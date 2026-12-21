#!/usr/bin/env python3
"""Hermes Chat dashboard: FastAPI + WebSockets, one file, no build step. Port 8788.

Two programs live here:
  * the web app (normal import, run by uvicorn in the dashboard venv);
  * the bridge (``__name__ == "__hermes_bridge__"``), which the app starts under Hermes's own Python.
    It attaches to the running gateway, the owner of every session, and relays JSON lines on stdio.

The app only ever reads state.db. Every write goes through Hermes itself.
"""
import asyncio
import json
import os
import sys
import uuid

HERMES = "/root/.hermes"

# ============================================================================ bridge (Hermes Python)
if __name__ == "__hermes_bridge__":
    from hermes_cli.gateway_client import GatewayClientError, connect_gateway
    from hermes_cli.gateway_runtime import attachable, discover_gateway_endpoint

    _wire = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # stray prints from imported code must not corrupt the JSON stream

    def emit(obj):
        _wire.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
        _wire.flush()

    def clip(value, limit=4000):
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        return text if len(text) <= limit else text[:limit] + " …"

    FORWARD = {"message.start", "message.delta", "message.complete", "thinking.delta", "tool.start",
               "tool.complete", "session.usage", "approval.request", "approval.settled",
               "clarify.request", "clarify.settled", "session.replay_gap", "turn.error"}

    def truncate(sid, keep):
        """Keep the newest ``keep`` messages, widened back to the start of a user turn so a tool call is
        never separated from its result. Dropped rows are archived (active = 0), not erased. Refused
        while a turn holds the session."""
        from hermes_state import SessionDB
        from persistence.conversation.messages import NewMessage, ReplaceMode
        with SessionDB() as db:
            messages = db.get_messages_as_conversation(sid)
            cut = max(0, len(messages) - keep)
            while cut > 0 and messages[cut].get("role") != "user":
                cut -= 1
            if cut == 0:
                return {"before": len(messages), "after": len(messages)}
            tail = messages[cut:]
            db._store.messages.replace_transcript(
                sid, [NewMessage.from_live(m) for m in tail], ReplaceMode.ARCHIVE_DROPPED,
                reject_active_turn_lease=True)
            return {"before": len(messages), "after": len(tail)}

    async def handle(client, op, a):
        sid = a.get("sid")
        if op == "create":
            s = await client.rpc("session.create", request_id=uuid.uuid4().hex, source="gui",
                                 model=a["model"], provider="openrouter", cwd="/root")
            return {"sid": s["stored_session_id"]}
        if op == "attach":
            s = await client.rpc("session.resume", session_id=sid)
            return {"sid": s["stored_session_id"], "prompts": s.get("prompts", []),
                    "generation": s.get("execution_generation", 0),
                    "running": any(p.get("status") == "started" for p in s.get("pending", []))}
        if op == "submit":
            return await client.rpc("prompt.submit", session_id=sid, input_id=uuid.uuid4().hex, text=a["text"])
        if op == "respond":
            field = "choice" if a["kind"] == "approval" else "answer"
            return await client.rpc(a["kind"] + ".respond", session_id=sid, prompt_id=a["prompt_id"],
                                    execution_generation=a["generation"], **{field: a["value"]})
        if op == "truncate":
            return await asyncio.to_thread(truncate, sid, a["keep"])
        snapshot = await client.rpc("session.resume", session_id=sid)
        if op == "stop":
            return await client.rpc("session.interrupt", session_id=sid,
                                    execution_generation=snapshot["execution_generation"])
        if op in ("model", "delete"):
            payload = {}
            if op == "model":
                payload = {"model": a["model"], "provider": "openrouter"}
                if a.get("confirm"):
                    payload["confirm"] = a["confirm"]
            return await client.rpc("session.mutate", session_id=sid, request_id=uuid.uuid4().hex,
                                    expected_revision=snapshot["revision"],
                                    expected_generation=snapshot["execution_generation"],
                                    operation=op, payload=payload)
        raise ValueError("unknown operation")

    async def answer(client, req):
        try:
            emit({"id": req["id"], "ok": await handle(client, req["op"], req.get("args", {}))})
        except GatewayClientError as exc:
            detail = getattr(exc, "data", None)
            detail = detail.get("detail") if isinstance(detail, dict) else None
            emit({"id": req["id"], "err": str(exc) + (f": {detail}" if detail else "")})
        except Exception as exc:
            emit({"id": req["id"], "err": f"{type(exc).__name__}: {exc}"})

    async def pump(client):
        while True:
            event = await client.events.get()
            if isinstance(event, Exception):
                return
            p = event.get("params", {})
            if p.get("type") not in FORWARD:
                continue
            body = dict(p.get("payload") or {})
            for key in ("result", "args"):
                if key in body:
                    body[key] = clip(body[key])
            emit({"ev": {"type": p["type"], "sid": p.get("session_id"),
                         "generation": p.get("execution_generation"), "payload": body}})

    async def commands(client):
        reader = asyncio.StreamReader(limit=16 * 1024 * 1024)
        await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
        tasks = set()
        while line := await reader.readline():
            task = asyncio.create_task(answer(client, json.loads(line)))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    async def bridge():
        # Attach only. Starting a gateway from here could take the place of the one that runs the bots.
        found = await asyncio.to_thread(discover_gateway_endpoint, HERMES)
        if not attachable(found):
            emit({"fatal": f"Hermes gateway is not reachable ({found.state}). Is it running?"})
            return
        async with connect_gateway(endpoint=found.endpoint) as client:
            emit({"ready": True})
            jobs = [asyncio.create_task(pump(client)), asyncio.create_task(commands(client))]
            await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
            for job in jobs:
                job.cancel()

    try:
        asyncio.run(bridge())
    except Exception as exc:
        emit({"fatal": f"Could not connect to the Hermes gateway: {exc}"})
    _wire.flush()
    os._exit(0)

# ============================================================================ web app (dashboard venv)
import base64
import re
import secrets
import sqlite3
import subprocess
import time
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from ruamel.yaml import YAML

ROOT = Path(HERMES)
STATE_DB = ROOT / "state.db"
UPLOADS = ROOT / "cache/scratch/uploads"
HERMES_BIN = ROOT / "hermes-agent/.hermes/bin/hermes"
MAX_UPLOAD = 100 * 1024 * 1024
MAX_FAILS, LOCK_SECONDS = 10, 300
COMPLETE_WINDOW = 15 * 60  # a finished turn reads "complete" this long, then "idle"

FREE_DEFAULT = "z-ai/glm-5.3:free"
# Offered in PAID mode when OpenRouter still lists them; prices always come from the live catalogue.
PAID = ["z-ai/glm-5.3-flash", "qwen/qwen4-35b-a3b", "mistralai/mistral-5-flash",
        "deepseek/deepseek-v4.1-flash-1214", "minimax/minimax-m3.1-flash", "meta/muse-ember-1.1",
        "anthropic/claude-haiku-5.5", "z-ai/glm-5.3"]


def load_env():
    env = {}
    for line in (ROOT / ".env").read_text(errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip("\"'")
    return env


PASSWORD = load_env().get("DASH_PASSWORD", "")
if not PASSWORD:
    raise SystemExit("DASH_PASSWORD not set in ~/.hermes/.env: refusing to start")


# ---------------------------------------------------------------------------- auth
class Guard:
    """Basic auth on every HTTP route and WebSocket, plus a same-origin check on anything that acts.

    Safari does not send Basic credentials on a WebSocket handshake, so the authenticated page also
    sets an HttpOnly cookie that is accepted for the WebSocket and nothing else."""

    def __init__(self, app):
        self.app = app
        self.fails = {}

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        status, message = self.check(scope, headers)
        if status == 200:
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await receive()
            return await send({"type": "websocket.close", "code": 1008})
        extra = {"WWW-Authenticate": 'Basic realm="Hermes", charset="UTF-8"'} if status == 401 else {}
        await JSONResponse({"detail": message}, status, extra)(scope, receive, send)

    def check(self, scope, headers):
        ip = (scope.get("client") or ("unknown",))[0]
        count, since = self.fails.get(ip, (0, 0))
        if count >= MAX_FAILS:
            if time.time() - since < LOCK_SECONDS:
                return 429, "Too many failed logins. Try again in a few minutes."
            self.fails.pop(ip, None)
            count = 0
        websocket = scope["type"] == "websocket"
        authorization = headers.get("authorization", "")
        allowed = False
        if authorization[:6].lower() == "basic ":
            try:
                user, _, password = base64.b64decode(authorization[6:]).decode().partition(":")
            except ValueError:
                user = password = ""
            allowed = (secrets.compare_digest(user.encode(), b"admin")
                       & secrets.compare_digest(password.encode(), PASSWORD.encode()))
            if not allowed:
                self.fails[ip] = (count + 1, time.time())
            else:
                self.fails.pop(ip, None)
        elif websocket:
            match = re.search(r"(?:^|;\s*)hermes_ws=([\w-]+)", headers.get("cookie", ""))
            allowed = bool(match) and secrets.compare_digest(match[1], WS_TOKEN)
        if not allowed:
            return 401, "Authentication required"
        if websocket or scope["method"] not in ("GET", "HEAD"):
            origin = headers.get("origin")
            if origin and urlsplit(origin).netloc != headers.get("host"):
                return 403, "Cross-origin request refused"
        return 200, ""


WS_TOKEN = secrets.token_urlsafe(32)


# ---------------------------------------------------------------------------- state.db (read only)
def query(sql, args=()):
    db = sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in db.execute(sql, args)]
    finally:
        db.close()


def plain(content):
    """Stored message content as text (multimodal content is stored as tagged JSON)."""
    if not isinstance(content, str):
        return ""
    raw = content.removeprefix("\x00json:")
    if raw is not content and raw != content:
        try:
            parts = json.loads(raw)
            if isinstance(parts, list):
                return "\n".join(p.get("text") or f"[{p.get('type', 'attachment')}]"
                                 for p in parts if isinstance(p, dict))
        except ValueError:
            pass
    return content


LIST_SQL = """
SELECT s.id, s.source, s.created_source, s.model, s.title, s.started_at, s.ended_at, s.message_count,
       COALESCE(s.input_tokens, 0) input_tokens, COALESCE(s.output_tokens, 0) output_tokens,
       COALESCE(s.cache_read_tokens, 0) cache_read_tokens,
       s.actual_cost_usd, s.estimated_cost_usd,
       COALESCE(s.last_activity_at, s.started_at) last_activity_at,
       (SELECT content FROM messages WHERE session_id = s.id AND role = 'user' AND active = 1
         ORDER BY id DESC LIMIT 1) last_user,
       (SELECT content FROM messages WHERE session_id = s.id AND role = 'user'
         ORDER BY id LIMIT 1) first_user,
       (SELECT role FROM messages WHERE session_id = s.id AND active = 1 ORDER BY id DESC LIMIT 1) last_role
FROM sessions s
WHERE COALESCE(s.hidden, 0) = 0 AND COALESCE(s.archived, 0) = 0
  AND COALESCE(s.end_reason, '') != 'compression' {extra}
ORDER BY last_activity_at DESC LIMIT 200
"""


def sessions(sid=None):
    now = time.time()
    active = {r["target_session_id"]: r for r in query(
        "SELECT target_session_id, status, payload_json FROM session_admissions"
        " WHERE status IN ('queued', 'started') ORDER BY status = 'started'")}
    children = {r["session_id"] for r in query("SELECT session_id FROM worker_executions WHERE status = 'running'")}
    rows = query(LIST_SQL.format(extra="AND s.id = ?" if sid else ""), (sid,) if sid else ())
    for row in rows:
        live = LIVE.get(row["id"])
        running = row["id"] in active or row["id"] in children or bool(live and live["running"])
        task = plain(row.pop("last_user"))
        first = plain(row.pop("first_user"))
        if row["id"] in active:  # the running turn's own prompt may not be in the transcript yet
            task = admitted_text(active[row["id"]]) or task
        recent = now - row["last_activity_at"] < COMPLETE_WINDOW
        if running:
            status = "thinking"
        elif row.pop("last_role") == "assistant" and recent:
            status = "complete"
        else:
            status = "idle"
        row.pop("last_role", None)
        made_by = row.pop("created_source")
        if row["source"] == "local":  # chats made here are stored as local, created by "desktop"
            row["source"] = "chat" if made_by == "desktop" else made_by or "local"
        actual, estimate = row.pop("actual_cost_usd"), row.pop("estimated_cost_usd")
        row.update(status=status, task=task[:400], title=(row["title"] or first or "New chat")[:90],
                   cost=actual if actual is not None else estimate, cost_estimated=actual is None,
                   waiting=bool(live and live["prompts"]), usage=live["usage"] if live else None,
                   mode="free" if str(row["model"] or "").endswith(":free") else "paid")
    return rows


def admitted_text(row):
    try:
        text = json.loads(row["payload_json"]).get("text")
    except (ValueError, AttributeError):
        return ""
    return plain(text)


def transcript(sid, limit=400):
    """Display blocks for a stored chat. While a turn is streaming, its own rows are left out: the live
    buffer already holds them."""
    live = LIVE.get(sid)
    cutoff = live["mark"] if live and live["running"] and live["whole"] else None
    rows = query("SELECT id, role, content, tool_calls, tool_call_id, _compressed_summary summary FROM messages"
                 " WHERE session_id = ? AND active = 1 AND (? IS NULL OR id <= ?) ORDER BY id DESC LIMIT ?",
                 (sid, cutoff, cutoff, limit))[::-1]
    out, tools = [], {}
    for row in rows:
        text = plain(row["content"])
        if row["role"] == "user" or row["summary"]:
            out.append({"role": "note" if row["summary"] else "user", "parts": [{"text": text}]})
        elif row["role"] == "assistant":
            if not out or out[-1]["role"] != "assistant":
                out.append({"role": "assistant", "parts": []})
            if text.strip():
                out[-1]["parts"].append({"text": text})
            try:
                calls = json.loads(row["tool_calls"] or "[]")
            except ValueError:
                calls = []
            for call in calls if isinstance(calls, list) else []:
                fn = call.get("function") or {}
                part = {"tool": fn.get("name") or "tool", "args": str(fn.get("arguments") or "")[:4000], "done": True}
                tools[call.get("id")] = part
                out[-1]["parts"].append(part)
        elif row["role"] == "tool" and row["tool_call_id"] in tools:
            tools[row["tool_call_id"]]["result"] = text[:4000]
    if cutoff is not None:
        out.append({"role": "user", "parts": [{"text": live["user"]}]})
    return out, len(rows) == limit


# ---------------------------------------------------------------------------- OpenRouter
CACHE = {}


def cached(key, seconds, load):
    """Last good value for ``seconds``; a failed refresh keeps serving the old one."""
    value, at = CACHE.get(key, (None, 0))
    if time.time() - at < seconds:
        return value
    try:
        value = load()
    except Exception as exc:
        print(f"{key}: refresh failed ({type(exc).__name__})", file=sys.stderr)
        seconds_left = min(seconds, 20)
        CACHE[key] = (value, time.time() - seconds + seconds_left)
        return value
    CACHE[key] = (value, time.time())
    return value


def openrouter(path, auth=False):
    headers = {"User-Agent": "hermes-dashboard"}
    if auth:
        headers["Authorization"] = "Bearer " + load_env().get("OPENROUTER_API_KEY", "")
    request = urllib.request.Request("https://openrouter.ai/api/v1/" + path, headers=headers)
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.load(response)["data"]


def usage():
    data = cached("usage", 30, lambda: openrouter("key", auth=True))
    if not data:
        return {"ok": False}
    free = data.get("free_model_daily_requests") or {}
    budget = next((b for b in data.get("budgets") or [] if b.get("reset_interval") == "daily"), None) or {}
    midnight = (int(time.time()) // 86400 + 1) * 86400  # OpenRouter's day is UTC
    return {"ok": True, "cost_today": data.get("usage_daily"),
            "free": {"used": free.get("used"), "limit": free.get("limit", 1000), "remaining": free.get("remaining")},
            "budget": {"limit": budget.get("limit_usd"), "remaining": budget.get("remaining_usd")},
            "resets_at": midnight}


def free_models():
    """glm-5.3:free first, then the free fallbacks already in config.yaml."""
    names = [FREE_DEFAULT]
    try:
        config = YAML(typ="safe").load((ROOT / "config.yaml").read_text()) or {}
        names += [m.get("model") for m in config.get("fallback_providers") or [] if isinstance(m, dict)]
    except Exception:
        pass
    return [n for n in dict.fromkeys(names) if isinstance(n, str) and n.endswith(":free")]


def models():
    listed = cached("models", 3600, lambda: {m["id"]: m for m in openrouter("models")}) or {}

    def entry(name):
        info = listed.get(name) or {}
        price = info.get("pricing") or {}
        return {"id": name, "name": re.sub(r"^.*?: ", "", info.get("name") or name),
                "context": info.get("context_length"),
                "in": float(price["prompt"]) * 1e6 if "prompt" in price else None,
                "out": float(price["completion"]) * 1e6 if "completion" in price else None}
    # Without a catalogue the prices are unknown, so paid mode falls back to the one named default.
    paid = [n for n in PAID if n in listed] or PAID[:1]
    return {"free": [entry(n) for n in free_models() if not listed or n in listed] or [entry(FREE_DEFAULT)],
            "paid": [entry(n) for n in paid]}


def require_model(name):
    if name not in {m["id"] for group in models().values() for m in group}:
        raise HTTPException(400, "Unknown model")
    return name


# ---------------------------------------------------------------------------- bridge client + live state
LIVE = {}      # session id -> the turn being streamed and the last usage figures
CLIENTS = set()  # one queue per open browser tab


def live_of(sid):
    return LIVE.setdefault(sid, {"running": False, "whole": False, "mark": 0, "user": "", "parts": [],
                                 "prompts": {}, "usage": None, "pending_user": None})


def broadcast(message):
    for queue in list(CLIENTS):
        try:
            queue.put_nowait(message)
        except asyncio.QueueFull:  # a stalled tab: drop it, the page reconnects and reloads
            CLIENTS.discard(queue)
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(None)


class Bridge:
    def __init__(self):
        self.process = None
        self.waiting = {}
        self.attached = set()
        self.lock = asyncio.Lock()
        self.reader = None

    async def start(self):
        async with self.lock:
            if self.process and self.process.returncode is None:
                return
            command = json.loads(await asyncio.to_thread(
                subprocess.check_output, [str(HERMES_BIN), "--print-runtime-command"], text=True, timeout=30))
            boot, found, _ = command[-1].partition("runpy.run_module(")
            if not found:
                raise HTTPException(503, "This Hermes version has an unknown launcher format")
            command[-1] = boot + f"runpy.run_path({str(Path(__file__).resolve())!r}, run_name='__hermes_bridge__')"
            env = {**os.environ, "HERMES_HOME": HERMES}
            process = await asyncio.create_subprocess_exec(
                *command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, limit=64 * 1024 * 1024, env=env)
            try:
                first = json.loads(await asyncio.wait_for(process.stdout.readline(), 45) or b"{}")
            except (TimeoutError, ValueError):
                first = {}
            if not first.get("ready"):
                if process.returncode is None:
                    process.kill()
                raise HTTPException(503, first.get("fatal") or "The Hermes bridge did not start")
            self.process = process
            self.attached.clear()
            self.reader = asyncio.create_task(self.read(process))

    async def read(self, process):
        try:
            while line := await process.stdout.readline():
                message = json.loads(line)
                if "ev" in message:
                    try:
                        await on_event(message["ev"])
                    except Exception as exc:
                        print(f"event {message['ev'].get('type')}: {exc!r}", file=sys.stderr)
                elif future := self.waiting.pop(message.get("id"), None):
                    if not future.done():
                        future.set_result(message)
        finally:
            if process.returncode is None:
                process.kill()
            await process.wait()
            self.attached.clear()
            for future in self.waiting.values():
                if not future.done():
                    future.set_result({"err": "The connection to the Hermes gateway was lost"})
            self.waiting.clear()
            interrupted = [sid for sid, live in LIVE.items() if live["running"]]
            for sid in interrupted:
                LIVE[sid].update(running=False, parts=[], prompts={}, whole=False)
            if not CLOSING.is_set():
                broadcast({"t": "resync"})
                if interrupted:
                    spawn(self.recover(interrupted))

    async def recover(self, sids):
        """The gateway's turns outlive this bridge: find it again and re-attach to them."""
        for delay in (1, 2, 5, 10, 20, 30, 60):
            await asyncio.sleep(delay)
            try:
                for sid in sids:
                    await self.attach(sid)
                return broadcast({"t": "resync"})
            except HTTPException:
                continue

    async def call(self, op, timeout=60, **args):
        await self.start()
        rid, future = uuid.uuid4().hex, asyncio.get_running_loop().create_future()
        self.waiting[rid] = future
        try:
            self.process.stdin.write(json.dumps({"id": rid, "op": op, "args": args}).encode() + b"\n")
            await self.process.stdin.drain()
            reply = await asyncio.wait_for(future, timeout)
        except (ConnectionError, TimeoutError) as exc:
            raise HTTPException(504, "The Hermes gateway did not answer") from exc
        finally:
            self.waiting.pop(rid, None)
        if "err" in reply:
            raise HTTPException(409, friendly(reply["err"]))
        return reply["ok"]

    async def attach(self, sid):
        """Subscribe to a session's events (once per bridge process)."""
        if sid in self.attached and self.process and self.process.returncode is None:
            return
        state = await self.call("attach", sid=sid)
        self.attached.add(sid)
        live = live_of(sid)
        if not live["running"]:
            live["running"] = state["running"]
        live["prompts"] = {p["prompt_id"]: p for p in state["prompts"]}


def friendly(error):
    known = {"session_busy": "This chat is busy. Wait for the reply or press Stop first.",
             "TurnLeaseLost": "This chat is busy. Wait for the reply or press Stop first.",
             "CompressionInProgress": "Hermes is compacting this chat right now. Try again shortly.",
             "revision_conflict": "The chat changed in the meantime. Try again.",
             "stale_generation": "The chat changed in the meantime. Try again.",
             "permission_denied": "Hermes does not allow the dashboard to change this session.",
             "not_found": "Hermes no longer has this session."}
    return next((text for code, text in known.items() if code in error), error)


BRIDGE = None
CLOSING = asyncio.Event()
TASKS = set()


def spawn(coroutine):
    task = asyncio.create_task(coroutine)
    TASKS.add(task)
    task.add_done_callback(TASKS.discard)


async def on_event(event):
    sid, kind, p = event["sid"], event["type"], event["payload"]
    if not sid:
        return
    live = live_of(sid)
    parts = live["parts"]
    if kind == "message.start":
        user = live["pending_user"]
        if user is None:  # the turn was started elsewhere (Telegram, CLI)
            row = await asyncio.to_thread(
                query, "SELECT payload_json, transcript_mark FROM session_admissions"
                       " WHERE target_session_id = ? AND status = 'started' ORDER BY seq DESC LIMIT 1", (sid,))
            user = admitted_text(row[0]) if row else ""
            live["mark"] = (row[0]["transcript_mark"] if row else 0) or 0
        live.update(running=True, whole=True, user=user, parts=[], pending_user=None, prompts={})
        broadcast({"t": "start", "sid": sid, "user": user})
    elif kind == "message.delta":
        text = p.get("text") or ""
        if parts and "text" in parts[-1]:
            parts[-1]["text"] += text
        else:
            parts.append({"text": text})
        broadcast({"t": "delta", "sid": sid, "text": text})
    elif kind == "thinking.delta":
        broadcast({"t": "thinking", "sid": sid, "text": (p.get("text") or "")[:200]})
    elif kind == "tool.start":
        part = {"tool": p.get("tool_name") or "tool", "args": p.get("args") or "", "id": p.get("tool_call_id"),
                "done": False}
        parts.append(part)
        broadcast({"t": "tool", "sid": sid, "part": part})
    elif kind == "tool.complete":
        for part in parts:
            if part.get("id") == p.get("tool_call_id") and "tool" in part:
                part.update(done=True, error=bool(p.get("is_error")), result=p.get("result") or "")
                broadcast({"t": "tool", "sid": sid, "part": part})
    elif kind == "session.usage":
        u = p.get("usage") or {}
        live["usage"] = {k: u.get(k) for k in ("model", "context_used", "context_max", "context_percent")}
        broadcast({"t": "usage", "sid": sid, "usage": live["usage"]})
    elif kind in ("approval.request", "clarify.request"):
        live["prompts"][p["prompt_id"]] = p
        broadcast({"t": "prompt", "sid": sid, "prompt": p})
    elif kind in ("approval.settled", "clarify.settled"):
        live["prompts"].pop(p.get("prompt_id"), None)
        broadcast({"t": "settled", "sid": sid, "prompt_id": p.get("prompt_id")})
    elif kind == "message.complete":
        live.update(running=False, parts=[], prompts={})
        outcome = p.get("outcome") or "completed"
        broadcast({"t": "done", "sid": sid, "outcome": outcome, "text": p.get("text") or "",
                   "warning": p.get("warning") or "", "model": (p.get("usage") or {}).get("model")})
        CACHE.pop("usage", None)
    elif kind == "session.replay_gap":
        BRIDGE.attached.discard(sid)
        live.update(running=False, parts=[], whole=False)
        spawn(reattach(sid))


async def reattach(sid):
    try:
        await BRIDGE.attach(sid)
    except HTTPException as exc:
        print(f"re-attach failed: {exc.detail}", file=sys.stderr)
    broadcast({"t": "resync"})


# ---------------------------------------------------------------------------- routes
@asynccontextmanager
async def lifespan(_app):
    global BRIDGE
    UPLOADS.mkdir(parents=True, exist_ok=True)
    BRIDGE = Bridge()
    try:
        await BRIDGE.start()
    except Exception as exc:  # the page still works for history; the next action retries
        print(f"bridge: {getattr(exc, 'detail', exc)}", file=sys.stderr)
    yield
    CLOSING.set()
    if BRIDGE.process and BRIDGE.process.returncode is None:
        BRIDGE.process.kill()
    if BRIDGE.reader:
        await asyncio.wait([BRIDGE.reader], timeout=5)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(Guard)


@app.get("/")
async def index(request: Request):
    nonce = secrets.token_urlsafe(16)
    host = re.sub(r"[^\w.:\[\]-]", "", request.headers.get("host", ""))
    response = HTMLResponse(PAGE.replace("__NONCE__", nonce))
    response.headers.update({
        "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline';"
                                   f" img-src 'self' data:; connect-src 'self' ws://{host} wss://{host};"
                                   " base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})
    response.set_cookie("hermes_ws", WS_TOKEN, httponly=True, samesite="strict", path="/ws")
    return response


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/api/state")
def api_state():
    """Everything the sidebar and the crew panel show."""
    rows = sessions()
    return {"sessions": rows, "running": sum(r["status"] == "thinking" for r in rows),
            "gateway": bool(BRIDGE.process and BRIDGE.process.returncode is None)}


@app.get("/api/usage")
def api_usage():
    return usage()


@app.get("/api/models")
def api_models():
    return models()


def known(sid):
    row = sessions(sid)
    if not row:
        raise HTTPException(404, "No such session")
    return row[0]


@app.get("/api/sessions/{sid}")
async def api_session(sid: str):
    info = await asyncio.to_thread(known, sid)
    if info["status"] == "thinking":
        try:
            await BRIDGE.attach(sid)
        except HTTPException:
            pass  # still readable, just not live
    messages, clipped = await asyncio.to_thread(transcript, sid)
    live = LIVE.get(sid)
    return {"session": info, "messages": messages, "clipped": clipped,
            "live": {"running": live["running"], "parts": live["parts"],
                     "prompts": list(live["prompts"].values())} if live else None}


@app.post("/api/sessions/{sid}/model")
async def api_model(sid: str, request: Request):
    body = await request.json()
    await asyncio.to_thread(known, sid)
    name = await asyncio.to_thread(require_model, body.get("model"))
    result = await BRIDGE.call("model", sid=sid, model=name, confirm=body.get("confirm"))
    if result.get("status") == "confirmation_required":
        return {"ok": False, "confirm": result.get("confirm"), "message": result.get("confirm_message")}
    return {"ok": True, "model": name}


@app.post("/api/sessions/{sid}/compact")
async def api_compact(sid: str, request: Request):
    keep = (await request.json()).get("keep", 10)
    if not isinstance(keep, int) or isinstance(keep, bool) or not 1 <= keep <= 1000:
        raise HTTPException(400, "keep must be a number from 1 to 1000")
    if (await asyncio.to_thread(known, sid))["status"] == "thinking":
        raise HTTPException(409, friendly("session_busy"))
    result = await BRIDGE.call("truncate", sid=sid, keep=keep)
    if sid in LIVE:
        LIVE[sid]["usage"] = None  # measured before the cut
    return {"ok": True, **result}


@app.post("/api/sessions/{sid}/stop")
async def api_stop(sid: str):
    await asyncio.to_thread(known, sid)
    await BRIDGE.call("stop", sid=sid)
    return {"ok": True}


@app.post("/api/sessions/{sid}/respond")
async def api_respond(sid: str, request: Request):
    body = await request.json()
    prompt = live_of(sid)["prompts"].get(body.get("prompt_id"))
    if not prompt:
        raise HTTPException(409, "That question was already answered")
    result = await BRIDGE.call("respond", sid=sid, kind=prompt["kind"], prompt_id=prompt["prompt_id"],
                               generation=prompt["execution_generation"], value=str(body.get("value", "")))
    return {"ok": True, "status": result.get("status")}


@app.delete("/api/sessions/{sid}")
async def api_delete(sid: str):
    if (await asyncio.to_thread(known, sid))["status"] == "thinking":
        raise HTTPException(409, friendly("session_busy"))
    await BRIDGE.call("delete", sid=sid)
    LIVE.pop(sid, None)
    BRIDGE.attached.discard(sid)
    broadcast({"t": "deleted", "sid": sid})
    return {"ok": True}


@app.post("/api/upload")
async def api_upload(request: Request, file: UploadFile = File(...)):
    name = re.sub(r"[^\w.\- ]", "_", Path(file.filename or "file").name).strip(". ")[-120:] or "file"
    path = UPLOADS / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}-{name}"
    size = 0
    try:
        with open(path, "xb") as handle:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Files can be up to 100 MB")
                await asyncio.to_thread(handle.write, chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {"name": name, "path": str(path), "size": size}


async def send_prompt(message, queue):
    """One chat message from the browser. A draft (no session yet) becomes a session here, on its model."""
    sid, draft = message.get("sid"), message.get("draft")
    try:
        text = str(message.get("text") or "").strip()
        files = []
        for item in message.get("files") or []:
            path = Path(str(item)).resolve()
            if path.parent != UPLOADS.resolve() or not path.is_file():
                raise HTTPException(400, "Unknown attachment")
            files.append(str(path))
        if files:
            text = (text + "\n\nAttached files:\n" + "\n".join(f"- {f}" for f in files)).strip()
        if not text:
            raise HTTPException(400, "Nothing to send")
        if sid:
            await asyncio.to_thread(known_or_live, sid)
            if live_of(sid)["running"]:
                raise HTTPException(409, friendly("session_busy"))
            await BRIDGE.attach(sid)
        else:
            name = await asyncio.to_thread(require_model, message.get("model"))
            sid = (await BRIDGE.call("create", model=name))["sid"]
            BRIDGE.attached.add(sid)
            live_of(sid)
            queue.put_nowait({"t": "created", "draft": draft, "sid": sid})
        live = live_of(sid)
        mark = await asyncio.to_thread(query, "SELECT COALESCE(MAX(id), 0) m FROM messages WHERE session_id = ?", (sid,))
        live.update(pending_user=text, mark=mark[0]["m"])
        try:
            await BRIDGE.call("submit", sid=sid, text=text)
        except HTTPException:
            live["pending_user"] = None
            raise
    except Exception as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else f"{type(exc).__name__}: {exc}"
        queue.put_nowait({"t": "error", "sid": sid, "draft": draft, "text": str(detail)})


def known_or_live(sid):
    return LIVE.get(sid) or known(sid)


@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    queue = asyncio.Queue(maxsize=5000)
    CLIENTS.add(queue)

    async def writer():
        while (message := await queue.get()) is not None:
            await socket.send_json(message)
        await socket.close(1013)

    task = asyncio.create_task(writer())
    try:
        while True:
            try:
                message = json.loads(await socket.receive_text())
            except ValueError:
                continue
            if isinstance(message, dict) and message.get("t") == "send":
                spawn(send_prompt(message, queue))
            elif isinstance(message, dict) and message.get("t") == "ping":
                queue.put_nowait({"t": "pong"})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        CLIENTS.discard(queue)
        task.cancel()


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover,interactive-widget=resizes-content">
<title>Hermes</title>
<style>
:root{color-scheme:light dark;
--bg:light-dark(#f7f8f6,#171a19);--side:light-dark(#eceeea,#111413);--card:light-dark(#fff,#202423);
--ink:light-dark(#1b211f,#e7ebe8);--dim:light-dark(#5d6764,#98a39f);--line:light-dark(#d7dcd7,#313836);
--accent:light-dark(#0d6b5c,#5cc4ae);--on:light-dark(#fff,#08211c);--user:light-dark(#dfe9e4,#26332f);
--paid:light-dark(#8f5200,#e5ae5c);--bad:light-dark(#b3261e,#f2938c);--code:light-dark(#eef0ed,#131615)}
*{box-sizing:border-box}html,body{height:100%;margin:0}
body{font:15px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--ink);overflow:hidden}
button,input,textarea{font:inherit;color:inherit}button{cursor:pointer;background:none;border:0;border-radius:8px}
:focus-visible{outline:2px solid var(--accent);outline-offset:1px}[hidden]{display:none!important}
.app{display:grid;grid-template-columns:280px minmax(0,1fr) 300px;height:100dvh}
.app.nocrew{grid-template-columns:280px minmax(0,1fr)}.app.nocrew .crew{display:none}
.side,.crew{background:var(--side);display:flex;flex-direction:column;min-height:0;padding:env(safe-area-inset-top) 0 env(safe-area-inset-bottom)}
.side{border-right:1px solid var(--line)}.crew{border-left:1px solid var(--line)}
.top{display:flex;align-items:center;justify-content:space-between;padding:14px 16px 8px}
.top b{font-size:17px;letter-spacing:-.01em}
.new{margin:4px 12px 8px;padding:9px 12px;background:var(--accent);color:var(--on);font-weight:600;text-align:left}
.list{flex:1;overflow-y:auto;padding:0 8px}
.item{display:block;width:100%;text-align:left;padding:8px 10px;margin:1px 0}
.item:hover{background:color-mix(in srgb,var(--ink) 6%,transparent)}.item.on{background:var(--card)}
.item span{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.item small,.dim{color:var(--dim);font-size:12.5px}
.toggle{display:flex;gap:8px;align-items:center;padding:8px 18px;color:var(--dim);font-size:13px}
.use{border-top:1px solid var(--line);padding:12px 16px;font-size:13px}
.row{display:flex;justify-content:space-between;gap:10px}.row b{font-weight:600;font-variant-numeric:tabular-nums}
.bar{height:5px;border-radius:3px;background:var(--line);margin:4px 0 8px;overflow:hidden}.bar i{display:block;height:100%;background:var(--accent)}
.bar.paid i{background:var(--paid)}
.main{display:flex;flex-direction:column;min-width:0;min-height:0;padding-top:env(safe-area-inset-top)}
.head{display:flex;align-items:center;gap:6px;padding:10px 14px;border-bottom:1px solid var(--line)}
.head h1{font-size:15px;font-weight:600;margin:0;flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.btn{padding:6px 10px;border:1px solid var(--line);font-size:13.5px;white-space:nowrap}.btn:hover{background:var(--card)}
.btn:disabled{opacity:.45;cursor:default}.danger{color:var(--bad)}.icon{padding:6px 9px;font-size:17px;line-height:1.2}
.menu{display:none}.info{display:flex;flex-wrap:wrap;gap:2px 16px;align-items:center;padding:6px 16px;border-bottom:1px solid var(--line);font-size:12.5px;color:var(--dim);font-variant-numeric:tabular-nums}
.info .bar{width:90px;margin:0;display:inline-block;vertical-align:middle}
.scroll{flex:1;overflow-y:auto;overflow-wrap:anywhere}.msgs{max-width:780px;margin:0 auto;padding:22px 18px 30px}
.m{margin:0 0 20px}.m.user{display:flex;justify-content:flex-end}
.m.user>div{background:var(--user);padding:9px 14px;border-radius:16px 16px 4px 16px;max-width:85%;white-space:pre-wrap}
.m.note{color:var(--dim);font-size:13.5px;border:1px dashed var(--line);border-radius:8px;padding:8px 12px;white-space:pre-wrap;max-height:180px;overflow:auto}
.md>:first-child{margin-top:0}.md>:last-child{margin-bottom:0}.md p,.md ul,.md ol{margin:.6em 0}.md ul,.md ol{padding-left:1.5em}
.md h1,.md h2,.md h3,.md h4{line-height:1.3;margin:1.1em 0 .4em;font-size:1.06em}.md h1{font-size:1.3em}.md h2{font-size:1.17em}
.md code{background:var(--code);padding:.12em .35em;border-radius:4px;font:.9em ui-monospace,Menlo,Consolas,monospace}
.md pre,.tool pre{background:var(--code);border:1px solid var(--line);border-radius:8px;padding:11px 13px;overflow-x:auto;font:13px/1.5 ui-monospace,Menlo,Consolas,monospace;margin:.7em 0}
.md pre code{background:none;padding:0;font:inherit}.cp{float:right;font-size:12px;color:var(--dim);padding:0 6px;margin-left:8px}
.md blockquote{margin:.7em 0;padding-left:13px;border-left:3px solid var(--line);color:var(--dim)}.md a{color:var(--accent)}
.tw{overflow-x:auto}.md table{border-collapse:collapse;font-size:14px}.md th,.md td{border:1px solid var(--line);padding:5px 9px;text-align:left}
.md hr{border:0;border-top:1px solid var(--line);margin:1.2em 0}
.tool{margin:8px 0;font-size:13px;border:1px solid var(--line);border-radius:8px;background:var(--card)}
.tool summary{cursor:pointer;padding:6px 11px;color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.tool summary b{color:var(--ink);font-weight:600}
.tool pre{margin:0 10px 10px;max-height:260px;overflow:auto;white-space:pre-wrap}
.ask{border:1px solid var(--paid);border-radius:10px;background:var(--card);padding:12px 14px;margin:0 0 18px}
.ask pre{white-space:pre-wrap;background:var(--code);padding:9px;border-radius:6px;font:13px/1.5 ui-monospace,Menlo,monospace}
.ask .btn{margin:6px 6px 0 0}.ask input{width:100%;padding:8px;border:1px solid var(--line);border-radius:8px;background:var(--bg);margin-top:8px;font-size:16px}
.err{color:var(--bad);font-size:14px;margin:0 0 18px}.think{color:var(--dim);font-size:13.5px;display:flex;gap:9px;align-items:center}
.dot{flex:none;width:8px;height:8px;border-radius:50%;background:var(--dim);display:inline-block}.dot.thinking{background:var(--accent);animation:p 1.3s infinite}.dot.complete{background:var(--accent)}.dot.waiting{background:var(--paid)}
@keyframes p{50%{opacity:.25}}@media(prefers-reduced-motion:reduce){.dot{animation:none!important}}
.empty{padding-top:16vh;text-align:center}.empty h2{font-size:25px;font-weight:600;letter-spacing:-.02em;margin:0 0 6px}
.foot{padding:0 14px calc(14px + env(safe-area-inset-bottom))}
.box{max-width:780px;margin:0 auto;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:9px}
.box:focus-within{border-color:var(--accent)}
.box textarea{display:block;width:100%;resize:none;border:0;outline:0;background:none;padding:5px 8px;max-height:200px;font-size:16px;line-height:1.5}
.tools{display:flex;gap:6px;align-items:center;margin-top:5px}.tools .sp{flex:1}
.send{background:var(--accent);color:var(--on);font-weight:600;padding:6px 15px}.send:disabled{opacity:.4;cursor:default}
.chips{display:flex;flex-wrap:wrap;gap:6px;padding:2px 6px}.chip{background:var(--code);border-radius:7px;padding:2px 4px 2px 9px;font-size:13px}
.tag{font-size:11.5px;font-weight:700;color:var(--accent)}.tag.paid{color:var(--paid)}
.crew .list{padding:0 12px 16px}.job{display:block;width:100%;text-align:left;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:8px;font-size:13.5px}
.job p{margin:4px 0;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;overflow-wrap:anywhere}
.job .st{display:flex;gap:7px;align-items:center;font-size:12.5px;font-weight:600}.sec{font-size:13px;font-weight:600;margin:12px 2px 6px;color:var(--dim)}
dialog{border:1px solid var(--line);border-radius:14px;background:var(--card);color:var(--ink);width:min(460px,calc(100vw - 28px));max-height:85dvh;padding:18px;overflow:auto}
dialog::backdrop{background:#0007}dialog h2{font-size:17px;margin:0 0 8px}dialog p{margin:0 0 12px;white-space:pre-wrap}
dialog .end{display:flex;justify-content:flex-end;gap:8px;margin-top:14px}dialog input{width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);font-size:16px}
.seg{display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--line);border-radius:10px;padding:3px;margin-bottom:8px}.seg button{padding:6px}.seg .on{background:var(--accent);color:var(--on);font-weight:600}
.opt{display:flex;justify-content:space-between;gap:12px;width:100%;text-align:left;padding:9px 10px}.opt:hover{background:var(--code)}.opt.on{background:var(--user)}.opt small{color:var(--dim);white-space:nowrap;font-variant-numeric:tabular-nums;padding-top:2px}
.shade{display:none}
@media(max-width:1150px){.app,.app.nocrew{grid-template-columns:280px minmax(0,1fr)}
.crew{display:flex!important;position:fixed;inset:0 0 0 auto;width:min(330px,88vw);z-index:5;transform:translateX(102%);visibility:hidden;transition:transform .18s,visibility .18s}.showcrew .crew{transform:none;visibility:visible}
.showcrew .shade,.showside .shade{display:block;position:fixed;inset:0;background:#0007;z-index:4}}
@media(max-width:760px){.app,.app.nocrew{grid-template-columns:minmax(0,1fr)}.menu{display:block}
.side{position:fixed;inset:0 auto 0 0;width:min(310px,86vw);z-index:5;transform:translateX(-102%);visibility:hidden;transition:transform .18s,visibility .18s}.showside .side{transform:none;visibility:visible}
.head{padding:8px 8px}.lbl{display:none}.msgs{padding:16px 14px 24px}.foot{padding-inline:8px}.hide{display:none}}
</style></head><body>
<div class="app" id="app">
<nav class="side" aria-label="Chats"><div class="top"><b>Hermes</b><small class="dim" id="conn">connecting…</small></div>
<button class="new" id="new">New chat</button><div class="list" id="list"></div>
<label class="toggle"><input type="checkbox" id="all"> Show one-shot runs and subagents</label>
<div class="use" id="use">Loading usage…</div></nav>
<main class="main"><header class="head"><button class="icon menu" id="menu" aria-label="Open chats"><svg width="18" height="14" viewBox="0 0 18 14" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M0 1h18M0 7h18M0 13h18"/></svg></button><h1 id="title">New chat</h1>
<button class="btn" id="compact">Compact<span class="lbl"> context</span></button><button class="btn danger" id="del">Delete<span class="lbl"> memory</span></button>
<button class="btn" id="crewb">Crew <b id="cn">0</b></button></header>
<div class="info" id="info" hidden></div>
<div class="scroll" id="scroll"><div class="msgs" id="msgs"></div></div>
<footer class="foot"><form class="box" id="form"><div class="chips" id="chips"></div>
<textarea id="text" rows="1" placeholder="Message Hermes" aria-label="Message"></textarea>
<div class="tools"><button type="button" class="btn" id="attach">Attach</button><input type="file" id="file" multiple hidden>
<button type="button" class="btn" id="model"></button><span class="sp"></span>
<button type="button" class="btn" id="stop" hidden>Stop</button><button class="send" id="send">Send</button></div></form></footer></main>
<aside class="crew" aria-label="Crew"><div class="top"><b>Crew</b><small class="dim" id="csum"></small></div><div class="list" id="crew"></div></aside>
<div class="shade" id="shade"></div></div>
<dialog id="dlg"></dialog>
<script nonce="__NONCE__">
"use strict";
const $=id=>document.getElementById(id);
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};
const store={get(k,d){try{return localStorage.getItem(k)??d}catch{return d}},set(k,v){try{localStorage.setItem(k,v)}catch{}}};
const money=v=>v==null?"–":v===0?"$0":"$"+(v>0&&v<.01?v.toFixed(5):v.toFixed(v<1?3:2));
const num=n=>n>=1e6?(n/1e6).toFixed(1)+"M":n>=1e3?(n/1e3).toFixed(1)+"k":String(n||0);
const clock=t=>{const d=new Date(t*1000),n=new Date();return d.toDateString()===n.toDateString()?d.toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"}):d.toLocaleDateString([],{month:"short",day:"numeric"})+" "+d.toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"})};
let models={free:[],paid:[]},state={sessions:[]},cur=null,sock,files=[],seq=0;
// A chat view: one per open session or draft. `live` is the turn being streamed.
const views=new Map();
const draft=()=>({key:"draft-"+Date.now()+"-"+(++seq),sid:null,model:store.get("model","z-ai/glm-5.3:free"),messages:[],live:null,prompts:[],error:"",busy:false,text:"",files:[]});

async function api(path,opt={}){if(opt.json!==undefined){opt.body=JSON.stringify(opt.json);opt.headers={"Content-Type":"application/json"}}
 const r=await fetch(path,opt);const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(typeof j.detail==="string"?j.detail:"Request failed ("+r.status+")");return j}

/* markdown: everything is escaped first; only the tags written here can appear */
const esc=s=>s.replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
function inline(src){const keep=[],hold=h=>"\u0001"+(keep.push(h)-1)+"\u0002";
 let s=src.replace(/[\u0001\u0002]/g,"").replace(/(`+)([\s\S]*?[^`])\1(?!`)/g,(_,t,c)=>hold("<code>"+esc(c.trim())+"</code>"));
 s=esc(s);const link=(u,t)=>hold('<a href="'+u+'" target="_blank" rel="noopener noreferrer">')+t+hold("</a>");
 s=s.replace(/\[([^\[\]]+)\]\((https?:\/\/[^\s()]+(?:\([^\s()]*\)[^\s()]*)*)\)/g,(_,t,u)=>link(u,t))
  .replace(/(^|[\s(])(https?:\/\/[^\s<\u0001]+[^\s<\u0001.,;:!?)])/g,(_,p,u)=>p+link(u,u))
  .replace(/\*\*(?=\S)([\s\S]+?)\*\*/g,"<strong>$1</strong>").replace(/(^|[^\w*])\*(?=\S)([^*\n]+?)\*(?!\w)/g,"$1<em>$2</em>")
  .replace(/(^|[^\w])_(?=\S)([^_\n]+?)_(?!\w)/g,"$1<em>$2</em>").replace(/~~(?=\S)([^~]+)~~/g,"<del>$1</del>");
 for(let i=0;i<3;i++)s=s.replace(/\u0001(\d+)\u0002/g,(_,n)=>keep[n]);return s}
function md(src){const L=src.replace(/\r\n?/g,"\n").split("\n");let out="",i=0;
 const item=/^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/,fence=/^\s*(`{3,}|~{3,})(.*)$/,cells=r=>r.trim().replace(/^\||\|$/g,"").split(/(?<!\\)\|/).map(c=>c.trim().replace(/\\\|/g,"|"));
 const sep=r=>r!=null&&r.includes("-")&&/^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(r);
 const list=base=>{const ord=/^\d/.test(L[i].match(item)[2]);let h=ord?'<ol start="'+parseInt(L[i].match(item)[2])+'">':"<ul>";
  while(i<L.length){const m=L[i].match(item);if(!m||m[1].length<base||/^\d/.test(m[2])!==ord&&m[1].length===base)break;
   i++;const body=[m[3]];const pad=m[1].length+m[2].length+1;
   while(i<L.length){const n=L[i].match(item);if(n&&n[1].length<=m[1].length)break;
    if(!L[i].trim()){if(L[i+1]!=null&&/^\s/.test(L[i+1])&&L[i+1].search(/\S/)>=Math.min(pad,2)+m[1].length){body.push("");i++;continue}break}
    if(!n&&L[i].search(/\S/)<=m[1].length&&/^\s*(#{1,6}\s|```|>)/.test(L[i]))break;
    body.push(L[i].replace(new RegExp("^\\s{0,"+pad+"}"),""));i++}
   const inner=body.join("\n").replace(/^\[( |x|X)\] /,(_,c)=>c===" "?"☐ ":"☑ ");
   h+="<li>"+(body.length>1?md(inner).replace(/^<p>([\s\S]*?)<\/p>/,"$1"):inline(inner))+"</li>";
   let k=i;while(k<L.length&&!L[k].trim())k++;if(k>i&&L[k]!=null){const n=L[k].match(item);if(n&&n[1].length===m[1].length&&/^\d/.test(n[2])===ord)i=k}}
  return h+(ord?"</ol>":"</ul>")};
 while(i<L.length){const l=L[i];let m;
  if(!l.trim()){i++;continue}
  if(m=l.match(fence)){const end=m[1],c=[];i++;while(i<L.length&&!(L[i].trim().startsWith(end)&&!L[i].trim().replace(/[`~]/g,"")))c.push(L[i++]);i++;out+='<pre><button type="button" class="cp">Copy</button><code>'+esc(c.join("\n"))+"</code></pre>";continue}
  if(m=l.match(/^(#{1,6})\s+(.*?)\s*#*$/)){out+="<h"+Math.min(m[1].length,4)+">"+inline(m[2])+"</h"+Math.min(m[1].length,4)+">";i++;continue}
  if(/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)){out+="<hr>";i++;continue}
  if(/^\s*>/.test(l)){const q=[];while(i<L.length&&/^\s*>/.test(L[i]))q.push(L[i++].replace(/^\s*> ?/,""));out+="<blockquote>"+md(q.join("\n"))+"</blockquote>";continue}
  if(l.includes("|")&&sep(L[i+1])){out+='<div class="tw"><table><tr>'+cells(l).map(c=>"<th>"+inline(c)+"</th>").join("")+"</tr>";i+=2;while(i<L.length&&L[i].includes("|")&&L[i].trim())out+="<tr>"+cells(L[i++]).map(c=>"<td>"+inline(c)+"</td>").join("")+"</tr>";out+="</table></div>";continue}
  if(m=l.match(item)){out+=list(m[1].length);continue}
  const p=[l];i++;while(i<L.length&&L[i].trim()&&!fence.test(L[i])&&!/^(#{1,6}\s|\s*>)/.test(L[i])&&!item.test(L[i])&&!(L[i].includes("|")&&sep(L[i+1])))p.push(L[i++]);
  out+="<p>"+inline(p.join("\n")).replace(/\n/g,"<br>")+"</p>"}
 return out}

/* messages */
function partNode(p,old){if("text" in p){const d=old&&old.classList.contains("md")?old:el("div","md");d.innerHTML=md(p.text);return d}
 const d=old&&old.tagName==="DETAILS"?old:el("details","tool");d.replaceChildren();const s=el("summary");
 let hint=p.args||"";try{const a=JSON.parse(hint);hint=a.command||a.path||a.query||a.url||Object.values(a).find(v=>typeof v==="string")||""}catch{}
 s.append(el("b","",p.tool),"  "+(p.done?p.error?"failed":"":"running…")+"  "+String(hint).slice(0,140));d.append(s);
 if(p.args)d.append(el("pre","",p.args));if(p.result)d.append(el("pre","",p.result));return d}
function msgNode(m){const d=el("div","m "+m.role);if(m.role==="user"||m.role==="note"){const t=m.parts.map(p=>p.text).join("\n");if(m.role==="user")d.append(el("div","",t));else d.textContent="Summary of earlier messages\n"+t}else d.append(...m.parts.map(p=>partNode(p)));return d}
let liveNode,thinkNode,askNode;
const nearEnd=()=>$("scroll").scrollHeight-$("scroll").scrollTop-$("scroll").clientHeight<120;
const toEnd=()=>{$("scroll").scrollTop=$("scroll").scrollHeight};
function render(){const v=cur,box=$("msgs");box.replaceChildren();
 if(!v.messages.length&&!v.live&&!v.loading){const e=el("div","empty");e.append(el("h2","","What should Hermes do?"),el("div","dim","Each chat runs on its own. Start several and follow them in Crew."));box.append(e)}
 if(v.loading)box.append(el("div","dim","Loading chat…"));
 if(v.clipped)box.append(el("div","m note","Only the latest messages of this chat are shown."));
 v.messages.forEach(m=>box.append(msgNode(m)));
 liveNode=el("div","m assistant");askNode=el("div");thinkNode=el("div","think");box.append(liveNode,askNode);
 if(v.error)box.append(el("div","err",v.error));box.append(thinkNode);
 if(v.live)v.live.parts.forEach(p=>liveNode.append(partNode(p)));asks();controls();toEnd()}
function asks(){askNode.replaceChildren(...cur.prompts.map(p=>{const d=el("div","ask"),clar=p.kind==="clarify";
 d.append(el("b","",clar?p.question||"Hermes has a question":"Hermes needs your approval"));if(!clar&&p.description)d.append(el("div","dim",p.description));if(p.command)d.append(el("pre","",p.command));
 if(p.edit)d.append(el("pre","",JSON.stringify(p.edit,null,1).slice(0,6000)));
 const sid=cur.sid,go=value=>api("/api/sessions/"+sid+"/respond",{method:"POST",json:{prompt_id:p.prompt_id,value}}).catch(e=>fail(sid,e.message));
 const names={once:"Allow once",session:"Allow for this chat",always:"Always allow",deny:"Deny"};
 for(const c of p.choices||[]){const b=el("button","btn"+(c==="deny"?" danger":""),clar?c:names[c]||c);b.onclick=()=>go(c);d.append(b)}
 if(clar){const i=el("input");i.placeholder="Type an answer and press Enter";i.onkeydown=e=>{if(e.key==="Enter"&&i.value.trim())go(i.value.trim())};d.append(i)}return d}))}
function controls(){const v=cur,run=!!v.live||v.busy,s=info();$("stop").hidden=!v.live;$("send").disabled=run||v.loading;
 $("title").textContent=s?s.title:"New chat";document.title=(state.running?"("+state.running+") ":"")+"Hermes";
 $("compact").disabled=$("del").disabled=!v.sid||run;
 const free=v.model.endsWith(":free"),b=$("model");b.replaceChildren(el("span","tag"+(free?"":" paid"),free?"FREE":"PAID"),"  "+short(v.model));b.disabled=run;
 thinkNode.replaceChildren();if(v.live&&!v.prompts.length){thinkNode.append(el("span","dot thinking"),v.live.note||"Working…")}
 else if(v.busy)thinkNode.append(el("span","dot thinking"),"Sending…");
 const i=$("info");i.hidden=!s;if(s){const u=v.usage||s.usage;i.replaceChildren(el("span","",num(s.input_tokens+s.output_tokens)+" tokens used ("+num(s.input_tokens)+" in, "+num(s.output_tokens)+" out"+(s.cache_read_tokens?", plus "+num(s.cache_read_tokens)+" cached":"")+")"));
  if(u&&u.context_max){const pc=100*u.context_used/u.context_max,c=el("span","","Context "+num(u.context_used)+" of "+num(u.context_max)+"  "),bar=el("span","bar"),f=el("i");f.style.width=Math.max(1,Math.min(100,pc))+"%";bar.append(f);c.append(bar);i.append(c)}
  i.append(el("span","","Cost "+money(s.cost)+(s.cost_estimated&&s.cost?" (estimate)":"")));
  if(u&&u.model&&u.model!==v.model)i.append(el("span","","Last reply came from "+short(u.model)))}}
const short=m=>String(m||"").split("/").pop().replace(/:free$/,"");
const info=()=>cur.sid&&state.sessions.find(s=>s.id===cur.sid);
const viewOf=sid=>[...views.values()].find(v=>v.sid===sid);
function fail(sid,text){const v=viewOf(sid)||cur;v.error=text;if(v===cur)render()}

/* navigation */
function leave(){if(cur){cur.text=$("text").value;cur.files=files}}
function show(v){leave();cur=v;views.set(v.key,v);files=v.files;$("text").value=v.text;grow();chips();render();lists();$("app").classList.remove("showside","showcrew");if(matchMedia("(min-width:761px)").matches)$("text").focus()}
function open(sid){let v=viewOf(sid);if(!v){const s=state.sessions.find(x=>x.id===sid);v={...draft(),key:sid,sid,model:s?s.model||"":"",loading:true}}store.set("sid",sid);show(v);load(v)}
async function load(v){const tag=v.loadTag=++seq;try{const d=await api("/api/sessions/"+v.sid);if(v.loadTag!==tag)return;
  v.messages=d.messages;v.clipped=d.clipped;v.model=d.session.model||v.model;v.seen=d.session.last_activity_at;v.usage=d.session.usage;
  const l=d.live;v.live=l&&l.running?{parts:l.parts,note:""}:d.session.status==="thinking"?{parts:[],note:"Working in another window…"}:null;v.prompts=l?l.prompts:[];v.busy=false}
 catch(e){if(v.loadTag!==tag)return;v.error=e.message}v.loading=false;if(v===cur){const keep=!nearEnd()&&$("scroll").scrollTop;render();if(keep)$("scroll").scrollTop=keep}}
const fresh=()=>{store.set("sid","");show(draft())};

/* sidebar, crew, usage */
const label={thinking:"Thinking",complete:"Complete",idle:"Idle"};
function lists(){const all=$("all").checked,vis=state.sessions.filter(s=>all||!["oneshot","subagent","cron"].includes(s.source)||s.id===cur.sid);
 $("list").replaceChildren(...vis.map(s=>{const b=el("button","item"+(s.id===cur.sid?" on":""));b.append(el("span","",s.title));const m=el("small");
  if(s.status!=="idle"){m.append(el("i","dot "+(s.waiting?"waiting":s.status))," ")}m.append((s.source==="chat"?"":s.source+" · ")+short(s.model)+" · "+clock(s.last_activity_at));b.append(m);b.onclick=()=>open(s.id);return b}));
 if(!vis.length)$("list").append(el("div","dim","No chats yet."));
 const run=state.sessions.filter(s=>s.status==="thinking"),rest=state.sessions.filter(s=>s.status!=="thinking"&&(all||!["oneshot","subagent","cron"].includes(s.source))).slice(0,12);
 $("cn").textContent=run.length;$("csum").textContent=run.length===1?"1 chat running":run.length+" chats running";
 const card=s=>{const b=el("button","job"),st=el("div","st");st.append(el("span","dot "+(s.waiting?"waiting":s.status)),s.waiting?"Needs your answer":label[s.status]);b.append(st,el("p","",s.task||"No task yet"),el("small","dim",short(s.model)+(s.source==="chat"?"":" · "+s.source)+" · started "+clock(s.started_at)));b.onclick=()=>open(s.id);return b};
 $("crew").replaceChildren(el("div","sec","Running now"),...(run.length?run.map(card):[el("div","dim","Nothing is running.")]),el("div","sec","Recent"),...rest.map(card))}
let polling=false;
async function poll(){if(polling)return;polling=true;try{state=await api("/api/state");const s=info();
  if(s&&!cur.live&&!cur.busy&&!cur.loading&&cur.seen!=null&&(s.status==="thinking"||s.last_activity_at>cur.seen+1))load(cur);
  else if(s&&cur.live&&s.status!=="thinking"&&cur.idle++>0)load(cur);else if(s&&s.status==="thinking")cur.idle=0;
  lists();controls()}catch{}polling=false}
async function usage(){try{const u=await api("/api/usage"),box=$("use");if(!u.ok){box.textContent="OpenRouter usage is unavailable right now.";return}
 const row=(a,b)=>{const r=el("div","row");r.append(a,el("b","",b));return r},bar=(f,c)=>{const b=el("div","bar "+(c||"")),i=el("i");i.style.width=Math.min(100,Math.max(0,f*100))+"%";b.append(i);return b};
 const f=u.free,k=[];if(f.used!=null)k.push(row("Free calls today",f.used+" of "+f.limit),bar(f.used/f.limit),row("Free calls left",String(f.remaining)));
 k.push(row("Cost today",money(u.cost_today)));if(u.budget.limit!=null)k.push(row("Paid left",money(u.budget.remaining)+" of "+money(u.budget.limit)),bar(1-u.budget.remaining/u.budget.limit,"paid"));
 k.push(row("Resets at",new Date(u.resets_at*1000).toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"})));box.replaceChildren(...k)}catch{}}

/* dialogs */
function ask(title,text,{value,ok="OK",danger}={}){return new Promise(done=>{const d=$("dlg"),f=el("form");f.method="dialog";f.append(el("h2","",title),el("p","",text));let i;
 if(value!=null){i=el("input");i.type="number";i.min=1;i.max=1000;i.value=value;i.required=true;f.append(i)}
 const end=el("div","end"),no=el("button","btn","Cancel"),yes=el("button","btn"+(danger?" danger":""),ok);no.type="button";no.onclick=()=>d.close();end.append(no,yes);f.append(end);
 let r=null;f.onsubmit=()=>{r=i?Number(i.value):true};d.onclose=()=>done(r);d.replaceChildren(f);d.showModal()})}
function pick(){let mode=cur.model.endsWith(":free")?"free":"paid";const v=cur,d=$("dlg");d.onclose=null;const draw=()=>{const seg=el("div","seg");
 for(const [k,t] of [["free","Free"],["paid","Paid"]]){const b=el("button",k===mode?"on":"",t);b.onclick=()=>{mode=k;draw()};seg.append(b)}
 d.replaceChildren(el("h2","","Model for this chat"),seg,el("p","dim",mode==="free"?"Costs nothing. Every model call counts toward the 1000 free calls a day, and one reply can use several.":"Billed through OpenRouter. Prices are per million tokens, in / out."),
 ...models[mode].map(m=>{const b=el("button","opt"+(m.id===v.model?" on":""));b.append(el("span","",m.name),el("small","",mode==="free"?num(m.context)+" context":m.in==null?"price unavailable":"$"+m.in.toFixed(2)+" / $"+m.out.toFixed(2)));b.onclick=()=>{d.close();choose(v,m.id)};return b}));
 const end=el("div","end"),c=el("button","btn","Close");c.onclick=()=>d.close();end.append(c);d.append(end)};draw();if(!d.open)d.showModal()}
async function choose(v,id,confirm){if(id===v.model)return;try{if(v.sid){const r=await api("/api/sessions/"+v.sid+"/model",{method:"POST",json:{model:id,confirm}});
  if(!r.ok){if(!confirm&&await ask("Switch model?",r.message||"Hermes asks you to confirm this model.",{ok:"Switch"}))return choose(v,id,r.confirm);return}}
  v.model=id;v.error="";store.set("model",id);if(v===cur)render()}catch(e){v.error=e.message;if(v===cur)render()}}

/* socket */
let painting=false;
function paint(){if(painting)return;painting=true;requestAnimationFrame(()=>{painting=false;const l=cur.live;if(!l)return;const end=nearEnd();
 l.parts.forEach((p,i)=>{if(!p.dirty&&liveNode.children[i])return;p.dirty=false;const old=liveNode.children[i],n=partNode(p,old);if(!old)liveNode.append(n)});if(end)toEnd()})}
let wait=500,beat;
function connect(){sock=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/ws");let first=true;
 sock.onopen=()=>{$("conn").textContent="connected";wait=500;clearInterval(beat);beat=setInterval(()=>{if(sock.readyState===1)sock.send('{"t":"ping"}')},25000);if(first)resync();first=false};
 sock.onclose=()=>{$("conn").textContent="reconnecting…";clearInterval(beat);setTimeout(connect,wait);wait=Math.min(wait*2,10000)};
 sock.onmessage=e=>on(JSON.parse(e.data))}
function resync(){for(const v of [...views.values()])if(v.sid&&v!==cur)views.delete(v.key);else if(v.busy&&!v.sid){v.busy=false;v.error="The connection dropped while sending. Check the chat list before sending again."}if(cur.sid)load(cur);else render();poll()}
function on(m){if(m.t==="pong")return;if(m.t==="resync")return resync();
 if(m.t==="created"){const v=views.get(m.draft);if(v){v.sid=m.sid;if(v===cur)store.set("sid",m.sid)}return poll()}
 if(m.t==="error"){const v=(m.draft&&views.get(m.draft))||viewOf(m.sid);if(v){v.busy=false;v.error=m.text;if(v.unsent){v.messages.pop();if(v===cur){if(!$("text").value)$("text").value=v.unsent.text;if(!files.length)files=v.unsent.files;grow();chips()}else if(!v.text){v.text=v.unsent.text;v.files=v.unsent.files}v.unsent=null}if(v===cur)render()}return}
 const v=viewOf(m.sid),here=v&&v===cur;
 if(["start","done","prompt","settled","deleted"].includes(m.t)){poll();if(m.t==="done")usage()}
 if(!v)return;
 if(m.t==="start"){v.loadTag=++seq;v.loading=false;if(v.unsent){v.messages.pop();v.unsent=null}v.messages.push({role:"user",parts:[{text:m.user}]});v.live={parts:[],note:""};v.busy=false;v.error="";v.prompts=[];v.idle=0;if(here)render()}
 else if(m.t==="delta"&&v.live){const ps=v.live.parts;let p=ps[ps.length-1];if(!p||!("text" in p))ps.push(p={text:""});p.text+=m.text;p.dirty=true;if(v.live.note){v.live.note="";if(here)controls()}if(here)paint()}
 else if(m.t==="thinking"&&v.live){v.live.note=m.text;if(here)controls()}
 else if(m.t==="tool"&&v.live){const ps=v.live.parts,i=ps.findIndex(p=>p.tool&&p.id===m.part.id);m.part.dirty=true;if(i<0)ps.push(m.part);else ps[i]=m.part;if(here)paint()}
 else if(m.t==="usage"){v.usage=m.usage;if(here)controls()}
 else if(m.t==="prompt"){v.prompts=v.prompts.filter(p=>p.prompt_id!==m.prompt.prompt_id).concat(m.prompt);if(here){asks();controls();toEnd()}}
 else if(m.t==="settled"){v.prompts=v.prompts.filter(p=>p.prompt_id!==m.prompt_id);if(here){asks();controls()}}
 else if(m.t==="done"){const ps=v.live?v.live.parts:[],last=ps[ps.length-1];
  if(m.text.trim()){if(last&&"text" in last)last.text=m.text;else ps.push({text:m.text})}
  ps.forEach(p=>{if(p.tool&&!p.done)p.done=true});if(ps.length)v.messages.push({role:"assistant",parts:ps});v.live=null;v.prompts=[];v.seen=Date.now()/1000+5;
  v.error=m.outcome==="completed"?m.warning:m.outcome==="cancelled"||m.outcome==="interrupted"?"Stopped.":"This reply failed ("+m.outcome+"). "+m.warning;
  if(here){const end=nearEnd(),y=$("scroll").scrollTop;render();if(!end)$("scroll").scrollTop=y}}
 else if(m.t==="deleted"){views.delete(v.key);if(here){store.set("sid","");cur=null;$("text").value="";show({...draft(),model:v.model})}}}

/* composer */
const grow=()=>{const t=$("text");t.style.height="auto";t.style.height=Math.min(t.scrollHeight,200)+"px"};
function chips(){$("chips").replaceChildren(...files.map(f=>{const c=el("span","chip",f.name+(f.path?"":" (uploading)")),x=el("button","","×");x.type="button";x.setAttribute("aria-label","Remove "+f.name);x.onclick=()=>{files.splice(files.indexOf(f),1);chips()};c.append(x);return c}))}
async function upload(list){const v=cur,into=files;for(const file of list){const f={name:file.name};into.push(f);if(v===cur)chips();const b=new FormData();b.append("file",file);
 try{Object.assign(f,await api("/api/upload",{method:"POST",body:b}))}catch(e){if(into.includes(f))into.splice(into.indexOf(f),1);v.error="Could not upload "+file.name+": "+e.message;if(v===cur)render()}if(v===cur)chips()}}
$("form").onsubmit=e=>{e.preventDefault();const v=cur,text=$("text").value.trim();if(v.live||v.busy||v.loading||(!text&&!files.length))return;
 if(files.some(f=>!f.path)){v.error="Wait for the upload to finish.";return render()}if(sock.readyState!==1){v.error="Not connected to the dashboard. Your message was not sent.";return render()}
 sock.send(JSON.stringify({t:"send",sid:v.sid,draft:v.sid?null:v.key,model:v.model,text,files:files.map(f=>f.path)}));
 v.unsent={text,files};v.messages.push({role:"user",parts:[{text:text+(files.length?"\n\nAttached files:\n"+files.map(f=>"- "+f.path).join("\n"):"")}]});v.busy=true;v.error="";v.text="";v.files=files=[];$("text").value="";grow();chips();render()};
$("text").oninput=grow;$("text").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing&&matchMedia("(hover:hover)").matches){e.preventDefault();$("form").requestSubmit()}};
$("text").onpaste=e=>{if(e.clipboardData.files.length){e.preventDefault();upload([...e.clipboardData.files])}};
$("attach").onclick=()=>$("file").click();$("file").onchange=e=>{upload([...e.target.files]);e.target.value=""};
document.ondragover=e=>e.preventDefault();document.ondrop=e=>{e.preventDefault();if(e.dataTransfer.files.length)upload([...e.dataTransfer.files])};
$("model").onclick=pick;$("new").onclick=fresh;$("all").onchange=lists;
$("stop").onclick=()=>{const sid=cur.sid;api("/api/sessions/"+sid+"/stop",{method:"POST"}).catch(e=>fail(sid,e.message))};
$("compact").onclick=async()=>{const v=cur,n=await ask("Compact context","Hermes forgets older messages and keeps the newest ones. The cut moves back to the start of a turn, so a few more may stay. Messages to keep:",{value:10,ok:"Compact"});if(!n)return;
 try{const r=await api("/api/sessions/"+v.sid+"/compact",{method:"POST",json:{keep:n}});v.error=r.after<r.before?"Compacted from "+r.before+" to "+r.after+" messages.":"Nothing to compact: this chat has "+r.before+" messages and the latest turns need them.";await load(v);poll()}catch(e){fail(v.sid,e.message)}};
$("del").onclick=async()=>{const v=cur,s=info(),o=s&&!["chat","cli"].includes(s.source)?"\n\nThis chat came from "+s.source+", so it disappears there too.":"";
 if(await ask("Delete this chat's memory?","This permanently removes the chat and its history from Hermes."+o,{ok:"Delete",danger:true}))api("/api/sessions/"+v.sid,{method:"DELETE"}).catch(e=>fail(v.sid,e.message))};
$("menu").onclick=()=>$("app").classList.add("showside");$("shade").onclick=()=>$("app").classList.remove("showside","showcrew");
$("crewb").onclick=()=>{if(matchMedia("(max-width:1150px)").matches)$("app").classList.toggle("showcrew");else $("app").classList.toggle("nocrew")};
document.onkeydown=e=>{if(e.key==="Escape")$("app").classList.remove("showside","showcrew")};
$("msgs").onclick=e=>{if(!e.target.classList.contains("cp"))return;const b=e.target,t=b.nextSibling.textContent,ok=()=>{b.textContent="Copied";setTimeout(()=>b.textContent="Copy",1200)};
 if(navigator.clipboard)navigator.clipboard.writeText(t).then(ok);else{const a=el("textarea");a.value=t;document.body.append(a);a.select();if(document.execCommand("copy"))ok();a.remove()}};
show(draft());
(async()=>{api("/api/models").then(m=>{models=m}).catch(()=>{});await poll();const sid=store.get("sid","");if(sid&&state.sessions.some(s=>s.id===sid))open(sid);connect();usage();setInterval(()=>{if(!document.hidden)poll()},4000);setInterval(()=>{if(!document.hidden)usage()},60000);document.onvisibilitychange=()=>{if(!document.hidden){poll();usage()}}})();
</script></body></html>"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8788, proxy_headers=False)
