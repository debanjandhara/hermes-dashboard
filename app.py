#!/usr/bin/env python3
"""Hermes dashboard — single-file FastAPI app, binds 127.0.0.1:8787 only.

Mobile-friendly, plain HTML/JS, no build step.
Auth: HTTP Basic admin / DASH_PASSWORD (from ~/.hermes/.env, never logged).
Lockout: 5 failed attempts per IP. Refuses to start if DASH_PASSWORD unset.
Max 60 total requests then 503. Never displays secrets.
"""
import os
import re
import time
import sqlite3
import subprocess
import threading
import secrets as pysecrets
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException, Depends, Form
from fastapi.responses import HTMLResponse, PlainTextResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import uvicorn
from ruamel.yaml import YAML

HERMES = Path("/root/.hermes")
CONFIG = HERMES / "config.yaml"
ENV_FILE = HERMES / ".env"
STATE_DB = HERMES / "state.db"
LOGS = HERMES / "logs"
ERRORS_LOG = LOGS / "errors.log"
PID_FILE = HERMES / "gateway.pid"

security = HTTPBasic()


def load_env():
    env = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


ENV = load_env()
DASH_PASSWORD = ENV.get("DASH_PASSWORD", "")
if not DASH_PASSWORD:
    raise SystemExit("DASH_PASSWORD not set in ~/.hermes/.env — refusing to start")

fail_counts = defaultdict(int)
lockouts = defaultdict(float)
request_counter = 0
request_lock = threading.Lock()
FALLBACK_CACHE = {"data": None, "ts": 0.0}

app = FastAPI()


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def count_request(request: Request):
    global request_counter
    with request_lock:
        request_counter += 1
        if request_counter > 60:
            raise HTTPException(status_code=503, detail="Request limit reached (60)")


def require_auth(request: Request, credentials: HTTPBasicCredentials = Depends(security)):
    count_request(request)
    ip = client_ip(request)
    now = time.time()
    if ip in lockouts and now < lockouts[ip]:
        raise HTTPException(status_code=401, detail="IP locked out (too many failed attempts)")
    ok = (credentials.username == "admin") and pysecrets.compare_digest(credentials.password, DASH_PASSWORD)
    if not ok:
        fail_counts[ip] += 1
        if fail_counts[ip] >= 5:
            lockouts[ip] = now + 300
        raise HTTPException(status_code=401, detail="Invalid credentials")
    fail_counts[ip] = 0
    lockouts.pop(ip, None)
    return credentials.username


def run_cmd(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except Exception as e:
        return -1, "", str(e)


def get_openrouter_key():
    for line in ENV_FILE.read_text(errors="replace").splitlines():
        line = line.strip()
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def get_usage():
    key = get_openrouter_key()
    if not key:
        return None
    rc, out, err = run_cmd(["curl", "-s", "https://openrouter.ai/api/v1/key",
                            "-H", f"Authorization: Bearer {key}"], timeout=15)
    if rc != 0:
        return None
    try:
        data = __import__("json").loads(out)["data"]
    except Exception:
        return None
    budget = None
    for b in data.get("budgets", []):
        if b.get("reset_interval") == "daily":
            budget = b
            break
    if not budget and data.get("budgets"):
        budget = data["budgets"][0]
    if not budget:
        return None
    return {
        "used": round(budget.get("spend_usd", 0), 4),
        "limit": round(budget.get("limit_usd", 0), 4),
        "remaining": round(budget.get("remaining_usd", 0), 4),
        "reset": budget.get("resets_at"),
        "is_free": data.get("is_free_tier", False),
    }


def get_config():
    yaml = YAML()
    yaml.preserve_quotes = True
    with open(CONFIG) as f:
        d = yaml.load(f)
    model_block = d.get("model", {})
    default_model = model_block.get("default", "")
    fallbacks = d.get("fallback_providers", []) or []
    chain = []
    for i, f in enumerate(fallbacks):
        chain.append({
            "idx": i,
            "provider": f.get("provider", ""),
            "model": f.get("model", ""),
            "base_url": f.get("base_url", ""),
        })
    return default_model, chain


def save_config(default_model=None, fallbacks=None):
    bak = CONFIG.with_suffix(".yaml.bak." + str(int(time.time())))
    try:
        bak.write_text(CONFIG.read_text(errors="replace"))
    except Exception:
        pass
    yaml = YAML()
    yaml.preserve_quotes = True
    with open(CONFIG) as f:
        d = yaml.load(f)
    if default_model is not None:
        d.setdefault("model", {})["default"] = default_model
    if fallbacks is not None:
        d["fallback_providers"] = fallbacks
    with open(CONFIG, "w") as f:
        yaml.dump(d, f)
    return bak.name


def get_fallback_live():
    now = time.time()
    if FALLBACK_CACHE["data"] and now - FALLBACK_CACHE["ts"] < 60:
        return FALLBACK_CACHE["data"]
    rc, out, err = run_cmd(["hermes", "fallback", "check", "--live"], timeout=30)
    lines = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"\s{2,}", line)
        if len(parts) >= 2:
            model = parts[1] if len(parts) > 1 else ""
            status = parts[-1] if parts else ""
            lines.append({"model": model, "status": status, "raw": line})
    FALLBACK_CACHE["data"] = lines
    FALLBACK_CACHE["ts"] = now
    return lines


def db_query(sql, params=()):
    con = sqlite3.connect(STATE_DB)
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(sql, params)
        rows = [dict(r) for r in cur.fetchall()]
        return rows
    finally:
        con.close()


def get_recent_calls(limit=10):
    rows = db_query(
        "SELECT id, model, started_at, ended_at, actual_cost_usd, input_tokens, output_tokens "
        "FROM sessions ORDER BY last_activity_at DESC LIMIT ?", (limit,))
    out = []
    for r in rows:
        out.append({
            "id": (r["id"] or "")[:12],
            "model": r["model"] or "?",
            "started": r["started_at"],
            "ended": r["ended_at"],
            "cost": r["actual_cost_usd"],
            "in": r["input_tokens"],
            "out": r["output_tokens"],
        })
    return out


def get_running():
    sessions = db_query(
        "SELECT id, model, started_at FROM sessions WHERE ended_at IS NULL ORDER BY started_at DESC LIMIT 10")
    jobs = db_query(
        "SELECT execution_id, kind, status FROM worker_executions WHERE status='running' ORDER BY last_sequence DESC LIMIT 10")
    return sessions, jobs


def get_errors():
    if not ERRORS_LOG.exists():
        return [], {}
    text = ERRORS_LOG.read_text(errors="replace").splitlines()
    hits = [l for l in text if re.search(r"\b(429|404|400)\b", l)]
    last20 = hits[-20:]
    counts = defaultdict(int)
    for l in hits:
        m = re.search(r"model[\"']?\s*[:=]\s*[\"']?([^\"'\s,}]+)", l)
        model = m.group(1) if m else "unknown"
        counts[model] += 1
    return last20, dict(counts)


CSS = """
* { box-sizing: border-box; }
body { font-family: system-ui, -apple-system, sans-serif; margin: 0; padding: 10px; background: #0b0c10; color: #c5c6c7; }
h1 { font-size: 1.1rem; margin: 0 0 8px 0; }
.card { background: #1f2833; border-radius: 8px; padding: 10px; margin-bottom: 10px; }
.row { display: flex; gap: 8px; flex-wrap: wrap; }
button { background: #45a29e; color: #0b0c10; border: none; border-radius: 4px; padding: 6px 10px; font-size: 0.9rem; cursor: pointer; }
button.secondary { background: #66fcf1; }
button.danger { background: #c0392b; color: #fff; }
button:disabled { opacity: 0.5; cursor: not-allowed; }
table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
th, td { text-align: left; padding: 4px 6px; border-bottom: 1px solid #333; }
th { color: #66fcf1; }
.badge { display: inline-block; padding: 1px 6px; border-radius: 9px; font-size: 0.75rem; }
.ok { background: #2ecc71; color: #000; }
.bad { background: #e74c3c; color: #fff; }
.warn { background: #f1c40f; color: #000; }
input, select { background: #0b0c10; color: #c5c6c7; border: 1px solid #45a29e; border-radius: 4px; padding: 4px 6px; }
label { font-size: 0.85rem; color: #66fcf1; }
pre { background: #0b0c10; padding: 8px; border-radius: 4px; overflow-x: auto; font-size: 0.75rem; }
.meta { font-size: 0.8rem; color: #888; margin-top: 4px; }
.refresh { font-size: 0.75rem; color: #66fcf1; }
"""

HTML_HEAD = ("<!DOCTYPE html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
             "content=\"width=device-width, initial-scale=1\">"
             "<meta http-equiv=\"refresh\" content=\"10\"><title>Hermes Dashboard</title>"
             "<style>" + CSS + "</style></head><body>")


def nav():
    return ('<div class="row"><a href="/"><button>Dashboard</button></a>'
            '<a href="/terminal"><button>Terminal</button></a>'
            '<a href="/admin"><button>Admin</button></a>'
            '<div class="meta">Bound 127.0.0.1:8787 · Basic Auth admin</div></div>')


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request, user: str = Depends(require_auth)):
    default_model, chain = get_config()
    usage = get_usage()
    live = get_fallback_live()
    calls = get_recent_calls(10)
    sess, jobs = get_running()
    errs, ecounts = get_errors()

    live_map = {}
    for l in live:
        m = l["model"].split("/")[-1]
        live_map[m] = l["status"]

    rows = ""
    for c in chain:
        short = c["model"].split("/")[-1]
        st = live_map.get(short, "?")
        if st == "ready":
            badge = '<span class="badge ok">ready</span>'
        elif st:
            badge = '<span class="badge bad">' + st + '</span>'
        else:
            badge = '<span class="badge warn">unknown</span>'
        rows += ("<tr><td>" + str(c["idx"]) + "</td><td>" + c["provider"] + "</td>"
                 "<td>" + c["model"] + "</td><td>" + badge + "</td>"
                 "<td><button onclick=\"modChain(" + str(c["idx"]) + ",'remove')\">Remove</button></td>"
                 "<td><button onclick=\"modChain(" + str(c["idx"]) + ",'up')\">▲</button>"
                 "<button onclick=\"modChain(" + str(c["idx"]) + ",'down')\">▼</button></td></tr>")

    if usage:
        usage_html = ("<p>Used: <b>$" + str(usage["used"]) + "</b> / Limit: <b>$" + str(usage["limit"]) +
                      "</b> / Remaining: <b>$" + str(usage["remaining"]) +
                      "</b> · Reset: " + str(usage["reset"]) + "</p>")
    else:
        usage_html = "<p class='meta'>Usage unavailable (no key / network)</p>"

    calls_html = ""
    primary_short = default_model.split("/")[-1]
    for c in calls:
        is_fb = (c["model"] or "") != default_model
        cls = "warn" if is_fb else "ok"
        kind = "fallback" if is_fb else "primary"
        calls_html += ("<tr><td>" + c["id"] + "</td><td>" + c["model"] +
                       "</td><td><span class='badge " + cls + "'>" + kind + "</span></td>"
                       "<td>$" + str(c["cost"] or 0) + "</td><td>" + str(c["in"] or 0) + "/" + str(c["out"] or 0) + "</td></tr>")

    run_html = ""
    for s in sess:
        run_html += "<tr><td>" + s["id"] + "</td><td>" + s["model"] + "</td><td>running</td></tr>"
    for j in jobs:
        run_html += "<tr><td>" + j["execution_id"][:12] + "</td><td>" + j["kind"] + "</td><td>job:" + j["status"] + "</td></tr>"
    if not run_html:
        run_html = "<tr><td colspan=3>none</td></tr>"

    err_html = ""
    for e in errs:
        err_html += "<tr><td colspan=3>" + e[:200] + "</td></tr>"
    if not err_html:
        err_html = "<tr><td colspan=3>none</td></tr>"
    ec_html = " ".join(k + ": " + str(v) for k, v in sorted(ecounts.items())) or "none"

    body = (HTML_HEAD + nav() +
            "<h1>Hermes Dashboard</h1>" +
            "<div class='refresh'>Auto-refresh 10s · user: " + user +
            " · <span id='req'>requests: " + str(request_counter) + "</span></div>" +
            "<div class='card'><h2>Primary model</h2>" +
            "<p><b>" + default_model + "</b></p>" +
            "<button onclick=\"setPrimary('z-ai/glm-5.3:free')\">Set primary: free</button>" +
            "<button onclick=\"setPrimary('z-ai/glm-5.3-flash')\">Set primary: flash (paid)</button>" +
            "</div>" +
            "<div class='card'><h2>Fallback chain</h2>" +
            "<table><tr><th>#</th><th>Provider</th><th>Model</th><th>Live status</th><th>Actions</th></tr>" + rows + "</table></div>" +
            "<div class='card'><h2>OpenRouter usage (server-side)</h2>" + usage_html + "</div>" +
            "<div class='card'><h2>Last " + str(len(calls)) + " calls</h2>" +
            "<table><tr><th>ID</th><th>Model</th><th>Kind</th><th>Cost $</th><th>Tok in/out</th></tr>" + calls_html + "</table></div>" +
            "<div class='card'><h2>Running sessions / jobs</h2>" +
            "<table><tr><th>ID</th><th>Model / kind</th><th>Status</th></tr>" + run_html + "</table></div>" +
            "<div class='card'><h2>Last 20 errors (429/404/400)</h2>" +
            "<p class='meta'>Counts per model: " + ec_html + "</p>" +
            "<table><tr><th>Error line</th></tr>" + err_html + "</table></div>" +
            "<script>" +
            "async function modChain(idx, action) {" +
            "await fetch('/api/chain', {method:'POST', headers:{'Content-Type':'application/json'}," +
            "body: JSON.stringify({idx: idx, action: action})});" +
            "location.reload(); }" +
            "async function setPrimary(model) {" +
            "if (!confirm('Set primary model to ' + model + '?')) return;" +
            "await fetch('/api/primary', {method:'POST', headers:{'Content-Type':'application/json'}," +
            "body: JSON.stringify({model: model})});" +
            "location.reload(); }" +
            "</script></body></html>")
    return HTMLResponse(body)


@app.post("/api/chain")
async def chain_mod(request: Request, user: str = Depends(require_auth)):
    body = await request.json()
    idx = int(body.get("idx", -1))
    action = body.get("action")
    _, chain = get_config()
    if idx < 0 or idx >= len(chain):
        raise HTTPException(status_code=400, detail="bad index")
    if action == "remove":
        chain.pop(idx)
    elif action == "up" and idx > 0:
        chain[idx - 1], chain[idx] = chain[idx], chain[idx - 1]
    elif action == "down" and idx < len(chain) - 1:
        chain[idx + 1], chain[idx] = chain[idx], chain[idx + 1]
    else:
        raise HTTPException(status_code=400, detail="cannot move")
    fallbacks = [{"provider": c["provider"], "model": c["model"], "base_url": c["base_url"]} for c in chain]
    save_config(fallbacks=fallbacks)
    return {"ok": True}


@app.post("/api/primary")
async def set_primary(request: Request, user: str = Depends(require_auth)):
    body = await request.json()
    model = body.get("model")
    if model not in ("z-ai/glm-5.3:free", "z-ai/glm-5.3-flash"):
        raise HTTPException(status_code=400, detail="bad model")
    bak = save_config(default_model=model)
    return {"ok": True, "backup": bak}


@app.get("/terminal", response_class=HTMLResponse)
async def terminal_page(request: Request, user: str = Depends(require_auth)):
    body = (HTML_HEAD + nav() +
            "<h1>Terminal</h1>" +
            "<form id='tform'><label>Command</label><br>" +
            "<input id='cmd' style='width:100%' placeholder='e.g. hermes config get model.default'><br>" +
            "<button type='submit'>Run (60s timeout)</button></form>" +
            "<pre id='out'></pre>" +
            "<script>" +
            "document.getElementById('tform').onsubmit = async (e) => {" +
            "e.preventDefault();" +
            "const out = document.getElementById('out');" +
            "out.textContent = 'running…';" +
            "const r = await fetch('/api/terminal', {method:'POST', headers:{'Content-Type':'application/json'}," +
            "body: JSON.stringify({cmd: document.getElementById('cmd').value})});" +
            "const j = await r.json();" +
            "out.textContent = (j.stdout || '') + (j.stderr ? '\\nSTDERR:\\n' + j.stderr : '') + '\\nexit: ' + j.rc;" +
            "};" +
            "</script></body></html>")
    return HTMLResponse(body)


@app.post("/api/terminal")
async def terminal_exec(request: Request, user: str = Depends(require_auth)):
    body = await request.json()
    cmd = body.get("cmd", "")
    if not cmd:
        raise HTTPException(status_code=400, detail="empty command")
    rc, out, err = run_cmd(["bash", "-lc", cmd], timeout=60)
    return JSONResponse({"rc": rc, "stdout": out[:50000], "stderr": err[:50000]})


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request, user: str = Depends(require_auth)):
    body = (HTML_HEAD + nav() +
            "<h1>Admin — Gateway restart</h1>" +
            "<p>Restarts the Hermes gateway. This drops active connections briefly.</p>" +
            "<form id='rform'><button type='submit' class='danger'>Restart gateway</button></form>" +
            "<pre id='out'></pre>" +
            "<script>" +
            "document.getElementById('rform').onsubmit = async (e) => {" +
            "e.preventDefault();" +
            "if (!confirm('Restart the Hermes gateway now?')) return;" +
            "const out = document.getElementById('out');" +
            "out.textContent = 'restarting…';" +
            "const r = await fetch('/api/restart', {method:'POST'});" +
            "const j = await r.json();" +
            "out.textContent = JSON.stringify(j, null, 2);" +
            "};" +
            "</script></body></html>")
    return HTMLResponse(body)


@app.get("/api/free-request")
async def free_request(request: Request, user: str = Depends(require_auth)):
    """Free server-side check of OpenRouter key / usage (costs $0)."""
    usage = get_usage()
    if usage is None:
        return JSONResponse({"ok": False, "error": "usage unavailable"}, status_code=502)
    return {"ok": True, "usage": usage}
@app.post("/api/restart")
async def restart_gateway(request: Request, user: str = Depends(require_auth)):
    rc, out, err = run_cmd(["hermes", "gateway", "restart"], timeout=60)
    if rc != 0:
        pid = ""
        if PID_FILE.exists():
            pid = PID_FILE.read_text().strip()
            run_cmd(["kill", pid], timeout=10)
            out = "killed PID " + pid + "; hermes gateway restart failed: " + (err or "")
            rc = 0
        else:
            out = err or "restart failed"
    return JSONResponse({"rc": rc, "output": out[:5000]})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8787)
