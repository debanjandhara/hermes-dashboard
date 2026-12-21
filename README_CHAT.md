# Hermes Chat dashboard

Web chat for Hermes on port 8788. It is separate from the dashboard on port 8787 (`app.py`).

## Start

```
/root/.hermes/bin/dash-chat-start
```

It runs in the foreground; Ctrl-C stops it. To keep it running after the terminal closes:

```
nohup /root/.hermes/bin/dash-chat-start >> /root/.hermes/logs/dash-chat.log 2>&1 &
```

The Hermes gateway must be running. If Hermes runs in Docker, restarting the container stops the dashboard,
so start it again afterwards.

## Log in

User `admin`, password = `DASH_PASSWORD` in `/root/.hermes/.env`. The app will not start without it.
Ten wrong passwords from one address lock that address out for 5 minutes.

## Open it

- Same computer: `http://localhost:8788/`
- Phone on the same WiFi: `http://<computer's WiFi IP>:8788/`, for example `http://192.168.1.20:8788/`

Use the computer's WiFi address (Windows: `ipconfig`, "IPv4 Address"), not the container's 172.17.x.x address.

If Hermes runs in Docker, the container must publish the port: `-p 8788:8788` on `docker run`, or
`"8788:8788"` under `ports:` in compose. Ports can only be added by recreating the container, so first check
that `/root/.hermes` is on a volume. Windows Firewall must also allow inbound TCP 8788 on private networks.

Anyone who can log in can make the agent run commands on this machine, and plain HTTP does not encrypt the
password. Use it on a trusted network only, and do not forward the port to the internet.

## What it does

- **Chats:** each chat is its own Hermes session with its own model, and several can run at once.
- **Models:** FREE uses `z-ai/glm-5.3:free` or the free fallbacks in `config.yaml`. PAID is a short list with live
  prices (`PAID` in `app_chat.py`). The choice is stored on the session in `state.db`. If Hermes falls back to
  another model, the chat says which one answered.
- **Usage:** free calls, cost today and reset time come from OpenRouter. One reply can use several calls.
- **Cost per chat:** `actual_cost_usd`, or Hermes's `estimated_cost_usd` (marked "estimate") when that is empty.
- **Crew:** every running session from any source, with its current task. "Complete" means it finished in the last
  15 minutes; after that it shows "Idle".
- **Compact context:** drops older messages from the model's context and keeps the last N, moved back to the start
  of a turn. Dropped rows stay in `state.db` with `active = 0`.
- **Delete memory:** permanently deletes the session and its messages. It does not touch Hermes's long-term memory
  files in `memories/`.
- **Uploads:** saved to `/root/.hermes/cache/scratch/uploads/`, up to 100 MB each. They are not cleaned up
  automatically.

## How it works

`app_chat.py` reads `state.db` read-only. It starts a small bridge under Hermes's own Python that connects to the
running gateway; sending, switching models and deleting go through the gateway, and compacting uses Hermes's own
storage code. It never starts a gateway itself. The venv needs `websockets` as well as the packages `app.py` uses.
