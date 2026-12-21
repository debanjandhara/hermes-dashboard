# Hermes Dashboard

Single-file FastAPI web dashboard for the Hermes agent, bound to 127.0.0.1:8787 (localhost only).

## Prerequisites
- `~/.hermes/.env` must contain `DASH_PASSWORD=<your-password>`. The dashboard refuses to start without it.
- Python packages: fastapi, uvicorn, ruamel.yaml, python-multipart (installed in `~/.hermes/dashboard/venv`).

## Start
```
~/.hermes/bin/dash-start
```
Then open http://127.0.0.1:8787/ in a browser (or curl with `-u admin:<password>`).

## Pages
- `/` — Dashboard: primary model, fallback chain, OpenRouter usage, recent calls, running jobs, errors. Auto-refresh 10s.
- `/terminal` — Run a shell command (60s timeout).
- `/admin` — Restart the Hermes gateway (confirmation required).

## Auth
HTTP Basic auth, username `admin`, password = `DASH_PASSWORD` from `~/.hermes/.env`.
5 failed attempts per IP → lockout for 5 minutes.
Maximum 60 total requests → 503 (restart the dashboard to reset).

## Security
- Listens on 127.0.0.1 only (not exposed to network).
- OpenRouter API key is read server-side from `~/.hermes/.env`; never sent to the browser.
- No secrets are logged or displayed.
- `config.yaml` is backed up (`.yaml.bak.<timestamp>`) before every edit; `.env` is never touched.
