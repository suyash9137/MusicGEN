# Render Backend Availability & Keep-Alive Guide

This setup reduces idle spin-down and monitors availability of the deployed Render backend using **GitHub Actions** and a lightweight `/health` endpoint.

> **Important limitation:** Scheduled pings reduce inactivity-related sleep and surface downtime alerts, but **do not guarantee 100% always-on operation**. Render free-tier services have platform limits and scheduled jobs on GitHub Actions can be delayed. Permanent always-on availability requires a paid Render instance.

## Files
- `.github/workflows/render-keepalive.yml` — Scheduled (`*/12 * * * *`) + manual (`workflow_dispatch`) monitor with `concurrency` protection, bounded retries, exponential backoff, latency logging, and Markdown step summaries.
- `config/backend.json` — Central non-secret config for backend URL, `/health` path, timeout, retries, backoff, and frontend timeout/retry settings.
- `server.py` — Lightweight `GET`/`HEAD /health` (`{"status":"ok"}`, zero DB/model/disk access, `Cache-Control: no-store`), safe `/api/health`, and dynamic `/config.js`.
- `web/js/app.js` — Request timeouts, idempotent GET/HEAD retries with backoff, waking/offline banner, and one-click Retry.

## GitHub Actions Setup
1. Push the `ai_music/` contents to your GitHub repository (ensure `.github/workflows/render-keepalive.yml` sits at the repository root).
2. Open **Settings → Secrets and variables → Actions → Variables** and create:
   - `BACKEND_URL` = `https://your-service.onrender.com` *(required; no trailing slash)*
3. Optional Repository Variables (defaults shown):
   - `HEALTH_PATH` = `/health`
   - `REQUEST_TIMEOUT_SECONDS` = `15` (clamped `3–60`)
   - `MAX_RETRIES` = `3` (clamped `1–5`)
   - `BACKOFF_BASE_SECONDS` = `2` (clamped `1–30`)
4. To adjust the schedule interval (recommended `10–14` minutes), edit `cron: '*/12 * * * *'` in `.github/workflows/render-keepalive.yml` (GitHub cron does not evaluate `vars.*`).
5. For separated frontends, set `PUBLIC_API_BASE_URL` env var on the host or `frontend.api_base_url` in `config/backend.json`.

## Manual Test Procedure
1. **Local endpoint check:**
   ```bash
   python run.py
   curl -i http://127.0.0.1:8500/health
   # Expect: HTTP/1.1 200 OK, Cache-Control: no-store, {"status":"ok"}
   curl -I http://127.0.0.1:8500/health
   ```
2. **GitHub Actions manual run:**
   - Open **Actions → Render Backend Keep-Alive & Monitor → Run workflow**.
   - Leave inputs blank to test `vars.BACKEND_URL` (or pass a test URL override).
   - Inspect the **Summary** table for HTTP status, latency (ms), UTC timestamp, and attempt count.
3. **Failure handling check:**
   - Run the workflow manually with `backend_url` set to an unreachable URL (e.g. `https://invalid.example`).
   - Confirm limited retries with exponential backoff (`2s`, `4s`), clear failure summary in `$GITHUB_STEP_SUMMARY`, non-zero job exit, and no interference with subsequent scheduled runs.
4. **Frontend resilience check:**
   - Stop the backend server, click **Dashboard** or **Refresh** in the UI, and verify the waking retry banner transitions to the friendly unavailable banner with a **Retry now** button (no infinite retry loop). Restart the backend and click **Retry now**.
