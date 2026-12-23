"""Launch Violet Room Studio (FastAPI + Web DAW)."""
from __future__ import annotations

import os
import socket
import webbrowser
import uvicorn


def _find_port(preferred: int = 8500) -> int:
    for p in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return 0


if __name__ == "__main__":
    is_prod = (
        os.getenv("APP_ENV", "").lower() == "production"
        or bool(os.getenv("RENDER"))
        or bool(os.getenv("PORT"))
    )
    port = int(os.getenv("PORT") or _find_port(8500))
    host = os.getenv("HOST") or ("0.0.0.0" if is_prod else "127.0.0.1")
    url = f"http://{host}:{port}"
    print(f"\n  Violet Room Studio  ->  {url}\n")
    if not is_prod and os.getenv("NO_BROWSER", "0") != "1":
        try:
            webbrowser.open(url)
        except Exception:
            pass
    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=False,
        proxy_headers=is_prod,
        forwarded_allow_ips="*" if is_prod else None,
        timeout_keep_alive=30,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
