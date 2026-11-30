import io
import socket
import sys
import threading
import time
import webbrowser

# stdout/stderr を UTF-8 に揃える (PyInstaller + リダイレクト時に cp1252 で落ちないように)
for stream_name in ("stdout", "stderr"):
    stream = getattr(sys, stream_name, None)
    if stream is not None and hasattr(stream, "buffer"):
        setattr(sys, stream_name, io.TextIOWrapper(stream.buffer, encoding="utf-8", errors="replace"))

import uvicorn

from app.main import app

def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]
    
def open_browser(url: str) -> None:
    time.sleep(1)  # サーバーが起動するのを待つ
    webbrowser.open(url)
  
def main() -> None:
    port = find_free_port()
    url = f"http://127.0.0.1:{port}"
    print(f"Starting 人口減少等対策支援ツール on {url}")
    threading.Thread(target=open_browser, args=(url,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")

if __name__ == "__main__":
    main()
