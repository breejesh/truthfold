"""One-command launcher for the TruthFold Interactive Demo Console."""

import threading
import time
import webbrowser
import uvicorn


def _open_browser(url: str) -> None:
    time.sleep(1.5)
    webbrowser.open(url)


if __name__ == "__main__":
    url = "http://127.0.0.1:8000/ui#demo"
    print(f"Starting TruthFold Demo Console at {url} ...")
    print("Swagger API Docs available at http://127.0.0.1:8000/docs")
    threading.Thread(target=_open_browser, args=(url,), daemon=True).start()
    uvicorn.run("truthfold.api:app", host="127.0.0.1", port=8000, log_level="info")
