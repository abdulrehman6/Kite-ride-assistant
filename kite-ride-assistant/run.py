"""Start the Kite Ride Assistant with one command.

    python run.py            normal start (model: qwen2.5:7b)
    python run.py --small    use the small model qwen2.5:3b (good for 8 GB RAM)
    python run.py --reindex  load the documents in data/docs again
    python run.py --port 8001

What it does, in order:
  1. checks your Python version
  2. checks that Ollama is installed and running (starts it if it can)
  3. downloads the AI models if they are missing
  4. makes the .venv folder and installs the libraries (first time only)
  5. loads the documents into the vector database (first time only)
  6. starts the server and opens the chat page in your browser

This file only uses the Python standard library, so it runs before
anything else is installed.
"""
import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
IS_WINDOWS = os.name == "nt"
VENV_PY = VENV / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")
REQS = ROOT / "requirements.txt"
REQS_STAMP = VENV / ".requirements.sha256"
QDRANT_DIR = ROOT / "data" / "qdrant"

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


# ------------------------------------------------------------------ helpers
def step(n: int, text: str) -> None:
    print(f"\n[{n}/6] {text}")


def ok(text: str) -> None:
    print(f"      OK  {text}")


def stop(text: str) -> None:
    print(f"\n  STOP: {text}\n")
    if IS_WINDOWS:
        input("Press Enter to close...")
    sys.exit(1)


def run(cmd: list, **kw) -> int:
    """Run a command and show its output live. Returns the exit code."""
    return subprocess.call([str(c) for c in cmd], cwd=ROOT, **kw)


def get_json(url: str, timeout: float = 3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def find_ollama() -> str | None:
    exe = shutil.which("ollama")
    if exe:
        return exe
    # PowerShell opened before Ollama was installed does not see it on PATH yet.
    if IS_WINDOWS:
        guess = Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if guess.exists():
            return str(guess)
    return None


def ollama_models() -> list[str] | None:
    """Model names Ollama has, or None if Ollama is not reachable."""
    try:
        return [m["name"] for m in get_json(f"{OLLAMA_URL}/api/tags").get("models", [])]
    except Exception:  # noqa: BLE001
        return None


def has_model(models: list[str], name: str) -> bool:
    want = name if ":" in name else f"{name}:latest"
    return any(m == want or m == name for m in models)


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ steps
def check_python() -> None:
    step(1, "Checking Python")
    if sys.version_info < (3, 10):
        stop(f"You have Python {sys.version.split()[0]}. You need 3.10 or newer (3.12 is best). "
             "Install it from python.org and tick 'Add python.exe to PATH'.")
    ok(f"Python {sys.version.split()[0]}")
    if IS_WINDOWS and len(str(ROOT)) > 60:
        print(f"      NOTE: the folder path is long:\n            {ROOT}\n"
              "            If you get 'filename or extension is too long', move the\n"
              "            project to C:\\ai and run this again.")


def check_ollama() -> list[str]:
    step(2, "Checking Ollama")
    models = ollama_models()
    if models is not None:
        ok("Ollama is running")
        return models

    exe = find_ollama()
    if not exe:
        stop("Ollama is not installed. Get it from https://ollama.com/download, "
             "install it, then run this file again.")

    print("      Ollama is installed but not running. Starting it...")
    flags = subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0
    subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=flags)
    for _ in range(30):
        time.sleep(1)
        models = ollama_models()
        if models is not None:
            ok("Ollama started")
            return models
    stop("Could not start Ollama. Open 'Ollama' from the Start menu, wait for the "
         "llama icon near the clock, then run this file again.")
    return []  # not reached


def pull_model(name: str) -> bool:
    """Download a model through Ollama's HTTP API and show the progress."""
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/pull",
        data=json.dumps({"model": name}).encode(),
        headers={"Content-Type": "application/json"},
    )
    last = ""
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if not line.strip():
                    continue
                msg = json.loads(line)
                if "error" in msg:
                    print(f"\n      Ollama says: {msg['error']}")
                    return False
                status = msg.get("status", "")
                total, done = msg.get("total"), msg.get("completed")
                if total and done:
                    text = f"{status}: {done / 1e9:.2f} / {total / 1e9:.2f} GB ({100 * done // total}%)"
                else:
                    text = status
                if text != last:
                    print(f"\r      {text:<70}", end="", flush=True)
                    last = text
        print()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"\n      Error: {e}")
        return False


def check_models(models: list[str], chat_model: str) -> None:
    step(3, "Checking AI models")
    for name in (chat_model, EMBED_MODEL):
        if has_model(models, name):
            ok(name)
            continue
        print(f"      Downloading {name}. This can take a long time the first time...")
        if not pull_model(name):
            stop(f"Download of {name} failed. Check the model name and your internet, "
                 "then run this file again. It continues from where it stopped.")
        ok(f"{name} downloaded")


def check_venv() -> None:
    step(4, "Checking Python libraries")
    if not VENV_PY.exists():
        print("      Making the .venv folder...")
        if run([sys.executable, "-m", "venv", VENV]) != 0:
            stop("Could not make the .venv folder.")

    want = file_hash(REQS)
    if REQS_STAMP.exists() and REQS_STAMP.read_text().strip() == want:
        ok("Libraries already installed")
        return

    print("      Installing libraries (2-5 minutes the first time)...")
    if run([VENV_PY, "-m", "pip", "install", "--disable-pip-version-check", "-r", REQS]) != 0:
        stop("Installing libraries failed. Read the red error above. If it says "
             "'filename or extension is too long', move the project to C:\\ai, delete "
             "the .venv folder and run this again.")
    REQS_STAMP.write_text(want)
    ok("Libraries installed")


def check_documents(force: bool, env: dict) -> None:
    step(5, "Checking documents (RAG)")
    has_index = QDRANT_DIR.exists() and any(QDRANT_DIR.iterdir())
    if has_index and not force:
        ok("Documents already loaded (use --reindex to load them again)")
        return
    if run([VENV_PY, "-m", "app.ingest"], env=env) != 0:
        stop("Loading the documents failed. Make sure Ollama is running and try again.")
    ok("Documents loaded")


def start_server(port: int, env: dict) -> None:
    step(6, "Starting the server")
    if not port_free(port):
        old = port
        while not port_free(port):
            port += 1
        print(f"      Port {old} is busy (maybe the server is already open in another window).")
        print(f"      Using port {port} instead.")

    url = f"http://localhost:{port}"

    def open_when_ready() -> None:
        for _ in range(120):
            try:
                get_json(f"{url}/api/health", timeout=1)
                webbrowser.open(url)
                print(f"\n  The assistant is ready: {url}")
                print("  Keep this window open. Press Ctrl+C to stop.\n")
                return
            except Exception:  # noqa: BLE001
                time.sleep(1)

    threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        run([VENV_PY, "-m", "uvicorn", "app.main:app", "--port", port], env=env)
    except KeyboardInterrupt:
        pass
    print("\nServer stopped. Run 'python run.py' to start it again.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Kite Ride Assistant.")
    parser.add_argument("--small", action="store_true", help="use qwen2.5:3b (for 8 GB RAM)")
    parser.add_argument("--model", help="any Ollama chat model with tool calling")
    parser.add_argument("--reindex", action="store_true", help="load data/docs again")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    chat_model = args.model or ("qwen2.5:3b" if args.small else os.getenv("CHAT_MODEL", "qwen2.5:7b"))
    env = {**os.environ, "CHAT_MODEL": chat_model, "PYTHONIOENCODING": "utf-8"}

    print("=" * 56)
    print("  Kite Ride Assistant")
    print(f"  Chat model: {chat_model}")
    print("=" * 56)

    check_python()
    models = check_ollama()
    check_models(models, chat_model)
    check_venv()
    check_documents(args.reindex, env)
    start_server(args.port, env)


if __name__ == "__main__":
    main()
