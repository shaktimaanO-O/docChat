"""Start DocChat's loopback API before running the existing Streamlit interface."""

import atexit
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SECRETS = ("PINECONE_API_KEY", "GROQ_API_KEY")


def stop_backend(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@st.cache_resource
def start_backend():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    url = f"http://127.0.0.1:{port}"
    process = subprocess.Popen([
        sys.executable, "-m", "uvicorn", "main:app",
        "--app-dir", "backend", "--host", "127.0.0.1", "--port", str(port),
    ], cwd=ROOT)
    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("DocChat's API exited during startup.")
            try:
                with urlopen(url + "/health", timeout=2):
                    atexit.register(stop_backend, process)
                    return process, url
            except (URLError, TimeoutError):
                time.sleep(1)
        raise RuntimeError("DocChat's API did not become ready.")
    except BaseException:
        stop_backend(process)
        raise


def main():
    os.environ["DOCCHAT_SESSION_ISOLATION"] = "1"
    os.environ.setdefault("PINECONE_INDEX_NAME", "docchat-portfolio")
    os.environ.setdefault("GROQ_MODEL", "openai/gpt-oss-120b")
    if not all(os.environ.get(name) for name in REQUIRED_SECRETS):
        try:
            # Reading Streamlit secrets also exposes top-level values to the child process.
            for name in REQUIRED_SECRETS:
                value = st.secrets.get(name)
                if value:
                    os.environ.setdefault(name, value)
        except FileNotFoundError:
            pass
    if not all(os.environ.get(name) for name in REQUIRED_SECRETS):
        st.title("DocChat")
        st.info("DocChat is waiting for its hosting configuration.")
        st.stop()

    try:
        with st.spinner("Starting DocChat…"):
            process, url = start_backend()
            if process.poll() is not None:
                start_backend.clear()
                _, url = start_backend()
    except (RuntimeError, OSError):
        st.error("DocChat couldn’t start. Please try again in a moment.")
        st.stop()

    frontend = str(ROOT / "frontend")
    if frontend not in sys.path:
        sys.path.insert(0, frontend)
    from app import main as show_docchat

    show_docchat(url)


if __name__ == "__main__":
    main()
