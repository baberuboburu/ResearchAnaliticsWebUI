#!/usr/bin/env python3
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"
BACKEND_PORT = 8000
FRONTEND_PORT = 3000
OPEN_URL = f"http://localhost:{FRONTEND_PORT}"
OPEN_DELAY_SECONDS = 5


def backend_app_target() -> str:
    if (BACKEND_DIR / "main.py").exists():
        return "main:app"
    return "app:app"


def spawn_backend() -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        backend_app_target(),
        "--host",
        "127.0.0.1",
        "--port",
        str(BACKEND_PORT),
    ]
    kwargs: dict[str, object] = {"cwd": str(BACKEND_DIR)}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    else:
        kwargs["preexec_fn"] = os.setsid
    return subprocess.Popen(cmd, **kwargs)


def spawn_frontend() -> subprocess.Popen[bytes]:
    cmd = ["npm", "run", "dev", "--", "-p", str(FRONTEND_PORT)]
    kwargs: dict[str, object] = {"cwd": str(FRONTEND_DIR)}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    else:
        kwargs["preexec_fn"] = os.setsid
    return subprocess.Popen(cmd, **kwargs)


def stop_process(proc: subprocess.Popen[bytes], name: str) -> None:
    if proc.poll() is not None:
        return

    try:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            proc.wait(timeout=5)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
    except Exception:
        pass

    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            pass

    if proc.poll() is None:
        try:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            proc.wait(timeout=3)
        except Exception:
            pass

    print(f"[launcher] stopped: {name}")


def main() -> int:
    print("[launcher] starting backend...")
    backend = spawn_backend()
    print("[launcher] starting frontend...")
    frontend = spawn_frontend()

    processes = [("backend", backend), ("frontend", frontend)]
    shutting_down = False

    def shutdown() -> None:
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        print("\n[launcher] shutting down...")
        for name, proc in reversed(processes):
            stop_process(proc, name)

    try:
        print(f"[launcher] waiting {OPEN_DELAY_SECONDS}s before opening browser...")
        time.sleep(OPEN_DELAY_SECONDS)
        webbrowser.open(OPEN_URL, new=2)
        print(f"[launcher] opened {OPEN_URL}")

        while True:
            for name, proc in processes:
                code = proc.poll()
                if code is not None:
                    print(f"[launcher] {name} exited with code {code}. stopping all processes...")
                    shutdown()
                    return code if code != 0 else 0
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[launcher] Ctrl+C received.")
        shutdown()
        return 0
    finally:
        shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
