"""Open the actual V17 application on Windows, reusing a verified instance when available."""
import ctypes
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:8013/"
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api(name):
    with client.open(URL + "api/" + name, timeout=3) as resp:
        return json.load(resp)


def ready():
    try:
        data = api("health")
    except OSError:
        return False
    digest = hashlib.sha256((ROOT / "profiles/v17/integrity.json").read_bytes()).hexdigest()
    if data.get("llm") != "deepseek" or api("presentation").get("ui_manifest_sha256") != digest:
        raise RuntimeError("8013 端口运行的是其他版本，请先确认正在使用的服务。")
    return data.get('status') == 'ok'


def ensure_running():
    if ready():
        return
    out = ROOT / "data/v17-launch.log"
    with out.open("ab") as log:
        server = subprocess.Popen(
            [str(ROOT / ".venv/Scripts/python.exe"), "-u", "scripts/start_v17.py", "--port", "8013"],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    for _ in range(100):
        time.sleep(1)
        if ready():
            return
        if server.poll() is not None:
            break
    raise RuntimeError(f"启动未完成，请查看 {out}")


if __name__ == "__main__":
    try:
        ensure_running()
        if "--check" not in sys.argv:
            webbrowser.open(URL)
    except Exception as error:
        if "--check" in sys.argv:
            raise
        ctypes.windll.user32.MessageBoxW(0, str(error), "CPR V17", 16)
