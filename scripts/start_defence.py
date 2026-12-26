"""CSIT998 on-device demonstration. Uses the verified V17 runtime and a separate library."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.request
import webbrowser

from start_v9 import ROOT, prepare
from start_v13 import install_weights

HOME = ROOT / "data/defence17"
PAGES = ROOT / "scripts/defence17"
CLIPS = ROOT / "data/defence17-clips"
URL = "http://127.0.0.1:8018"
TAG = "g11-v17-live"
SLOTS = ("01", "02", "03", "04", "05")


def running():
    try:
        with urllib.request.urlopen(URL + "/show/status", timeout=1) as res:
            info = json.load(res)
            return info.get("mode") if info.get("profile") == TAG else None
    except (OSError, ValueError):
        return False


def verify_active():
    # An open console can outlive a deployment. Never replace files under its worker.
    expected = hashlib.sha256((ROOT / "profiles/v17/integrity.json").read_bytes()).hexdigest()
    try:
        with urllib.request.urlopen(URL + "/api/presentation", timeout=3) as res:
            live = json.load(res)
    except (OSError, ValueError) as exc:
        raise SystemExit("Cannot verify the active demo. Check the console and retry.") from exc
    if not isinstance(live, dict) or live.get("ui_manifest_sha256") != expected:
        raise SystemExit("V17 已更新。请先保存笔记并等待任务完成，关闭旧演示服务窗口，再重新启动演示。")


def reveal():
    for _ in range(100):
        if running():
            webbrowser.open(URL + "/show/")
            break
        time.sleep(.4)


def add_stage(app, mode):
    from starlette.responses import FileResponse, JSONResponse, Response
    from starlette.routing import Route

    async def page(req):
        return FileResponse(PAGES / "stage.html", headers={"Cache-Control": "no-store",
            "Content-Security-Policy": "frame-ancestors 'none'; frame-src 'self'; object-src 'none'"})

    async def guide(req):
        book = ROOT / "data/defence17-handbook.html"
        return FileResponse(book if book.is_file() else PAGES / "guide.html", headers={"Cache-Control": "no-store"})

    def available():
        return [i for i in SLOTS if (CLIPS / (i + ".mp4")).is_file()
                and (CLIPS / (i + ".mp4")).resolve().parent == CLIPS]

    async def status(req):
        return JSONResponse(dict(profile=TAG, mode=mode, clips=available()), headers={"Cache-Control": "no-store"})

    async def clip(req):
        key = req.path_params["slot"]
        if key not in available():
            return Response(status_code=404)
        return FileResponse(CLIPS / (key + ".mp4"), media_type="video/mp4",
                            headers={"Cross-Origin-Resource-Policy": "same-origin"})

    app.router.routes[:0] = [Route("/show/", page), Route("/show/guide", guide),
                             Route("/show/status", status), Route("/show/clip/{slot}", clip)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    active = running()
    if active:
        verify_active()
        if active != ("disabled" if args.offline else "deepseek"):
            raise SystemExit("Another demo mode is running. Close its console first, then relaunch.")
        if args.check:
            print("Active V17 demo matches the installed profile.")
            return
        if args.open:
            reveal()
        print("Existing demo at " + URL + "/show/")
        return
    if HOME.resolve() != HOME:
        raise SystemExit("Refusing a redirected demo directory")
    install_weights(None, "v17")
    prepare(ROOT / "profiles/v17", HOME)
    os.chdir(HOME)
    sys.path.insert(0, str(HOME / "scripts"))
    import run_main
    import product_frontend
    sys.path.insert(0, str(run_main.WORKSPACE / "backend"))
    from cpr_agent.config import read_environment

    os.environ["CPR_LOCAL_PROVIDER_FILE"] = str(ROOT / ".env")
    os.environ["CPR_ML_PYTHON"] = str((ROOT / read_environment(ROOT / ".env")["CPR_ML_PYTHON"]).resolve())
    mode = "disabled" if args.offline else "deepseek"
    original = product_frontend.mount_product

    def mount(app):
        verified = original(app)
        add_stage(app, mode)
        if args.open:
            threading.Thread(target=reveal, daemon=True).start()
        return verified

    product_frontend.mount_product = mount
    sys.argv = ["run_main.py", "--mode", mode, "--port", "8018"]
    if args.check:
        sys.argv.append("--check")
    run_main.main()


if __name__ == "__main__":
    main()
