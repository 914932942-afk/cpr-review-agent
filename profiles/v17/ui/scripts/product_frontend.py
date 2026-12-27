"""Versioned default presentation; analytical profiles and saved evidence stay immutable."""

from __future__ import annotations

import hashlib
import html
import re
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCT = ROOT / "frontend/product-v2"
MANIFEST = PRODUCT / "integrity.json"


def verify_product() -> dict:
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if value.get("schema") != "cpr-product-ui-v2" or value.get("version") != "product-v2":
        raise ValueError("PRODUCT_UI_MANIFEST_INVALID")
    pipeline = ROOT / "workspaces/m5-cascade-v1/data/m5-cascade-v1/pipeline-manifest.json"
    if hashlib.sha256(pipeline.read_bytes()).hexdigest() != value["analysis_pipeline_sha256"]:
        raise ValueError("PRODUCT_UI_ANALYSIS_VERSION_CHANGED")
    files = value["files"]
    if not isinstance(files, dict) or not files or "frontend/product-v2/dist/index.html" not in files:
        raise ValueError("PRODUCT_UI_FILES_MISSING")
    for name, expected in files.items():
        if not (
            name.startswith("frontend/product-v2/")
            or name in {"scripts/product_frontend.py", "scripts/run_main.py", "scripts/review_chat.py"}
        ):
            raise ValueError("PRODUCT_UI_PATH_INVALID")
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError("PRODUCT_UI_FILE_MISSING: " + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("PRODUCT_UI_SOURCE_CHANGED: " + name)
    return {
        "version": value["version"],
        "files_checked": len(files),
        "ui_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "analysis_pipeline_sha256": value["analysis_pipeline_sha256"],
    }


def mount_product(app) -> dict:
    from starlette.routing import Mount, Route
    from starlette.responses import JSONResponse
    from starlette.staticfiles import StaticFiles

    verified = verify_product()
    from review_chat import install_chat
    install_chat(app)
    app.add_middleware(ChineseReviewPages)
    matches = [
        (i, r) for i, r in enumerate(app.router.routes) if isinstance(r, Mount) and r.name == "frontend"
    ]
    if len(matches) != 1:
        raise ValueError("PRODUCT_UI_MOUNT_AMBIGUOUS")
    index, route = matches[0]
    route.app = StaticFiles(directory=PRODUCT / "dist", html=True)

    async def presentation(request):
        return JSONResponse(verified, headers={"Cache-Control": "no-store"})

    app.router.routes.insert(index, Route("/api/presentation", presentation, methods=["GET"]))
    return verified


def _report_zh(page, terms):
    # User-supplied file names and the original machine-readable record are opaque.
    body, sep, raw = page.partition("<pre>")

    def translate(match):
        source = html.unescape(match.group(1))
        if source.startswith("Video: "):
            name, _, when = source[7:].rpartition(" · Opened ")
            name = re.sub(r"^Practice (\d+)\.mp4$", r"练习 \1.mp4", name)
            return "视频：" + html.escape(terms.get(name, name)) + " · 打开时间：" + html.escape(when)
        if source in terms:
            return html.escape(terms[source])
        line = re.sub(
            r"^Review summary: (\d+) model-flagged categories among (\d+) displayed\. ",
            r"所选 \2 项中，模型原始结果标记了 \1 项。",
            source,
        )
        line = re.sub(
            r"^(\d+) model-flagged categories in this (\d+)-category review scope\.",
            r"本次查看 \2 个类别，模型原始结果标记了 \1 项。",
            line,
        )
        line = re.sub(
            r" (\d+) categories need another look; raw flags have not changed\.",
            r"其中 \1 项需要确认，原始标记未变。",
            line,
        )
        if line.startswith("#") and " · " in line:
            key, label = line.split(" · ", 1)
            return html.escape(key + " · " + terms.get(label, label))
        if not any(
            source.startswith(k)
            for k in (
                "Model flagged: ",
                "Recorded evidence ",
                "Review summary:",
                "Experimental ",
                "Historical ",
                "Some selected ",
                "The saved final ",
                "This category ",
            )
        ):
            return html.escape(line) if line != source else match.group(1)
        for key in phrases:
            if key in line:
                line = line.replace(key, terms[key])
        return html.escape(
            line.replace(", ", "、").replace(". ", "。").removesuffix(".").replace("。 ", "。")
        )

    phrases = sorted((k for k in terms if len(k) > 5), key=len, reverse=True)
    body = re.sub(r"(?<=>)([^<>]+)(?=<)", translate, body)
    return (
        body.replace('lang="en"', 'lang="zh-CN"').replace(
            'aria-label="Posture replay cue"', 'aria-label="姿态回看提示"'
        )
        + sep
        + raw
    )


class ChineseReviewPages:
    """Localise only complete HTML responses. Never buffer video or JSON routes."""

    def __init__(self, app):
        self.app = app
        self.terms = {}
        for name in ("terms.json", "report.zh.json"):
            self.terms.update(json.loads((PRODUCT / "src" / name).read_text(encoding="utf-8")))

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope.get("method") != "GET" or not re.fullmatch(
            r"/(?:api/reports/[^/]+/export|demo/open/[^/]+)", path
        ):
            return await self.app(scope, receive, send)

        start = None
        chunks = []

        async def localise(message):
            nonlocal start
            if message["type"] == "http.response.start" and message["status"] == 200:
                headers = dict(message["headers"])
                if (
                    headers.get(b"content-type", b"").startswith(b"text/html")
                    and b"content-encoding" not in headers
                ):
                    start = message
                    return
            if start and message["type"] == "http.response.body":
                chunks.append(message["body"])
                if message.get("more_body"):
                    return
                page = b"".join(chunks).decode("utf-8")
                if path.endswith("/export"):
                    page = _report_zh(page, self.terms)
                else:
                    page = page.replace("</title><p>Opening ", "</title><p>正在打开：", 1)
                data = page.encode("utf-8")
                start["headers"] = [
                    (k, v) for k, v in start["headers"] if k not in (b"content-length", b"etag")
                ]
                start["headers"].append((b"content-length", str(len(data)).encode()))
                await send(start)
                await send({**message, "body": data})
                return
            await send(message)

        await self.app(scope, receive, localise)

