"""Serve the local Gemini 335 labeling workspace and persist annotations."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import mimetypes
import os
import re
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
STATUSES = {"crack", "no_crack", "uncertain"}
TOOLS = {"crack", "joint", "uncertain"}
STATIC = {"/": "index.html", "/styles.css": "styles.css", "/app.js": "app.js"}


def load_photos(root):
    photos = {}
    for folder, hint in (("有裂缝", "crack"), ("无裂缝", "no_crack")):
        for path in (root / folder).glob("*_Color.png"):
            match = re.fullmatch(r"(\d+)_Color\.png", path.name)
            if not match:
                continue
            photo_id = int(match[1])
            if photo_id in photos:
                raise ValueError(f"Duplicate photo ID: {photo_id}")
            with path.open("rb") as source:
                header = source.read(24)
            if header[:8] != b"\x89PNG\r\n\x1a\n" or len(header) != 24:
                raise ValueError(f"Invalid PNG: {path}")
            width = int.from_bytes(header[16:20], "big")
            height = int.from_bytes(header[20:24], "big")
            photos[photo_id] = {"id": photo_id, "file": path.relative_to(root).as_posix(),
                                "width": width, "height": height, "folder_hint": hint}
    if not photos:
        raise ValueError(f"No RGB pictures found in {root}")
    return photos


def validate_record(record, photo):
    if not isinstance(record, dict):
        raise ValueError("无效的标注记录")
    label, done = record.get("label"), record.get("done")
    strokes, notes = record.get("strokes"), record.get("notes")
    if label not in (*STATUSES, None) or type(done) is not bool:
        raise ValueError("请选择有效的照片结论")
    if not isinstance(notes, str) or len(notes) > 1000:
        raise ValueError("备注限 1000 字")
    if not isinstance(strokes, list) or len(strokes) > 250:
        raise ValueError("每张图最多保存 250 条笔迹")
    cleaned = []
    for stroke in strokes:
        if not isinstance(stroke, dict):
            raise ValueError("无效的笔迹")
        kind, width, points = stroke.get("kind"), stroke.get("width"), stroke.get("points")
        if kind not in TOOLS or type(width) not in (int, float) or not 2 <= width <= 40:
            raise ValueError("无效的笔迹类型或宽度")
        if not isinstance(points, list) or not 1 <= len(points) <= 5000:
            raise ValueError("笔迹过长，请分段描线")
        for point in points:
            if (not isinstance(point, list) or len(point) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in point)
                or not (0 <= point[0] <= photo["width"] and 0 <= point[1] <= photo["height"])):
                raise ValueError("笔迹坐标超出原图")
        cleaned.append({"kind": kind, "width": width, "points": points})
    has_crack = any(s["kind"] == "crack" for s in cleaned)
    if done and label is None:
        raise ValueError("请先选择整张照片的结论")
    if done and label == "crack" and not has_crack:
        raise ValueError("请至少描出一段真实裂缝")
    if done and label == "no_crack" and has_crack:
        raise ValueError("无裂缝结论与红色裂缝笔迹冲突，请检查")
    return {"label": label, "done": done, "strokes": cleaned, "notes": notes}


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as output:
        temp = Path(output.name)
        try:
            json.dump(content, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            output.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def create_server(dataset, save_path, port):
    photos = load_photos(dataset)
    store = (json.loads(save_path.read_text(encoding="utf-8")) if save_path.exists()
             else {"schema_version": 1, "records": {}})
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, body, mime, disposition=None):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if disposition:
                self.send_header("Content-Disposition", disposition)
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=200, disposition=None):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if status == 200:
                self.send_bytes(body, "application/json; charset=utf-8", disposition)
                return
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            if self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}":
                return True
            self.send_json({"error": "请使用本机页面地址"}, 403)
            return False

        def do_GET(self):
            if not self.valid_host():
                return
            route = urlsplit(self.path).path
            if route in STATIC:
                path = ROOT / "dist" / STATIC[route]
                self.send_bytes(path.read_bytes(), mimetypes.guess_type(path.name)[0] + "; charset=utf-8")
            elif route in {"/api/workspace", "/api/export"}:
                with lock:
                    payload = {"dataset": dataset.name, "schema_version": 1,
                               "coordinate_space": "original_rgb_pixels",
                               "photos": list(photos.values()), "records": copy.deepcopy(store["records"])}
                export = route == "/api/export"
                self.send_json(payload, disposition='attachment; filename="gemini335_annotations.json"' if export else None)
            elif match := re.fullmatch(r"/api/photo/(\d+)", route):
                photo = photos.get(int(match[1]))
                if not photo:
                    self.send_error(404)
                    return
                self.send_bytes((dataset / photo["file"]).read_bytes(), "image/png")
            else:
                self.send_error(404)

        def do_PUT(self):
            if not self.valid_host():
                return
            expected_origin = f"http://127.0.0.1:{self.server.server_port}"
            if self.headers.get("Origin", expected_origin) != expected_origin:
                self.send_json({"error": "仅允许本机标注页面保存"}, 403)
                return
            match = re.fullmatch(r"/api/annotation/(\d+)", self.path)
            photo = photos.get(int(match[1])) if match else None
            if not photo:
                self.send_json({"error": "找不到这张照片"}, 404)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 8_000_000:
                    raise ValueError("无效的保存请求")
                payload = json.loads(self.rfile.read(size))
                record = validate_record(payload, photo)
                key = str(photo["id"])
                with lock:
                    revision = store["records"].get(key, {}).get("revision", 0)
                    if payload.get("revision") != revision:
                        self.send_json({"error": "此照片已在另一个窗口保存。请刷新页面后继续。"}, 409)
                        return
                    record["revision"] = revision + 1
                    updated = {**store, "records": {**store["records"], key: record}}
                    write_atomic(save_path, updated)
                    store.update(updated)
                self.send_json(record)
            except (TypeError, ValueError, OverflowError) as error:
                self.send_json({"error": str(error)}, 400)
            except OSError:
                self.send_json({"error": "写入本地文件失败，请检查磁盘空间后重试"}, 500)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--save-path", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    dataset_key = hashlib.sha256(os.fsencode(dataset)).hexdigest()[:16]
    save_path = args.save_path or ROOT / "data" / f"{dataset_key}.json"
    with create_server(dataset, save_path.resolve(), args.port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        print(f"Annotations: {save_path.resolve()}", flush=True)
        if args.open:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
