"""Blind stroke review. Run python scripts/review_strokes.py and open the printed URL."""
import argparse
import csv
import json
import os
import random
import re
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "data/broadcast/stroke_v1/deliveries.csv"
SHOTS = ("drive", "cut", "pull", "sweep", "flick", "defend", "slog", "scoop", "leave")
DETAILS = {
    "length": ("full", "good", "short"),
    "contact": ("hit", "left", "edged", "missed", "body"),
    "side": ("leg", "off", "straight", "behind"),
}
ID = r"[0-9]+(?:-[0-9]+){3}"


def make_server(queue=DEFAULT, port=8093):
    queue = Path(queue).resolve()
    directory = queue.parent
    with queue.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    random.Random(1276906).shuffle(rows)  # Mix matches in a reproducible blind review order.
    ids = {r["delivery_id"] for r in rows}
    if not ids or len(ids) != len(rows) or not all(re.fullmatch(ID, i) for i in ids):
        raise ValueError("Expected unique numeric delivery IDs, e.g. 1276906-0-0-1")
    reviews = directory / "reviews.json"
    if reviews.is_symlink():
        raise ValueError("Refusing a symlink for reviews.json")
    saved = json.loads(reviews.read_text(encoding="utf-8")) if reviews.exists() else {}
    if not isinstance(saved, dict):
        raise ValueError("Expected a JSON object in reviews.json")
    lock = threading.Lock()
    page = Path(__file__).with_suffix(".html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def valid_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def reply(self, data, mime="application/json"):
            if not isinstance(data, bytes):
                data = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, max-age=600" if mime == "image/jpeg" else "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                             "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not self.valid_host():
                return self.send_error(403)
            if self.path == "/":
                return self.reply(page, "text/html; charset=utf-8")
            if self.path == "/queue":
                with lock:
                    snapshot = saved.copy()
                return self.reply(dict(rows=rows, saved=snapshot, shots=SHOTS, details=DETAILS))
            match = re.fullmatch(rf"/frame/({ID})/(0[0-9]|1[0-5])\.jpg", self.path)
            if match and match[1] in ids:
                path = directory / "frames" / match[1] / (match[2] + ".jpg")
                if path.resolve() == path and path.is_file():
                    return self.reply(path.read_bytes(), "image/jpeg")
            self.send_error(404)

        def do_POST(self):
            if (not self.valid_host() or self.headers.get("X-Review") != "stroke"
                    or self.headers.get("Origin", "http://" + self.headers["Host"]) != "http://" + self.headers["Host"]):
                return self.send_error(403)
            if self.path != "/review":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384 or self.headers.get_content_type() != "application/json":
                    raise ValueError
                payload = json.loads(self.rfile.read(size))
                uid, status = payload["delivery_id"], payload["status"]
                shot, notes = payload.get("shot"), payload.get("notes", "")
                if uid not in ids or status not in ("verified", "reject", "unclear"):
                    raise ValueError
                if status == "verified" and shot not in SHOTS:
                    raise ValueError
                details = {key: payload[key] for key in DETAILS if payload.get(key) is not None}
                if any(value not in DETAILS[key] for key, value in details.items()):
                    raise ValueError
                if not isinstance(notes, str) or len(notes) > 1500:
                    raise ValueError
            except (ValueError, KeyError, TypeError, RecursionError):
                return self.send_error(400, "Invalid annotation")
            entry = dict(status=status, shot=shot if status == "verified" else None, notes=notes.strip())
            if status != "reject":
                entry.update(details)
            with lock:
                if saved.get(uid) != payload.get("previous"):
                    return self.send_error(409, "Review changed. Reload before editing.")
                try:
                    with tempfile.NamedTemporaryFile(dir=directory, delete=False, mode="w", encoding="utf-8") as f:
                        json.dump({**saved, uid: entry}, f, indent=2)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(f.name, reviews)
                    saved[uid] = entry
                except OSError:
                    return self.send_error(500, "Could not write reviews.json")
            self.reply(entry)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=DEFAULT)
    parser.add_argument("--port", type=int, default=8093)
    args = parser.parse_args()
    with make_server(args.queue, args.port) as httpd:
        print(f"Open http://127.0.0.1:{httpd.server_port}/  •  Ctrl+C to stop", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
