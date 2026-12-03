"""
IBVS vs PBVS demo server.

Run:  python ui/app.py [--port 8000]      then open http://127.0.0.1:8000
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flask import Flask, Response, jsonify, request, send_from_directory  # noqa: E402

import demo  # noqa: E402

app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")


def _flag(name, default):
    v = request.args.get(name)
    return default if v is None else v.lower() in ("1", "true", "yes", "on")


# ------------------------------------------------------------------ IBVS vs PBVS demo (default page)
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/demo")
def demo_run():
    try:
        return jsonify(demo.get(request.args.get("mode", "ibvs"), _flag("bias", True), _flag("occlusion", False)))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.get("/api/demo/<key>/frame/<int:i>")
def demo_frame(key, i):
    jpg = demo.frame(key, i)
    if jpg is None:
        return jsonify(error="no such frame"), 404
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-cache"})


@app.get("/api/demo/summary")
def demo_summary():
    return jsonify(demo.cached())



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-prewarm", action="store_true", help="do not pre-compute the default IBVS/PBVS runs")
    a = ap.parse_args()
    if not a.no_prewarm:
        demo.prewarm()
    app.run(host=a.host, port=a.port, debug=False, threaded=True)
