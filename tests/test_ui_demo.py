"""IBVS vs PBVS demo (ui/demo.py, ui/app.py): it reruns Vision Experiment 5, so its numbers must
equal the stored Exp 5 results, and the camera frames must be served."""
import csv
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ui"))
pytest.importorskip("flask")
pytest.importorskip("cv2")
import app as ui_app  # noqa: E402

EXP5 = os.path.join(ROOT, "results", "vision", "exp5_position_vs_vision", "metrics.csv")


def _stored(variant):
    for r in csv.DictReader(open(EXP5)):
        if r["target"] == "line_0.5mps" and r["variant"] == variant:
            return float(r["horiz_rmse_eval"])
    raise KeyError(variant)


@pytest.fixture(scope="module")
def client():
    return ui_app.app.test_client()


def test_page_and_bad_mode(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/demo?mode=lqr").status_code == 400


@pytest.mark.parametrize("mode,variant", [("ibvs", "Vision (IBVS)"), ("pbvs", "Position-based (GPS bias)")])
def test_demo_reproduces_exp5_with_gps_bias(client, mode, variant):
    j = client.get(f"/api/demo?mode={mode}&bias=1&occlusion=0").get_json()
    assert j["summary"]["finite"] and j["bias_m"] == pytest.approx(0.6)
    assert j["summary"]["horiz_rmse_eval"] == pytest.approx(_stored(variant), rel=1e-6)
    assert len(j["frames"]) > 200
    im = client.get(f"/api/demo/{j['key']}/frame/100")
    assert im.status_code == 200 and im.mimetype == "image/jpeg" and len(im.data) > 5000
    assert client.get(f"/api/demo/{j['key']}/frame/99999").status_code == 404


def test_ibvs_target_loss_and_reacquisition(client):
    j = client.get("/api/demo?mode=ibvs&bias=1&occlusion=1").get_json()
    raw = [f["raw_mode"] for f in j["frames"] if 10.0 <= f["t"] <= 16.0]
    assert {"COAST", "HOVER", "SEARCH"} <= set(raw)
    assert raw[-1] == "TRACKING"                       # re-acquired after the occlusion
    assert {"LOST", "SEARCHING", "TRACKING"} <= {f["status"] for f in j["frames"]}
