"""End-to-end vision mission: phase order, target-loss handling, re-acquisition, landing, determinism.
Thresholds carry margin above the values in results/vision/exp6_mission/mission_metrics.json (regression guards)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "vision"))

cv2 = pytest.importorskip("cv2")
import run_vision_exp6_mission as E  # noqa: E402


@pytest.fixture(scope="module")
def runs():
    sc = E.scenarios()
    return {n: E.run_scenario(n, sc[n]) for n in ("static_clean", "moving_line_noisy")}


def _first(mode, name):
    idx = np.flatnonzero(np.asarray(mode).astype(str) == name)
    return idx[0] if len(idx) else None


def test_phase_order_and_completion(runs):
    for r in runs.values():
        m = r["metrics"]
        assert m["finite"] and not m["aborted"]
        mode = r["log"]["mode"]
        order = [_first(mode, k) for k in ("TAKEOFF", "ACQUIRE", "TRACKING", "LAND")]
        assert all(o is not None for o in order) and order == sorted(order)
        assert m["acquisition_delay_s"] < 2.0


def test_clean_static_tracking_is_accurate(runs):
    m = runs["static_clean"]["metrics"]["static_track"]
    assert m["image_rmse_px"] < 5.0 and m["world_xy_rmse_m"] < 0.03 and m["world_z_rmse_m"] < 0.03
    assert runs["static_clean"]["metrics"]["loss_events"] == []


def test_occlusion_triggers_coast_hover_search_and_reacquisition(runs):
    m = runs["moving_line_noisy"]["metrics"]
    for k in ("COAST", "HOVER", "SEARCH"):
        assert k in m["modes_visited"]
    assert len(m["loss_events"]) == 1
    ev = m["loss_events"][0]
    assert ev["modes"] == ["COAST", "HOVER", "SEARCH"] and ev["reacquired"]
    assert 3.0 < ev["duration_s"] < 4.2
    assert ev["time_to_xy_within_tol_s"] < 6.0
    assert m["moving_track"]["seconds"] > 5.0
    assert m["moving_track"]["world_xy_rmse_m"] < 0.25 and m["moving_track"]["image_rmse_px"] < 20.0


def test_landing_and_actuators(runs):
    for r in runs.values():
        m = r["metrics"]
        assert m["landing"]["final_height_m"] < 0.10 and abs(m["landing"]["touchdown_vz_mps"]) < 0.4
        assert m["landing"]["final_xy_error_to_target_m"] < 0.20
        assert m["rotor_saturation_fraction"] == 0.0 and m["max_tilt_deg"] < 30.0 + 1e-6
        assert 0.298 <= m["rotor_thrust_min_N"] and m["rotor_thrust_max_N"] <= 12.0


def test_mission_is_deterministic(runs):
    again = E.run_scenario("static_clean", E.scenarios()["static_clean"])
    import json
    dump = lambda m: json.dumps(m, sort_keys=True, default=float)     # NaN-safe comparison
    assert dump(again["metrics"]) == dump(runs["static_clean"]["metrics"])
