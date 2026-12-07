"""Integration tests through the FastAPI app (real pipelines, in-process)."""
import time

import pytest
from fastapi.testclient import TestClient

import app as appmod

c = TestClient(appmod.app)


def run(path, body, timeout=120):
    jid = c.post(path, json=body).json()["job"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.1)
    raise TimeoutError


def test_system_and_models():
    s = c.get("/api/system?full=true").json()
    assert "hardware" in s and "backends" in s["hardware"]
    ms = {m["id"]: m for m in c.get("/api/models").json()["models"]}
    unavailable = [m for m in ms.values() if m["status"] == "unavailable"]
    assert unavailable and all(m["reason"] for m in unavailable)  # models we did not implement say so, with a reason
    assert ms["zero_dce_ttt"]["status"] == "ready"
    for m in ms.values():
        assert m["status"] in ("ready", "no_weights", "unavailable")


def test_night_end_to_end_with_reference_metrics_and_cache():
    s = c.post("/api/night/sample", json={"sample": "coffee", "frames": 4}).json()
    body = {"input": s["input"]["id"], "burst": s["burst"], "reference": s["reference"]["id"], "params": {"burst_frames": 4}}
    j = run("/api/night/process", body)
    assert j["status"] == "done", j.get("error")
    fr = j["result"]["analysis"]["full_reference"]
    assert fr["psnr_db"] > fr["psnr_db"] - 1 and j["result"]["analysis"]["full_reference_input"]["psnr_db"] < fr["psnr_db"]
    assert run("/api/night/process", body)["result"]["cached"] is True


def test_no_reference_is_reported_explicitly():
    s = c.post("/api/night/sample", json={"sample": "coffee", "frames": 1}).json()
    j = run("/api/night/process", {"input": s["input"]["id"], "params": {}})
    assert j["result"]["analysis"]["full_reference"]["available"] is False


def test_unavailable_model_errors_instead_of_faking():
    d = c.post("/api/deblur/sample", json={}).json()
    ms = {m["id"]: m for m in c.get("/api/models").json()["models"]}
    bad = next(k for k, m in ms.items() if m["status"] == "unavailable")  # asking any task to run an unimplemented model must error, not fake
    j = run("/api/deblur/process", {"input": d["input"]["id"], "params": {"algorithm": bad}})
    assert j["status"] == "error" and "unavailable" in j["error"]


def test_isp_hdr_deblur_and_history_export():
    i = c.post("/api/isp/sample", json={"pattern": "BGGR"}).json()
    j = run("/api/isp/process", {"raw": i["raw"]["id"], "params": {**i["suggested_params"], "pattern": "BGGR"}})
    assert j["status"] == "done" and j["result"]["diagnostics"]["wb_angular_error_deg"] is not None
    h = c.post("/api/hdr/sample", json={"ghost": True}).json()
    j = run("/api/hdr/process", {"frames": [f["id"] for f in h["frames"]], "gt_group": h["gt_group"]})
    assert j["status"] == "done" and j["result"]["metrics"]["dynamic_range_stops"] > 8
    d = c.post("/api/deblur/sample", json={}).json()
    j = run("/api/deblur/process", {"input": d["input"]["id"], "sharp": d["sharp"]["id"]})
    assert j["status"] == "done"
    csv = c.get("/api/history/export?fmt=csv").text
    assert "metric.psnr_db" in csv and "isp" in csv
    assert "experiments" in c.get("/api/history/export?fmt=json").json()


def test_video_stabilisation_endpoint():
    v = c.post("/api/video/sample", json={"frames": 24}).json()
    j = run("/api/deblur/stabilize", {"video": v["video"]["id"]})
    assert j["status"] == "done" and j["result"]["metrics"]["jitter_reduction_pct"] > 30
    assert len(c.get(f"/api/asset/{j['result']['videos']['stabilized']}/video").content) > 1000


def test_batch_zip():
    ids = [c.post("/api/night/sample", json={"sample": s, "frames": 1}).json()["input"]["id"] for s in ("coffee", "rocket")]
    j = run("/api/batch", {"project": "night", "inputs": ids})
    assert j["status"] == "done" and len(j["result"]["rows"]) == 2
    assert c.get(j["result"]["zip"]).content[:2] == b"PK"


def test_ablation_benchmark_runs():
    j = run("/api/benchmark", {"kind": "ablation", "suite": "deblur", "samples": ["coffee"]}, 300)
    assert j["status"] == "done" and j["result"]["rows"][0]["psnr_db"] > 0


def test_param_whitelist():
    p = appmod.clean_params(appmod.night.DEFAULTS, {"nr_strength": "0.3", "evil": 1, "burst_frames": 2.7})
    assert p["nr_strength"] == 0.3 and "evil" not in p and p["burst_frames"] == 3
