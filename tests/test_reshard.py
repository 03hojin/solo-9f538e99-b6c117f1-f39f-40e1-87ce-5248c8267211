"""Split-point (re-shard) switching: pause-time sample-load rebalancing.

Verifies, against real uvicorn processes:
1. moving the contiguous split point mid-training keeps the trajectory
   bit-identical to uninterrupted single-process training on the same CSV;
2. the switch reuses the confirmed round's weights/momentum, needs no CSV
   re-upload, and both sides keep >= 1 row;
3. validation: only while paused/idle, cut in [1, n-1], no-op rejected;
4. fault handling: a worker outage or a coordinator restart mid-switch keeps
   the group paused ('resharding'), the same switch can be retried to
   completion, old/new shards are never mixed, and confirmed weights stay
   downloadable throughout.
"""

from __future__ import annotations

import time

import httpx
import numpy as np

from test_integration import (  # noqa: F401  (shared fixture + helpers)
    _create_and_start, _dataset_csv, _wait_status, cluster)


def _pause_reliably(base):
    deadline = time.time() + 20
    while True:
        r = httpx.post(base + "/api/pause", timeout=5)
        if r.status_code == 200:
            return r.json()
        if httpx.get(base + "/api/status", timeout=5).json()["status"] == \
                "completed":
            raise AssertionError("training completed before pause took effect")
        assert time.time() < deadline, "could not pause a running group"
        time.sleep(0.2)


def _assert_matches_reference(base, st, rounds):
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    assert [p["round"] for p in st["loss_history"]] == \
        list(range(rounds + 1)), "one loss entry per round, no dup/skip"
    for k, point in enumerate(st["loss_history"]):
        assert point["loss"] == ref["loss"][k], f"round {k} loss differs"
    np.testing.assert_array_equal(np.asarray(st["w"]),
                                  np.asarray(ref["weights"][-1]))
    np.testing.assert_array_equal(np.asarray(st["v"]),
                                  np.asarray(ref["momentum"][-1]))


def _worker_health(cluster, key):
    return httpx.get(f"http://127.0.0.1:{cluster[key].port}/health",
                     timeout=5).json()


def test_reshard_mid_training_is_bit_identical(cluster, tmp_path):
    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.15}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path, n=40), rounds=24)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 6)
    _pause_reliably(base)
    st = _wait_status(base, lambda d: d["status"] == "paused")
    confirmed_before = st["confirmed_round"]
    w_before, v_before = list(st["w"]), list(st["v"])

    # While paused the page can see both sides' row counts (default 20/20).
    st = httpx.get(base + "/api/status", timeout=5).json()
    assert st["shard"]["worker1_rows"] == 20
    assert st["shard"]["worker2_rows"] == 20
    assert st["shard"]["shard_epoch"] == 1

    # Move load off the slow side: worker1 20 -> 8 rows, no CSV re-upload.
    r = httpx.post(base + "/api/reshard", json={"cut": 8}, timeout=15)
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["status"] == "paused"
    # The switch carries over the confirmed round's weights and momentum.
    assert st["confirmed_round"] == confirmed_before
    assert st["w"] == w_before and st["v"] == v_before

    st = httpx.get(base + "/api/status", timeout=5).json()
    assert st["shard"]["worker1_rows"] == 8
    assert st["shard"]["worker2_rows"] == 32
    assert st["shard"]["shard_epoch"] == 2
    assert st["shard"]["pending"] is None
    assert _worker_health(cluster, "w1")["shard_n"] == 8
    assert _worker_health(cluster, "w2")["shard_n"] == 32

    # Confirmed weights remain downloadable and still the confirmed round.
    wdoc = httpx.get(base + "/api/weights", timeout=5).json()
    assert wdoc["confirmed_round"] == confirmed_before

    # Continue, then switch the other way (load back to worker1).
    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 14)
    _pause_reliably(base)
    _wait_status(base, lambda d: d["status"] == "paused")
    r = httpx.post(base + "/api/reshard", json={"cut": 33}, timeout=15)
    assert r.status_code == 200, r.text
    st = httpx.get(base + "/api/status", timeout=5).json()
    assert st["shard"]["shard_epoch"] == 3
    assert st["shard"]["worker1_rows"] == 33

    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    st = _wait_status(base, lambda d: d["status"] == "completed", timeout=90)
    assert st["confirmed_round"] == 24
    # Same CSV, never switched -> identical trajectory, bit for bit.
    _assert_matches_reference(base, st, 24)
    wdoc = httpx.get(base + "/api/weights", timeout=5).json()
    assert wdoc["confirmed_round"] == 24
    assert wdoc["weights"]["w1"] == st["w"][1]


def test_reshard_validation_rules(cluster, tmp_path):
    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.3}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path, n=20), rounds=10)
    _wait_status(base, lambda d: d["status"] == "running"
                 and d["confirmed_round"] >= 1)
    # Cannot switch while a round is in flight.
    r = httpx.post(base + "/api/reshard", json={"cut": 5}, timeout=5)
    assert r.status_code == 409

    _pause_reliably(base)
    _wait_status(base, lambda d: d["status"] == "paused")
    # Both sides must keep at least one row.
    assert httpx.post(base + "/api/reshard", json={"cut": 0},
                      timeout=5).status_code == 400
    assert httpx.post(base + "/api/reshard", json={"cut": 20},
                      timeout=5).status_code == 400
    assert httpx.post(base + "/api/reshard", json={"cut": -3},
                      timeout=5).status_code == 400
    # Unchanged cut is a no-op -> rejected.
    assert httpx.post(base + "/api/reshard", json={"cut": 10},
                      timeout=5).status_code == 409
    # A real switch works, then the new current cut is likewise a no-op.
    r = httpx.post(base + "/api/reshard", json={"cut": 3}, timeout=15)
    assert r.status_code == 200, r.text
    assert httpx.post(base + "/api/reshard", json={"cut": 3},
                      timeout=5).status_code == 409

    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    st = _wait_status(base, lambda d: d["status"] == "completed", timeout=60)
    _assert_matches_reference(base, st, 10)


def test_reshard_worker_outage_and_coordinator_restart_retry_same_cut(
        cluster, tmp_path):
    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.15}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path, n=30), rounds=16)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 4)
    _pause_reliably(base)
    st = _wait_status(base, lambda d: d["status"] == "paused")
    confirmed = st["confirmed_round"]

    # worker2 dies before the switch: delivery half-completes (worker1 has
    # the new shard, worker2 still the old one) -> group stays paused.
    cluster["w2"].hard_kill()
    r = httpx.post(base + "/api/reshard", json={"cut": 7}, timeout=15)
    assert r.status_code == 202, r.text
    st = r.json()
    assert st["status"] == "resharding"
    assert st["confirmed_round"] == confirmed  # no round published
    h1 = _worker_health(cluster, "w1")
    assert h1["shard_epoch"] == 2 and h1["shard_n"] == 7

    # Training must not continue while the switch is incomplete.
    assert httpx.post(base + "/api/resume", timeout=5).status_code == 409
    assert httpx.post(base + "/api/start", timeout=5).status_code == 409

    # Coordinator reboots mid-switch: the group remains paused/resharding.
    cluster["coord_svc"].hard_kill()
    cluster["coord_svc"].start()
    st = httpx.get(base + "/api/status", timeout=10).json()
    assert st["status"] == "resharding"
    assert st["confirmed_round"] == confirmed
    assert st["shard"]["pending"] == {"cut": 7, "target_epoch": 2}
    assert st["shard"]["shard_epoch"] == 1  # commit point never reached
    # Confirmed weights are still downloadable throughout the interruption.
    wdoc = httpx.get(base + "/api/weights", timeout=5).json()
    assert wdoc["confirmed_round"] == confirmed

    # Bring worker2 back and retry the SAME switch: worker1 dedups its
    # already-installed epoch-2 shard, worker2 catches up; no mixed state.
    cluster["w2"].start()
    r = httpx.post(base + "/api/reshard", json={"cut": 7}, timeout=15)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "paused"
    st = httpx.get(base + "/api/status", timeout=5).json()
    assert st["shard"]["worker1_rows"] == 7
    assert st["shard"]["worker2_rows"] == 23
    assert st["shard"]["shard_epoch"] == 2
    assert st["shard"]["pending"] is None
    assert _worker_health(cluster, "w1")["shard_epoch"] == 2
    assert _worker_health(cluster, "w2")["shard_epoch"] == 2

    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    st = _wait_status(base, lambda d: d["status"] == "completed", timeout=90)
    assert st["confirmed_round"] == 16
    _assert_matches_reference(base, st, 16)


def test_reshard_before_first_start(cluster, tmp_path):
    base = cluster["coord"]
    csv_path = _dataset_csv(tmp_path, n=24)
    with open(csv_path, "rb") as f:
        httpx.post(base + "/api/job?rounds=8",
                   files={"file": ("d.csv", f, "text/csv")},
                   timeout=15).raise_for_status()
    # Allowed from 'idle' as well (never-trained task).
    r = httpx.post(base + "/api/reshard", json={"cut": 5}, timeout=15)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "paused"
    st = httpx.get(base + "/api/status", timeout=5).json()
    assert st["shard"]["worker1_rows"] == 5
    assert st["shard"]["worker2_rows"] == 19

    httpx.post(base + "/api/start", timeout=10).raise_for_status()
    st = _wait_status(base, lambda d: d["status"] == "completed", timeout=60)
    _assert_matches_reference(base, st, 8)


def test_restart_after_committed_switch_only_finishes_cleanup(
        cluster, tmp_path):
    """Crash window: the switch committed to job.json but the intent file was
    not yet deleted. A restart must finish the cleanup and unpause, never
    re-deliver or roll anything back."""
    import json as _json

    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.15}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path, n=20), rounds=10)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 3)
    _pause_reliably(base)
    st = _wait_status(base, lambda d: d["status"] == "paused")
    confirmed = st["confirmed_round"]
    r = httpx.post(base + "/api/reshard", json={"cut": 8}, timeout=15)
    assert r.status_code == 200

    # Simulate the crash window: intent file still present although the
    # commit point (job.json) already holds epoch 2.
    cluster["coord_svc"].hard_kill()
    cdir = cluster["paths"]["coord"]
    job = _json.loads((cdir / "job.json").read_text())
    assert job["shard_epoch"] == 2
    (cdir / "reshard.json").write_text(_json.dumps({
        "task_id": job["task_id"], "cut": 8, "target_epoch": 2,
        "idx1": list(range(8)), "idx2": list(range(8, 20)),
        "started_at": 0}))
    status = _json.loads((cdir / "status.json").read_text())
    status["status"] = "resharding"
    (cdir / "status.json").write_text(_json.dumps(status))

    cluster["coord_svc"].start()
    st = httpx.get(base + "/api/status", timeout=10).json()
    # Cleanup finished: no pending intent, group is paused (not stuck
    # resharding), confirmed round untouched.
    assert st["status"] == "paused"
    assert st["confirmed_round"] == confirmed
    assert st["shard"]["pending"] is None
    assert st["shard"]["shard_epoch"] == 2
    assert st["shard"]["worker1_rows"] == 8
    assert not (cdir / "reshard.json").exists()

    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    st = _wait_status(base, lambda d: d["status"] == "completed", timeout=60)
    _assert_matches_reference(base, st, 10)
