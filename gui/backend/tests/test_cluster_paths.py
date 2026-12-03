"""A cluster whose storage this machine mounts under another path.

The GUI keeps a cluster run's folders the way this machine sees them (the
profile's ``path_map``), so every viewer opens them like local folders; the
submit writes them the way the cluster sees them. No cluster and no SSH here:
task creation only records the run, and LocalTransport plays the cluster.
"""
import json
import os
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]  # gui/backend
_REPO = _BACKEND.parents[1]
for _p in (str(_REPO), str(_BACKEND)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inference.cluster import profile as profile_mod  # noqa: E402
from inference.cluster.transport import LocalTransport  # noqa: E402

@pytest.fixture
def gui(app_module, tmp_path, monkeypatch):
    """A test client with its own database, state folders and cluster profiles.
    No queue coordinator runs, so a submitted task is recorded but not started."""
    import db
    monkeypatch.setenv("MAMMA_DB_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(app_module, "RUN_CONFIG_DIR", str(tmp_path / "run_configs"))
    monkeypatch.setattr(app_module, "_DEFAULT_DATA_DIR", tmp_path / "data")
    db.initialize_database()
    return app_module.app.test_client()


@pytest.fixture
def two_views(tmp_path):
    """One folder under two paths: as the cluster and as this machine see it."""
    cluster = tmp_path / "cluster_view"
    (cluster / "footage" / "seq1" / "videos").mkdir(parents=True)
    (cluster / "ws").mkdir()
    local = tmp_path / "laptop_view"
    local.symlink_to(cluster)
    return str(cluster), str(local)


def _profile(name, workspace, pairs=()):
    profile_mod.ClusterProfile(
        name=name, host="h", transport="local", workspace_root=workspace,
        engine="conda", conda_env="mamma",
        path_map=[{"cluster": c, "local": l} for c, l in pairs]).save()


def _submit(client, tmp_path, footage, profile, output_dir=""):
    capture = tmp_path / f"capture_{profile}.json"
    capture.write_text(json.dumps({
        "ioi_root": footage, "videos_subdir": "videos",
        "calib": os.path.join(os.path.dirname(footage), "calib.yaml"),
        "cams": ["A", "B"], "sequences": {"000": {"name": "seq1"}}}))
    r = client.post("/api/tasks", json={
        "captureJsonPath": str(capture),
        "taskJsonPath": str(_REPO / "configs" / "examples" / "presets" / "quick.yaml"),
        "outputDir": output_dir, "seqNames": ["seq1"], "processes": ["ma_cap", "ma_masks"],
        "taskOverrides": {"global": {"engine": "cluster", "cluster_profile": profile}}})
    assert r.status_code == 201, r.get_json()
    return r.get_json()["taskId"]


def _recorded(task_id):
    """(output folder, a step log, frozen run config) as stored for a task."""
    import db
    task = next(t for t in db.get_all_tasks_with_processes() if t["taskId"] == str(task_id))
    with open(db.get_task_json_path(task_id)) as f:
        cfg = json.load(f)
    return task["outputPath"], task["sequences"][0]["processes"][0]["outFile"], cfg


def test_cluster_task_is_recorded_as_this_machine_sees_the_storage(gui, tmp_path, two_views):
    cluster, local = two_views
    _profile("mapped", f"{cluster}/ws", [(cluster, local)])
    task_id = _submit(gui, tmp_path, f"{local}/footage", "mapped")
    out, log, cfg = _recorded(task_id)
    assert out == f"{local}/ws/output"
    assert log.startswith(f"{local}/ws/logs/")
    assert cfg["global"]["out_dir"] == f"{local}/ws/output"
    assert cfg["global"]["jobs_log_dir"] == f"{local}/ws/logs"
    assert cfg["ma_cap"]["videos_dir"] == f"{local}/footage/{{seq_name}}/videos"
    assert os.path.isdir(os.path.dirname(os.path.dirname(out)))   # it opens here

    # an output folder typed as the cluster sees it is stored the same way
    task_id = _submit(gui, tmp_path, f"{local}/footage", "mapped", f"{cluster}/elsewhere")
    assert _recorded(task_id)[0] == f"{local}/elsewhere"


def test_cluster_task_without_path_map_keeps_the_cluster_paths(gui, tmp_path, two_views):
    cluster, _ = two_views
    _profile("plain", f"{cluster}/ws")
    out, log, cfg = _recorded(_submit(gui, tmp_path, f"{cluster}/footage", "plain"))
    assert out == cfg["global"]["out_dir"] == f"{cluster}/ws/output"
    assert log.startswith(f"{cluster}/ws/logs/")


def test_cluster_task_on_storage_not_seen_here_is_reported_as_such(gui, tmp_path):
    # No mount at all: the workspace exists on the cluster only.
    _profile("far", "/not/on/this/machine/ws")
    task_id = _submit(gui, tmp_path, str(tmp_path / "footage"), "far")
    _, log, _ = _recorded(task_id)

    r = gui.get("/api/files/content", query_string={"path": log})
    assert r.status_code == 200 and r.get_json()["note"] == "not-reachable"
    assert "which this machine does" in r.get_json()["content"]

    # its outputs are not gone: the import check must not offer to delete the task
    audit = gui.get("/api/sync/audit").get_json()
    assert str(task_id) not in [t["taskId"] for t in audit["databaseOnly"]]


def test_runner_log_of_a_cluster_task_stays_on_this_machine(app_module, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "_DEFAULT_DATA_DIR", tmp_path)
    assert app_module._runner_log_path(7, "/not/on/this/machine/ws/logs", True) == \
        str(tmp_path / "logs" / "cluster_tasks" / "7" / "runner.log")
    local = app_module._runner_log_path(7, "/logs", False)
    assert local == f"/logs/{app_module.LOCAL_USER}/7/runner.log"


def test_start_error_is_stored_on_the_task_and_listed(gui, tmp_path, two_views):
    import db
    cluster, _ = two_views
    _profile("plain", f"{cluster}/ws")
    task_id = _submit(gui, tmp_path, f"{cluster}/footage", "plain")

    def listed():
        return next(t for t in gui.get("/api/tasks/history").get_json()
                    if t["taskId"] == str(task_id))

    assert listed()["startError"] is None
    db.set_task_start_error(task_id, "Cluster submit failed: the cluster cannot see /x")
    assert listed()["startError"] == "Cluster submit failed: the cluster cannot see /x"
    db.set_task_start_error(task_id, None)   # a restart clears it
    assert listed()["startError"] is None


def test_shared_folder_check_tells_one_folder_from_two(two_views, tmp_path):
    from cluster_api import _shared_folder_check
    cluster, local = two_views
    tr = LocalTransport()
    same = _shared_folder_check(tr, {"cluster": cluster, "local": local})
    assert same["ok"] and "same content" in same["detail"]

    empty = tmp_path / "empty"
    empty.mkdir()
    nothing = _shared_folder_check(tr, {"cluster": str(empty), "local": str(empty)})
    assert nothing["ok"] and "nothing to compare" in nothing["detail"]

    wrong = _shared_folder_check(tr, {"cluster": cluster, "local": str(empty)})
    assert not wrong["ok"] and "not the same folder" in wrong["detail"]

    gone = _shared_folder_check(tr, {"cluster": cluster, "local": str(tmp_path / "nope")})
    assert not gone["ok"] and "not a folder on this machine" in gone["detail"]

    unlisted = _shared_folder_check(tr, {"cluster": str(tmp_path / "nope"), "local": local})
    assert not unlisted["ok"] and "cannot list" in unlisted["detail"]
