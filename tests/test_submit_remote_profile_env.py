"""``submit-remote --cfg/--capture``: the steps run in the cluster profile's
execution environment, not in the engine the preset names for this machine."""
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from inference.cli import submit_remote
from inference.cluster.profile import ClusterProfile


def _cfg():
    return {
        "global": {"conda_env": "mamma"},
        "ma_cap": {"enabled": True, "engine": "conda", "script": "run_ma_cap.py", "repo_path": "capture"},
        "ma_masks": {"enabled": True, "engine": "apptainer", "sif_path": "/local/old.sif",
                     "script": "run_ma_masks.py", "repo_path": "segmentation"},
    }


def test_profile_image_replaces_the_preset_engines(capsys):
    cfg = _cfg()
    prof = ClusterProfile(name="c", host="h", workspace_root="/ws",
                          engine="apptainer", sif_path="/shared/mamma.sif")
    submit_remote._apply_profile_env(cfg, prof)
    assert cfg["global"]["engine"] == "apptainer" and cfg["global"]["sif_path"] == "/shared/mamma.sif"
    assert cfg["ma_cap"]["engine"] == "apptainer"               # was conda
    assert cfg["ma_masks"]["sif_path"] == "/shared/mamma.sif"   # a step's own image does not survive
    assert "apptainer /shared/mamma.sif" in capsys.readouterr().out


def test_conda_profile_names_its_env():
    cfg = _cfg()
    submit_remote._apply_profile_env(cfg, ClusterProfile(name="c", host="h", workspace_root="/ws",
                                                         engine="conda", conda_env="mamma_cluster"))
    assert cfg["ma_masks"]["engine"] == "conda" and cfg["global"]["conda_env"] == "mamma_cluster"


def test_profile_without_environment_leaves_the_preset(capsys):
    cfg = _cfg()
    submit_remote._apply_profile_env(cfg, ClusterProfile(name="c", host="h", workspace_root="/ws"))
    assert cfg == _cfg()
    assert capsys.readouterr().out == ""


def test_documented_command_builds_a_run_in_the_profile_image():
    """``--cfg <example preset> --capture <capture>`` with an apptainer profile."""
    import argparse
    import json
    ex = os.path.join(_REPO, "configs", "examples")
    args = argparse.Namespace(task=None, cfg=os.path.join(ex, "presets", "full.yaml"),
                              capture=os.path.join(ex, "captures", "140725_Bachata.json"))
    prof = ClusterProfile(name="c", host="h", workspace_root="/ws",
                          engine="apptainer", sif_path="/shared/mamma.sif")
    path = submit_remote._resolve_task_path(args, prof)       # validates the result
    try:
        cfg = json.load(open(path))
    finally:
        os.remove(path)
    engines = {v["engine"] for k, v in cfg.items() if k != "global" and isinstance(v, dict) and v.get("enabled")}
    assert engines == {"apptainer"} and cfg["global"]["sif_path"] == "/shared/mamma.sif"
