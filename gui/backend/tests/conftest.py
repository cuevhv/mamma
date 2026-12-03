"""Shared fixtures for the GUI backend tests."""
import importlib
import os
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]  # gui/backend


@pytest.fixture(scope="session")
def app_module(tmp_path_factory):
    """The GUI app, imported against throwaway state.

    Once per session: the module configures itself at import, so every test
    file gets the app the first import built.
    """
    tmp = tmp_path_factory.mktemp("gui")
    env = {
        "MAMMA_DATA_DIR": str(tmp),
        "MAMMA_DB_PATH": str(tmp / "db.sqlite"),
        "MAMMA_INTERFACE_DIR": str(tmp / "interface"),
        "MAMMA_DEBUG": "1",  # reloader-parent branch: no queue coordinator thread
        "MAMMA_ALLOWED_ORIGINS": "https://mamma.lab.example/",
    }
    saved = {k: os.environ.get(k) for k in (*env, "WERKZEUG_RUN_MAIN")}
    os.environ.update(env)
    os.environ.pop("WERKZEUG_RUN_MAIN", None)
    sys.path.insert(0, str(_BACKEND))
    try:
        return importlib.import_module("app")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
