"""Every row of the Pipeline assets panel states its licence and links to the page that says so."""
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]  # gui/backend
for _p in (str(_BACKEND.parents[1]), str(_BACKEND)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_every_asset_states_its_license(app_module):
    items = app_module.app.test_client().get("/api/data/readiness/status").get_json()["items"]
    assert items
    for item in items:
        assert item["license"], item["id"]
        assert item["license_url"].startswith("https://"), item["id"]
