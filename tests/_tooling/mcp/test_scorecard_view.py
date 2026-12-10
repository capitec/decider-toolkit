import json

from decikit._tooling.mcp._scorecards import scorecard_view


def test_the_view_shows_what_a_null_and_a_nan_score(tmp_path):
    path = tmp_path / "card.json"
    path.write_text(json.dumps({"type": "scorecard", "name": "card", "variables": [
        {"type": "scored", "variable_name": "age", "default": {"value": 0}, "missing": {"value": -7, "name": "none"},
         "bins": [{"value": 5, "upper_bound": 25}, {"value": 10, "lower_bound": 25}]},
        {"type": "scored", "variable_name": "tier", "default": {"value": 1}, "nan_handling": "error",
         "bins": [{"value": 3, "items": ["gold"]}]}]}))

    age, tier = scorecard_view(str(path))["variables"]

    assert age["nan_handling"] == "missing" and tier["nan_handling"] == "error"
    assert age["bins_markdown"].splitlines()[-2:] == ["| missing | null or NaN | -7 | none |", "| default | no bin matches | 0 |  |"]
    assert tier["bins_markdown"].splitlines()[-1] == "| default | no bin matches, or null | 1 |  |"
