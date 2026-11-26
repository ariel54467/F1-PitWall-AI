"""The static demo finds saved answers by request key, so the keys build_demo.py writes must be
the ones the website builds (demoKey in frontend/src/lib/api.ts): JSON with sorted keys and
numbers as JavaScript writes them. scripts/check_demo.py tests the two together in a browser."""
from scripts.build_demo import canonical, canonical_path, demo_key


def test_numbers_are_written_like_javascript():
    assert canonical(40.0) == "40"                      # JSON.stringify(40.0) is "40"
    assert canonical(19.5) == "19.5"
    assert canonical(0.1 + 0.2) == "0.30000000000000004"
    assert canonical(-0.0) == "0"
    assert canonical(float("nan")) == "null"
    assert canonical(2026) == "2026"


def test_keys_are_sorted_and_text_is_kept_as_is():
    body = {"session": "Q", "lap": None, "used": ["MEDIUM"], "circuit": "São Paulo", "sc_now": True}
    assert canonical(body) == '{"circuit":"São Paulo","lap":null,"sc_now":true,"session":"Q","used":["MEDIUM"]}'


def test_request_keys():
    assert canonical_path("/x?b=2&a=1") == "/x?a=1&b=2"
    assert demo_key("GET", "/sessions/2026/9/Q/laps?driver=HAM") == "GET /sessions/2026/9/Q/laps?driver=HAM"
    assert demo_key("POST", "/ers/optimise", {"year": 2026, "mode": "race"}) == 'POST /ers/optimise {"mode":"race","year":2026}'
