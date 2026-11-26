import io

import pytest
from fastapi.testclient import TestClient

from app.data.uploads import UploadError, parse_stints, parse_telemetry
from app.main import app
from tests.conftest import synthetic_lap

client = TestClient(app)


def lap_csv(**kw) -> bytes:
    df = synthetic_lap(**kw)
    df["Brake"] = df["Brake"].astype(int)
    return df.to_csv(index=False).encode()


def test_telemetry_csv_ok():
    df, warnings = parse_telemetry(lap_csv())
    assert len(df) > 500 and df["Brake"].dtype == bool and not warnings


def test_telemetry_csv_rescales_and_integrates_time():
    df = synthetic_lap().drop(columns=["Time"])
    df["Throttle"] = df["Throttle"] / 100
    df["Brake"] = df["Brake"].astype(int) * 80   # pressure %
    parsed, warnings = parse_telemetry(df.to_csv(index=False).encode())
    assert parsed["Throttle"].max() == 100 and parsed["Time"].iloc[-1] > 40 and len(warnings) == 3


def test_telemetry_csv_missing_columns():
    with pytest.raises(UploadError) as e:
        parse_telemetry(b"Distance,Speed\n0,100\n")
    assert "Throttle" in e.value.errors[0]


def test_stints_csv_parses_laptime_formats_and_infers_stints():
    csv = "Lap,Compound,TyreLife,LapTime\n" + "\n".join(
        f"{i},{'medium' if i < 8 else 'HARD'},{i if i < 8 else i - 7},{'1:30.5' if i % 2 else 90.7}" for i in range(2, 14))
    df, warnings = parse_stints(csv.encode())
    assert df["LapTime"].between(90, 91).all() and df["Stint"].nunique() == 2 and warnings


def test_api_health_and_templates():
    assert client.get("/health").json()["status"] == "ok"
    r = client.get("/upload/template/telemetry")
    assert r.status_code == 200 and r.text.startswith("Distance")


def test_api_validate_upload():
    r = client.post("/upload/validate", data={"kind": "telemetry"},
                    files={"file": ("lap.csv", io.BytesIO(lap_csv()), "text/csv")})
    body = r.json()
    assert body["ok"] and body["lap_length_m"] > 3900
    bad = client.post("/upload/validate", data={"kind": "stints"},
                      files={"file": ("x.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")}).json()
    assert not bad["ok"] and bad["errors"]


def test_api_ers_upload_without_session():
    r = client.post("/ers/optimise-upload", data={"preset": "2026", "mode": "race"},
                    files={"file": ("lap.csv", io.BytesIO(lap_csv()), "text/csv")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["totals"]["time_gain_s"] > 0 and body["zones"] and body["trace"]
