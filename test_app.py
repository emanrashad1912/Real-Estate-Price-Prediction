import pytest
from fastapi.testclient import TestClient

import app as api

client = TestClient(api.app)

VALID = {"GrLivArea": 1068, "TotalBsmtSF": 1059, "OverallQual": 6,
         "BedroomAbvGr": 3, "FullBath": 1, "GarageCars": 1,
         "YearBuilt": 1963, "BldgType": "1Fam", "Neighborhood": "Sawyer"}


@pytest.fixture(autouse=True)
def temp_log(tmp_path, monkeypatch):
    # Keep test requests out of the real monitoring log
    monkeypatch.setattr(api, "LOG_FILE", str(tmp_path / "log.csv"))


def test_form():
    assert client.get("/").status_code == 200


def test_valid():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert r.json()["Predicted Price"] > 0


@pytest.mark.parametrize("field", list(VALID))
def test_missing(field):
    body = {k: v for k, v in VALID.items() if k != field}
    assert client.post("/predict", json=body).status_code == 422


@pytest.mark.parametrize("field,value", [
    ("GrLivArea", 0), ("GrLivArea", "big"), ("TotalBsmtSF", -1),
    ("OverallQual", 11), ("BedroomAbvGr", 2.5), ("FullBath", 50),
    ("GarageCars", None), ("YearBuilt", 1700),
    ("BldgType", "Villa"), ("Neighborhood", "Smouha"),
])
def test_invalid(field, value):
    assert client.post("/predict", json={**VALID, field: value}).status_code == 422
