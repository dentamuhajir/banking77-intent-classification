"""Skenario Tabel 3.4 yang dapat diuji tanpa checkpoint asli (model diganti prediktor tiruan)."""

import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model import LoadedModel
from app.settings import Settings


@pytest.fixture
def settings(tmp_path):
    selection = tmp_path / "model_selection.json"
    selection.write_text(json.dumps({"model": "bert", "model_version": "bert-s42-test"}), encoding="utf-8")
    report = tmp_path / "test_report.json"
    report.write_text(json.dumps({"metrics": {"official": {"bert_s42": {"macro_f1": 0.9}}}}), encoding="utf-8")
    return replace(Settings(), selection=selection, database=tmp_path / "predictions.db",
                   metrics={"test_evaluation": report, "test_benchmark": tmp_path / "missing.json"})


def fake_loader(settings):
    return LoadedModel(version="bert-s42-test", pipeline="bert",
                       predict=lambda text: "card_arrival" if "card" in text.lower() else "exchange_rate")


def failing_loader(settings):
    raise FileNotFoundError("checkpoint tidak ada")


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, loader=fake_loader)) as c:
        yield c


def test_health_ready(client):
    assert client.get("/health").json()["status"] == "ready"


def test_classify_returns_label_version_and_saves(client):
    r = client.post("/api/v1/classify", json={"text": "Where is my card?"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "card_arrival" and body["model_version"] == "bert-s42-test"
    assert body["pipeline_latency_ms"] >= 0
    items = client.get("/api/v1/predictions").json()["items"]
    assert items[0]["id"] == body["prediction_id"] and items[0]["input_text"] == "Where is my card?"


@pytest.mark.parametrize("text", ["", "   \n\t "])
def test_empty_input_rejected_without_history(client, text):
    assert client.post("/api/v1/classify", json={"text": text}).status_code == 422
    assert client.get("/api/v1/predictions").json()["total"] == 0


def test_length_limit(client):
    assert client.post("/api/v1/classify", json={"text": "a" * 2000}).status_code == 200
    assert client.post("/api/v1/classify", json={"text": "a" * 2001}).status_code == 422
    assert client.post("/api/v1/classify", json={"text": "  " + "a" * 2000 + "  "}).status_code == 200


def test_special_characters_and_non_english_get_a_label(client):
    for text in ("Where is my card?! #123", "Kapan kartu saya tiba?", "What is the weather today?"):
        r = client.post("/api/v1/classify", json={"text": text})
        assert r.status_code == 200 and r.json()["intent"]


def test_history_pagination_newest_first(client):
    ids = [client.post("/api/v1/classify", json={"text": f"card {i}"}).json()["prediction_id"] for i in range(5)]
    first = client.get("/api/v1/predictions", params={"limit": 2, "offset": 0}).json()
    second = client.get("/api/v1/predictions", params={"limit": 2, "offset": 2}).json()
    assert first["total"] == 5
    assert [x["id"] for x in first["items"]] == ids[::-1][:2]
    assert [x["id"] for x in second["items"]] == ids[::-1][2:4]
    assert client.get("/api/v1/predictions", params={"limit": 0}).status_code == 422


def test_history_survives_restart(settings):
    with TestClient(create_app(settings, loader=fake_loader)) as c:
        c.post("/api/v1/classify", json={"text": "card"})
    with TestClient(create_app(settings, loader=fake_loader)) as c:
        assert c.get("/api/v1/predictions").json()["total"] == 1


def test_model_not_ready_is_controlled(settings):
    with TestClient(create_app(settings, loader=failing_loader)) as c:
        health = c.get("/health")
        assert health.status_code == 503 and health.json()["detail"]["status"] == "not_ready"
        assert c.post("/api/v1/classify", json={"text": "Where is my card?"}).status_code == 503
        assert c.get("/api/v1/predictions").json()["total"] == 0


def test_metrics_reads_stored_files(client):
    body = client.get("/api/v1/model/metrics").json()
    assert body["model_selection"]["model_version"] == "bert-s42-test"
    assert body["test_evaluation"]["metrics"]["official"]["bert_s42"]["macro_f1"] == 0.9
    assert body["test_benchmark"] is None
