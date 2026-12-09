import uuid
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.classifier import Prediction, get_classifier
from app.classifier.neural_net import forward
from app.controllers import detections
from app.core.config import settings
from app.models import DETECTION_MAX_CHARS, ModelResult, ModelRun, Submission

URL = f"{settings.API_V1_STR}/detections"
TEXT = "It is important to note that there are several factors to consider."


def test_submit_then_get_result_without_login(client: TestClient, db: Session) -> None:
    response = client.post(f"{URL}/", json={"text": TEXT})
    assert response.status_code == 202
    assert response.json()["status"] == "pending"
    run_id = response.json()["run_id"]

    # The test client runs background tasks before returning, so it is done
    body = client.get(f"{URL}/{run_id}").json()
    assert body["status"] == "succeeded"
    assert body["label"] in ("human", "ai")
    assert 0 <= body["ai_probability"] <= 1
    assert 0.5 <= body["confidence"] <= 1
    assert body["model_name"] == "tfidf-neural-net"
    assert body["model_version"]
    assert body["error"] is None

    # One row in each of the three tables
    db.expire_all()
    run = db.get(ModelRun, uuid.UUID(run_id))
    assert run is not None
    assert run.started_at is not None and run.finished_at is not None
    submission = db.get(Submission, run.submission_id)
    assert submission is not None and submission.text == TEXT
    results = db.exec(select(ModelResult).where(ModelResult.run_id == run.id)).all()
    assert len(results) == 1


def test_pending_run_has_no_result(client: TestClient, db: Session) -> None:
    run = detections.create_run_job(session=db, text=TEXT)
    body = client.get(f"{URL}/{run.id}").json()
    assert body["status"] == "pending"
    assert body["label"] is None
    assert body["confidence"] is None


def test_failed_run_hides_internal_error(client: TestClient, db: Session) -> None:
    with patch.object(
        detections, "get_classifier", side_effect=RuntimeError("secret path")
    ):
        run_id = client.post(f"{URL}/", json={"text": TEXT}).json()["run_id"]

    body = client.get(f"{URL}/{run_id}").json()
    assert body["status"] == "failed"
    assert body["error"] == detections.PUBLIC_ERROR
    assert body["label"] is None
    db.expire_all()
    run = db.get(ModelRun, uuid.UUID(run_id))
    assert run is not None and run.error == "RuntimeError: secret path"


def test_finished_run_is_not_executed_twice(client: TestClient, db: Session) -> None:
    run_id = client.post(f"{URL}/", json={"text": TEXT}).json()["run_id"]
    detections.execute_run(uuid.UUID(run_id))
    detections.execute_run(uuid.uuid4())  # unknown id is ignored
    results = db.exec(
        select(ModelResult).where(ModelResult.run_id == uuid.UUID(run_id))
    ).all()
    assert len(results) == 1


def test_rejects_blank_null_and_oversized_text(client: TestClient) -> None:
    for text in ["", "   \n ", "bad\x00text", "a" * (DETECTION_MAX_CHARS + 1)]:
        assert client.post(f"{URL}/", json={"text": text}).status_code == 422


def test_unknown_run_is_404(client: TestClient) -> None:
    assert client.get(f"{URL}/{uuid.uuid4()}").status_code == 404


def test_label_threshold() -> None:
    assert Prediction(ai_probability=0.5).label == "ai"
    assert Prediction(ai_probability=0.49).label == "human"


def test_model_ignores_extra_whitespace() -> None:
    classifier = get_classifier()
    spaced = TEXT.replace(" ", "  \n ")
    assert classifier.predict(spaced) == classifier.predict(TEXT)


def test_forward_applies_relu_then_sigmoid() -> None:
    layers = [
        (np.array([[1.0], [-1.0]], dtype=np.float32), np.zeros(1, dtype=np.float32)),
        (np.array([[2.0]], dtype=np.float32), np.array([-1.0], dtype=np.float32)),
    ]
    rows = np.array([[3.0, 1.0], [1.0, 3.0], [1000.0, 0.0]], dtype=np.float32)
    # Hidden values 2, 0 (negative is cut off) and 1000, then sigmoid(2h - 1)
    expected = [1 / (1 + np.exp(-3)), 1 / (1 + np.exp(1)), 1.0]
    np.testing.assert_allclose(forward(rows, layers), expected, rtol=1e-6)
