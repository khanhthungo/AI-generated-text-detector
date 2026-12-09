"""The two detector jobs: start a run, and read its result."""

import logging
import uuid
from typing import cast

from sqlmodel import Session

from app.classifier import get_classifier
from app.core.db import engine
from app.models import (
    DetectionLabel,
    DetectionPublic,
    ModelResult,
    ModelRun,
    RunStatus,
    Submission,
    get_datetime_utc,
)

logger = logging.getLogger(__name__)

PUBLIC_ERROR = "Classification failed. Please try again."


def create_run_job(*, session: Session, text: str) -> ModelRun:
    """Save the raw text and a pending run. The caller schedules `execute_run`."""
    submission = Submission(text=text)
    run = ModelRun(submission_id=submission.id)
    session.add(submission)
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def execute_run(run_id: uuid.UUID) -> None:
    """Classify a pending run.

    Runs after the response has been sent, so it opens its own session.
    """
    with Session(engine) as session:
        run = session.get(ModelRun, run_id)
        if run is None or run.status != "pending" or run.submission is None:
            return
        run.status = "running"
        run.started_at = get_datetime_utc()
        session.add(run)
        session.commit()

        try:
            classifier = get_classifier()
            run.model_name = classifier.name
            run.model_version = classifier.version
            prediction = classifier.predict(run.submission.text)
            session.add(
                ModelResult(
                    run_id=run.id,
                    label=prediction.label,
                    ai_probability=prediction.ai_probability,
                )
            )
            run.status = "succeeded"
        except Exception as exc:
            logger.exception("Detection run %s failed", run_id)
            run.status = "failed"
            run.error = f"{type(exc).__name__}: {exc}"

        run.finished_at = get_datetime_utc()
        session.add(run)
        session.commit()


def get_run_result(*, session: Session, run_id: uuid.UUID) -> DetectionPublic | None:
    """Current state of a run, or None if there is no such run."""
    run = session.get(ModelRun, run_id)
    if run is None:
        return None
    response = DetectionPublic(
        run_id=run.id,
        status=cast(RunStatus, run.status),
        model_name=run.model_name,
        model_version=run.model_version,
        # The stored error can contain internals, so it stays in the database
        error=PUBLIC_ERROR if run.status == "failed" else None,
    )
    if run.result is not None:
        probability = run.result.ai_probability
        response.label = cast(DetectionLabel, run.result.label)
        response.ai_probability = probability
        response.confidence = max(probability, 1 - probability)
    return response
