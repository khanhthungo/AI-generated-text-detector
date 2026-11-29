"""Public detector endpoints: no login needed."""

import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.api.deps import SessionDep
from app.controllers import detections
from app.models import DetectionAccepted, DetectionCreate, DetectionPublic

router = APIRouter(prefix="/detections", tags=["detections"])


@router.post("/", response_model=DetectionAccepted, status_code=202)
def create_detection(
    *,
    session: SessionDep,
    detection_in: DetectionCreate,
    background_tasks: BackgroundTasks,
) -> Any:
    """
    Save the text and start a classification run.
    """
    run = detections.create_run_job(session=session, text=detection_in.text)
    background_tasks.add_task(detections.execute_run, run.id)
    return DetectionAccepted(run_id=run.id, status="pending")


@router.get("/{run_id}", response_model=DetectionPublic)
def read_detection(session: SessionDep, run_id: uuid.UUID) -> Any:
    """
    Get the status of a run, and its result once finished.
    """
    result = detections.get_run_result(session=session, run_id=run_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return result
