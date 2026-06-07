import json
import uuid

import psycopg2.extensions
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from psycopg2.extras import RealDictCursor

from app.dependencies import get_db
from app.schemas.train import JobStatusResponse, TrainRequest, TrainResponse, TrainResult
from app.services.training_pipeline import TrainingPipelineService

router = APIRouter()


@router.post("", response_model=TrainResponse, status_code=202)
def start_training(
    request: TrainRequest,
    background_tasks: BackgroundTasks,
    conn: psycopg2.extensions.connection = Depends(get_db),
) -> TrainResponse:
    job_id = str(uuid.uuid4())
    urls = [str(u) for u in request.urls]

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO training_jobs (id, status, urls) VALUES (%s, %s, %s)",
            (job_id, "pending", json.dumps(urls)),
        )
    conn.commit()

    async def _run():
        await TrainingPipelineService().run(job_id=job_id, urls=urls)

    background_tasks.add_task(_run)
    return TrainResponse(job_id=job_id, status="pending", message="Training job queued")


@router.get("/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: uuid.UUID,
    conn: psycopg2.extensions.connection = Depends(get_db),
) -> JobStatusResponse:
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT * FROM training_jobs WHERE id = %s", (str(job_id),))
        job = cur.fetchone()

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    result = TrainResult(**job["result"]) if job["result"] else None
    return JobStatusResponse(
        job_id=job["id"],
        status=job["status"],
        created_at=job["created_at"],
        updated_at=job["updated_at"],
        result=result,
        error=job["error"],
    )
