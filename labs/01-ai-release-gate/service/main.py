"""FastAPI service for AI physiotherapy pose analysis.

Run (from the repo root):
    uvicorn service.main:app --app-dir labs/01-ai-release-gate --reload

Endpoints:
    GET  /health                 liveness + available models
    POST /analyze?model=v1|v2    keypoints in, bounding box + rep count + form verdict out
"""

from __future__ import annotations

from typing import Dict, List, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .models import MODEL_NAMES, get_model

app = FastAPI(
    title="AI physiotherapy pose analysis",
    version="1.0.0",
    description="Mock pose-analysis service used by the test-automation labs.",
)

_EXAMPLE_FRAME = {
    "left_shoulder": [256.2, 57.6, 0.91], "right_shoulder": [343.1, 55.4, 0.84],
    "left_hip": [267.7, 163.3, 0.84], "right_hip": [326.3, 159.9, 0.97],
    "left_ankle": [272.0, 318.5, 0.93], "right_ankle": [330.2, 317.9, 0.90],
}


class AnalyzeRequest(BaseModel):
    exercise: Literal["squat", "arm_raise"]
    keypoints: List[Dict[str, List[float]]] = Field(
        ...,
        min_length=1,
        max_length=3000,
        description="One object per frame: joint name -> [x, y, confidence] in pixels (640x480).",
    )

    model_config = {"json_schema_extra": {"examples": [{"exercise": "squat", "keypoints": [_EXAMPLE_FRAME]}]}}


class BoundingBox(BaseModel):
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class AnalyzeResponse(BaseModel):
    model: Literal["v1", "v2"]
    bbox: BoundingBox
    rep_count: int
    form_verdict: Literal["correct", "incorrect"]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models": list(MODEL_NAMES)}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(
    request: AnalyzeRequest,
    model: Literal["v1", "v2"] = Query("v1", description="Pose model version; v1 is in production."),
) -> dict:
    try:
        prediction = get_model(model).analyze(request.keypoints, request.exercise)
    except ValueError as exc:
        # Structure is checked by pydantic; joint names and confidence range by the model contract.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return prediction.to_dict()
