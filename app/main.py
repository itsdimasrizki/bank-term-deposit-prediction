"""FastAPI application serving propensity scoring REST endpoints and web UI."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse

from app.predictor import BASE_DIR, PropensityService, TIER_1_MIN_PROBA, TIER_2_MIN_PROBA
from app.schemas import (
    BatchPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
TEMPLATE_CSV = BASE_DIR / "data" / "template_nasabah_baru.csv"

_service: PropensityService | None = None


def get_service() -> PropensityService:
    """Lazy-load and cache the PropensityService singleton."""
    global _service
    if _service is None:
        _service = PropensityService()
    return _service


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_service()
    yield


app = FastAPI(
    title="Bank Term Deposit Propensity Scoring API",
    description=(
        "REST API & Dashboard operasional ex-ante propensity scoring untuk kampanye "
        "telemarketing deposito berjangka (Kelompok 44 — UPN 'Veteran' Yogyakarta)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_dashboard() -> HTMLResponse:
    """Serve the integrated editorial scoring dashboard."""
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI tidak ditemukan.")
    return HTMLResponse(content=STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check() -> HealthResponse:
    """Verify API readiness and serialized model status."""
    svc = get_service()
    return HealthResponse(
        status="ok",
        model_loaded=svc.model is not None,
        model_name=svc.model_name,
        optimal_threshold=svc.optimal_threshold,
        feature_count=len(svc.features),
    )


@app.get("/model-info", tags=["Monitoring"])
def model_info() -> dict[str, Any]:
    """Return serialized model metadata, metrics, and 3-Tier probability cutoffs."""
    svc = get_service()
    return {
        **svc.config,
        "tier_cutoffs": {
            "tier_1_min_proba": TIER_1_MIN_PROBA,
            "tier_2_min_proba": TIER_2_MIN_PROBA,
        },
    }


@app.get("/template-sample", tags=["Demo"])
def get_template_sample() -> dict[str, Any]:
    """Return the sample 5-customer template rows for quick dashboard testing."""
    if not TEMPLATE_CSV.exists():
        raise HTTPException(status_code=404, detail="File template_nasabah_baru.csv tidak ditemukan.")
    df_sample = pd.read_csv(TEMPLATE_CSV)
    return {"filename": TEMPLATE_CSV.name, "rows": df_sample.to_dict(orient="records")}


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_single(customer: CustomerFeatures) -> PredictionResponse:
    """Predict term deposit propensity score for a single customer."""
    svc = get_service()
    result = svc.predict_single(customer.model_dump())
    return PredictionResponse(**result)


@app.post("/predict-json-batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_json_batch(customers: list[CustomerFeatures]) -> BatchPredictionResponse:
    """Predict and rank a JSON list of customers descending by propensity score."""
    if not customers:
        raise HTTPException(status_code=400, detail="Daftar nasabah tidak boleh kosong.")
    svc = get_service()
    result = svc.predict_records([c.model_dump() for c in customers])
    return BatchPredictionResponse(**result)


@app.post("/predict-batch", tags=["Inference"])
async def predict_csv_batch(
    file: UploadFile = File(..., description="File CSV berisi 15 fitur ex-ante nasabah"),
    output_format: str = Query("json", pattern="^(json|csv)$", alias="format"),
):
    """Upload a CSV file to compute ranked propensity scores and 3-Tier assignments."""
    svc = get_service()
    raw_bytes = await file.read()
    try:
        response, scored_df = svc.predict_csv_bytes(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal memproses CSV: {exc}") from exc

    if output_format == "csv":
        buf = io.StringIO()
        scored_df.to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=hasil_scoring_deposito.csv"},
        )

    return BatchPredictionResponse(**response)
