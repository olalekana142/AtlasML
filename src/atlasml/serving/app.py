"""The FastAPI application.

Endpoints
---------
    GET  /health           Is the service up, and is a model loaded?
    GET  /model            Which model version is serving, and how good was it in testing?
    GET  /model/schema     Which input fields the serving model accepts, and their kinds.
    POST /predict          Score one transaction.
    POST /predict/batch    Score many transactions in one call.
    POST /feedback         Report the true outcome of earlier transactions.
    POST /admin/reload     Check the registry for a new champion right now.
    GET  /metrics          Prometheus metrics.

Why a factory function
----------------------
`create_app()` builds the app from its three collaborators (the model service,
the prediction log and the metrics). Production code calls it with no
arguments and gets the real ones. Tests pass in a model service pointed at a
temporary registry and a temporary database, so the whole API can be exercised
without touching real data.

What happens on a prediction
----------------------------
    request -> Pydantic schema -> model contract -> features -> model -> decision
                    |                  |                                    |
                    +---- 422 ---------+                    response + background log

The prediction is written to the log *after* the response is sent, so logging
never adds to the caller's latency. If the log is unavailable the prediction
still succeeds, and the failure is counted in a metric that can raise an alert.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from atlasml.config import load_config, resolve_path
from atlasml.monitoring.service_metrics import ServiceMetrics
from atlasml.monitoring.store import PredictionStore
from atlasml.registry.model_registry import ModelRegistry
from atlasml.serving.schemas import (
    BatchRequest,
    BatchResponse,
    FeedbackRequest,
    Health,
    ModelInfo,
    ModelSchema,
    Prediction,
    Transaction,
)
from atlasml.serving.service import ContractViolation, ModelNotAvailable, ModelService

logger = logging.getLogger(__name__)

DRIFT_REPORT = "artifacts/monitoring/latest.json"


def create_app(
    service: ModelService | None = None,
    store: PredictionStore | None = None,
    metrics: ServiceMetrics | None = None,
) -> FastAPI:
    """Build the API. Arguments left out are replaced with the real implementations."""
    serving = load_config("monitoring")["serving"]

    service = service or ModelService(ModelRegistry(), serving["model_refresh_seconds"])
    store = store or PredictionStore()
    metrics = metrics or ServiceMetrics(resolve_path(DRIFT_REPORT))
    max_batch_size = serving["max_batch_size"]

    published = {"version": "nothing published yet"}

    def publish_model() -> None:
        """Keep the "which version is serving" metric in step with the service.

        The model can change on any request (the periodic registry check runs
        inside one), so this is called wherever a change could be noticed, and
        does nothing when the version is the one already published.
        """
        loaded = service.loaded
        version = loaded.version if loaded else None
        if version == published["version"]:
            return
        metrics.set_model(version, loaded.policy["candidate"] if loaded else "unknown")
        published["version"] = version

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Load the champion before accepting traffic, so the first request is
        # not the one that pays for loading the model.
        service.refresh(force=True)
        publish_model()
        yield

    app = FastAPI(
        title="AtlasML Fraud Detection API",
        description="Scores transactions for fraud with the current champion model.",
        version="0.1.0",
        lifespan=lifespan,
    )

    # ---------------------------------------------------------- middleware

    @app.middleware("http")
    async def measure_requests(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        # Use the route template, not the raw URL, to keep metric labels bounded.
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")
        metrics.requests.labels(endpoint=endpoint, status=str(response.status_code)).inc()
        metrics.request_latency.labels(endpoint=endpoint).observe(time.perf_counter() - started)
        return response

    @app.exception_handler(ModelNotAvailable)
    async def no_model(_request: Request, error: ModelNotAvailable):
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(ContractViolation)
    async def contract_violation(_request: Request, error: ContractViolation):
        metrics.rejected.inc()
        return JSONResponse(
            status_code=422,
            content={"detail": "Request rejected by the data contract.",
                     "problems": error.problems},
        )

    # -------------------------------------------------------------- helpers

    def log_predictions(records: list[dict], results: list[dict], latency_ms: float) -> None:
        """Write predictions to the log. Runs after the response has been sent."""
        try:
            store.log_predictions([
                {
                    "request_id": result["request_id"],
                    "transaction_id": result["transaction_id"],
                    "model_version": result["model_version"],
                    "score": result["fraud_probability"],
                    "flagged": result["flagged"],
                    "threshold": result["threshold"],
                    "latency_ms": latency_ms,
                    "amount": record.get("TransactionAmt"),
                    "features": record,
                }
                for record, result in zip(records, results)
            ])
        except Exception:
            metrics.log_failures.inc(len(results))
            logger.exception("Could not write predictions to the prediction log.")

    def score(records: list[dict], background: BackgroundTasks) -> tuple[list[dict], str]:
        results, loaded, seconds = service.predict(records)
        publish_model()

        per_row = seconds / len(records)
        metrics.observe_predictions(results, loaded.version, per_row)
        background.add_task(log_predictions, records, results, per_row * 1000)
        return results, loaded.version

    # ------------------------------------------------------------ endpoints

    @app.get("/health", response_model=Health)
    def health():
        service.refresh()
        publish_model()
        loaded = service.loaded
        return Health(status="ok" if loaded else "no_model",
                      model_version=loaded.version if loaded else None)

    @app.get("/model", response_model=ModelInfo)
    def model_info():
        return service.info()

    @app.get("/model/schema", response_model=ModelSchema)
    def model_schema():
        return service.schema()

    @app.post("/predict", response_model=Prediction)
    def predict(transaction: Transaction, background: BackgroundTasks):
        results, _version = score([transaction.to_record()], background)
        return results[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(batch: BatchRequest, background: BackgroundTasks):
        if len(batch.transactions) > max_batch_size:
            raise HTTPException(
                status_code=413,
                detail=f"A batch may contain at most {max_batch_size} transactions.")
        results, version = score([t.to_record() for t in batch.transactions], background)
        return BatchResponse(model_version=version, predictions=results)

    @app.post("/feedback")
    def feedback(request: FeedbackRequest):
        stored = store.record_feedback([label.model_dump() for label in request.labels])
        return {"stored": stored}

    @app.post("/admin/reload")
    def reload_model():
        changed = service.refresh(force=True)
        publish_model()
        loaded = service.loaded
        return {"reloaded": changed, "model_version": loaded.version if loaded else None}

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        publish_model()
        return Response(content=metrics.render(), media_type=metrics.content_type)

    return app
