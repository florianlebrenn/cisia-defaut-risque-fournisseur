"""Scoring API: one supplier, its risk, its expected loss and its place against the last review.

Plans/018 (P5.02) and 019 (P5.03). The model and the summary of the last panel scoring are loaded
**once**, in the lifespan; if either is missing, or if the summary was computed with another model,
the process still starts but ``/ready`` answers 503 and scoring is refused with 503. The measure
returned is indicative: where the supplier would have fallen at the last panel scoring. The buyer
decides.

Guards, in the order a request meets them (measured, docs/securite/threat_model.md): request id
and access log, body size (413, 400), API key (401), rate per key (429), contract (422), readiness
(503).
The probability is returned with three decimals and the expected loss computed from it: at full
precision, a logistic regression is rebuilt from a few dozen answers.

Plan 027: the same answer carries the expected delivery delay (secondary model, same 17 inputs),
rounded to the day, with its typical error and its model. ``/ready`` needs both models.

Plan 031: the answer also carries the factors of the score (``explanation``): direction and share
of each variable, the main ones up to 80 % of the explanation; no weight, for the same reason as the
rounding of the probability. ``/ready`` needs the factor reference saved with the model.

    uv run uvicorn risque_fournisseur.api:app --port 8000 --no-access-log   # then /docs
"""

import hashlib
import json
import logging
import math
import secrets
import time
import uuid
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_fastapi_instrumentator import metrics as http_metrics
from pydantic import BaseModel

from risque_fournisseur.config import Settings, find_project_root, get_settings
from risque_fournisseur.predict import (
    INPUTS,
    DelayEstimator,
    Scorer,
    Supplier,
    indicative_measure,
)

logger = logging.getLogger("risque_fournisseur.api")
access = logging.getLogger("risque_fournisseur.api.access")

REQUEST_ID = "X-Request-ID"
API_KEY = "X-API-Key"
HUMAN_DECISION = "indicative: the buyer decides and writes down the reason"
MAX_BODY_BYTES = 16 * 1024  # one supplier weighs about 600 bytes
RATE_LIMIT = 60  # scoring requests per key...
RATE_WINDOW_SECONDS = 60.0  # ...per sliding minute
PROBABILITY_DECIMALS = 3  # enough for a buyer; full precision eases model extraction


class Ready(BaseModel):
    ready: bool
    model: dict | None = None
    delay_model: dict | None = None
    reference_panel: dict | None = None
    reason: str | None = None


class DeliveryDelay(BaseModel):
    expected_days: int
    typical_error_days: int
    bounds_days: list[int]
    warning: str
    model: dict


class Factor(BaseModel):
    variable: str
    label: str
    value: bool | int | float | str | None  # None: not provided (never the imputed median)
    reference: float | None  # training mean; None for a category or an interaction
    direction: str
    share_pct: int  # share of the explanation, in steps of 5 points
    main: bool


class Explanation(BaseModel):
    n_main_factors: int
    share_explained_by_main_factors_pct: int
    factors: list[Factor]


class GlobalFactor(BaseModel):
    variable: str
    label: str
    share_pct: int  # share of what the model leans on, in steps of 5 points
    direction: str
    main: bool


class GlobalExplanation(BaseModel):
    computed_on_rows: int
    method: str
    n_main_factors: int
    share_explained_by_main_factors_pct: int
    factors: list[GlobalFactor]


class Carbon(BaseModel):
    estimated: bool
    refit_seconds: float
    refit_micrograms_co2: float
    scoring_rows: int
    scoring_seconds: float
    method: str
    country: str


class ModelCard(BaseModel):
    model: dict
    training: dict
    global_explanation: GlobalExplanation
    carbon: Carbon


class Score(BaseModel):
    request_id: str
    probability: float
    criticite: str
    miss_cost_eur: float
    expected_loss_eur: float
    audit_cutoff_eur: float
    monitoring_cutoff_eur: float | None
    indicative_measure: str
    decision: str
    model: dict
    reference_panel: dict
    explanation: Explanation
    delivery_delay: DeliveryDelay


class Metrics:
    """Prometheus metrics of one application, in its own registry (plans/020).

    No supplier identifier nor value in any label: a label per supplier would multiply the series
    and leak a business identifier. Labels: the indicative measure and the criticality (3 x 3).
    """

    def __init__(self, registry: CollectorRegistry):
        self.registry = registry
        self.scores = Counter(
            "rf_scores_total",
            "Suppliers scored by the API, by indicative measure and criticality",
            ["measure", "criticite"],
            registry=registry,
        )
        self.probability = Histogram(
            "rf_score_probability",
            "Probability of risk returned by the API (rounded)",
            buckets=[i / 10 for i in range(1, 11)],
            registry=registry,
        )
        self.ready = Gauge(
            "rf_ready",
            "1 when the model and the panel cut-offs are loaded and agree",
            registry=registry,
        )
        self.model = Gauge(
            "rf_model_info", "Models served (value 1)", ["name", "sha256"], registry=registry
        )
        self.cutoff = Gauge(
            "rf_panel_cutoff_eur",
            "Expected-loss cut-offs of the reference panel scoring",
            ["measure"],
            registry=registry,
        )
        self.panel = Gauge(
            "rf_panel_suppliers",
            "Suppliers of the reference panel by proposed measure (completeness, capacity SLO)",
            ["measure"],
            registry=registry,
        )
        self.scored = Gauge(
            "rf_panel_scored_timestamp_seconds",
            "When the reference panel was scored (Unix time, UTC)",
            registry=registry,
        )

    def set_state(self, scorer, summary, reason, delay=None) -> None:
        self.ready.set(0 if reason else 1)
        for served in (scorer, delay):
            if served is not None:
                self.model.labels(**served.model).set(1)
        if summary is not None:
            self.cutoff.labels(measure="audit").set(summary["audit_cutoff_eur"])
            if summary["monitoring_cutoff_eur"] is not None:
                self.cutoff.labels(measure="surveillance").set(summary["monitoring_cutoff_eur"])
            for measure, count in summary["counts"].items():
                self.panel.labels(measure=measure).set(count)
            scored_at = datetime.fromisoformat(summary["scored_at"])
            self.scored.set(scored_at.timestamp())


class SlidingWindow:
    """At most ``limit`` calls per bucket within ``window`` seconds, in one process's memory."""

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self.calls: dict[str, deque] = {}

    def retry_after(self, bucket: str) -> int:
        """0 if the call is allowed (and counted), else the seconds to wait."""
        now = self.clock()
        calls = self.calls.setdefault(bucket, deque())
        while calls and calls[0] <= now - self.window:
            calls.popleft()
        if len(calls) >= self.limit:
            return max(1, math.ceil(calls[0] + self.window - now))
        calls.append(now)
        return 0


def configure_access_log() -> logging.Logger:
    """Give the access log its own output: under uvicorn the root logger has none, and its lines
    would be lost. Run uvicorn with ``--no-access-log``: its own access log writes the query
    string and the client address, which this one leaves out (plans/019)."""
    if not access.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        access.addHandler(handler)
    access.setLevel(logging.INFO)
    return access


def load_service(settings: Settings, loader: Callable[[], Scorer]) -> tuple:
    """(scorer, summary, reason): the reason says why the service is not ready, None if it is."""
    try:
        scorer = loader()
    except (FileNotFoundError, ValueError) as error:
        return None, None, f"model not loaded: {error}"
    if list(INPUTS) != scorer.metadata["inputs"]:
        return None, None, "the contract fields differ from the model inputs"
    if scorer.reference is None:
        return None, None, "no factor reference loaded with the model"
    if "global" not in scorer.reference:
        return None, None, "no global factors in the factor reference: run `make model-reference`"
    path = Path(settings.panel_summary_path)
    if not path.is_absolute():
        path = find_project_root() / path
    if not path.is_file():
        return scorer, None, f"no panel summary at {path.name}: run `make panel-score`"
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["model"]["sha256"] != scorer.model["sha256"]:
        return scorer, None, "the panel summary was computed with another model"
    return scorer, summary, None


def load_delay(loader: Callable[[], DelayEstimator]) -> tuple:
    """(delay, reason): the delay model, or why the service cannot serve it."""
    try:
        delay = loader()
    except (FileNotFoundError, ValueError) as error:
        return None, f"delay model not loaded: {error}"
    if list(INPUTS) != delay.metadata["inputs"]:
        return None, "the contract fields differ from the delay model inputs"
    return delay, None


def create_app(
    settings: Settings | None = None,
    loader: Callable[[], Scorer] = Scorer.load,
    delay_loader: Callable[[], DelayEstimator] = DelayEstimator.load,
) -> FastAPI:
    settings = settings or get_settings()
    configure_access_log()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.scorer, app.state.summary, reason = load_service(settings, loader)
        app.state.delay, delay_reason = load_delay(delay_loader)
        app.state.reason = reason or delay_reason
        app.state.limiter = SlidingWindow(RATE_LIMIT, RATE_WINDOW_SECONDS)
        metrics.set_state(app.state.scorer, app.state.summary, app.state.reason, app.state.delay)
        if app.state.reason:
            logger.warning("not ready: %s", app.state.reason)
        yield

    app = FastAPI(
        title="Voltaïs · supplier risk scoring",
        version="1.0",
        description="Risk of default of one supplier, its expected loss, its place against the "
        "cut-offs of the last panel review, the factors that weigh most for it, and its expected "
        "delivery delay (indicative, with its typical error); the model in brief: what it leans "
        "on in general and its estimated carbon. The tool proposes; the buyer decides.",
        lifespan=lifespan,
    )
    metrics = Metrics(CollectorRegistry())
    app.state.metrics = metrics

    # Middlewares: the last one declared runs first. The request id wraps everything, so that a
    # 413 or a 400 still carries it and is logged; the size limit answers before any dependency.
    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                size = int(declared)
            except ValueError:
                return JSONResponse({"detail": "unreadable Content-Length"}, status_code=400)
            if size > MAX_BODY_BYTES:
                return JSONResponse({"detail": "request body too large"}, status_code=413)
        return await call_next(request)

    @app.middleware("http")
    async def request_id_and_access_log(request: Request, call_next):
        rid = request.headers.get(REQUEST_ID) or uuid.uuid4().hex
        request.state.request_id = rid
        started = time.perf_counter()
        response = await call_next(request)
        response.headers[REQUEST_ID] = rid
        # path only: no query string, no header, no body, no supplier value
        access.info(
            "request_id=%s method=%s path=%s status=%d duration_ms=%.1f",
            rid,
            request.method,
            request.url.path,
            response.status_code,
            1000 * (time.perf_counter() - started),
        )
        return response

    # declared as an OpenAPI security scheme: Swagger shows an Authorize button for the demo
    api_key_header = APIKeyHeader(
        name=API_KEY, auto_error=False, description="The key set in RF_API_KEY"
    )

    def require_key(key: Annotated[str | None, Security(api_key_header)]) -> None:
        expected = settings.api_key.get_secret_value()
        valid = bool(expected) and key is not None
        if not (valid and secrets.compare_digest(key.encode(), expected.encode())):
            # one answer whether the key is missing or wrong: nothing to learn about valid keys
            raise HTTPException(
                status_code=401,
                detail="invalid or missing API key",
                headers={"WWW-Authenticate": API_KEY},
            )

    def rate_limit(request: Request) -> None:
        """Closed signature: the client cannot set the limit (no query parameter)."""
        key = request.headers.get(API_KEY, "")
        bucket = hashlib.sha256(key.encode()).hexdigest()  # the key itself is never kept
        wait = request.app.state.limiter.retry_after(bucket)
        if wait:
            raise HTTPException(
                status_code=429,
                detail="too many requests",
                headers={"Retry-After": str(wait)},
            )

    @app.get("/health")
    def health() -> dict:
        """The process is alive (it says nothing about the model)."""
        return {"status": "ok"}

    @app.get("/ready", response_model=Ready, responses={503: {"model": Ready}})
    def ready(request: Request):
        """The model and the cut-offs of the last panel review are loaded and agree."""
        state = request.app.state
        if state.reason:
            return JSONResponse(
                status_code=503, content=Ready(ready=False, reason=state.reason).model_dump()
            )
        return Ready(
            ready=True,
            model=state.scorer.model,
            delay_model=state.delay.model,
            reference_panel=_reference(state.summary),
        )

    @app.post(
        "/v1/score",
        response_model=Score,
        dependencies=[Depends(require_key), Depends(rate_limit)],
        responses={
            400: {"description": "unreadable Content-Length"},
            401: {"description": "missing or wrong API key"},
            413: {"description": "request body too large"},
            429: {"description": "too many requests (see Retry-After)"},
            503: {"description": "not ready"},
        },
    )
    def score(supplier: Supplier, request: Request) -> Score:
        """Score one cleaned supplier (the 17 model inputs): risk, its factors, delivery delay."""
        state = request.app.state
        if state.reason:
            raise HTTPException(status_code=503, detail="not ready: " + state.reason)
        result = state.scorer.score(supplier)
        summary = state.summary
        probability = round(result["probability"], PROBABILITY_DECIMALS)
        # full precision here, as in the panel scoring the cut-offs come from
        measure = indicative_measure(result["expected_loss_eur"], summary)
        metrics.scores.labels(measure=measure, criticite=result["criticite"]).inc()
        metrics.probability.observe(probability)
        return Score(
            request_id=request.state.request_id,
            probability=probability,
            criticite=result["criticite"],
            miss_cost_eur=result["miss_cost_eur"],
            # from the rounded probability: dividing by the miss cost must not give it back
            expected_loss_eur=probability * result["miss_cost_eur"],
            audit_cutoff_eur=summary["audit_cutoff_eur"],
            monitoring_cutoff_eur=summary["monitoring_cutoff_eur"],
            indicative_measure=measure,
            decision=HUMAN_DECISION,
            model=result["model"],
            reference_panel=_reference(summary),
            explanation=state.scorer.explain(supplier),
            delivery_delay=state.delay.estimate(supplier),
        )

    @app.get(
        "/v1/model",
        response_model=ModelCard,
        dependencies=[Depends(require_key), Depends(rate_limit)],
        responses={
            401: {"description": "missing or wrong API key"},
            429: {"description": "too many requests (see Retry-After)"},
            503: {"description": "not ready"},
        },
    )
    def model_card(request: Request) -> ModelCard:
        """The risk model in brief: what it leans on in general, its validation, its carbon.

        The same answer on every call for one model (its hash is shown): computed on the training
        suppliers, not on the panel of the day. Shares and directions only, never a weight.
        """
        state = request.app.state
        if state.reason:
            raise HTTPException(status_code=503, detail="not ready: " + state.reason)
        return ModelCard(**state.scorer.card())

    # Declared last, so it wraps the other middlewares: 413 and 400 are counted too. Only requests
    # and latency: the library's default set also reads the client's Content-Length with int(),
    # and an unreadable one ("abc") turned our 400 into a 500 (2026-11-16).
    registry = metrics.registry
    (
        Instrumentator(
            should_group_status_codes=False,  # 401, 413, 429 stay distinct (security monitoring)
            excluded_handlers=["/metrics"],
            registry=registry,
        )
        .add(http_metrics.requests(registry=registry))
        .add(http_metrics.latency(registry=registry))
        .instrument(app)
        .expose(app, include_in_schema=False)
    )
    return app


def _reference(summary: dict) -> dict:
    keys = ("gold", "scored_at", "suppliers", "regime", "counts")
    return {key: summary[key] for key in keys}


app = create_app()
