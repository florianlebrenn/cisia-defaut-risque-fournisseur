"""Feedback service: what buyers and auditors did after a panel review (plan 030, AM16 option B).

A separate service from the scoring API: it is the only one that touches the database, so a database
outage never makes the scoring unavailable. Everything it writes is append-only (migration 0008): a
correction is a new row pointing to the one it replaces, a validation turns « enregistré » into
« validé » once.

Roles, one key each: ``entry`` (buyers, auditors) records decisions, audits and events; ``review``
(the supplier quality manager) reads the queue and validates. Codes: 401 unknown key, 403 wrong
role, 404 unknown review or supplier, 409 same request key with another content or already
validated, 422 out of contract (future date, missing reason, value outside its list). The access
log holds neither the key nor what was entered.

    uv run uvicorn risque_fournisseur.feedback_api:app --port 8011 --no-access-log   # then /docs
"""

import logging
import secrets
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import Engine, exists, select, text
from sqlalchemy.exc import IntegrityError, OperationalError

from risque_fournisseur.config import Settings, get_settings
from risque_fournisseur.db.models.feedback import (
    ACTION_PLANS,
    CONCLUSIONS,
    EVENT_TYPES,
    KINDS,
    REASONS,
    SOURCES,
    Audit,
    Decision,
    Event,
    Validation,
)
from risque_fournisseur.db.models.scoring import MEASURES
from risque_fournisseur.db.session import get_engine

access = logging.getLogger("risque_fournisseur.feedback.access")
API_KEY = "X-API-Key"
REQUEST_ID = "X-Request-ID"
MAX_BODY_BYTES = 8 * 1024  # one entry weighs a few hundred bytes
ENTRY, REVIEW = "entry", "review"
RECORDED, VALIDATED = "enregistré", "validé"

Measure = Literal[MEASURES]  # type: ignore[valid-type]
Reason = Literal[REASONS]  # type: ignore[valid-type]
Conclusion = Literal[CONCLUSIONS]  # type: ignore[valid-type]
ActionPlan = Literal[ACTION_PLANS]  # type: ignore[valid-type]
EventType = Literal[EVENT_TYPES]  # type: ignore[valid-type]
Source = Literal[SOURCES]  # type: ignore[valid-type]
Kind = Literal[KINDS]  # type: ignore[valid-type]


def not_in_future(day: date) -> date:
    """A fact observed after today cannot be entered (« date future » refusée)."""
    if day > datetime.now(UTC).date():
        raise ValueError("date in the future")
    return day


class Entry(BaseModel):
    """Fields shared by every entry; ``request_key`` makes a retry harmless."""

    model_config = ConfigDict(extra="forbid")

    request_key: str = Field(min_length=8, max_length=64)
    supersedes_id: int | None = Field(default=None, ge=1)


class DecisionIn(Entry):
    run_id: str = Field(min_length=1, max_length=64)
    fournisseur_key: str = Field(min_length=1, max_length=128)
    measure_retained: Measure
    reason_code: Reason | None = None
    reason_text: str | None = Field(default=None, max_length=300)


class AuditIn(Entry):
    run_id: str = Field(min_length=1, max_length=64)
    fournisseur_key: str = Field(min_length=1, max_length=128)
    audit_date: date
    score_audit: float | None = Field(default=None, ge=0, le=100)
    conclusion: Conclusion
    action_plan: ActionPlan

    _past = field_validator("audit_date")(not_in_future)


class EventIn(Entry):
    fournisseur_key: str = Field(min_length=1, max_length=128)
    event_type: EventType
    event_date: date
    severity_eur: float | None = Field(default=None, ge=0)
    source: Source

    _past = field_validator("event_date")(not_in_future)


TABLES = {"decision": Decision, "audit": Audit, "event": Event}


def rounded_risk(probability: float, expected_loss: float) -> dict:
    """Probability at 3 decimals, and the loss computed from it (as the scoring API does).

    The loss is probability x miss cost: computed from the exact probability, dividing it by the
    miss cost of the category would give the exact probability back.
    """
    shown = round(probability, 3)
    miss_cost = expected_loss / probability
    return {"probability": shown, "expected_loss_eur": shown * miss_cost}


ID = {"decision": "decision_id", "audit": "audit_id", "event": "event_id"}


def configure_access_log() -> logging.Logger:
    """One line per request on the standard output: id, route, status, duration; nothing else."""
    if not access.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        access.addHandler(handler)
    access.setLevel(logging.INFO)
    access.disabled = False  # Alembic's fileConfig disables the loggers that exist before it runs
    return access


def create_feedback_app(
    settings: Settings | None = None, engine_factory: Callable[[], Engine] = get_engine
) -> FastAPI:
    settings = settings or get_settings()
    configure_access_log()
    keys = {
        ENTRY: settings.feedback_key_entry.get_secret_value(),
        REVIEW: settings.feedback_key_review.get_secret_value(),
    }

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine_factory()
        yield

    app = FastAPI(
        title="Voltaïs · feedback after the panel review",
        version="0.1",
        description="Decisions, audits and events entered after a panel review; append-only, "
        "validated by a reviewer. Prototype (plan 030): in production, behind the IT proxy "
        "and SSO.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def limit_body_and_log(request: Request, call_next):
        request.state.request_id = request.headers.get(REQUEST_ID) or uuid.uuid4().hex
        started = time.perf_counter()
        length = request.headers.get("content-length")
        if length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
            response = JSONResponse({"detail": "request body too large or unreadable"}, 413)
        else:
            response = await call_next(request)
        response.headers[REQUEST_ID] = request.state.request_id
        access.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
            request.state.request_id,
            request.method,
            request.url.path,
            response.status_code,
            1000 * (time.perf_counter() - started),
        )
        return response

    header = APIKeyHeader(name=API_KEY, auto_error=False)

    def role_of(key: Annotated[str | None, Security(header)]) -> str:
        for role, expected in keys.items():
            if key and expected and secrets.compare_digest(key, expected):
                return role
        raise HTTPException(401, "invalid or missing API key")

    def allow(*roles: str):
        def check(role: Annotated[str, Depends(role_of)]) -> str:
            if role not in roles:
                raise HTTPException(403, "this key's role cannot do that")
            return role

        return check

    def engine(request: Request) -> Engine:
        return request.app.state.engine

    @app.get("/health")
    def health() -> dict:
        """The process is alive (it says nothing about the database)."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request):
        """The database answers: entries can be recorded."""
        try:
            with engine(request).connect() as connection:
                connection.execute(text("SELECT 1"))
        except OperationalError:
            return JSONResponse({"ready": False, "reason": "database unreachable"}, 503)
        return {"ready": True}

    @app.get("/v1/feedback/review/{review_date}", dependencies=[Depends(allow(ENTRY, REVIEW))])
    def review(review_date: date, request: Request) -> dict:
        """Suppliers proposed for audit or monitoring at the last execution of this review."""
        with engine(request).connect() as connection:
            run = connection.execute(
                text(
                    "SELECT run_id FROM scoring.prediction WHERE review_date = :day "
                    "GROUP BY run_id ORDER BY max(scored_at) DESC LIMIT 1"
                ),
                {"day": review_date},
            ).scalar()
            if run is None:
                raise HTTPException(404, "no scoring for this review date")
            rows = connection.execute(
                text(
                    "SELECT p.fournisseur_key, p.rank, p.measure, p.criticite, p.probability, "
                    "p.expected_loss_eur, p.expected_delay_days, d.decision_id, "
                    "d.measure_retained, "
                    "v.validation_id FROM scoring.prediction p "
                    "LEFT JOIN LATERAL (SELECT decision_id, measure_retained "
                    "FROM feedback.decision x WHERE x.run_id = p.run_id "
                    "AND x.fournisseur_key = p.fournisseur_key "
                    "ORDER BY decision_id DESC LIMIT 1) d "
                    "ON true LEFT JOIN feedback.validation v "
                    "ON v.kind = 'decision' AND v.target_id = d.decision_id "
                    "WHERE p.run_id = :run AND p.measure <> 'aucune' ORDER BY p.rank"
                ),
                {"run": run},
            ).mappings()
            suppliers = [
                {
                    "fournisseur_key": r["fournisseur_key"],
                    "rank": r["rank"],
                    "measure_proposed": r["measure"],
                    "criticite": r["criticite"],
                    **rounded_risk(r["probability"], r["expected_loss_eur"]),
                    "expected_delay_days": round(r["expected_delay_days"]),
                    "decision": (
                        None
                        if r["decision_id"] is None
                        else {
                            "id": r["decision_id"],
                            "measure_retained": r["measure_retained"],
                            "status": VALIDATED if r["validation_id"] else RECORDED,
                        }
                    ),
                }
                for r in rows
            ]
        return {"review_date": review_date, "run_id": run, "suppliers": suppliers}

    def record(kind: str, values: dict, request: Request) -> JSONResponse:
        """Insert once per request key: same content again → same id (200); other content → 409."""
        table = TABLES[kind].__table__
        with engine(request).begin() as connection:
            if values.get("supersedes_id") is not None:
                replaced = connection.execute(
                    select(table.c.fournisseur_key).where(
                        table.c[ID[kind]] == values["supersedes_id"]
                    )
                ).scalar()
                if replaced != values["fournisseur_key"]:
                    raise HTTPException(422, "supersedes_id is not an entry of this supplier")
            existing = (
                connection.execute(
                    table.select().where(table.c.request_key == values["request_key"])
                )
                .mappings()
                .first()
            )
            if existing is None:
                try:
                    new_id = connection.execute(
                        table.insert().values(**values).returning(table.c[ID[kind]])
                    ).scalar()
                except IntegrityError as error:  # a concurrent retry won the race
                    raise HTTPException(409, "request key already used") from error
                return JSONResponse({"id": new_id, "status": RECORDED}, 201)
        same = all(existing[k] == v for k, v in values.items())
        if not same:
            raise HTTPException(409, "request key already used with another content")
        return JSONResponse({"id": existing[ID[kind]], "status": RECORDED}, 200)

    def proposed_measure(request: Request, run_id: str, key: str) -> str:
        with engine(request).connect() as connection:
            measure = connection.execute(
                text(
                    "SELECT measure FROM scoring.prediction "
                    "WHERE run_id = :run AND fournisseur_key = :key"
                ),
                {"run": run_id, "key": key},
            ).scalar()
        if measure is None:
            raise HTTPException(404, "unknown supplier for this scoring execution")
        return measure

    responses = {
        401: {"description": "missing or wrong API key"},
        403: {"description": "this key's role cannot do that"},
        404: {"description": "unknown review or supplier"},
        409: {"description": "request key already used with another content"},
    }

    @app.post(
        "/v1/feedback/decisions",
        status_code=201,
        responses=responses,
        dependencies=[Depends(allow(ENTRY))],
    )
    def decision(entry: DecisionIn, request: Request):
        """The measure a buyer retains; a reason is required when it differs from the proposal."""
        proposed = proposed_measure(request, entry.run_id, entry.fournisseur_key)
        if entry.measure_retained != proposed and entry.reason_code is None:
            raise HTTPException(422, "a reason is required when the measure differs")
        return record("decision", entry.model_dump() | {"measure_proposed": proposed}, request)

    @app.post(
        "/v1/feedback/audits",
        status_code=201,
        responses=responses,
        dependencies=[Depends(allow(ENTRY))],
    )
    def audit(entry: AuditIn, request: Request):
        """An audit carried out on a supplier of the review."""
        proposed_measure(request, entry.run_id, entry.fournisseur_key)
        return record("audit", entry.model_dump(), request)

    @app.post(
        "/v1/feedback/events",
        status_code=201,
        responses=responses,
        dependencies=[Depends(allow(ENTRY))],
    )
    def event(entry: EventIn, request: Request):
        """A failure or a rupture declared outside the ERP, for a supplier of the panel."""
        with engine(request).connect() as connection:
            known = connection.execute(
                text("SELECT 1 FROM scoring.prediction WHERE fournisseur_key = :key LIMIT 1"),
                {"key": entry.fournisseur_key},
            ).scalar()
        if known is None:
            raise HTTPException(404, "unknown supplier")
        return record("event", entry.model_dump(), request)

    @app.get("/v1/feedback/queue", responses=responses, dependencies=[Depends(allow(REVIEW))])
    def queue(request: Request) -> dict:
        """Entries recorded but not validated yet, corrections excluded once replaced."""
        items = []
        with engine(request).connect() as connection:
            validation = Validation.__table__
            for kind in KINDS:
                table = TABLES[kind].__table__
                newer, key = table.alias("newer"), table.c[ID[kind]]
                rows = connection.execute(
                    select(table)
                    .where(
                        ~exists().where(validation.c.kind == kind, validation.c.target_id == key),
                        ~exists().where(newer.c.supersedes_id == key),
                    )
                    .order_by(key)
                ).mappings()
                for row in rows:
                    item = {k: v for k, v in row.items() if k != "request_key"}
                    items.append({"kind": kind, "id": row[ID[kind]], "status": RECORDED} | item)
        return {"pending": len(items), "items": items}

    @app.post(
        "/v1/feedback/{kind}/{entry_id}/validate",
        responses=responses,
        dependencies=[Depends(allow(REVIEW))],
    )
    def validate(kind: Kind, entry_id: int, request: Request) -> dict:
        """« enregistré » becomes « validé », once; a replaced entry cannot be validated."""
        table = TABLES[kind].__table__
        with engine(request).begin() as connection:
            found = connection.execute(
                select(table.c[ID[kind]]).where(table.c[ID[kind]] == entry_id)
            ).scalar()
            if found is None:
                raise HTTPException(404, "unknown entry")
            replaced = connection.execute(
                select(table.c[ID[kind]]).where(table.c.supersedes_id == entry_id)
            ).first()
            if replaced:
                raise HTTPException(409, "this entry was replaced by a correction")
            try:
                connection.execute(
                    Validation.__table__.insert().values(kind=kind, target_id=entry_id)
                )
            except IntegrityError as error:
                raise HTTPException(409, "already validated") from error
        return {"kind": kind, "id": entry_id, "status": VALIDATED}

    return app


app = create_feedback_app()
