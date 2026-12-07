"""FastAPI app for the product UI.

Run:  uvicorn api.main:app --port 8000        (from the project root, project venv)
Docs: http://localhost:8000/docs               (Swagger UI served from api/static, works offline)

Models load once at startup (lifespan). Scoring endpoints are plain `def`, so FastAPI runs them in a
thread pool and /health stays responsive during a large upload.
"""
from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from api import planning
from api.engine import MAX_CSV_BYTES, MAX_REASONS, MAX_ROWS, SAMPLE_LABEL, Engine
from api.schemas import (CustomerIn, ErrorOut, Health, Meta, PlanIn, PlanOut, ReasonsOut, SampleOut, ScoreOut)
from api.validation import (TEMPLATE_COLUMNS, FileError, Report, add_shape_errors, parse_csv, validate_records)

ALLOWED_ORIGINS = ["http://localhost:3000"]
MAX_JSON_BYTES = 64_000_000
MULTIPART_OVERHEAD = 64_000
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = Engine()
    app.state.meta = app.state.engine.meta()
    yield


app = FastAPI(title="Uplift campaign planner API",
              description="Scores customers with the 30-seed Hillstrom B (womens e-mail) S-learner ensemble, "
                          "calibrated to held-out measured uplift, and plans e-mail campaigns. Model estimates; "
                          "₹ values are assumptions.",
              version="2.0.0", lifespan=lifespan, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

TOO_BIG = {413: {"model": ErrorOut, "description": "Too many rows or too large"}}


@app.middleware("http")
async def limit_body(request: Request, call_next):
    """Refuse oversized bodies from their Content-Length before reading them."""
    size = request.headers.get("content-length")
    if size and size.isdigit():
        cap = MAX_CSV_BYTES + MULTIPART_OVERHEAD if request.url.path == "/score/csv" else MAX_JSON_BYTES
        if int(size) > cap:
            return JSONResponse({"detail": f"Request too large ({int(size) / 1e6:.1f} MB). The limit is "
                                           f"{MAX_CSV_BYTES / 1e6:.0f} MB for CSV uploads."}, status_code=413)
    return await call_next(request)


# Added last = outermost, so 413s from the size guard still carry CORS headers.
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["*"])


@app.get("/docs", include_in_schema=False, response_class=HTMLResponse)
def docs():
    """Swagger UI from local files (swagger-ui-dist, see api/static/swagger/VERSION.txt): no CDN needed."""
    return get_swagger_ui_html(openapi_url=app.openapi_url, title=f"{app.title} - docs",
                               swagger_js_url="/static/swagger/swagger-ui-bundle.js",
                               swagger_css_url="/static/swagger/swagger-ui.css",
                               swagger_favicon_url="/static/swagger/favicon-32x32.png",
                               swagger_ui_parameters={"validatorUrl": None})


def _engine(request: Request) -> Engine:
    return request.app.state.engine


def _too_many(n: int, limit: int = MAX_ROWS) -> None:
    if n > limit:
        raise HTTPException(413, f"{n:,} rows: the limit is {limit:,} customers per request.")


def _validation(rep: Report, n_scored: int, n_oor: int, file_errors: list[str]) -> dict:
    return {"ok": bool(n_scored) and not file_errors, "n_input": rep.n_input, "n_scored": n_scored,
            "n_invalid": rep.n_input - n_scored, "file_errors": file_errors, "missing_columns": rep.missing_columns,
            "extra_columns": rep.extra_columns, "errors": rep.errors, "n_errors_total": rep.n_errors_total,
            "bad_rows": rep.bad_rows, "warnings": rep.warnings,
            "pct_out_of_range": n_oor / n_scored * 100 if n_scored else 0.0}


def _respond(engine: Engine, rep: Report) -> dict:
    file_errors = []
    if rep.missing_columns:
        file_errors.append("Missing required columns: " + ", ".join(rep.missing_columns)
                           + ". Download the template to see the expected columns.")
    out = engine.score(rep.valid)
    out["validation"] = _validation(rep, out["n_rows"], len(out["out_of_range"]), file_errors)
    return out


def _records(customers: list[CustomerIn]) -> tuple[list[dict], list[str]]:
    # JSON rows may differ in keys: a missing field is a row-level error, unknown keys are reported as extras.
    extras = list(dict.fromkeys(k for c in customers for k in (c.model_extra or {})))
    return [c.model_dump() for c in customers], TEMPLATE_COLUMNS + extras


@app.get("/health", response_model=Health, tags=["service"])
def health(request: Request):
    e = _engine(request)
    return {"status": "ok", "models_loaded": len(e.slearners) + len(e.naives), "dataset": "hillstrom_b"}


@app.get("/meta", response_model=Meta, tags=["service"],
         summary="Feature schema, defaults, persona rules, calibration, measured table, verdicts, disclaimers")
def meta(request: Request):
    return request.app.state.meta


@app.get("/template.csv", tags=["data"], response_class=Response,
         responses={200: {"content": {"text/csv": {}}, "description": "Empty template with three example rows"}})
def template(request: Request):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(TEMPLATE_COLUMNS)
    for r in _engine(request).sample_pool[:3]:
        w.writerow([r[c] for c in TEMPLATE_COLUMNS])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="customers_template.csv"'})


@app.get("/sample", response_model=SampleOut, tags=["data"],
         summary="Demo customers from the seed-42 test set (no outcome or treatment columns)")
def sample(request: Request, n: int = Query(200, ge=1, description="Number of customers (fixed order)")):
    pool = _engine(request).sample_pool
    if n > len(pool):
        raise HTTPException(422, f"n must be at most {len(pool):,}")
    return {"customers": pool[:n], "source": SAMPLE_LABEL}


@app.post("/score", response_model=ScoreOut, tags=["scoring"], responses=TOO_BIG,
          summary="Score a JSON list of customers (max 50,000); reasons for the top 500 only")
def score(request: Request, customers: list[CustomerIn]):
    _too_many(len(customers))
    records, cols = _records(customers)
    return _respond(_engine(request), validate_records(records, cols, _engine(request).spec))


@app.post("/score/csv", response_model=ScoreOut, tags=["scoring"],
          responses={**TOO_BIG, 400: {"model": ErrorOut, "description": "Unreadable file"}},
          summary="Score an uploaded CSV (max 10 MB, 50,000 rows); reasons for the top 500 only")
def score_csv(request: Request, file: UploadFile = File(..., description="CSV with the template columns")):
    data = file.file.read(MAX_CSV_BYTES + 1)
    if len(data) > MAX_CSV_BYTES:
        raise HTTPException(413, f"File larger than {MAX_CSV_BYTES / 1e6:.0f} MB.")
    try:
        records, header, shape_errors = parse_csv(data)
    except FileError as e:
        raise HTTPException(400, str(e)) from None
    _too_many(len(records))
    engine = _engine(request)
    rep = add_shape_errors(validate_records(records, header, engine.spec), records, shape_errors, len(header))
    return _respond(engine, rep)


@app.post("/reasons", response_model=ReasonsOut, tags=["scoring"], responses=TOO_BIG,
          summary="Three reasons for specific customers (send their id and features; max 500)")
def reasons(request: Request, customers: list[CustomerIn]):
    _too_many(len(customers), MAX_REASONS)
    records, cols = _records(customers)
    rep = validate_records(records, cols, _engine(request).spec)
    return {"reasons": _engine(request).reasons_for(rep.valid), "errors": rep.errors}


@app.post("/plan", response_model=PlanOut, tags=["planning"], responses=TOO_BIG,
          summary="Campaign plan from scored rows (reference implementation for web/lib/plan.ts)")
def plan(request: Request, body: PlanIn):
    _too_many(len(body.rows))
    ids = [r.id for r in body.rows]
    if len(set(ids)) != len(ids):
        raise HTTPException(422, "Row ids must be unique.")
    return planning.compute_plan(ids, [r.uplift_raw for r in body.rows], [r.uplift_calibrated for r in body.rows],
                                 budget_pct=body.budget.pct, budget_count=body.budget.count,
                                 cost=body.cost_per_email_inr, value=body.value_per_visit_inr,
                                 measured_table=_engine(request).measured_table)
