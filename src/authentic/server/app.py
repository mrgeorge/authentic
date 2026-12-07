"""The FastAPI app: `POST /score` and `GET /health`.

Privacy rules, enforced here:
- it is only ever bound to 127.0.0.1 (see `__main__`);
- a browser request must come from a `chrome-extension://` origin (CORS and an explicit 403 for other
  origins, since a web page can send a "simple" POST without a preflight); requests with no Origin header
  (curl, tests) are allowed;
- request text is never logged: there is no access log of bodies, and errors are logged without inputs.
"""

from __future__ import annotations

import logging
import re

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from authentic.server.backends import Scorer
from authentic.server.schema import Health, ScoreRequest, ScoreResponse

log = logging.getLogger("authentic.server")

EXTENSION_ORIGIN = r"chrome-extension://[a-p]{32}"


def create_app(scorer: Scorer, extension_id: str | None = None) -> FastAPI:
    origin = (
        re.escape(f"chrome-extension://{extension_id}")
        if extension_id
        else EXTENSION_ORIGIN
    )
    allowed = re.compile(f"^{origin}$")
    app = FastAPI(title="authentic /score", version="1", docs_url=None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=f"^{origin}$",
        allow_methods=["GET", "POST"],
        allow_headers=["content-type"],
        max_age=600,
    )

    @app.middleware("http")
    async def only_the_extension(request: Request, call_next):
        o = request.headers.get("origin")
        if o is not None and not allowed.match(o):
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        # FastAPI's default echoes the offending input (the page's text) back; keep only where and why.
        errors = [
            {"loc": e.get("loc"), "msg": e.get("msg"), "type": e.get("type")}
            for e in exc.errors()
        ]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.get("/health", response_model=Health)
    def health() -> Health:
        b = scorer.backend
        return Health(backend=b.name, model=b.model, version=b.version)

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        b = scorer.backend
        try:
            results = scorer.score(req.items)
        except Exception as e:  # noqa: BLE001 -- log the error type only: messages and tracebacks can carry text
            log.error("scoring failed: %s", type(e).__name__)
            return JSONResponse({"detail": "scoring failed"}, status_code=500)
        return ScoreResponse(
            results=results, model=b.model, version=b.version, backend=b.name
        )

    return app
