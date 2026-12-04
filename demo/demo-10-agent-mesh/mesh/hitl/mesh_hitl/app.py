"""mesh-hitl — the human-in-the-loop intent board of the Agent Mesh.

Implements the mesh-hitl contract from docs/CONTRACTS.md: any component (broker
via the approval-bridge, agents, demo scripts) can request a human decision as a
`HitlIntent`; decisions are immutable once made and attributed to a free-text
human identity (`decided_by`).

- `POST /v1/intents` creates intents with sequential ids `H-0001`, `H-0002`, ...
- `GET /v1/intents` lists (oldest first, newest last), filterable by
  `status` / `source`.
- `POST /v1/intents/{id}/approve|reject` records the decision; a second decision
  on the same intent is rejected with 409 (append-only decisions).
- `GET /` serves a minimal HTML board (no JS frameworks): a table of pending
  intents with approve/reject forms that post to the API endpoints. The decide
  endpoints accept both JSON (API clients) and form-encoded bodies (the board);
  form posts are redirected back to the board.

⚠️ Hardening note: this service is unauthenticated by design — it is an internal
demo component. A production deployment must front it with authentication
(e.g. the airlock or an SSO-gated ingress) and rate limiting.

Run: ``python -m mesh_hitl.app`` (env: PORT, SUPERBP_DATA_DIR — see README.md).
"""

from __future__ import annotations

import html
from urllib.parse import parse_qs

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import ValidationError
from superbp_common.config import load_service_settings
from superbp_common.schemas import (
    HitlCreateRequest,
    HitlDecisionRequest,
    HitlIntent,
    HitlStatus,
    utcnow,
)
from superbp_common.telemetry import setup_telemetry

from .store import HitlStore

TRACER, METER = setup_telemetry("mesh-hitl")
SETTINGS = load_service_settings("mesh-hitl", 8103)

STORE = HitlStore(SETTINGS.data_dir)

app = FastAPI(
    title="mesh-hitl",
    version="0.1.0",
    description="Human-in-the-loop intent board: create, list, approve, reject.",
)

BOARD_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Agent Mesh — HITL board</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 2rem; color: #1a1a1a; }
  table { border-collapse: collapse; width: 100%; }
  th, td { border: 1px solid #ccc; padding: 0.5rem 0.75rem; text-align: left; vertical-align: top; }
  th { background: #f4f4f4; }
  form { display: inline-block; margin: 0.15rem 0; }
  input[name=decided_by] { width: 10rem; }
  button { cursor: pointer; }
  .approve button { background: #2e7d32; color: white; border: 0; padding: 0.3rem 0.7rem; }
  .reject button { background: #c62828; color: white; border: 0; padding: 0.3rem 0.7rem; }
  .empty { color: #666; }
</style>
</head>
<body>
<h1>Human-in-the-loop board</h1>
<p>Pending intents awaiting a human decision. Decisions are immutable and attributed.</p>
<table>
  <thead>
    <tr><th>Id</th><th>Title</th><th>Description</th><th>Requested by</th><th>Decision</th></tr>
  </thead>
  <tbody>
{{ROWS}}
  </tbody>
</table>
</body>
</html>
"""


def _intent_row(intent: HitlIntent) -> str:
    """One pending-intent table row with approve/reject forms posting to the API."""
    intent_id = html.escape(intent.id)
    return f"""    <tr>
      <td>{intent_id}</td>
      <td>{html.escape(intent.title)}</td>
      <td>{html.escape(intent.description)}</td>
      <td>{html.escape(intent.requested_by)}</td>
      <td>
        <form class="approve" method="post" action="/v1/intents/{intent_id}/approve">
          <input name="decided_by" placeholder="your name" required>
          <input name="note" placeholder="note (optional)">
          <button type="submit">Approve</button>
        </form>
        <form class="reject" method="post" action="/v1/intents/{intent_id}/reject">
          <input name="decided_by" placeholder="your name" required>
          <input name="note" placeholder="note (optional)">
          <button type="submit">Reject</button>
        </form>
      </td>
    </tr>"""


@app.post("/v1/intents", status_code=201, response_model=HitlIntent)
def create_intent(req: HitlCreateRequest) -> HitlIntent:
    """Create a pending intent with the next H-#### id."""
    with STORE.lock:
        intent = HitlIntent(
            id=STORE.next_id(),
            title=req.title,
            description=req.description,
            requested_by=req.requested_by,
            source=req.source,
            ref=req.ref,
            payload=req.payload,
        )
        STORE.create(intent)
    return intent


@app.get("/v1/intents")
def list_intents(status: str | None = None, source: str | None = None) -> dict:
    """List intents (creation order: oldest first, newest last)."""
    intents = STORE.list()
    if status:
        intents = [i for i in intents if i.status == status]
    if source:
        intents = [i for i in intents if i.source == source]
    return {"intents": [i.model_dump() for i in intents]}


@app.get("/v1/intents/{intent_id}", response_model=HitlIntent)
def get_intent(intent_id: str) -> HitlIntent:
    intent = STORE.get(intent_id)
    if intent is None:
        raise HTTPException(status_code=404, detail="unknown intent")
    return intent


async def _parse_decision(request: Request) -> tuple[HitlDecisionRequest, bool]:
    """Parse the decision body as JSON (API) or form-encoded (HTML board).

    Returns (request-model, came-from-form). Form bodies are urlencoded and are
    parsed manually (the board uses plain HTML forms; no multipart support is
    needed and no extra dependency is introduced).
    """
    content_type = request.headers.get("content-type", "")
    from_form = "application/x-www-form-urlencoded" in content_type
    data: dict
    if from_form:
        body = await request.body()
        fields = parse_qs(body.decode("utf-8"), keep_blank_values=True)
        data = {name: values[-1] for name, values in fields.items()}
    else:
        try:
            data = await request.json()
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail="body must be JSON or form-encoded"
            ) from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=422, detail="body must be a JSON object")
    try:
        return HitlDecisionRequest.model_validate(data), from_form
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False)) from exc


async def _decide(intent_id: str, request: Request, approve: bool) -> Response | HitlIntent:
    """Shared approve/reject: set status, decided_by, decided_at, note (immutable)."""
    req, from_form = await _parse_decision(request)
    with STORE.lock:
        intent = STORE.get(intent_id)
        if intent is None:
            raise HTTPException(status_code=404, detail="unknown intent")
        if intent.status != HitlStatus.pending:
            raise HTTPException(status_code=409, detail="intent already decided")
        intent.status = HitlStatus.approved if approve else HitlStatus.rejected
        intent.decided_by = req.decided_by
        intent.decided_at = utcnow()
        intent.note = req.note
        STORE.persist_mutation()
    if from_form:
        return RedirectResponse(url="/", status_code=303)
    return intent


@app.post("/v1/intents/{intent_id}/approve", response_model=None)
async def approve(intent_id: str, request: Request) -> Response | HitlIntent:
    return await _decide(intent_id, request, approve=True)


@app.post("/v1/intents/{intent_id}/reject", response_model=None)
async def reject(intent_id: str, request: Request) -> Response | HitlIntent:
    return await _decide(intent_id, request, approve=False)


@app.get("/", response_class=HTMLResponse)
def board() -> str:
    """Minimal HTML board of pending intents with approve/reject forms."""
    pending = [i for i in STORE.list() if i.status == HitlStatus.pending]
    if pending:
        rows = "\n".join(_intent_row(i) for i in pending)
    else:
        rows = '    <tr><td colspan="5" class="empty">No pending intents.</td></tr>'
    return BOARD_PAGE.replace("{{ROWS}}", rows)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "mesh-hitl"}


if __name__ == "__main__":
    uvicorn.run(app, host=SETTINGS.host, port=SETTINGS.port)
