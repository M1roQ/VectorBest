import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .config import load_config
from .service import AnalysisService

state = {}


@asynccontextmanager
async def lifespan(app):
    cfg = load_config()
    state["cfg"] = cfg
    state["service"] = AnalysisService(cfg)
    yield
    state.clear()


app = FastAPI(title="VectorBest", lifespan=lifespan)


class FeedbackIn(BaseModel):
    check_id: str
    label_index: int
    decision: Literal["confirmed", "wrong"]
    correct_verdict: Optional[Literal["ok", "review", "defect"]] = None
    comment: str = ""


@app.get("/health")
def health():
    return {"status": "ok", "seed": state["cfg"]["pipeline"]["seed"]}


@app.post("/analyze")
def analyze(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in state["cfg"]["display"]["allowed_extensions"]:
        raise HTTPException(415, f"Unsupported file type: {suffix or 'none'}")
    service = state["service"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        with path.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        try:
            result = service.analyze(path, source_name=file.filename)
        except Exception as exc:
            raise HTTPException(500, f"{type(exc).__name__}: {exc}")
    return {
        "id": result["id"],
        "verdict": result["verdict"],
        "labels": service.rows(result),
        "annotated_url": f"/checks/{result['id']}/annotated",
    }


@app.get("/history")
def history(verdict: Optional[str] = None, limit: int = 100):
    return state["service"].db.list_checks(verdict=verdict, limit=limit)


@app.get("/checks/{check_id}")
def get_check(check_id: str):
    db = state["service"].db
    check = db.get_check(check_id)
    if check is None:
        raise HTTPException(404, "Check not found")
    check["feedback"] = db.get_feedback(check_id)
    return check


@app.get("/checks/{check_id}/annotated")
def annotated(check_id: str):
    check = state["service"].db.get_check(check_id)
    if check is None:
        raise HTTPException(404, "Check not found")
    path = Path(check["result"].get("annotated_path", ""))
    if not path.is_file():
        raise HTTPException(404, "Image not available")
    return FileResponse(path)


@app.post("/feedback")
def feedback(body: FeedbackIn):
    db = state["service"].db
    check = db.get_check(body.check_id)
    if check is None:
        raise HTTPException(404, "Check not found")
    if not 0 <= body.label_index < len(check["result"]["labels"]):
        raise HTTPException(422, "label_index out of range")
    try:
        db.add_feedback(body.check_id, body.label_index, body.decision,
                        body.correct_verdict, body.comment)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return {"status": "saved"}

import gradio as gr  # noqa: E402
from .ui import build_ui  # noqa: E402

app = gr.mount_gradio_app(app, build_ui(lambda: state["service"]), path="/ui")
