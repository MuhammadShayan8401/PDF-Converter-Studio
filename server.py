"""
Conversion API for the PDF Studio mobile app. Uses the same engine as the desktop app (converters.py),
so Word / PowerPoint / Excel <-> PDF results look identical.

Run (works with NO internet - the phone only needs to reach this computer over Wi-Fi or a hotspot):
    uvicorn server:app --host 0.0.0.0 --port 8000
Optional shared secret:  set API_TOKEN=yourtoken   (then enter the same token in the app)
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

import converters as C
import ocr_tools

TOKEN = os.getenv("API_TOKEN", "")
MAX_BYTES = 100 * 1024 * 1024

app = FastAPI(title="PDF Studio API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# kind -> (output mime, allowed input extensions)
KINDS = {
    "word2pdf": ("application/pdf", {".doc", ".docx", ".odt", ".rtf"}),
    "ppt2pdf": ("application/pdf", {".ppt", ".pptx", ".odp"}),
    "xls2pdf": ("application/pdf", {".xls", ".xlsx", ".ods", ".csv"}),
    "pdf2word": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", {".pdf"}),
    "pdf2ppt": ("application/vnd.openxmlformats-officedocument.presentationml.presentation", {".pdf"}),
    "pdf2xls": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", {".pdf"}),
}


def _check(token: str | None) -> None:
    if TOKEN and token != TOKEN:
        raise HTTPException(401, "Wrong or missing token.")


@app.get("/health")
def health(x_token: str | None = Header(None)):
    _check(x_token)
    return {"ok": True, "libreoffice": bool(C.find_soffice()), "ocr": ocr_tools.available()}


def _run(kind: str, name: str, data: bytes, mode: str, dpi: int) -> tuple[str, bytes]:
    stem = Path(name).stem
    ocr = {"mode": "Auto (scanned pages only)", "lang": "eng"} if ocr_tools.available() else None
    if kind in ("word2pdf", "ppt2pdf", "xls2pdf"):
        out = C.office_to_pdf(name, data)
    elif kind == "pdf2word":
        out = C.pdf_to_word(data, stem, ocr)
    elif kind == "pdf2ppt":
        out = C.pdf_to_pptx(data, stem, mode, dpi)
    else:
        out, _ = C.pdf_to_excel(data, stem, "One sheet per table", ocr)
    return out[0]


@app.post("/convert/{kind}")
async def convert(kind: str, file: UploadFile = File(...),
                  mode: str = Form("Exact look (page images)"), dpi: int = Form(150),
                  x_token: str | None = Header(None)):
    _check(x_token)
    if kind not in KINDS:
        raise HTTPException(404, f"Unknown conversion '{kind}'.")
    mime, exts = KINDS[kind]
    name = Path(file.filename or "file").name
    if Path(name).suffix.lower() not in exts:
        raise HTTPException(400, f"{name}: expected {', '.join(sorted(exts))}")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is too large (limit 100 MB).")
    try:
        _, out = await run_in_threadpool(_run, kind, name, data, mode, dpi)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Conversion failed: {e}") from e
    return Response(out, media_type=mime)
