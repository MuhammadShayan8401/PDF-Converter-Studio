"""
OCR helpers for PDF Converter Studio (Tesseract via pytesseract).

  * searchable_pdf()  - add an invisible text layer to scanned PDFs / images
  * pdf_to_docx()     - editable Word output from scans (text-based, layout is simplified)
  * ocr_tables()      - rebuild tables from a page image by clustering word positions

Tesseract itself must be installed on the machine (apt: tesseract-ocr, Windows: UB-Mannheim
installer). Extra languages need their traineddata, e.g. apt `tesseract-ocr-urd` for Urdu.
"""
from __future__ import annotations

import io
import os
import re
import shutil
from collections.abc import Callable
from functools import lru_cache
from statistics import median

import fitz  # PyMuPDF
import numpy as np
import pandas as pd
from PIL import Image

try:
    import pytesseract
except ImportError:
    pytesseract = None

LANG_NAMES = {
    "eng": "English", "urd": "Urdu", "ara": "Arabic", "hin": "Hindi", "fas": "Persian",
    "tur": "Turkish", "fra": "French", "deu": "German", "spa": "Spanish", "por": "Portuguese",
    "ita": "Italian", "rus": "Russian", "chi_sim": "Chinese (Simplified)", "jpn": "Japanese",
    "kor": "Korean", "ben": "Bengali",
}
RTL_CODES = {"urd", "ara", "fas", "heb"}
_WIN_PATHS = (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")


# --------------------------------------------------------------------------- #
# Setup / detection
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def available() -> bool:
    """True when pytesseract is installed and a Tesseract binary can be found."""
    if pytesseract is None:
        return False
    cmd = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
    if not cmd:
        cmd = next((p for p in _WIN_PATHS if os.path.exists(p)), None)
    if not cmd:
        return False
    pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:  # noqa: BLE001
        return False


@lru_cache(maxsize=1)
def installed_languages() -> list[str]:
    if not available():
        return []
    try:
        return sorted(l for l in pytesseract.get_languages(config="") if l != "osd")
    except Exception:  # noqa: BLE001
        return ["eng"]


def lang_label(code: str) -> str:
    return f"{LANG_NAMES.get(code, code)} ({code})"


def is_rtl(lang: str) -> bool:
    return any(c in RTL_CODES for c in lang.split("+"))


INSTALL_HELP = (
    "Tesseract OCR was not found. Install it first - Windows: the UB-Mannheim installer; "
    "macOS: `brew install tesseract`; Linux: `sudo apt install tesseract-ocr`. "
    "Then `pip install pytesseract`. For other languages install their traineddata "
    "(e.g. `tesseract-ocr-urd`)."
)


def _require():
    if not available():
        raise RuntimeError(INSTALL_HELP)


# --------------------------------------------------------------------------- #
# Page helpers
# --------------------------------------------------------------------------- #
def page_needs_ocr(page: fitz.Page) -> bool:
    return len(page.get_text().strip()) < 20


def needs_ocr(data: bytes) -> bool:
    doc = fitz.open(stream=data, filetype="pdf")
    return any(page_needs_ocr(p) for p in doc)


def _long_runs(mask: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of pixels that sit in a horizontal run of >= k consecutive True values."""
    h, w = mask.shape
    if w < k:
        return np.zeros_like(mask)
    c = np.concatenate([np.zeros((h, 1), np.int32), np.cumsum(mask, axis=1, dtype=np.int32)], axis=1)
    starts = (c[:, k:] - c[:, :-k]) == k  # windows that are fully dark
    diff = np.zeros((h, w + 1), np.int32)
    diff[:, : w - k + 1] += starts
    diff[:, k: w + 1] -= starts
    return np.cumsum(diff, axis=1)[:, :w] > 0


def remove_lines(img: Image.Image) -> Image.Image:
    """Whiten table borders / underlines - ruling lines make Tesseract misread the cells."""
    a = np.asarray(img.convert("L"))
    dark = a < 170
    k = max(40, int(0.025 * max(a.shape)))
    lines = _long_runs(dark, k) | _long_runs(dark.T, k).T
    frac = lines.mean()
    if frac < 0.0005 or frac > 0.04:  # nothing to clean, or a dark photo/banner - leave alone
        return img
    m = lines.copy()
    m[1:] |= lines[:-1]; m[:-1] |= lines[1:]
    m[:, 1:] |= lines[:, :-1]; m[:, :-1] |= lines[:, 1:]
    out = a.copy()
    out[m] = 255
    return Image.fromarray(out).convert("RGB")


def render(page: fitz.Page, dpi: int = 250) -> Image.Image:
    """Page image prepared for OCR (ruling lines removed)."""
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    return remove_lines(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))


def to_pdf_bytes(name: str, data: bytes) -> bytes:
    """Accept a PDF or an image (jpg/png/...) and return PDF bytes."""
    ext = name.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return data
    return fitz.open(stream=data, filetype=ext).convert_to_pdf()


# --------------------------------------------------------------------------- #
# 1. Searchable PDF
# --------------------------------------------------------------------------- #
def searchable_pdf(data: bytes, lang: str = "eng", dpi: int = 250, skip_text_pages: bool = True,
                   progress: Callable[[float], None] | None = None) -> tuple[bytes, int]:
    """Returns (pdf_bytes, number_of_pages_that_were_OCRed)."""
    _require()
    src = fitz.open(stream=data, filetype="pdf")
    out = fitz.open()
    done = 0
    for i, page in enumerate(src):
        if skip_text_pages and not page_needs_ocr(page):
            out.insert_pdf(src, from_page=i, to_page=i)
        else:
            raw = pytesseract.image_to_pdf_or_hocr(render(page, dpi), lang=lang, extension="pdf")
            ocr_doc = fitz.open("pdf", raw)
            for xref, *_ in ocr_doc[0].get_images():  # keep only Tesseract's invisible text layer
                ocr_doc[0].delete_image(xref)
            # original page untouched (no re-encoding), text layer laid over it at the original size
            new = out.new_page(width=page.rect.width, height=page.rect.height)
            new.show_pdf_page(new.rect, src, i)
            new.show_pdf_page(new.rect, ocr_doc, 0, overlay=True)
            done += 1
        if progress:
            progress((i + 1) / len(src))
    out.set_metadata(src.metadata or {})
    return out.tobytes(garbage=3, deflate=True), done


# --------------------------------------------------------------------------- #
# 2. Scanned PDF -> Word
# --------------------------------------------------------------------------- #
def ocr_paragraphs(img: Image.Image, lang: str) -> list[str]:
    d = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
    paras: dict[tuple, dict[int, list[str]]] = {}
    for i, txt in enumerate(d["text"]):
        if not txt.strip() or float(d["conf"][i]) < 0:
            continue
        key = (d["block_num"][i], d["par_num"][i])
        paras.setdefault(key, {}).setdefault(d["line_num"][i], []).append(txt)
    return [" ".join(" ".join(ws) for _, ws in sorted(lines.items()))
            for _, lines in sorted(paras.items())]


def page_paragraphs(page: fitz.Page, lang: str, dpi: int, force: bool) -> tuple[list[str], bool]:
    """Native text when the page has any, OCR otherwise. Returns (paragraphs, used_ocr)."""
    if not force and not page_needs_ocr(page):
        blocks = [b[4].strip().replace("\n", " ") for b in page.get_text("blocks") if b[6] == 0]
        return [b for b in blocks if b], False
    return ocr_paragraphs(render(page, dpi), lang), True


def pdf_to_docx(data: bytes, lang: str = "eng", dpi: int = 250, force: bool = False,
                progress: Callable[[float], None] | None = None) -> tuple[bytes, int]:
    from docx import Document
    from docx.enum.text import WD_BREAK
    from docx.oxml import OxmlElement

    _require()
    rtl = is_rtl(lang)
    src = fitz.open(stream=data, filetype="pdf")
    doc = Document()
    used = 0
    for i, page in enumerate(src):
        paras, did_ocr = page_paragraphs(page, lang, dpi, force)
        used += did_ocr
        for text in paras:
            p = doc.add_paragraph(text)
            if rtl:
                p._p.get_or_add_pPr().append(OxmlElement("w:bidi"))
                for r in p.runs:
                    r._r.get_or_add_rPr().append(OxmlElement("w:rtl"))
        if i < len(src) - 1:
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        if progress:
            progress((i + 1) / len(src))
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue(), used


# --------------------------------------------------------------------------- #
# 3. Scanned PDF -> Excel (tables from word positions)
# --------------------------------------------------------------------------- #
def _ocr_words(img: Image.Image, lang: str) -> list[dict]:
    d = pytesseract.image_to_data(img, lang=lang, config="--psm 6",
                                  output_type=pytesseract.Output.DICT)
    words = []
    for i, t in enumerate(d["text"]):
        if t.strip() and float(d["conf"][i]) >= 30:
            words.append({"text": t.strip(), "l": d["left"][i], "t": d["top"][i],
                          "r": d["left"][i] + d["width"][i], "h": d["height"][i]})
    return words


def _lines(words: list[dict], med_h: float) -> list[list[dict]]:
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: w["t"] + w["h"] / 2):
        cy = w["t"] + w["h"] / 2
        if lines:
            cur = lines[-1]
            mean_cy = sum(x["t"] + x["h"] / 2 for x in cur) / len(cur)
            if abs(cy - mean_cy) <= 0.6 * med_h:
                cur.append(w)
                continue
        lines.append([w])
    return [sorted(l, key=lambda w: w["l"]) for l in lines]


def _cells(line: list[dict], gap: float) -> list[dict]:
    cells = [dict(text=line[0]["text"], l=line[0]["l"], r=line[0]["r"])]
    for w in line[1:]:
        if w["l"] - cells[-1]["r"] > gap:
            cells.append(dict(text=w["text"], l=w["l"], r=w["r"]))
        else:
            cells[-1]["text"] += " " + w["text"]
            cells[-1]["r"] = w["r"]
    return cells


def _column_bands(rows: list[list[dict]], eps: float) -> list[list[float]]:
    spans = sorted((c["l"], c["r"]) for r in rows for c in r)
    bands: list[list[float]] = []
    for l, r in spans:
        if bands and l - bands[-1][1] <= eps:
            bands[-1][1] = max(bands[-1][1], r)
        else:
            bands.append([l, r])
    return bands


def _clean_cell(text: str) -> str:
    """Drop stray punctuation OCR adds after numbers ('4.00.' -> '4.00')."""
    t = text.strip(" |_")
    if re.fullmatch(r"[-+$€£]?\d[\d,]*\.?\d*[.,;:]+", t):
        t = t.rstrip(".,;:")
    return t


def ocr_tables(img: Image.Image, lang: str) -> list[pd.DataFrame]:
    """Detect table-like regions (consecutive lines with 2+ cells) and rebuild them."""
    from ai_tools import rows_to_df

    words = _ocr_words(img, lang)
    if not words:
        return []
    med_h = median(w["h"] for w in words)
    lines = _lines(words, med_h)
    rows = [_cells(l, gap=1.0 * med_h) for l in lines]

    groups, cur = [], []
    for r in rows:
        if len(r) >= 2:
            cur.append(r)
        else:
            if len(cur) >= 2:
                groups.append(cur)
            cur = []
    if len(cur) >= 2:
        groups.append(cur)

    tables = []
    for g in groups:
        bands = _column_bands(g, eps=0.5 * med_h)
        if len(bands) < 2:
            continue
        grid = []
        for r in g:
            row = [""] * len(bands)
            for c in r:
                mid = (c["l"] + c["r"]) / 2
                j = next((k for k, (l, rr) in enumerate(bands) if l - 1 <= mid <= rr + 1), None)
                if j is None:
                    j = min(range(len(bands)), key=lambda k: abs(mid - (bands[k][0] + bands[k][1]) / 2))
                row[j] = (row[j] + " " + _clean_cell(c["text"])).strip()
            grid.append(row)
        df = rows_to_df(grid[0], grid[1:])
        if df is not None:
            tables.append(df)
    return tables


def ocr_text_lines(img: Image.Image, lang: str) -> list[str]:
    return [ln for ln in pytesseract.image_to_string(img, lang=lang).splitlines() if ln.strip()]
