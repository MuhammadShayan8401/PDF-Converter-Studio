"""
Conversion engine (no Streamlit): used by the Streamlit app and by the mobile API (server.py).
Every function returns a list of (filename, bytes).
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd
from PIL import Image

import ocr_tools


def find_soffice() -> str | None:
    for name in ("soffice", "libreoffice"):
        p = shutil.which(name)
        if p:
            return p
    for p in (
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ):
        if os.path.exists(p):
            return p
    return None


def office_to_pdf(name: str, data: bytes) -> list[tuple[str, bytes]]:
    soffice = find_soffice()
    if not soffice:
        raise RuntimeError(
            "LibreOffice was not found. Install it (https://www.libreoffice.org) "
            "or, on Streamlit Cloud, add `libreoffice` to packages.txt."
        )
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / Path(name).name
        src.write_bytes(data)
        # isolated profile dir avoids lock-ups when several conversions run
        profile = Path(tmp) / "profile"
        cmd = [
            soffice,
            f"-env:UserInstallation=file://{profile.as_posix()}",
            "--headless", "--convert-to", "pdf", "--outdir", tmp, str(src),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        out = src.with_suffix(".pdf")
        if not out.exists():
            raise RuntimeError(f"LibreOffice failed: {proc.stderr or proc.stdout}")
        return [(out.name, out.read_bytes())]


def pdf_to_jpg(data: bytes, stem: str, dpi: int, quality: int) -> list[tuple[str, bytes]]:
    doc = fitz.open(stream=data, filetype="pdf")
    out = []
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        buf = io.BytesIO()
        Image.frombytes("RGB", (pix.width, pix.height), pix.samples).save(
            buf, format="JPEG", quality=quality, optimize=True
        )
        out.append((f"{stem}_page_{i:03d}.jpg", buf.getvalue()))
    return out


def pdf_to_word(data: bytes, stem: str, ocr: dict | None = None) -> list[tuple[str, bytes]]:
    from pdf2docx import Converter

    # scanned pages (or forced OCR): rebuild the text with Tesseract instead of pdf2docx
    if ocr and ocr["mode"] != "Off":
        force = ocr["mode"].startswith("Force")
        if force or ocr_tools.needs_ocr(data):
            docx_bytes, _ = ocr_tools.pdf_to_docx(data, ocr["lang"], force=force)
            return [(f"{stem}.docx", docx_bytes)]

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.pdf", Path(tmp) / "out.docx"
        src.write_bytes(data)
        cv = Converter(str(src))
        try:
            cv.convert(str(dst))
        finally:
            cv.close()
        return [(f"{stem}.docx", dst.read_bytes())]


def pdf_to_pptx(data: bytes, stem: str, mode: str, dpi: int) -> list[tuple[str, bytes]]:
    from pptx import Presentation
    from pptx.util import Emu, Pt

    doc = fitz.open(stream=data, filetype="pdf")
    prs = Presentation()
    first = doc[0].rect
    # 1 PDF point = 12700 EMU
    prs.slide_width, prs.slide_height = Emu(int(first.width * 12700)), Emu(int(first.height * 12700))
    blank = prs.slide_layouts[6]

    for page in doc:
        slide = prs.slides.add_slide(blank)
        if mode == "Exact look (page images)":
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            img_path = io.BytesIO(pix.tobytes("png"))
            slide.shapes.add_picture(img_path, 0, 0, prs.slide_width, prs.slide_height)
        else:  # editable text + images
            for block in page.get_text("dict")["blocks"]:
                x0, y0, x1, y1 = block["bbox"]
                if block["type"] == 1:  # image block
                    try:
                        slide.shapes.add_picture(
                            io.BytesIO(block["image"]),
                            Emu(int(x0 * 12700)), Emu(int(y0 * 12700)),
                            Emu(int((x1 - x0) * 12700)), Emu(int((y1 - y0) * 12700)),
                        )
                    except Exception:
                        pass
                    continue
                tb = slide.shapes.add_textbox(
                    Emu(int(x0 * 12700)), Emu(int(y0 * 12700)),
                    Emu(int((x1 - x0 + 6) * 12700)), Emu(int((y1 - y0) * 12700)),
                )
                tf = tb.text_frame
                tf.word_wrap = True
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                first_line = True
                for line in block["lines"]:
                    spans = line["spans"]
                    if not spans:
                        continue
                    para = tf.paragraphs[0] if first_line else tf.add_paragraph()
                    first_line = False
                    for s in spans:
                        run = para.add_run()
                        run.text = s["text"]
                        run.font.size = Pt(max(4, round(s["size"])))
                        run.font.bold = bool(s["flags"] & 16)
                        run.font.italic = bool(s["flags"] & 2)
                        c = s["color"]
                        from pptx.dml.color import RGBColor
                        run.font.color.rgb = RGBColor((c >> 16) & 255, (c >> 8) & 255, c & 255)
    buf = io.BytesIO()
    prs.save(buf)
    return [(f"{stem}.pptx", buf.getvalue())]


def _try_numeric(col: pd.Series) -> pd.Series:
    try:
        return pd.to_numeric(col.str.replace(",", ""))
    except (ValueError, AttributeError):
        return col


def pdf_to_excel(data: bytes, stem: str, layout: str,
                 ocr: dict | None = None) -> tuple[list[tuple[str, bytes]], int]:
    """Returns (files, tables_found)."""
    import pdfplumber

    tables = []  # (sheet_name, DataFrame)
    ocr_on = bool(ocr and ocr["mode"] != "Off")
    fdoc = fitz.open(stream=data, filetype="pdf") if ocr_on else None
    ocr_pages: list[int] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for p_no, page in enumerate(pdf.pages, start=1):
            if ocr_on and (ocr["mode"].startswith("Force") or len(page.chars) < 20):
                img = ocr_tools.render(fdoc[p_no - 1], 250)
                for t_no, df in enumerate(ocr_tools.ocr_tables(img, ocr["lang"]), start=1):
                    tables.append((f"P{p_no}_T{t_no}", df))
                ocr_pages.append(p_no)
                continue
            found = page.extract_tables()
            if not found:  # fallback: text-alignment based detection
                found = page.extract_tables(
                    {"vertical_strategy": "text", "horizontal_strategy": "text"}
                )
            for t_no, t in enumerate(found, start=1):
                rows = [[(c or "").strip() for c in r] for r in t if any(c for c in r)]
                if len(rows) < 2:
                    continue
                header = rows[0]
                if len(set(header)) != len(header) or not all(header):  # unusable header
                    header = [f"Col {i+1}" for i in range(len(rows[0]))]
                    body = rows
                else:
                    body = rows[1:]
                width = len(header)
                body = [r + [""] * (width - len(r)) if len(r) < width else r[:width] for r in body]
                df = pd.DataFrame(body, columns=header).apply(_try_numeric)
                tables.append((f"P{p_no}_T{t_no}", df))

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        if not tables:
            # last resort: raw text, one line per row
            lines: list[str] = []
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                for n, pg in enumerate(pdf.pages, start=1):
                    if n in ocr_pages:
                        lines += ocr_tools.ocr_text_lines(ocr_tools.render(fdoc[n - 1], 250), ocr["lang"])
                    else:
                        lines += (pg.extract_text() or "").splitlines()
            pd.DataFrame({"Text": lines}).to_excel(xw, sheet_name="Text", index=False)
        elif layout == "One sheet per table":
            for name, df in tables:
                df.to_excel(xw, sheet_name=name[:31], index=False)
        else:  # everything stacked on one sheet
            row = 0
            for name, df in tables:
                pd.DataFrame([[f"Table {name}"]]).to_excel(
                    xw, sheet_name="All tables", startrow=row, index=False, header=False
                )
                df.to_excel(xw, sheet_name="All tables", startrow=row + 1, index=False)
                row += len(df) + 4
        # nicer column widths
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(width + 2, 50)
    return [(f"{stem}.xlsx", buf.getvalue())], len(tables)


def zip_files(files: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files:
            z.writestr(n, b)
    return buf.getvalue()
