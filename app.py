"""
PDF Converter Studio - a Streamlit app
--------------------------------------
Convert TO PDF : JPG, Word, PowerPoint, Excel
Convert FROM PDF: JPG, Word, PowerPoint, Excel
Edit PDFs (also straight after a conversion), OCR, metadata, redaction, AI tools.

Office -> PDF uses LibreOffice (headless).  Everything else is pure Python.
"""
import io
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd
import streamlit as st
from PIL import Image

import ai_tools
import ocr_tools
import session_store
import ui_pages
from ai_tools import AI_TOOLS

# --------------------------------------------------------------------------- #
# Page setup & styling
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="PDF Converter Studio", page_icon=":material/picture_as_pdf:",
                   layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    .group-title {font-size: .8rem; font-weight: 700; letter-spacing: .08em;
                  color: #6b7280; text-transform: uppercase; margin: .5rem 0 .25rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Conversion registry  (icons are Material Symbols names)
# --------------------------------------------------------------------------- #
CONVERTERS = {
    "jpg2pdf": dict(title="JPG to PDF", icon="image", group="Convert to PDF",
                    types=["jpg", "jpeg", "png"], multi=True,
                    desc="Combine JPG/PNG images into a PDF."),
    "word2pdf": dict(title="Word to PDF", icon="description", group="Convert to PDF",
                     types=["doc", "docx", "odt", "rtf"], multi=True,
                     desc="Turn Word documents into PDFs, keeping the layout."),
    "ppt2pdf": dict(title="PowerPoint to PDF", icon="slideshow", group="Convert to PDF",
                    types=["ppt", "pptx", "odp"], multi=True,
                    desc="Turn PowerPoint presentations into PDFs."),
    "xls2pdf": dict(title="Excel to PDF", icon="table_chart", group="Convert to PDF",
                    types=["xls", "xlsx", "ods", "csv"], multi=True,
                    desc="Turn Excel workbooks into PDFs."),
    "pdf2jpg": dict(title="PDF to JPG", icon="image", group="Convert from PDF",
                    types=["pdf"], multi=True,
                    desc="Render every PDF page as a high-quality JPG image."),
    "pdf2word": dict(title="PDF to Word", icon="description", group="Convert from PDF",
                     types=["pdf"], multi=True,
                     desc="Convert a PDF into an editable Word document."),
    "pdf2ppt": dict(title="PDF to PowerPoint", icon="slideshow", group="Convert from PDF",
                    types=["pdf"], multi=True,
                    desc="Convert a PDF into a PowerPoint presentation."),
    "pdf2xls": dict(title="PDF to Excel", icon="table_chart", group="Convert from PDF",
                    types=["pdf"], multi=True,
                    desc="Extract tables from a PDF into an Excel workbook."),
    "pdfocr": dict(title="PDF OCR", icon="document_scanner", group="PDF tools",
                   types=["pdf", "jpg", "jpeg", "png"], multi=True,
                   desc="Add an invisible text layer to scanned PDFs or photos of documents, so "
                        "they can be searched, copied and indexed. The pages look exactly the same."),
}
# conversions whose result is a PDF - these can be sent straight to the PDF editor
PDF_OUTPUT_KEYS = {"jpg2pdf", "word2pdf", "ppt2pdf", "xls2pdf", "pdfocr"}

MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "zip": "application/zip",
    "jpg": "image/jpeg",
}


# --------------------------------------------------------------------------- #
# Converters  (each returns: list of (filename, bytes))
# --------------------------------------------------------------------------- #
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


def images_to_pdf(files, page_mode: str, merge: bool) -> list[tuple[str, bytes]]:
    """page_mode: 'Fit image' | 'A4'."""
    def to_rgb(f):
        img = Image.open(io.BytesIO(f.getvalue()))
        if img.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", img.size, "white")
            rgba = img.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            return bg
        return img.convert("RGB")

    def to_a4(img: Image.Image) -> Image.Image:
        w, h = 1240, 1754  # A4 @150dpi
        if img.width > img.height:
            w, h = h, w
        img = img.copy()
        img.thumbnail((w, h))
        page = Image.new("RGB", (w, h), "white")
        page.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
        return page

    imgs = [to_rgb(f) for f in files]
    if page_mode == "A4":
        imgs = [to_a4(i) for i in imgs]

    def save(pages, fname):
        buf = io.BytesIO()
        pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:], resolution=150)
        return fname, buf.getvalue()

    if merge:
        return [save(imgs, "images.pdf")]
    return [save([i], f"{Path(f.name).stem}.pdf") for i, f in zip(imgs, files)]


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



def order_files(files, key: str):
    """Drag-and-drop ordering of uploaded files. Returns the files in the chosen order."""
    if len(files) < 2:
        return files
    try:
        from streamlit_sortables import sort_items
    except ImportError:
        st.info("Install `streamlit-sortables` to enable drag-and-drop ordering.")
        return files

    # unique labels (two uploads can share a name)
    labels, seen = [], {}
    for f in files:
        seen[f.name] = seen.get(f.name, 0) + 1
        labels.append(f.name if seen[f.name] == 1 else f"{f.name} ({seen[f.name]})")
    by_label = dict(zip(labels, files))

    st.markdown("**Drag to reorder** – the first item is processed first "
                "(and becomes page 1 when merging).")
    # key includes the upload signature so the list resets when files change
    sig = "|".join(f"{f.name}:{f.size}" for f in files)
    ordered = sort_items(labels, direction="vertical", key=f"sort_{key}_{hash(sig)}")
    return [by_label[l] for l in ordered if l in by_label]

# --------------------------------------------------------------------------- #
# Hand-off to the PDF editor
# --------------------------------------------------------------------------- #
def send_to_editor(name: str, data: bytes) -> None:
    """Load a produced PDF into the editor page and switch to it."""
    st.session_state["edit_handoff"] = {"name": name, "data": data}
    st.switch_page(EDIT_PAGE)


# --------------------------------------------------------------------------- #
# Converter page (one page per conversion type)
# --------------------------------------------------------------------------- #
def ocr_language_picker(label: str = "OCR language(s)") -> str:
    langs = ocr_tools.installed_languages() or ["eng"]
    chosen = st.multiselect(label, langs, default=["eng"] if "eng" in langs else langs[:1],
                            format_func=ocr_tools.lang_label,
                            help="Only languages whose Tesseract data is installed are listed.")
    return "+".join(chosen) or "eng"


def converter_page(key: str) -> None:
    cfg = CONVERTERS[key]
    st.header(f":material/{cfg['icon']}: {cfg['title']}")
    st.write(cfg["desc"])

    uploads = st.file_uploader(
        "Drop one or many files here (Ctrl/Cmd-click or drag to select several)",
        type=cfg["types"],
        accept_multiple_files=cfg["multi"],
        key=f"up_{key}",
    )
    files = uploads if isinstance(uploads, list) else ([uploads] if uploads else [])
    files = order_files(files, key)

    # ---- options ----
    opts = {}
    if key == "jpg2pdf":
        c1, c2 = st.columns(2)
        opts["page_mode"] = c1.selectbox("Page size", ["Fit image", "A4"])
        opts["merge"] = c2.checkbox("Merge all images into one PDF", value=True)
    elif key == "pdf2jpg":
        c1, c2 = st.columns(2)
        opts["dpi"] = c1.select_slider("Resolution (DPI)", [72, 100, 150, 200, 300], value=150)
        opts["quality"] = c2.slider("JPG quality", 40, 100, 90)
    elif key == "pdf2ppt":
        c1, c2 = st.columns(2)
        opts["mode"] = c1.radio("Output style", ["Exact look (page images)", "Editable text boxes"])
        opts["dpi"] = c2.select_slider("Image DPI", [100, 150, 200], value=150,
                                       disabled=opts["mode"] != "Exact look (page images)")
    elif key == "pdf2xls":
        opts["layout"] = st.radio("Layout", ["One sheet per table", "All tables on one sheet"],
                                  horizontal=True)

    if key in ("pdf2word", "pdf2xls"):
        with st.expander(":material/document_scanner: OCR for scanned pages", expanded=False):
            if not ocr_tools.available():
                st.warning(ocr_tools.INSTALL_HELP)
                opts["ocr"] = None
            else:
                o1, o2 = st.columns(2)
                mode = o1.selectbox("OCR mode", ["Auto (scanned pages only)", "Force on every page", "Off"])
                with o2:
                    lang = ocr_language_picker()
                opts["ocr"] = {"mode": mode, "lang": lang}
                if key == "pdf2word":
                    st.caption("Scanned pages become editable text (layout is simplified). "
                               "Pages that already contain text keep the full-layout conversion.")
    elif key == "pdfocr":
        if not ocr_tools.available():
            st.warning(ocr_tools.INSTALL_HELP)
        o1, o2, o3 = st.columns(3)
        with o1:
            opts["lang"] = ocr_language_picker()
        opts["dpi"] = o2.select_slider("Scan resolution (DPI)", [150, 200, 250, 300, 400], value=250,
                                       help="Higher = better accuracy on small print, but slower.")
        opts["skip"] = o3.checkbox("Skip pages that already have text", value=True)

    # ---- preview of source PDF ----
    if key.startswith("pdf2") and files:
        with st.expander(f"Preview ({len(files)} file(s) uploaded)"):
            pick = st.selectbox("File", [f.name for f in files], label_visibility="collapsed")
            pf = next(f for f in files if f.name == pick)
            d = fitz.open(stream=pf.getvalue(), filetype="pdf")
            st.image(d[0].get_pixmap(dpi=80).tobytes("png"), caption=f"{pf.name} · {len(d)} page(s)")

    # ---- convert ----
    if st.button("Convert", type="primary", icon=":material/play_arrow:", disabled=not files,
                 key=f"go_{key}"):
        results: list[tuple[str, bytes]] = []
        errors: list[str] = []
        tables_total = 0
        ocr_total = 0
        try:
            if key == "jpg2pdf":
                with st.spinner("Converting…"):
                    results = images_to_pdf(files, opts["page_mode"], opts["merge"])
            else:
                bar = st.progress(0.0, text="Starting…")
                for i, f in enumerate(files, 1):
                    bar.progress((i - 1) / len(files), text=f"Converting {f.name} ({i}/{len(files)})")
                    stem, data = Path(f.name).stem, f.getvalue()
                    try:
                        if key in ("word2pdf", "ppt2pdf", "xls2pdf"):
                            out = office_to_pdf(f.name, data)
                        elif key == "pdf2jpg":
                            out = pdf_to_jpg(data, stem, opts["dpi"], opts["quality"])
                            if len(files) > 1:  # keep files from different PDFs apart
                                out = [(f"{stem}/{n}", b) for n, b in out]
                        elif key == "pdf2word":
                            out = pdf_to_word(data, stem, opts.get("ocr"))
                        elif key == "pdfocr":
                            ocr_bytes, n_ocr = ocr_tools.searchable_pdf(
                                ocr_tools.to_pdf_bytes(f.name, data), opts["lang"], opts["dpi"], opts["skip"],
                                lambda p, i=i: bar.progress(min((i - 1 + p) / len(files), 1.0),
                                                            text=f"OCR {f.name} ({i}/{len(files)})"))
                            out = [(f"{stem}_searchable.pdf", ocr_bytes)]
                            ocr_total += n_ocr
                        elif key == "pdf2ppt":
                            out = pdf_to_pptx(data, stem, opts["mode"], opts["dpi"])
                        else:  # pdf2xls
                            out, n = pdf_to_excel(data, stem, opts["layout"], opts.get("ocr"))
                            tables_total += n
                        results += out
                    except Exception as e:  # one bad file must not stop the batch
                        errors.append(f"{f.name}: {e}")
                bar.progress(1.0, text="Finished")
            st.session_state[f"res_{key}"] = results
            if results:
                session_store.add(cfg["title"], results)
            if key == "pdf2xls" and results:
                st.info(f"Found {tables_total} table(s) across {len(files)} file(s)."
                        if tables_total else "No tables detected – text was exported instead "
                        "(for borderless tables on scans, try the Smart table extraction tool).")
            if key == "pdfocr" and results:
                st.info(f"OCR added a text layer to {ocr_total} page(s)."
                        if ocr_total else "Every page already had text, so nothing needed OCR.")
            for msg in errors:
                st.error(f"Failed – {msg}")
        except Exception as e:
            st.error(f"Conversion failed: {e}")

    results = st.session_state.get(f"res_{key}")
    if not results:
        return

    st.success(f"Done – {len(results)} file(s) ready.")
    dl = ":material/download:"
    if len(results) == 1:
        name, data = results[0]
        st.download_button(f"Download {name}", data, file_name=name, icon=dl,
                           mime=MIME.get(name.rsplit(".", 1)[-1], "application/octet-stream"),
                           type="primary")
    else:
        st.download_button("Download all (ZIP)", zip_files(results), icon=dl,
                           file_name="converted.zip", mime=MIME["zip"], type="primary")
        with st.expander("Individual files"):
            for i, (n, b) in enumerate(results):
                st.download_button(n, b, file_name=n, icon=dl,
                                   mime=MIME.get(n.rsplit(".", 1)[-1], "application/octet-stream"),
                                   key=f"dl_{key}_{i}_{n}")
    if key == "pdf2jpg":
        st.image([b for _, b in results[:6]], width=180, caption=[n for n, _ in results[:6]])

    # ---- edit the converted PDF ----
    pdfs = [(n, b) for n, b in results if n.lower().endswith(".pdf")]
    if key in PDF_OUTPUT_KEYS and pdfs:
        st.divider()
        st.subheader("Edit the converted PDF")
        st.caption("Fix text, add a signature or watermark, reorder or delete pages, highlight and more "
                   "- without downloading and re-uploading the file.")
        if len(pdfs) > 1:
            pick = st.selectbox("PDF to edit", [n for n, _ in pdfs], key=f"editpick_{key}")
        else:
            pick = pdfs[0][0]
        if st.button("Edit this PDF", icon=":material/edit_document:", key=f"edit_{key}"):
            send_to_editor(pick, next(b for n, b in pdfs if n == pick))


# --------------------------------------------------------------------------- #
# Pages & navigation
# --------------------------------------------------------------------------- #
SECTIONS: dict[str, list[dict]] = {}  # drives both the sidebar navigation and the home cards


def _add(group: str, fn, title: str, icon: str, path: str, desc: str) -> st.Page:
    page = st.Page(fn, title=title, icon=f":material/{icon}:", url_path=path)
    SECTIONS.setdefault(group, []).append(dict(page=page, title=title, icon=icon, desc=desc))
    return page


def _converter_fn(key: str):
    def run() -> None:
        converter_page(key)
    return run


def _ai_fn(key: str):
    def run() -> None:
        ai_tools.render(key, office_to_pdf)
    return run


def home_page() -> None:
    ui_pages.home(SECTIONS)


def edit_page() -> None:
    ui_pages.edit_tool()


def metadata_page() -> None:
    ui_pages.metadata_tool()


def redact_page() -> None:
    ui_pages.redact_tool()


def history_page() -> None:
    session_store.render(on_edit=send_to_editor)


HOME_PAGE = st.Page(home_page, title="Home", icon=":material/home:", default=True)

for _key, _c in CONVERTERS.items():
    if _c["group"] != "PDF tools":
        _add(_c["group"], _converter_fn(_key), _c["title"], _c["icon"], _key, _c["desc"])

EDIT_PAGE = _add("PDF tools", edit_page, "Edit PDF", "edit_document", "edit-pdf",
                 "Reorder, delete and rotate pages, add text, images and watermarks, fix text, highlight.")
_add("PDF tools", _converter_fn("pdfocr"), CONVERTERS["pdfocr"]["title"], CONVERTERS["pdfocr"]["icon"],
     "pdfocr", CONVERTERS["pdfocr"]["desc"])
_add("PDF tools", metadata_page, "Edit metadata", "sell", "metadata",
     "Change the title, author and keywords inside a PDF, or strip all metadata.")
_add("PDF tools", redact_page, "Redact PDF", "visibility_off", "redact",
     "Permanently remove sensitive text from a PDF.")

for _key, _t in AI_TOOLS.items():
    _add("AI tools (Gemini)", _ai_fn(_key), _t["title"], _t["icon"], f"ai-{_key}", _t["desc"])

HISTORY_PAGE = st.Page(history_page, title="History", icon=":material/history:", url_path="history")

nav = st.navigation({"Studio": [HOME_PAGE],
                     **{g: [s["page"] for s in items] for g, items in SECTIONS.items()},
                     "Session": [HISTORY_PAGE]})
with st.sidebar:
    st.caption("Converters run on this machine and files are never stored. "
               "AI tools send the content you upload to Google's Gemini API.")
nav.run()
