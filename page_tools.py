"""Merge, Organise pages and Sign pages."""
import io

import fitz
import pandas as pd
import streamlit as st
from PIL import Image

import session_store


def _open(data: bytes) -> fitz.Document:
    doc = fitz.open(stream=data, filetype="pdf")
    if doc.needs_pass:
        raise ValueError("This PDF is password-protected. Unlock it first.")
    return doc


def merge(files: list[bytes]) -> bytes:
    out = fitz.open()
    for data in files:
        out.insert_pdf(_open(data))
    return out.tobytes(garbage=3, deflate=True)


def organise(data: bytes, plan: list[tuple[int, int]]) -> bytes:
    """plan = [(zero-based page, extra clockwise rotation)] in output order."""
    if not plan:
        raise ValueError("Keep at least one page.")
    doc = _open(data)
    out = fitz.open()
    for number, turn in plan:
        out.insert_pdf(doc, from_page=number, to_page=number)
        out[-1].set_rotation((doc[number].rotation + turn) % 360)
    return out.tobytes(garbage=3, deflate=True)


def clean_signature(data: bytes) -> bytes:
    """Makes a white paper background transparent."""
    img = Image.open(io.BytesIO(data)).convert("RGBA")
    img.putdata([(r, g, b, 0) if min(r, g, b) > 220 else (r, g, b, a) for r, g, b, a in img.getdata()])
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def sign(data: bytes, image: bytes, number: int, x: float, y: float, width: float) -> bytes:
    """x, y, width are fractions of the page as it is seen on screen."""
    doc = _open(data)
    page = doc[number]
    iw, ih = Image.open(io.BytesIO(image)).size
    w = width * page.rect.width
    h = w * ih / iw
    left, top = x * (page.rect.width - w), y * max(page.rect.height - h, 0)
    rect = fitz.Rect(left, top, left + w, top + h) * page.derotation_matrix
    page.insert_image(rect, stream=image, rotate=page.rotation)
    return doc.tobytes(garbage=3, deflate=True)


def _finish(key: str, name: str, make):
    if st.button("Create PDF", type="primary", key=f"{key}_go"):
        try:
            out = make()
        except Exception as e:  # noqa: BLE001
            st.error(f"Couldn't create the PDF: {e}")
            return
        session_store.add(key, [(name, out)])
        st.download_button("Download", out, name, "application/pdf", key=f"{key}_dl")


def merge_page():
    st.header(":material/call_merge: Merge PDF")
    files = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True, key="merge_up")
    if len(files or []) < 2:
        st.info("Upload at least two PDFs.")
        return
    table = st.data_editor(pd.DataFrame({"Order": range(1, len(files) + 1), "File": [f.name for f in files]}),
                           disabled=["File"], hide_index=True, key=f"merge_{[f.file_id for f in files]}")
    order = table.sort_values("Order", kind="stable").index
    _finish("merge", "merged.pdf", lambda: merge([files[i].getvalue() for i in order]))


def organise_page():
    st.header(":material/low_priority: Organise pages")
    f = st.file_uploader("PDF file", type="pdf", key="org_up")
    if not f:
        return
    try:
        doc = _open(f.getvalue())
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
        return
    count = doc.page_count
    with st.expander("Page previews (first 30)"):
        cols = st.columns(5)
        for i in range(min(count, 30)):
            cols[i % 5].image(doc[i].get_pixmap(dpi=40).tobytes("png"), caption=f"Page {i + 1}")
    st.write("Change **Order** to move pages, untick **Keep** to delete them.")
    table = st.data_editor(
        pd.DataFrame({"Page": range(1, count + 1), "Order": range(1, count + 1), "Rotate": 0, "Keep": True}),
        column_config={"Rotate": st.column_config.SelectboxColumn(options=[0, 90, 180, 270], required=True)},
        disabled=["Page"], hide_index=True, key=f"org_{f.file_id}")
    plan = [(int(r.Page) - 1, int(r.Rotate))
            for r in table[table.Keep].sort_values("Order", kind="stable").itertuples()]
    _finish("organise", "organised.pdf", lambda: organise(f.getvalue(), plan))


def sign_page():
    st.header(":material/draw: Sign PDF")
    f = st.file_uploader("PDF file", type="pdf", key="sign_up")
    pic = st.file_uploader("Signature image (photo or scan on white paper)", type=["png", "jpg", "jpeg"],
                           key="sign_img")
    if not (f and pic):
        return
    try:
        count = _open(f.getvalue()).page_count
        image = clean_signature(pic.getvalue())
        number = int(st.number_input("Page", 1, count, count)) - 1
        x = st.slider("Left to right", 0, 100, 70) / 100
        y = st.slider("Top to bottom", 0, 100, 85) / 100
        width = st.slider("Size", 5, 60, 25) / 100
        preview = _open(sign(f.getvalue(), image, number, x, y, width))
        st.image(preview[number].get_pixmap(dpi=70).tobytes("png"))
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't read these files: {e}")
        return
    st.caption("This places a picture of your signature. It is not a certificate-based digital signature.")
    _finish("sign", "signed.pdf", lambda: sign(f.getvalue(), image, number, x, y, width))
