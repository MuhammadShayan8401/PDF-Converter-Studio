"""Streamlit pages for the extra PDF tools: compress, split, password, extract images, PDF to text/MD/HTML, crop & resize."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import fitz  # PyMuPDF
import streamlit as st

import pdf_extra as X
import pdf_tools as P
import session_store

DL = ":material/download:"
MM = 72 / 25.4  # points per millimetre


def _zip(files: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files:
            z.writestr(n, b)
    return buf.getvalue()


def _offer(files: list[tuple[str, bytes]], zip_name: str, key: str, label: str = "Download") -> None:
    """One file -> a download button; several -> a ZIP button plus an expander with each file."""
    if not files:
        return
    if len(files) == 1:
        n, b = files[0]
        st.download_button(f"{label} {n}", b, n, session_store.mime_for(n), icon=DL, type="primary", key=f"{key}_one")
        return
    st.download_button(f"{label} all ({len(files)} files, ZIP)", _zip(files), zip_name, "application/zip",
                       icon=DL, type="primary", key=f"{key}_zip")
    with st.expander("Individual files"):
        for i, (n, b) in enumerate(files):
            st.download_button(f"{n}  ·  {session_store.human(len(b))}", b, n, session_store.mime_for(n), icon=DL,
                               key=f"{key}_f{i}")


def _pages_input(n: int, key: str, default: str = "all") -> list[int]:
    mode = st.radio("Pages", ["All pages", "Page range"], horizontal=True, key=f"{key}_mode")
    if mode == "All pages":
        return list(range(1, n + 1))
    try:
        pages = P.parse_pages(st.text_input("Range", "1-3", key=f"{key}_rng", help="For example 1-3, 7"), n)
    except ValueError:
        st.error("Use a format like 1-3, 7")
        return []
    if not pages:
        st.error("That range is outside the document.")
    return pages


def _open_pdf(label: str, key: str, multiple: bool = False):
    up = st.file_uploader(label, type=["pdf"], accept_multiple_files=multiple, key=key)
    return up


# --------------------------------------------------------------------------- #
# Compress
# --------------------------------------------------------------------------- #
def compress_tool() -> None:
    st.header(":material/compress: Compress PDF")
    st.write("Make PDFs smaller for email and uploads. Large images are re-encoded and downsampled, and the file "
             "structure is cleaned up. Text stays sharp and searchable.")
    files = _open_pdf("PDF file(s)", "cmp_up", multiple=True)
    c1, c2 = st.columns([2, 1])
    preset = c1.select_slider("Compression level", list(X.COMPRESS_PRESETS) + ["Custom"], value="Balanced",
                              help="Stronger = smaller file, softer images.")
    if preset == "Custom":
        q = c1.slider("JPEG quality", 20, 95, 65)
        dpi = c1.slider("Maximum image resolution (DPI)", 50, 300, 130, step=10)
    else:
        q, dpi = X.COMPRESS_PRESETS[preset]
        c1.caption(f"Images re-encoded at JPEG quality {q} and limited to {dpi} DPI.")
    gray = c2.checkbox("Grayscale images")
    strip = c2.checkbox("Remove metadata")
    if st.button("Compress", type="primary", icon=":material/compress:", disabled=not files, key="cmp_go"):
        results, rows, bar = [], [], st.progress(0.0)
        for i, f in enumerate(files, 1):
            bar.progress((i - 1) / len(files), text=f"Compressing {f.name} ({i}/{len(files)})")
            try:
                src = f.getvalue()
                out = X.compress(src, q, dpi, gray, strip)
                name = f"{Path(f.name).stem}_compressed.pdf"
                results.append((name, out))
                rows.append((f.name, len(src), len(out)))
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: {e}")
        bar.empty()
        st.session_state["cmp_res"] = {"files": results, "rows": rows}
        if results:
            session_store.add("Compress PDF", results)
    res = st.session_state.get("cmp_res")
    if not res:
        return
    for name, before, after in res["rows"]:
        saved = 100 * (1 - after / before) if before else 0
        a, b, c = st.columns(3)
        a.metric(f"{name} · before", session_store.human(before))
        b.metric("After", session_store.human(after))
        c.metric("Saved", f"{saved:.0f}%" if after < before else "0%")
        if after >= before:
            st.caption("This file is already well optimised - there was nothing more to remove, so it was kept as it is.")
    _offer(res["files"], "compressed.zip", "cmp_dl")


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def split_tool() -> None:
    st.header(":material/call_split: Split PDF")
    st.write("Cut a PDF into several files - by page ranges, every N pages, or one file per page.")
    f = _open_pdf("PDF file", "spl_up")
    if not f:
        return
    data = f.getvalue()
    try:
        n = P.page_count(data)
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't open this PDF: {e}")
        return
    st.caption(f"{n} page(s)")
    mode = st.radio("Split by", ["Page ranges", "Every N pages", "One file per page"], horizontal=True, key="spl_mode")
    kw: dict = {}
    if mode == "Page ranges":
        kw = {"mode": "ranges", "spec": st.text_input("Ranges (comma = a new file)", f"1-{min(3, n)}, {min(4, n)}-{n}",
                                                      help="'1-3, 5, 8-10' makes three files.")}
    elif mode == "Every N pages":
        kw = {"mode": "every", "every": int(st.number_input("Pages per file", 1, max(1, n), min(2, n)))}
    else:
        kw = {"mode": "single"}
    stem = Path(f.name).stem
    try:
        preview = X.split_pdf(data, stem=stem, **kw)
    except ValueError as e:
        st.error(str(e))
        return
    st.write(f"This will create **{len(preview)}** file(s):")
    st.caption(", ".join(f"{n_} ({P.page_count(b)} p)" for n_, b in preview[:8]) + (" …" if len(preview) > 8 else ""))
    if st.button("Split", type="primary", icon=":material/call_split:", key="spl_go"):
        st.session_state["spl_res"] = {"sig": f"{f.name}:{f.size}", "files": preview}
        session_store.add("Split PDF", preview)
    res = st.session_state.get("spl_res")
    if res and res["sig"] == f"{f.name}:{f.size}":
        st.success(f"Created {len(res['files'])} file(s).")
        _offer(res["files"], f"{stem}_split.zip", "spl_dl")


# --------------------------------------------------------------------------- #
# Protect / unlock
# --------------------------------------------------------------------------- #
def protect_tool() -> None:
    st.header(":material/lock: Password protect / unlock")
    st.write("Add a password and restrict printing, copying or editing - or remove an existing password. "
             "Files are encrypted with AES-256 and never leave this machine.")
    f = _open_pdf("PDF file", "pw_up")
    if not f:
        return
    data, sig = f.getvalue(), f"{f.name}:{f.size}"
    try:
        info = X.protection_info(data)
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't open this PDF: {e}")
        return
    if info["needs_password"]:
        st.warning("This PDF is protected with a password.", icon=":material/lock:")
    elif info["encrypted"]:
        st.info("This PDF is encrypted" + (f" and restricts: {', '.join(info['restricted'])}." if info["restricted"] else "."))
    add, remove = st.tabs([":material/lock: Add password", ":material/lock_open: Remove password"])
    stem = Path(f.name).stem
    with add:
        open_pw = ""
        if info["needs_password"]:
            open_pw = st.text_input("Current password (to open this file)", type="password", key="pw_cur")
        c1, c2 = st.columns(2)
        pw = c1.text_input("Password to open the file", type="password", key="pw_new",
                           help="Leave empty to only restrict printing/copying/editing.")
        pw2 = c2.text_input("Repeat password", type="password", key="pw_new2")
        owner = st.text_input("Owner password (lifts the restrictions)", type="password", key="pw_owner",
                              help="Optional. If you leave it empty, the open password is used.")
        st.markdown("**Allow people to…**")
        cols = st.columns(len(X.PERMISSIONS))
        allow = {k: col.checkbox(label, value=True, key=f"pw_perm_{k}")
                 for col, (k, (label, _)) in zip(cols, X.PERMISSIONS.items())}
        restricted = not all(allow.values())
        problem = ("Passwords don't match." if pw != pw2 else
                   "Set a password or untick at least one permission." if not pw and not restricted else
                   "Type the current password first." if info["needs_password"] and not open_pw else "")
        if problem:
            st.caption(f":material/info: {problem}")
        if st.button("Protect PDF", type="primary", icon=":material/lock:", disabled=bool(problem), key="pw_go"):
            try:
                out = X.protect(data, pw, owner, allow, open_pw)
                name = f"{stem}_protected.pdf"
                st.session_state["pw_res"] = {"sig": sig, "name": name, "data": out}
                session_store.add("Password protect", [(name, out)])
            except Exception as e:  # noqa: BLE001
                st.error(f"Couldn't protect the file: {e}")
        st.caption("Keep your password safe - there is no way to recover a lost one.")
    with remove:
        pw_in = ""
        if info["needs_password"]:
            pw_in = st.text_input("Password", type="password", key="pw_unlock")
        elif info["encrypted"]:
            st.caption("This file opens without a password but has restrictions. They can be removed here.")
        else:
            st.caption("This PDF has no password or restrictions.")
        st.caption("Only remove protection from documents you own or have permission to change.")
        if st.button("Remove protection", type="primary", icon=":material/lock_open:", key="un_go",
                     disabled=not info["encrypted"]):
            try:
                out = X.unlock(data, pw_in)
                name = f"{stem}_unlocked.pdf"
                st.session_state["pw_res"] = {"sig": sig, "name": name, "data": out}
                session_store.add("Unlock PDF", [(name, out)])
            except ValueError as e:
                st.error(str(e))
            except Exception as e:  # noqa: BLE001
                st.error(f"Couldn't remove protection: {e}")
    res = st.session_state.get("pw_res")
    if res and res["sig"] == sig:
        st.success("Done.")
        st.download_button(f"Download {res['name']}", res["data"], res["name"], "application/pdf", icon=DL,
                           type="primary", key="pw_dl")


# --------------------------------------------------------------------------- #
# Extract images
# --------------------------------------------------------------------------- #
def images_tool() -> None:
    st.header(":material/photo_library: Extract images")
    st.write("Pull every picture out of a PDF in its original quality. Transparent images keep their transparency.")
    f = _open_pdf("PDF file", "img_up")
    c1, c2 = st.columns(2)
    min_px = c1.slider("Skip images smaller than (px)", 1, 400, 64, help="Filters out icons, bullets and lines.")
    fmt = c2.radio("Save as", ["Original", "PNG", "JPG"], horizontal=True, key="img_fmt")
    if not f:
        return
    if st.button("Extract images", type="primary", icon=":material/photo_library:", key="img_go"):
        with st.spinner("Extracting…"):
            try:
                imgs = X.extract_images(f.getvalue(), Path(f.name).stem, min_px, fmt.lower() if fmt != "Original" else "original")
            except Exception as e:  # noqa: BLE001
                st.error(f"Couldn't read this PDF: {e}")
                return
        st.session_state["img_res"] = {"sig": f"{f.name}:{f.size}", "files": imgs}
        if imgs:
            session_store.add("Extract images", imgs)
    res = st.session_state.get("img_res")
    if not res or res["sig"] != f"{f.name}:{f.size}":
        return
    if not res["files"]:
        st.warning("No images found (try lowering the minimum size). Scanned PDFs store each page as one big image.")
        return
    st.success(f"Found {len(res['files'])} image(s).")
    _offer(res["files"], f"{Path(f.name).stem}_images.zip", "img_dl")
    st.image([b for _, b in res["files"][:12]], width=150, caption=[n for n, _ in res["files"][:12]])
    if len(res["files"]) > 12:
        st.caption(f"Showing 12 of {len(res['files'])}. The ZIP has them all.")


# --------------------------------------------------------------------------- #
# PDF -> text / Markdown / HTML
# --------------------------------------------------------------------------- #
def text_tool() -> None:
    st.header(":material/article: PDF to Text / Markdown / HTML")
    st.write("Turn a PDF into plain text, Markdown (headings, lists and tables are detected) or a web page.")
    files = _open_pdf("PDF file(s)", "txt_up", multiple=True)
    fmt = st.radio("Format", ["Plain text (.txt)", "Markdown (.md)", "HTML (.html)"], horizontal=True, key="txt_fmt")
    opts: dict = {}
    c1, c2 = st.columns(2)
    if fmt.startswith("Plain"):
        opts["marks"] = c1.checkbox("Mark page breaks", value=True)
    elif fmt.startswith("Markdown"):
        opts["marks"] = c1.checkbox("Add page-break comments", value=False)
    else:
        opts["layout"] = c1.radio("HTML style", ["Clean, reflowable", "Match the page layout"], key="txt_layout") == "Match the page layout"
    if files:
        st.caption("Scanned pages have no text layer - run **PDF OCR** first." if any(
            P.text_layer_missing(f.getvalue()) for f in files[:3]) else "")
    if st.button("Convert", type="primary", icon=":material/play_arrow:", disabled=not files, key="txt_go"):
        out = []
        for f in files:
            stem, data = Path(f.name).stem, f.getvalue()
            try:
                if fmt.startswith("Plain"):
                    out.append((f"{stem}.txt", X.to_text(data, opts["marks"]).encode()))
                elif fmt.startswith("Markdown"):
                    out.append((f"{stem}.md", X.to_markdown(data, page_marks=opts["marks"]).encode()))
                else:
                    out.append((f"{stem}.html", X.to_html(data, stem, layout=opts["layout"]).encode()))
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: {e}")
        st.session_state["txt_res"] = out
        if out:
            session_store.add("PDF to text", out)
    res = st.session_state.get("txt_res")
    if res:
        st.success(f"Done - {len(res)} file(s).")
        _offer(res, "converted.zip", "txt_dl")
        name, body = res[0]
        with st.expander(f"Preview of {name}", expanded=True):
            if name.endswith(".html"):
                st.components.v1.html(body.decode(), height=420, scrolling=True)
            elif name.endswith(".md"):
                st.code(body.decode()[:6000], language="markdown")
            else:
                st.code(body.decode()[:6000], language=None)


# --------------------------------------------------------------------------- #
# Crop & resize
# --------------------------------------------------------------------------- #
def crop_tool() -> None:
    st.header(":material/crop: Crop & resize pages")
    st.write("Trim margins, auto-crop to the content, or put pages onto a different paper size (for example A4 to Letter).")
    f = _open_pdf("PDF file", "crp_up")
    if not f:
        return
    data, sig = f.getvalue(), f"{f.name}:{f.size}"
    try:
        n = P.page_count(data)
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't open this PDF: {e}")
        return
    crop, resize = st.tabs([":material/crop: Crop", ":material/aspect_ratio: Resize to paper size"])
    out_fn = None
    with crop:
        pages = _pages_input(n, "crp")
        how = st.radio("Crop", ["Trim margins", "Auto-crop to content"], horizontal=True, key="crp_how")
        if how == "Trim margins":
            c = st.columns(4)
            ml, mt, mr, mb = (c[0].number_input("Left (mm)", 0.0, 200.0, 10.0, key="crp_l"),
                              c[1].number_input("Top (mm)", 0.0, 200.0, 10.0, key="crp_t"),
                              c[2].number_input("Right (mm)", 0.0, 200.0, 10.0, key="crp_r"),
                              c[3].number_input("Bottom (mm)", 0.0, 200.0, 10.0, key="crp_b"))
            fn = lambda d, pg: X.crop_pages(d, pg, (ml * MM, mt * MM, mr * MM, mb * MM))  # noqa: E731
        else:
            pad = st.slider("Space around the content (mm)", 0, 30, 3, key="crp_pad")
            fn = lambda d, pg: X.crop_pages(d, pg, auto=True, pad=pad * MM)  # noqa: E731
        _crop_preview_and_apply(data, sig, pages, fn, "crop", "Crop")
    with resize:
        pages_r = _pages_input(n, "rsz")
        c1, c2, c3 = st.columns(3)
        size = c1.selectbox("Paper size", list(X.PAPER), index=list(X.PAPER).index("Letter"), key="rsz_size")
        fit = c2.selectbox("Scaling", ["Fit (keep proportions)", "Fill (may crop edges)", "Stretch"], key="rsz_fit")
        margin = c3.number_input("Margin (mm)", 0.0, 50.0, 0.0, key="rsz_margin")
        mode = {"Fit (keep proportions)": "fit", "Fill (may crop edges)": "fill", "Stretch": "stretch"}[fit]
        fn = lambda d, pg: X.resize_pages(d, pg, size, mode, margin * MM)  # noqa: E731
        _crop_preview_and_apply(data, sig, pages_r, fn, "resize", "Resize")


def _crop_preview_and_apply(data: bytes, sig: str, pages: list[int], fn, key: str, verb: str) -> None:
    if not pages:
        return
    try:
        preview = fn(data, [pages[0]])
        r = fitz.open(stream=preview, filetype="pdf")[pages[0] - 1]
        st.image(P.render_page(preview, pages[0], 60), width=320,
                 caption=f"Preview of page {pages[0]} ({r.rect.width / MM:.0f} × {r.rect.height / MM:.0f} mm)")
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
        return
    if st.button(f"{verb} {len(pages)} page(s)", type="primary", key=f"{key}_go"):
        try:
            out = fn(data, pages)
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
            return
        name = f"{sig.rsplit(':', 1)[0].rsplit('.', 1)[0]}_{key}.pdf"
        st.session_state[f"{key}_res"] = {"sig": sig, "name": name, "data": out}
        session_store.add(f"{verb} pages", [(name, out)])
    res = st.session_state.get(f"{key}_res")
    if res and res["sig"] == sig:
        st.success("Done.")
        st.download_button(f"Download {res['name']}", res["data"], res["name"], "application/pdf", icon=DL,
                           type="primary", key=f"{key}_dl")
