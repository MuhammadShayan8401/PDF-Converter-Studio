"""Streamlit pages: landing page, file thumbnails, metadata editor, redaction and PDF editor."""
from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont

import ai_tools
import pdf_tools as P
import session_store

# --------------------------------------------------------------------------- #
# Landing page
# --------------------------------------------------------------------------- #
def home(sections: dict[str, list[dict]]) -> None:
    """Landing page. `sections` maps a group title to cards: {page, title, icon, desc}."""
    st.title("PDF Converter Studio")
    st.caption("Convert, edit, redact, OCR and chat with your PDFs - all in one place. Pick a tool to start.")
    for title, tools in sections.items():
        st.markdown(f'<div class="group-title">{title}</div>', unsafe_allow_html=True)
        for row in range(0, len(tools), 4):
            cols = st.columns(4)
            for col, t in zip(cols, tools[row:row + 4]):
                with col.container(border=True):
                    st.markdown(f"##### :material/{t['icon']}: {t['title']}")
                    st.caption(t["desc"])
                    st.page_link(t["page"], label="Open", icon=":material/arrow_forward:", width="stretch")
        st.write("")


# --------------------------------------------------------------------------- #
# Thumbnails for the file-order list
# --------------------------------------------------------------------------- #
_TILE_COLORS = {"doc": "#2B579A", "docx": "#2B579A", "odt": "#2B579A", "rtf": "#2B579A",
                "ppt": "#D24726", "pptx": "#D24726", "odp": "#D24726",
                "xls": "#217346", "xlsx": "#217346", "ods": "#217346", "csv": "#217346"}


def file_thumb(name: str, data: bytes) -> bytes:
    cache = st.session_state.setdefault("_thumbs", {})
    key = (name, len(data))
    if key in cache:
        return cache[key]
    ext = name.rsplit(".", 1)[-1].lower()
    png = None
    try:
        if ext == "pdf":
            png = fitz.open(stream=data, filetype="pdf")[0].get_pixmap(dpi=36, alpha=False).tobytes("png")
        elif ext in ("jpg", "jpeg", "png", "webp", "bmp", "gif"):
            im = Image.open(io.BytesIO(data)).convert("RGB")
            im.thumbnail((160, 200))
            buf = io.BytesIO()
            im.save(buf, "PNG")
            png = buf.getvalue()
    except Exception:  # noqa: BLE001
        png = None
    if png is None:  # coloured tile with the extension
        im = Image.new("RGB", (150, 190), _TILE_COLORS.get(ext, "#6b7280"))
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.load_default(size=36)
        except TypeError:
            font = ImageFont.load_default()
        d.text((75, 95), ext.upper(), fill="white", font=font, anchor="mm")
        buf = io.BytesIO()
        im.save(buf, "PNG")
        png = buf.getvalue()
    cache[key] = png
    return png


def show_thumbs(files: list, per_row: int = 6) -> None:
    """Numbered thumbnail strip, in the current processing order."""
    st.caption("Order preview")
    for start in range(0, len(files), per_row):
        cols = st.columns(per_row)
        for col, (i, f) in zip(cols, list(enumerate(files, 1))[start:start + per_row]):
            name = f.name if len(f.name) <= 20 else f.name[:17] + "…"
            col.image(file_thumb(f.name, f.getvalue()), caption=f"{i}. {name}", width="stretch")


# --------------------------------------------------------------------------- #
# Metadata editor
# --------------------------------------------------------------------------- #
def metadata_tool() -> None:
    st.header(":material/sell: Edit metadata")
    st.write("Change the title, author, subject and keywords stored inside a PDF - or strip all metadata "
             "before sharing.")
    f = st.file_uploader("PDF file", type=["pdf"], key="meta_up")
    if not f:
        return
    data = f.getvalue()
    sig = f"{f.name}:{f.size}"
    md = P.get_metadata(data)
    st.caption(f"{md['pages']} page(s) · created {md.get('creationDate') or '-'} · "
               f"modified {md.get('modDate') or '-'}" + (" · encrypted" if md["encrypted"] else ""))
    c1, c2 = st.columns(2)
    vals = {
        "title": c1.text_input("Title", md.get("title", ""), key=f"mt_{sig}"),
        "author": c2.text_input("Author", md.get("author", ""), key=f"ma_{sig}"),
        "subject": c1.text_input("Subject", md.get("subject", ""), key=f"ms_{sig}"),
        "keywords": c2.text_input("Keywords", md.get("keywords", ""), key=f"mk_{sig}",
                                  help="Separate keywords with commas."),
        "creator": c1.text_input("Creator (app)", md.get("creator", ""), key=f"mc_{sig}"),
        "producer": c2.text_input("Producer", md.get("producer", ""), key=f"mp_{sig}"),
    }
    clear = st.checkbox("Remove ALL metadata instead (including XMP data)", key=f"mx_{sig}")
    if st.button("Save changes", type="primary", icon=":material/save:"):
        try:
            out = P.set_metadata(data, vals, clear_all=clear)
            name = f"{f.name.rsplit('.', 1)[0]}_metadata.pdf"
            st.session_state["meta_out"] = {"sig": sig, "name": name, "data": out}
            session_store.add("Edit metadata", [(name, out)])
        except Exception as e:  # noqa: BLE001
            st.error(f"Couldn't update the metadata: {e}")
    out = st.session_state.get("meta_out")
    if out and out["sig"] == sig:
        st.success("Metadata updated.")
        st.download_button("Download PDF", out["data"], out["name"], "application/pdf", type="primary",
                           icon=":material/download:")


# --------------------------------------------------------------------------- #
# Redaction
# --------------------------------------------------------------------------- #
AI_REDACT_PROMPT = (
    "You help redact sensitive information from a document. From the PAGE TEXT below, list every "
    "piece of text that matches this instruction: \"{instruction}\".\n"
    "Copy each string EXACTLY as it appears in the page text (same spelling, spacing, punctuation). "
    "Do not paraphrase, merge or invent. Return JSON only: {{\"items\": [\"string\", ...]}}. "
    "If nothing matches return {{\"items\": []}}.\n\nPAGE TEXT:\n{text}"
)


def _ai_items(cfg: dict, data: bytes, instruction: str, bar) -> dict[int, list[str]]:
    doc = fitz.open(stream=data, filetype="pdf")
    out: dict[int, list[str]] = {}
    for pno, page in enumerate(doc, 1):
        text = page.get_text().strip()[:20000]
        bar.progress((pno - 1) / len(doc), text=f"Asking Gemini about page {pno}/{len(doc)}…")
        if not text:
            continue
        raw = ai_tools.generate(cfg["client"], cfg["gen"],
                                AI_REDACT_PROMPT.format(instruction=instruction, text=text),
                                json_out=True, temperature=0.0)
        parsed = ai_tools.parse_json(raw)
        items = parsed.get("items", []) if isinstance(parsed, dict) else parsed
        out[pno] = [s for s in (str(i) for i in items) if s and s in text]  # must be real substrings
    return out


def redact_tool() -> None:
    st.header(":material/visibility_off: Redact PDF")
    st.write("Permanently black out sensitive text. Redaction **removes** the text from the file - it "
             "isn't just covered by a black box.")
    f = st.file_uploader("PDF file", type=["pdf"], key="red_up")
    if not f:
        return
    data, sig = f.getvalue(), f"{f.name}:{f.size}"

    missing = P.text_layer_missing(data)
    if missing:
        st.warning(f"Page(s) {', '.join(map(str, missing[:10]))}{'…' if len(missing) > 10 else ''} have "
                   "no text layer (scanned). Run **PDF OCR** first, then redact the searchable result.")

    c1, c2 = st.columns(2)
    with c1:
        terms_txt = st.text_area("Words or phrases to hide (one per line)", height=120,
                                 placeholder="John Smith\nAcme Corp")
        regex = st.checkbox("Treat lines as regular expressions")
        case = st.checkbox("Case sensitive")
    with c2:
        presets = st.multiselect("Detect common patterns", list(P.PRESETS),
                                 help="Matched locally - nothing leaves your computer.")
        use_ai = st.checkbox("Describe what to hide with Gemini")
        instruction = ""
        if use_ai:
            instruction = st.text_input("What should be hidden?",
                                        value="all phone numbers and email addresses")
            st.caption("The text of each page is sent to Google's Gemini API. Don't use it for "
                       "documents that must not leave your machine.")
        scrub = st.checkbox("Also remove metadata", value=True)

    cfg = ai_tools.gemini_settings() if use_ai else None
    if use_ai and cfg is None:
        st.error(ai_tools.NO_KEY_HELP, icon=":material/key_off:")

    state = st.session_state.get("redact")
    if state and state["sig"] != sig:
        state = None

    if st.button("Find matches", type="primary", icon=":material/search:"):
        terms = [t for t in terms_txt.splitlines() if t.strip()]
        if not (terms or presets or (use_ai and cfg)):
            st.error("Enter at least one term, pick a pattern, or describe what to hide.")
        else:
            try:
                ai = None
                if use_ai and cfg:
                    bar = st.progress(0.0)
                    ai = _ai_items(cfg, data, instruction, bar)
                    bar.empty()
                matches = P.find_matches(data, terms, regex, case, presets, ai)
                state = {"sig": sig, "matches": matches, "ver": 0, "default": True}
                st.session_state["redact"] = state
                st.session_state.pop("redact_out", None)
            except Exception as e:  # noqa: BLE001
                st.error(f"Search failed: {e}")

    if not state:
        return
    matches = state["matches"]
    if not matches:
        st.warning("No matches found.")
        return

    st.subheader(f"{len(matches)} match(es) found")
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Select all"):
        state["default"], state["ver"] = True, state["ver"] + 1
    if b2.button("Select none"):
        state["default"], state["ver"] = False, state["ver"] + 1
    df = pd.DataFrame({"Redact": state["default"], "Page": [m["page"] for m in matches],
                       "Text": [m["text"] for m in matches], "Source": [m["source"] for m in matches]})
    edited = st.data_editor(df, hide_index=True, width="stretch",
                            disabled=["Page", "Text", "Source"], key=f"red_editor_{sig}_{state['ver']}")
    chosen = [m for m, keep in zip(matches, edited["Redact"]) if keep]

    pages_with = sorted({m["page"] for m in matches})
    pv = st.selectbox("Preview page", pages_with)
    st.image(P.preview_boxes(data, pv, [m["rect"] for m in chosen if m["page"] == pv]), width=480,
             caption="Red boxes = will be blacked out")

    if st.button(f"Redact {len(chosen)} item(s)", type="primary", icon=":material/ink_eraser:", disabled=not chosen):
        try:
            out = P.apply_redactions(data, chosen, scrub=scrub)
            left = P.remaining(out, [m["text"] for m in chosen])
            name = f"{f.name.rsplit('.', 1)[0]}_redacted.pdf"
            st.session_state["redact_out"] = {"sig": sig, "name": name, "data": out, "left": left,
                                              "n": len(chosen)}
            session_store.add("Redact PDF", [(name, out)])
        except Exception as e:  # noqa: BLE001
            st.error(f"Redaction failed: {e}")
    res = st.session_state.get("redact_out")
    if res and res["sig"] == sig:
        if res["left"] == 0:
            st.success(f"Redacted {res['n']} item(s). Check: none of the redacted text can be found in "
                       "the file any more.")
        else:
            st.warning(f"Redacted {res['n']} item(s), but {res['left']} string(s) still appear in the "
                       "text layer (e.g. split across lines). Review the file before sharing.")
        st.download_button("Download redacted PDF", res["data"], res["name"], "application/pdf",
                           type="primary", icon=":material/download:")


# --------------------------------------------------------------------------- #
# PDF editor
# --------------------------------------------------------------------------- #
MAX_VERSIONS = 15


@st.cache_data(show_spinner=False, max_entries=6)
def _thumbs(data: bytes) -> list[bytes]:
    return P.thumbnails(data)


def _push(state: dict, data: bytes, page: int | None = None) -> None:
    """Record a new version. `page` lets undo/redo jump back to the page that changed."""
    state["versions"].append(data)
    state.setdefault("pages", []).append(page)
    state["redo"] = []                                   # a new change ends the redo chain
    if len(state["versions"]) > MAX_VERSIONS:
        state["versions"].pop(1)  # keep the original at index 0
        if state["pages"]:
            state["pages"].pop(0)
    state["n"] += 1
    st.rerun()


def _undo(state: dict) -> None:
    if len(state["versions"]) <= 1:
        return
    data = state["versions"].pop()
    page = state["pages"].pop() if state.get("pages") else None
    state.setdefault("redo", []).append((data, page))
    state["n"] += 1
    if page:
        st.session_state["ve_goto"] = page
    st.rerun()


def _redo(state: dict) -> None:
    if not state.get("redo"):
        return
    data, page = state["redo"].pop()
    state["versions"].append(data)
    state.setdefault("pages", []).append(page)
    state["n"] += 1
    if page:
        st.session_state["ve_goto"] = page
    st.rerun()


def _scope(n: int, key: str) -> list[int]:
    mode = st.radio("Apply to", ["One page", "All pages", "Page range"], horizontal=True, key=f"{key}_scope")
    if mode == "One page":
        return [int(st.number_input("Page", 1, n, 1, key=f"{key}_pg"))]
    if mode == "All pages":
        return list(range(1, n + 1))
    try:
        pages = P.parse_pages(st.text_input("Pages", "1-3", key=f"{key}_rng"), n)
    except ValueError:
        st.error("Use a format like 1-3, 7")
        return []
    if not pages:
        st.error("That range is outside the document.")
    return pages


def _preview(cur: bytes, fn: Callable[[bytes, list[int]], bytes], pages: list[int]) -> None:
    if not pages:
        return
    try:
        st.image(P.render_page(fn(cur, [pages[0]]), pages[0], 70), width=420,
                 caption=f"Preview - page {pages[0]}")
    except Exception as e:  # noqa: BLE001
        st.error(f"Preview failed: {e}")


_page_editor = components.declare_component(
    "pdf_page_editor", path=str(Path(__file__).parent / "editor_component"))


@st.cache_data(show_spinner=False, max_entries=6)
def _page_model(data: bytes, index: int) -> dict:
    return P.page_model(data, index)


def _ai_available() -> bool:
    return ai_tools.genai is not None and bool(ai_tools._secret_key())


def _run_ai_rewrite(req: dict) -> None:
    """Handle a 'rewrite this text' request from the editor and hand the answer back through the next render."""
    import ai_more

    out = {"id": req.get("reqId")}
    qc = ai_more.quick_client()
    if qc is None:
        out["error"] = "AI isn't set up on this server (no Gemini key)."
    else:
        try:
            with st.spinner("Asking Gemini…"):
                out["text"] = ai_more.rewrite_text(qc[0], qc[1], str(req.get("text", ""))[:4000], str(req.get("mode", "")))
        except Exception as e:  # noqa: BLE001
            out["error"] = f"AI request failed: {str(e)[:100]}"
    st.session_state["ve_ai"] = out
    st.rerun()


def _go_page(delta: int, n: int) -> None:
    st.session_state["ve_page"] = min(max(st.session_state.get("ve_page", 1) + delta, 1), n)


def _tab_visual(state: dict, cur: bytes, n: int) -> None:
    st.caption("Work directly on the page: click a line to retype it, or use the toolbar to add text, highlight, cover, "
               "draw, place shapes, notes, images and signatures, or fill form fields. Drag a box to select several "
               "items. Press Apply to save the changes to the page you are viewing. Ctrl+Z also undoes earlier applied "
               "changes, even on other pages.")
    if "ve_goto" in st.session_state:                      # set by undo/redo so you land on the page that changed
        st.session_state["ve_page"] = int(st.session_state.pop("ve_goto"))
    st.session_state["ve_page"] = min(max(st.session_state.get("ve_page", 1), 1), n)
    c1, c2, c3, _ = st.columns([1, 1, 2, 4], vertical_alignment="bottom")
    c1.button("Previous", icon=":material/chevron_left:", on_click=_go_page, args=(-1, n),
              disabled=st.session_state["ve_page"] <= 1, key="ve_prev", width="stretch")
    c2.button("Next", icon=":material/chevron_right:", on_click=_go_page, args=(1, n),
              disabled=st.session_state["ve_page"] >= n, key="ve_next", width="stretch")
    page_no = int(c3.number_input(f"Page (of {n})", 1, n, key="ve_page"))

    try:
        model = _page_model(cur, page_no - 1)
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't render this page: {e}")
        return
    if model["rotation"]:
        st.warning(f"This page is rotated {model['rotation']} degrees, so it can't be edited visually. "
                   "Rotate it back first.")
        if st.button("Rotate page back to upright", icon=":material/rotate_right:", key="ve_unrotate"):
            _push(state, P.rotate_pages(cur, [page_no], -model["rotation"]))
        return
    if not model["lines"]:
        st.info("No selectable text on this page (it may be a scan). You can still add text, highlights, "
                "covers and images - or run PDF OCR first.")

    token = f"{state['key']}|{state['n']}|{len(state['versions'])}|{page_no}"
    result = _page_editor(model=model, page=page_no, token=token, default=None,
                          key=f"ve_{state['n']}_{len(state['versions'])}_{page_no}",
                          hostUndo=len(state["versions"]) > 1, hostRedo=bool(state.get("redo")),
                          aiEnabled=_ai_available(), ai=st.session_state.get("ve_ai"))
    done = state.setdefault("ve_done", set())
    if result and result.get("nonce") not in done and result.get("action") in ("undo", "redo"):
        done.add(result["nonce"])
        (_undo if result["action"] == "undo" else _redo)(state)
    elif result and result.get("nonce") not in done and result.get("action") == "ai":
        done.add(result["nonce"])
        _run_ai_rewrite(result)
    elif result and result.get("edits") and result["nonce"] not in done:
        state["ve_done"].add(result["nonce"])
        try:
            out, warns = P.apply_edits(cur, page_no - 1, result["edits"])
        except Exception as e:  # noqa: BLE001
            st.error(f"Couldn't apply the changes: {e}")
            return
        extra = f" {' '.join(warns)}" if warns else ""
        st.session_state["edit_msg"] = f"Applied {len(result['edits'])} change(s) to page {page_no}.{extra}"
        _push(state, out, page_no)
    st.caption("Retyped text uses a similar standard font, so it may not match the original typeface exactly. "
               "Cover boxes permanently remove the text underneath.")


def _tab_pages(state: dict, cur: bytes, n: int) -> None:
    thumbs = _thumbs(cur)
    st.caption("Tick pages, then choose an action." + (" (Showing the first 120 pages.)" if n > 120 else ""))
    per_row = 6
    for start in range(0, len(thumbs), per_row):
        cols = st.columns(per_row)
        for col, i in zip(cols, range(start, min(start + per_row, len(thumbs)))):
            col.image(thumbs[i], width="stretch")
            col.checkbox(f"Page {i + 1}", key=f"sel_{state['n']}_{i + 1}")
    selected = [i for i in range(1, n + 1) if st.session_state.get(f"sel_{state['n']}_{i}")]
    st.write(f"**{len(selected)}** selected")
    a, b, c, d = st.columns(4)
    try:
        if a.button("Delete", icon=":material/delete:", disabled=not selected, width="stretch"):
            _push(state, P.delete_pages(cur, selected))
        if b.button("Rotate left", icon=":material/rotate_left:", disabled=not selected, width="stretch"):
            _push(state, P.rotate_pages(cur, selected, -90))
        if c.button("Rotate right", icon=":material/rotate_right:", disabled=not selected, width="stretch"):
            _push(state, P.rotate_pages(cur, selected, 90))
        if d.button("Keep only these", icon=":material/content_cut:", disabled=not selected, width="stretch"):
            _push(state, P.keep_pages(cur, selected))
    except ValueError as e:
        st.error(str(e))

    with st.expander(":material/swap_vert: Reorder pages (drag & drop)"):
        try:
            from streamlit_sortables import sort_items
            labels = [f"Page {i}" for i in range(1, n + 1)]
            order = sort_items(labels, direction="vertical", key=f"reorder_{state['n']}")
            new = [int(o.split()[1]) for o in order]
            if st.button("Apply new order", disabled=new == list(range(1, n + 1))):
                _push(state, P.reorder_pages(cur, new))
        except ImportError:
            st.info("Install `streamlit-sortables` for drag-and-drop reordering.")

    with st.expander(":material/note_add: Insert blank page / append PDFs"):
        x, y = st.columns(2)
        after = int(x.number_input("Insert a blank page after page", 0, n, n, key=f"blank_{state['n']}"))
        if x.button("Insert blank page"):
            _push(state, P.insert_blank(cur, after))
        extra = y.file_uploader("PDFs to append at the end", type=["pdf"], accept_multiple_files=True,
                                key=f"append_{state['n']}")
        if y.button("Append", disabled=not extra):
            _push(state, P.append_pdfs(cur, [e.getvalue() for e in extra]))


def _tab_add(state: dict, cur: bytes, n: int) -> None:
    kind = st.radio("Add", ["Text", "Image / logo / signature"], horizontal=True, key="add_kind")
    pages = _scope(n, "add")
    c1, c2 = st.columns([1, 1])
    with c1:
        x = st.slider("Left position (%)", 0, 100, 10, key="add_x")
        y = st.slider("Top position (%)", 0, 100, 10, key="add_y")
        if kind == "Text":
            text = st.text_area("Text", "Your text here", key="add_text")
            f1, f2 = st.columns(2)
            font = f1.selectbox("Font", list(P.FONTS), key="add_font")
            size = f2.slider("Size", 6, 96, 16, key="add_size")
            g1, g2 = st.columns(2)
            color = g1.color_picker("Colour", "#000000", key="add_color")
            width = g2.slider("Box width (%)", 5, 100, 60, key="add_w")
            st.caption("Built-in fonts support Latin text only.")
            fn = lambda d, pg: P.add_text(d, pg, text, x, y, width, size, color, font)  # noqa: E731
            ready = bool(text.strip())
        else:
            img = st.file_uploader("Image (PNG with transparent background works best)",
                                   type=["png", "jpg", "jpeg"], key="add_img")
            width = st.slider("Width (% of page)", 5, 100, 25, key="add_iw")
            fn = lambda d, pg: P.add_image(d, pg, img.getvalue(), x, y, width)  # noqa: E731
            ready = img is not None
    with c2:
        if ready:
            _preview(cur, fn, pages)
    if st.button("Apply", type="primary", disabled=not (ready and pages), key="add_apply"):
        _push(state, fn(cur, pages))


def _tab_replace(state: dict, cur: bytes, n: int) -> None:
    st.caption("Search the whole document (or part of it), review every match, untick the ones you want to keep, then "
               "replace. The new text is written in the same size and colour, and the rest of the line moves with it.")
    c1, c2 = st.columns(2)
    find = c1.text_input("Find", key="rep_find")
    repl = c2.text_input("Replace with", key="rep_repl")
    case = st.checkbox("Case sensitive", key="rep_case")
    pages = _scope(n, "rep")
    matches = P.find_all(cur, find, pages, case) if find and pages else []
    if not find:
        return
    if not matches:
        st.info("No matches in the selected pages.")
        return
    npg = len({m["page"] for m in matches})
    st.write(f"**{len(matches)}** match(es) on **{npg}** page(s). Untick any you want to leave alone.")
    sig = f"{state['key']}|{state['n']}|{len(state['versions'])}|{find}|{case}|{pages[:1]}|{pages[-1:]}|{len(matches)}"
    df = pd.DataFrame({"Replace": True, "Page": [m["page"] for m in matches],
                       "In context": [m["context"] for m in matches]})
    edited = st.data_editor(df, hide_index=True, width="stretch", disabled=["Page", "In context"],
                            height=min(380, 40 + 35 * len(df)), key=f"rep_tbl_{hash(sig)}",
                            column_config={"Replace": st.column_config.CheckboxColumn(width="small"),
                                           "Page": st.column_config.NumberColumn(width="small")})
    chosen = [m for m, keep in zip(matches, edited["Replace"]) if keep]
    pv_pages = sorted({m["page"] for m in chosen}) or sorted({m["page"] for m in matches})
    pv = st.selectbox("Preview page", pv_pages, key=f"rep_pv_{hash(sig)}")
    st.image(P.preview_boxes(cur, pv, [fitz.Rect(*m["rect"]) for m in chosen if m["page"] == pv]), width=480,
             caption=f"Page {pv}: boxes show what will be replaced")
    if st.button(f"Replace {len(chosen)} match(es)", type="primary", disabled=not chosen, key="rep_apply"):
        out, cnt = P.replace_matches(cur, chosen, repl)
        st.session_state["edit_msg"] = f"Replaced {cnt} occurrence(s)."
        _push(state, out, chosen[0]["page"])
    st.caption("Tip: for scanned pages, run OCR first. Characters the bundled font lacks show as ?.")


def _tab_highlight(state: dict, cur: bytes, n: int) -> None:
    c1, c2, c3 = st.columns(3)
    term = c1.text_input("Text to mark", key="hl_term")
    kind = c2.selectbox("Style", ["Highlight", "Underline", "Strikeout"], key="hl_kind")
    color = c3.color_picker("Colour", "#ffe14d", key="hl_color")
    case = st.checkbox("Case sensitive", key="hl_case")
    pages = _scope(n, "hl")
    found = P.count_matches(cur, term, pages, case) if term and pages else 0
    if term:
        st.write(f"**{found}** match(es) in the selected pages.")
    if st.button("Apply", type="primary", disabled=not (found and pages), key="hl_apply"):
        out, cnt = P.highlight(cur, term, pages, kind, color, case)
        st.session_state["edit_msg"] = f"Marked {cnt} occurrence(s)."
        _push(state, out)


def _tab_stamp(state: dict, cur: bytes, n: int) -> None:
    kind = st.radio("Add", ["Watermark", "Page numbers"], horizontal=True, key="st_kind")
    pages = _scope(n, "st")
    c1, c2 = st.columns(2)
    with c1:
        if kind == "Watermark":
            text = st.text_input("Text", "CONFIDENTIAL", key="wm_text")
            size = st.slider("Size", 20, 160, 64, key="wm_size")
            color = st.color_picker("Colour", "#999999", key="wm_color")
            opacity = st.slider("Opacity", 0.05, 1.0, 0.25, key="wm_op")
            angle = st.slider("Angle", -90, 90, 45, key="wm_angle")
            fn = lambda d, pg: P.add_watermark(d, pg, text, size, color, opacity, angle)  # noqa: E731
            ready = bool(text.strip())
        else:
            fmt = st.text_input("Format", "Page {n} of {total}", key="pn_fmt",
                                help="{n} = page number, {total} = page count")
            pos = st.selectbox("Position", ["bottom-center", "bottom-right", "bottom-left",
                                            "top-center", "top-right", "top-left"], key="pn_pos")
            size = st.slider("Size", 6, 24, 10, key="pn_size")
            start = int(st.number_input("First number", 1, 9999, 1, key="pn_start"))
            fn = lambda d, pg: P.add_page_numbers(d, pg, fmt, pos, size, start)  # noqa: E731
            ready = bool(fmt.strip())
    with c2:
        if ready:
            _preview(cur, fn, pages)
    if st.button("Apply", type="primary", disabled=not (ready and pages), key="st_apply"):
        _push(state, fn(cur, pages))


def edit_tool() -> None:
    st.header(":material/edit_document: Edit PDF")
    st.write("Edit the PDF right on the page: retype existing text, add text, highlight, cover and place images. "
             "Plus page tools, watermarks and page numbers - all with undo. Works on any PDF, including one you just converted.")
    f = st.file_uploader("PDF file", type=["pdf"], key="edit_up")
    handoff = st.session_state.get("edit_handoff")
    if f:
        src_name, raw = f.name, f.getvalue()
    elif handoff:
        src_name, raw = handoff["name"], handoff["data"]
        i1, i2 = st.columns([5, 1], vertical_alignment="center")
        i1.info(f"Editing **{src_name}** from your last conversion. Upload another PDF above to "
                "work on a different file.", icon=":material/edit_document:")
        if i2.button("Close file", icon=":material/close:", width="stretch"):
            st.session_state.pop("edit_handoff", None)
            st.session_state.pop("edit", None)
            st.rerun()
    else:
        return
    key = f"{src_name}:{len(raw)}"
    state = st.session_state.get("edit")
    if not state or state["key"] != key:
        state = {"key": key, "name": src_name, "versions": [raw], "n": 0, "pages": [], "redo": []}
        st.session_state["edit"] = state
        st.session_state["ve_page"] = 1
    cur = state["versions"][-1]
    try:
        n = P.page_count(cur)
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't open this PDF: {e}")
        return

    if msg := st.session_state.pop("edit_msg", None):
        st.success(msg)

    tv, t1, t2, t3, t4, t5 = st.tabs([":material/edit_document: Visual editor", ":material/grid_view: Pages",
                                      ":material/add_photo_alternate: Add text / image",
                                      ":material/find_replace: Find & replace", ":material/border_color: Highlight",
                                      ":material/branding_watermark: Watermark & numbers"])
    with tv:
        _tab_visual(state, cur, n)
    with t1:
        _tab_pages(state, cur, n)
    with t2:
        _tab_add(state, cur, n)
    with t3:
        _tab_replace(state, cur, n)
    with t4:
        _tab_highlight(state, cur, n)
    with t5:
        _tab_stamp(state, cur, n)

    st.divider()
    a, a2, b, c, d = st.columns([1, 1, 1, 2, 2])
    changed = len(state["versions"]) > 1
    if a.button("Undo", icon=":material/undo:", disabled=not changed, width="stretch", key="ed_undo"):
        _undo(state)
    if a2.button("Redo", icon=":material/redo:", disabled=not state.get("redo"), width="stretch", key="ed_redo"):
        _redo(state)
    if b.button("Reset", icon=":material/restart_alt:", disabled=not changed, width="stretch",
                help="Go back to the original file"):
        state["versions"] = state["versions"][:1]
        state["pages"], state["redo"] = [], []
        state["n"] += 1
        st.rerun()
    c.caption(f"{n} page(s) · {len(state['versions']) - 1} change(s) · {session_store.human(len(cur))}")
    name = f"{src_name.rsplit('.', 1)[0]}_edited.pdf"
    d.download_button("Download edited PDF", cur, name, "application/pdf", type="primary",
                      icon=":material/download:",
                      on_click=session_store.add, args=("Edit PDF", [(name, cur)]),
                      width="stretch")
