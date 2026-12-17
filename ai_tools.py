"""
AI tools for PDF Converter Studio, powered by the Google Gemini API.

  1. Chat with your PDF      - chunking + Gemini embeddings + in-memory vector search + Gemini answer
  2. Summarise / Translate   - long-document aware, exports to DOCX / PDF / Markdown
  3. Smart table extraction  - pdfplumber first, Gemini vision on pages where it finds nothing

Core logic lives in plain functions (no Streamlit) so it can be tested; the render_*
functions at the bottom are the UI.
"""
from __future__ import annotations

import io
import json
import os
import re
import time
from collections.abc import Callable, Iterator

import fitz  # PyMuPDF
import numpy as np
import pandas as pd
import streamlit as st

try:
    from google import genai
    from google.genai import types
except ImportError:  # shown as a friendly message in the UI
    genai = None
    types = None

FALLBACK_GEN_MODEL = "gemini-flash-latest"
FALLBACK_EMB_MODEL = "gemini-embedding-001"

LANGUAGES = [
    "English", "Urdu", "Arabic", "Hindi", "Persian", "Turkish", "French", "German",
    "Spanish", "Portuguese", "Italian", "Russian", "Chinese (Simplified)", "Japanese",
    "Korean", "Indonesian", "Bengali",
]
RTL_LANGUAGES = {"Urdu", "Arabic", "Persian", "Hebrew"}


# --------------------------------------------------------------------------- #
# Gemini helpers
# --------------------------------------------------------------------------- #
_RETRYABLE = ("429", "500", "503", "unavailable", "overloaded", "resource_exhausted", "timeout")


def _retry(fn: Callable, tries: int = 3):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1 or not any(t in str(e).lower() for t in _RETRYABLE):
                raise
            time.sleep(2 * (2 ** i))


def generate(client, model: str, contents, system: str | None = None,
             temperature: float = 0.2, json_out: bool = False) -> str:
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        response_mime_type="application/json" if json_out else None,
    )
    resp = _retry(lambda: client.models.generate_content(model=model, contents=contents, config=cfg))
    return resp.text or ""


def stream_generate(client, model: str, contents, system: str | None = None,
                    temperature: float = 0.2) -> Iterator[str]:
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature)
    for chunk in client.models.generate_content_stream(model=model, contents=contents, config=cfg):
        if getattr(chunk, "text", None):
            yield chunk.text


def embed_texts(client, model: str, texts: list[str], task: str, batch: int = 50) -> np.ndarray:
    """Returns an (n, dim) array of L2-normalised embeddings."""
    vecs: list[list[float]] = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        res = _retry(lambda: client.models.embed_content(
            model=model, contents=part, config=types.EmbedContentConfig(task_type=task)))
        vecs += [e.values for e in res.embeddings]
    arr = np.asarray(vecs, dtype="float32")
    return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9)


def ocr_page(client, model: str, page: fitz.Page) -> str:
    png = page.get_pixmap(dpi=150).tobytes("png")
    return generate(
        client, model,
        [types.Part.from_bytes(data=png, mime_type="image/png"),
         "Transcribe all text on this page exactly as written, in reading order. "
         "Output plain text only, no commentary."],
        temperature=0.0,
    )


# --------------------------------------------------------------------------- #
# PDF text + chunking + retrieval
# --------------------------------------------------------------------------- #
def extract_pages(data: bytes, client=None, model: str | None = None,
                  ocr: bool = False, progress: Callable | None = None) -> tuple[list[tuple[int, str]], int]:
    """Returns ([(page_no, text)], number_of_pages_that_needed_OCR)."""
    doc = fitz.open(stream=data, filetype="pdf")
    pages, ocr_count = [], 0
    for i, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if len(text) < 20 and ocr and client is not None:
            text = ocr_page(client, model, page).strip()
            ocr_count += 1
        pages.append((i, text))
        if progress:
            progress(i / len(doc))
    return pages, ocr_count


def chunk_pages(pages: list[tuple[int, str]], source: str, size: int = 1200,
                overlap: int = 200) -> list[dict]:
    chunks = []
    for page_no, text in pages:
        text = re.sub(r"[ \t]+", " ", text)
        i = 0
        while i < len(text):
            piece = text[i:i + size].strip()
            if len(piece) >= 30:
                chunks.append({"source": source, "page": page_no, "text": piece})
            i += size - overlap
    return chunks


def retrieve(query_vec: np.ndarray, vecs: np.ndarray, k: int) -> list[int]:
    scores = vecs @ query_vec
    return list(np.argsort(-scores)[:k])


def standalone_question(client, model: str, q: str, history: list[dict]) -> str:
    """Rewrites a follow-up so it can be searched on its own. Falls back to the original question."""
    if not history:
        return q
    hist = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    try:
        out = generate(client, model,
                       "Rewrite the last question so it makes sense on its own. Keep its language. "
                       f"Return only the question.\n\n{hist}\n\nLast question: {q}")
    except Exception:  # noqa: BLE001  - a failed rewrite must not block the answer
        return q
    return out.strip() or q


def hybrid_retrieve(query: str, query_vec: np.ndarray, vecs: np.ndarray, chunks: list[dict], k: int) -> list[int]:
    """Embedding search and BM25 keyword search, merged with Reciprocal Rank Fusion."""
    if not chunks:
        return []
    docs = [re.findall(r"\w+", c["text"].lower()) for c in chunks]
    lengths = np.array([len(d) for d in docs], dtype=float)
    norm = 1.5 * (0.25 + 0.75 * lengths / (lengths.mean() or 1))
    bm25 = np.zeros(len(docs))
    for term in set(re.findall(r"\w+", query.lower())):
        tf = np.array([d.count(term) for d in docs], dtype=float)
        df = (tf > 0).sum()
        bm25 += np.log(1 + (len(docs) - df + 0.5) / (df + 0.5)) * tf * 2.5 / (tf + norm)

    score = np.zeros(len(docs))
    for rank, i in enumerate(np.argsort(-(vecs @ query_vec), kind="stable")):
        score[i] += 1 / (60 + rank)
    for rank, i in enumerate(np.argsort(-bm25, kind="stable")):
        if bm25[i] > 0:
            score[i] += 1 / (60 + rank)
    return [int(i) for i in np.argsort(-score, kind="stable")[:k]]


CHAT_SYSTEM = (
    "You answer questions about the user's PDF documents using ONLY the numbered context "
    "excerpts provided. Cite the source after each claim like [file.pdf p.3]. If the answer "
    "is not in the excerpts, say you could not find it in the document - do not guess. "
    "Reply in the language of the question."
)


def build_chat_prompt(question: str, excerpts: list[dict], history: list[dict]) -> str:
    ctx = "\n\n".join(
        f"[{i}] ({c['source']} p.{c['page']})\n{c['text']}" for i, c in enumerate(excerpts, 1))
    hist = "\n".join(f"{m['role'].title()}: {m['content']}" for m in history[-6:])
    return (f"Context excerpts:\n{ctx}\n\n"
            f"{'Conversation so far:' + chr(10) + hist + chr(10) + chr(10) if hist else ''}"
            f"Question: {question}")


# --------------------------------------------------------------------------- #
# Summarise / translate
# --------------------------------------------------------------------------- #
SUMMARY_STYLES = {
    "Short paragraph": "one concise paragraph (under 150 words)",
    "Bullet points": "8-12 clear bullet points covering the key ideas, facts and figures",
    "Executive summary": "an executive summary: purpose, key findings, conclusions, recommended actions",
    "Detailed with sections": "a detailed structured summary using markdown headings per major section",
}


def _blocks(pages: list[tuple[int, str]], max_chars: int) -> list[str]:
    blocks, cur, size = [], [], 0
    for n, t in pages:
        if not t:
            continue
        piece = f"[Page {n}]\n{t}"
        if cur and size + len(piece) > max_chars:
            blocks.append("\n\n".join(cur))
            cur, size = [], 0
        cur.append(piece)
        size += len(piece)
    if cur:
        blocks.append("\n\n".join(cur))
    return blocks


def summarise(client, model: str, pages, style: str, out_lang: str,
              progress: Callable | None = None) -> str:
    blocks = _blocks(pages, 80_000)
    if not blocks:
        raise ValueError("No text found in this PDF.")
    want = SUMMARY_STYLES[style]
    final_rules = (f"Write {want}. Output language: {out_lang}. Use markdown. "
                   "Be faithful to the document; do not invent facts.")
    if len(blocks) == 1:
        return generate(client, model, f"{final_rules}\n\nDOCUMENT:\n{blocks[0]}")
    partials = []
    for i, b in enumerate(blocks, 1):
        partials.append(generate(client, model,
                                 "Summarise this section of a longer document, keeping key facts, "
                                 f"figures and names.\n\n{b}"))
        if progress:
            progress(i / (len(blocks) + 1))
    combined = "\n\n".join(f"Section {i}:\n{p}" for i, p in enumerate(partials, 1))
    return generate(client, model, f"{final_rules}\n\nSECTION SUMMARIES:\n{combined}")


def translate(client, model: str, pages, target: str, progress: Callable | None = None) -> str:
    blocks = _blocks(pages, 6000)
    if not blocks:
        raise ValueError("No text found in this PDF.")
    out = []
    for i, b in enumerate(blocks, 1):
        out.append(generate(
            client, model,
            f"Translate the following text into {target}. Preserve headings, lists, numbers and "
            "paragraph structure using markdown. Remove the '[Page N]' markers. Output only the "
            f"translation, no commentary.\n\n{b}", temperature=0.1))
        if progress:
            progress(i / len(blocks))
    return "\n\n".join(out)


def markdown_to_docx(md: str, rtl: bool = False, title: str | None = None) -> bytes:
    from docx import Document
    from docx.oxml import OxmlElement

    doc = Document()
    if title:
        doc.add_heading(title, 0)

    def mark_rtl(par):
        if not rtl:
            return
        par._p.get_or_add_pPr().append(OxmlElement("w:bidi"))
        for r in par.runs:
            r._r.get_or_add_rPr().append(OxmlElement("w:rtl"))

    def add_runs(par, text):
        for part in re.split(r"(\*\*[^*]+\*\*)", text):
            if part.startswith("**") and part.endswith("**") and len(part) > 4:
                par.add_run(part[2:-2]).bold = True
            elif part:
                par.add_run(part)
        mark_rtl(par)

    for line in md.splitlines():
        s = line.strip()
        if not s:
            continue
        if m := re.match(r"^(#{1,4})\s+(.*)", s):
            par = doc.add_heading(m.group(2).replace("**", ""), min(len(m.group(1)), 4))
            mark_rtl(par)
        elif m := re.match(r"^[-*•]\s+(.*)", s):
            add_runs(doc.add_paragraph(style="List Bullet"), m.group(1))
        elif m := re.match(r"^\d+[.)]\s+(.*)", s):
            add_runs(doc.add_paragraph(style="List Number"), m.group(1))
        else:
            add_runs(doc.add_paragraph(), s)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Smart table extraction
# --------------------------------------------------------------------------- #
TABLE_PROMPT = (
    "Extract EVERY table visible on this page. Return JSON only, in exactly this shape:\n"
    '{"tables": [{"title": "short title or empty", "headers": ["col1", "col2"], '
    '"rows": [["cell", "cell"], ["cell", "cell"]]}]}\n'
    "Rules: keep the original cell text and number formatting, keep rows aligned with the "
    "headers, use empty strings for blank cells, merge multi-line cells into one line. "
    'If the page has no table return {"tables": []}.'
)


def parse_json(txt: str):
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip(), flags=re.M).strip()
    return json.loads(txt)


def rows_to_df(headers: list, rows: list) -> pd.DataFrame | None:
    rows = [[("" if c is None else str(c)).strip() for c in r] for r in rows]
    width = max([len(headers)] + [len(r) for r in rows]) if (headers or rows) else 0
    if not rows or width == 0:
        return None
    headers = [str(h).strip() for h in headers] + [""] * (width - len(headers))
    seen: dict[str, int] = {}
    cols = []
    for i, h in enumerate(headers):  # unique, non-empty column names
        h = h or f"Col {i + 1}"
        seen[h] = seen.get(h, 0) + 1
        cols.append(h if seen[h] == 1 else f"{h} ({seen[h]})")
    body = [r + [""] * (width - len(r)) for r in rows]
    df = pd.DataFrame(body, columns=cols)
    for c in df.columns:  # numbers become real numbers when every non-empty cell parses
        try:
            nonempty = df[c] != ""
            conv = pd.to_numeric(df.loc[nonempty, c].str.replace(",", ""))
            df[c] = df[c].astype(object)
            df.loc[nonempty, c] = conv
        except (ValueError, AttributeError):
            pass
    return df


def ai_page_tables(client, model: str, page: fitz.Page) -> list[tuple[str, pd.DataFrame]]:
    png = page.get_pixmap(dpi=170).tobytes("png")
    raw = generate(client, model,
                   [types.Part.from_bytes(data=png, mime_type="image/png"), TABLE_PROMPT],
                   temperature=0.0, json_out=True)
    data = parse_json(raw)
    items = data.get("tables", []) if isinstance(data, dict) else data
    out = []
    for t in items:
        df = rows_to_df(t.get("headers", []), t.get("rows", []))
        if df is not None:
            out.append((t.get("title") or "", df))
    return out


def plumber_page_tables(pl_page) -> list[pd.DataFrame]:
    out = []
    for t in pl_page.extract_tables():
        rows = [[(c or "").strip() for c in r] for r in t if any(c for c in r)]
        if len(rows) >= 2:
            df = rows_to_df(rows[0], rows[1:])
            if df is not None:
                out.append(df)
    return out


def parse_page_range(spec: str, n: int) -> list[int]:
    spec = spec.strip()
    if not spec:
        return list(range(1, n + 1))
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            pages.update(range(int(a), int(b) + 1))
        elif part:
            pages.add(int(part))
    return sorted(p for p in pages if 1 <= p <= n)


def tables_to_xlsx(tables: list[dict], layout: str) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        if layout == "One sheet per table":
            used: set[str] = set()
            for t in tables:
                name = re.sub(r"[\\/*?:\[\]]", "", t["name"])[:31] or "Table"
                base, k = name, 2
                while name in used:
                    name = f"{base[:28]}_{k}"
                    k += 1
                used.add(name)
                t["df"].to_excel(xw, sheet_name=name, index=False)
        else:
            row = 0
            for t in tables:
                pd.DataFrame([[t["name"]]]).to_excel(
                    xw, sheet_name="All tables", startrow=row, index=False, header=False)
                t["df"].to_excel(xw, sheet_name="All tables", startrow=row + 1, index=False)
                row += len(t["df"]) + 4
        for ws in xw.book.worksheets:
            for col in ws.columns:
                w = max((len(str(c.value)) for c in col if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(w + 2, 50)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Streamlit UI
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=3600, show_spinner=False)
def _list_models(api_key: str) -> tuple[list[str], list[str]]:
    client = genai.Client(api_key=api_key)
    gen, emb = set(), set()
    for m in client.models.list():
        name = (m.name or "").replace("models/", "")
        actions = m.supported_actions or []
        if "generateContent" in actions and name.startswith("gemini"):
            gen.add(name)
        if "embedContent" in actions:
            emb.add(name)
    return sorted(gen, reverse=True), sorted(emb, reverse=True)


def _default_gen(models: list[str]) -> int:
    if FALLBACK_GEN_MODEL in models:
        return models.index(FALLBACK_GEN_MODEL)
    bad = ("lite", "image", "tts", "live", "audio", "robotics", "computer", "embedding")
    for i, m in enumerate(models):
        if "flash" in m and not any(b in m for b in bad):
            return i
    return 0


def _secret_key() -> str:
    """The Gemini key lives on the server only: .streamlit/secrets.toml or an environment variable.
    It is never typed into, shown in, or sent to the browser."""
    try:
        v = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:  # no secrets file
        v = ""
    return str(v or os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()


def key_configured() -> bool:
    return bool(_secret_key())


NO_KEY_HELP = ("The Gemini API key is not configured on the server. Add `GEMINI_API_KEY` to "
               "`.streamlit/secrets.toml` (or set it as an environment variable) and restart the app.")


def gemini_settings() -> dict | None:
    """Builds the Gemini client from the server-side key. Returns {client, gen, emb} or None."""
    if genai is None:
        st.error("The `google-genai` package is missing. Run `pip install google-genai`.")
        return None
    key = _secret_key()
    if not key:
        return None
    try:
        gen_models, emb_models = _list_models(key)
    except Exception as e:  # noqa: BLE001
        st.warning(f"Couldn't list models ({str(e)[:120]}). Using defaults.")
        gen_models, emb_models = [], []
    gen_models = gen_models or [FALLBACK_GEN_MODEL]
    emb_models = emb_models or [FALLBACK_EMB_MODEL]
    with st.expander(":material/tune: Model settings"):
        gen = st.selectbox("Model", gen_models, index=_default_gen(gen_models), key="gemini_model")
        emb_idx = emb_models.index(FALLBACK_EMB_MODEL) if FALLBACK_EMB_MODEL in emb_models else 0
        emb = st.selectbox("Embedding model", emb_models, index=emb_idx, key="gemini_emb_model")
    return {"client": genai.Client(api_key=key), "gen": gen, "emb": emb}


def _need_key(cfg):
    if cfg is None:
        st.error(NO_KEY_HELP, icon=":material/key_off:")
        st.stop()


def render_chat(cfg: dict):
    st.write("Upload one or more PDFs, build the index, then ask questions. Answers cite file and page.")
    files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True, key="chat_up")
    c1, c2 = st.columns(2)
    ocr = c1.checkbox("Use Gemini OCR for pages without text (scans)", value=True)
    top_k = c2.slider("Passages retrieved per question", 3, 12, 6)
    sig = (cfg["emb"], tuple((f.name, f.size) for f in files or []))

    if st.button("Build index", type="primary", disabled=not files):
        try:
            chunks, ocr_total = [], 0
            bar = st.progress(0.0, text="Reading PDFs…")
            for fi, f in enumerate(files):
                pages, n_ocr = extract_pages(
                    f.getvalue(), cfg["client"], cfg["gen"], ocr,
                    lambda p, fi=fi: bar.progress((fi + p * 0.5) / len(files), text=f"Reading {f.name}…"))
                ocr_total += n_ocr
                chunks += chunk_pages(pages, f.name)
            if not chunks:
                bar.empty()
                st.error("No readable text found. Tick the OCR option for scanned PDFs.")
            else:
                bar.progress(0.6, text=f"Embedding {len(chunks)} passages…")
                vecs = embed_texts(cfg["client"], cfg["emb"], [c["text"] for c in chunks],
                                   "RETRIEVAL_DOCUMENT")
                st.session_state["rag"] = {"chunks": chunks, "vecs": vecs, "sig": sig}
                st.session_state["chat"] = []
                bar.empty()
                st.success(f"Indexed {len(chunks)} passages from {len(files)} file(s)"
                           + (f" ({ocr_total} page(s) OCR'd)." if ocr_total else "."))
        except Exception as e:  # noqa: BLE001
            st.error(f"Indexing failed: {e}")

    rag = st.session_state.get("rag")
    if rag and rag["sig"] != sig:
        st.warning("The files or embedding model changed since the index was built - click **Build index** again.")
    history = st.session_state.setdefault("chat", [])

    for m in history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander("Sources"):
                    for s in m["sources"]:
                        st.caption(f"**{s['source']} · p.{s['page']}**")
                        st.write(s["text"][:400] + ("…" if len(s["text"]) > 400 else ""))

    if history and st.button("Clear chat"):
        st.session_state["chat"] = []
        st.rerun()

    q = st.chat_input("Ask something about your PDFs…", disabled=not rag)
    if q and rag and rag["sig"][0] != cfg["emb"]:
        st.error("The embedding model changed - click **Build index** again.")
    elif q and rag:
        with st.chat_message("user"):
            st.markdown(q)
        try:
            search_q = standalone_question(cfg["client"], cfg["gen"], q, history)
            qv = embed_texts(cfg["client"], cfg["emb"], [search_q], "RETRIEVAL_QUERY")[0]
            idx = hybrid_retrieve(search_q, qv, rag["vecs"], rag["chunks"], top_k)
            excerpts = [rag["chunks"][i] for i in idx]
            prompt = build_chat_prompt(q, excerpts, history)
            with st.chat_message("assistant"):
                answer = st.write_stream(
                    stream_generate(cfg["client"], cfg["gen"], prompt, system=CHAT_SYSTEM))
                with st.expander("Sources"):
                    for s in excerpts:
                        st.caption(f"**{s['source']} · p.{s['page']}**")
                        st.write(s["text"][:400] + ("…" if len(s["text"]) > 400 else ""))
            history += [{"role": "user", "content": q},
                        {"role": "assistant", "content": answer, "sources": excerpts}]
        except Exception as e:  # noqa: BLE001
            st.error(f"Couldn't get an answer: {e}")


def render_summarize(cfg: dict, to_pdf: Callable):
    st.write("Summarise a PDF or translate it, then export the result as Word, PDF or Markdown.")
    f = st.file_uploader("PDF file", type=["pdf"], key="sum_up")
    mode = st.radio("Task", ["Summarise", "Translate"], horizontal=True)
    c1, c2 = st.columns(2)
    if mode == "Summarise":
        style = c1.selectbox("Style", list(SUMMARY_STYLES))
        lang = c2.selectbox("Output language", LANGUAGES, index=0)
    else:
        lang = c1.selectbox("Translate into", LANGUAGES, index=1)
        style = None
    ocr = st.checkbox("Use Gemini OCR for pages without text (scans)", value=True)

    if st.button("Run", type="primary", disabled=not f):
        try:
            bar = st.progress(0.0, text="Reading PDF…")
            pages, n_ocr = extract_pages(f.getvalue(), cfg["client"], cfg["gen"], ocr,
                                         lambda p: bar.progress(p * 0.2, text="Reading PDF…"))
            cb = lambda p: bar.progress(0.2 + 0.8 * p, text="Working with Gemini…")  # noqa: E731
            if mode == "Summarise":
                text = summarise(cfg["client"], cfg["gen"], pages, style, lang, cb)
            else:
                text = translate(cfg["client"], cfg["gen"], pages, lang, cb)
            bar.empty()
            stem = f.name.rsplit(".", 1)[0]
            st.session_state["sum_out"] = {
                "text": text, "stem": f"{stem}_{'summary' if mode == 'Summarise' else lang.split()[0].lower()}",
                "rtl": lang in RTL_LANGUAGES, "pdf": None,
                "title": f"{'Summary' if mode == 'Summarise' else 'Translation'} - {stem}",
            }
            if n_ocr:
                st.info(f"{n_ocr} page(s) had no text layer and were read with Gemini OCR.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Failed: {e}")

    out = st.session_state.get("sum_out")
    if out:
        st.divider()
        with st.container(border=True):
            st.markdown(out["text"])
        docx_bytes = markdown_to_docx(out["text"], out["rtl"], out["title"])
        d1, d2, d3 = st.columns(3)
        d1.download_button("Word (.docx)", docx_bytes, f"{out['stem']}.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           icon=":material/download:")
        d2.download_button("Markdown", out["text"], f"{out['stem']}.md", "text/markdown",
                           icon=":material/download:")
        if d3.button("Create PDF", icon=":material/picture_as_pdf:"):
            try:
                with st.spinner("Rendering PDF…"):
                    out["pdf"] = to_pdf(f"{out['stem']}.docx", docx_bytes)[0][1]
            except Exception as e:  # noqa: BLE001
                st.error(f"PDF export needs LibreOffice: {e}")
        if out.get("pdf"):
            d3.download_button("Download PDF", out["pdf"], f"{out['stem']}.pdf", "application/pdf",
                               icon=":material/download:")


def render_tables(cfg: dict):
    import pdfplumber

    st.write("Tables are first read with pdfplumber (fast, free). Pages where it finds none can be "
             "sent to Gemini as an image - handy for scanned pages and borderless tables.")
    f = st.file_uploader("PDF file", type=["pdf"], key="tab_up")
    c1, c2 = st.columns(2)
    mode = c1.radio("Mode", ["Hybrid (AI only where pdfplumber finds nothing)",
                             "AI on every selected page"])
    pages_spec = c2.text_input("Pages (blank = all)", placeholder="e.g. 1-3, 7")
    layout = st.radio("Excel layout", ["One sheet per table", "All tables on one sheet"], horizontal=True)

    if st.button("Extract tables", type="primary", disabled=not f):
        try:
            data = f.getvalue()
            doc = fitz.open(stream=data, filetype="pdf")
            page_nos = parse_page_range(pages_spec, len(doc))
            if not page_nos:
                st.error("That page range is outside the document.")
                st.stop()
            found: list[dict] = []
            ai_pages, errors = 0, []
            bar = st.progress(0.0)
            with pdfplumber.open(io.BytesIO(data)) as pl:
                for i, pn in enumerate(page_nos, 1):
                    bar.progress((i - 1) / len(page_nos), text=f"Page {pn} ({i}/{len(page_nos)})")
                    local = [] if mode.startswith("AI on") else plumber_page_tables(pl.pages[pn - 1])
                    for k, df in enumerate(local, 1):
                        found.append({"name": f"P{pn}_T{k}", "df": df, "source": "pdfplumber", "page": pn})
                    if not local:
                        try:
                            ai_pages += 1
                            for k, (title, df) in enumerate(ai_page_tables(cfg["client"], cfg["gen"], doc[pn - 1]), 1):
                                found.append({"name": f"P{pn}_T{k}" + (f" {title}" if title else ""),
                                              "df": df, "source": "Gemini", "page": pn})
                        except Exception as e:  # noqa: BLE001
                            errors.append(f"page {pn}: {str(e)[:150]}")
            bar.empty()
            st.session_state["tab_out"] = {"tables": found, "stem": f.name.rsplit(".", 1)[0],
                                           "ai_pages": ai_pages}
            for e in errors:
                st.warning(f"Gemini failed on {e}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Extraction failed: {e}")

    out = st.session_state.get("tab_out")
    if out:
        tables = out["tables"]
        if not tables:
            st.warning("No tables found.")
            return
        n_ai = sum(t["source"] == "Gemini" for t in tables)
        st.success(f"{len(tables)} table(s) found - {len(tables) - n_ai} by pdfplumber, {n_ai} by Gemini "
                   f"({out['ai_pages']} page(s) sent to the model).")
        st.download_button("Download Excel", tables_to_xlsx([dict(t) for t in tables], layout),
                           f"{out['stem']}_tables.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           type="primary", icon=":material/download:")
        for t in tables:
            with st.expander(f"{t['name']} · page {t['page']} · {t['source']}", expanded=len(tables) <= 3):
                st.dataframe(t["df"], width="stretch")


AI_TOOLS = {
    "chat": dict(title="Chat with PDF", icon="forum",
                 desc="Ask questions about one or more PDFs. Answers cite file and page."),
    "summarize": dict(title="Summarise / Translate", icon="translate",
                      desc="Summarise or translate a PDF and export it as Word, PDF or Markdown."),
    "tables": dict(title="Smart table extraction", icon="table_view",
                   desc="Pull tables out of PDFs - including scans and borderless tables."),
    "extract": dict(title="Extract data to JSON / Excel", icon="data_object",
                    desc="Pull chosen fields out of invoices, receipts, CVs and certificates into a table, with a check for made-up values."),
    "compare": dict(title="Compare two PDFs", icon="compare",
                    desc="See exactly what changed between two versions, with marked-up copies. An AI summary is optional."),
    "report": dict(title="Report to Excel", icon="table_chart",
                   desc="Describe the sheet you want from your reports, such as dashboard vs real idle time."),
    "quiz": dict(title="Quiz & flashcards", icon="quiz",
                 desc="Turn notes or a chapter into a quiz and flashcards. Export to Anki or Markdown."),
}


def render(tool: str, to_pdf: Callable):
    """Entry point used by app.py. `tool` is a key of AI_TOOLS."""
    meta = AI_TOOLS[tool]
    st.header(f":material/{meta['icon']}: {meta['title']}")
    cfg = gemini_settings()
    if tool == "compare":              # the comparison itself is local; the key is only needed for the AI summary
        import ai_more
        return ai_more.render_compare(cfg)
    _need_key(cfg)
    if tool in ("extract", "quiz"):
        import ai_more
        return ai_more.render(tool, cfg)
    if tool == "report":
        import reports
        return reports.render_report(cfg)
    if tool == "chat":
        render_chat(cfg)
    elif tool == "summarize":
        render_summarize(cfg, to_pdf)
    else:
        render_tables(cfg)
