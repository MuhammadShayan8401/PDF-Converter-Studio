"""
More AI features:
  * rewrite_text      - fix grammar / shorten / formal / rephrase (used by the visual editor)
  * extract_structured - pull chosen fields out of invoices, receipts, CVs... as JSON / Excel, with a grounding check
  * compare_pdfs      - local word-level diff of two PDFs (+ marked-up copies and an optional AI summary)
  * make_quiz         - multiple-choice quiz + flashcards from a PDF (Anki CSV / Markdown export)
The logic takes a `generate` callable so it is testable without the network; the render_* functions are the Streamlit UI.
"""
from __future__ import annotations

import csv
import difflib
import io
import json
import random
import re
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd

import ai_tools as AI
import pdf_tools as P


def _gen(generate):
    return generate or AI.generate


# --------------------------------------------------------------------------- #
# Rewrite helper (visual editor)
# --------------------------------------------------------------------------- #
REWRITE_MODES = {
    "grammar": "Fix spelling, grammar and punctuation. Change as little else as possible; keep the wording and tone.",
    "shorten": "Make the text noticeably shorter while keeping every key fact and the meaning.",
    "formal": "Rewrite in a more formal, professional tone. Keep the meaning and all facts.",
    "rephrase": "Rephrase the text with different wording and sentence structure. Keep the meaning and all facts.",
}
REWRITE_SYSTEM = (
    "You are a careful text-editing assistant inside a PDF editor. Reply with ONLY the edited text: no quotes, no "
    "explanations, no markdown. Keep the language of the input. Never change numbers, dates, names, codes or "
    "identifiers (for example 2023F-BSE-081). If the text is already fine, return it unchanged."
)


def rewrite_text(client, model: str, text: str, mode: str, generate=None) -> str:
    if mode not in REWRITE_MODES:
        raise ValueError("Unknown rewrite mode")
    text = text.strip()
    if not text:
        raise ValueError("Nothing to rewrite")
    out = _gen(generate)(client, model, f"{REWRITE_MODES[mode]}\n\nTEXT:\n{text}", system=REWRITE_SYSTEM, temperature=0.2)
    out = re.sub(r"^```[a-z]*\s*|\s*```$", "", out.strip())
    if len(out) > 1 and out[0] == out[-1] and out[0] in "\"'\u201c" and out[0] not in text[:1]:
        out = out[1:-1]
    out = out.strip()
    if not out:
        raise ValueError("The AI returned an empty answer")
    if "\n" not in text:
        out = " ".join(out.split())
    return out


def quick_client():
    """(client, model) for background helpers that must not draw UI, or None when no key is configured."""
    if AI.genai is None:
        return None
    key = AI._secret_key()
    if not key:
        return None
    import streamlit as st
    return AI.genai.Client(api_key=key), st.session_state.get("gemini_model") or AI.FALLBACK_GEN_MODEL


# --------------------------------------------------------------------------- #
# Structured data extraction
# --------------------------------------------------------------------------- #
TEMPLATES = {
    "Invoice": ["Vendor name", "Invoice number", "Invoice date", "Due date", "Currency", "Subtotal", "Tax", "Total",
                "Line items (description, quantity, unit price, amount)"],
    "Receipt": ["Merchant", "Date", "Time", "Payment method", "Subtotal", "Tax", "Total",
                "Items (name, quantity, price)"],
    "Resume / CV": ["Full name", "Email", "Phone", "Location", "Summary", "Skills", "Education (degree, institution, years)",
                    "Experience (title, company, dates)"],
    "ID / Admit card / Certificate": ["Name", "ID or registration number", "Issuing organisation", "Issue date",
                                      "Expiry or exam date", "Course or program"],
    "Contract": ["Parties", "Effective date", "Term", "Payment terms", "Termination clause", "Governing law"],
    "Custom": [],
}
EXTRACT_SYSTEM = (
    "You extract structured data from documents. Use ONLY information that is present in the document; never guess "
    "or calculate. If a field is not present return null. Keep values exactly as written (dates, amounts, currency "
    "symbols). For fields that describe a list of things (marked with items in brackets) return an array of objects."
)


def doc_content(data: bytes, max_pages: int = 15, max_chars: int = 60000):
    """('text', str) for PDFs with a text layer, otherwise ('images', [png bytes]) for scans."""
    doc = P._open(data)
    parts, total = [], 0
    for i, page in enumerate(doc, 1):
        if i > max_pages:
            break
        t = page.get_text("text", sort=True).strip()
        parts.append(f"[Page {i}]\n{t}")
        total += len(t)
    if total >= 30:          # a scan has (almost) no text layer
        return "text", "\n\n".join(parts)[:max_chars]
    return "images", [doc[i].get_pixmap(dpi=110).tobytes("png") for i in range(min(len(doc), 6))]


def _norm(s: str) -> str:
    return re.sub(r"[\s,]+", "", s.lower())


def grounded(value, source: str) -> bool:
    """True when a scalar value can be found in the source text (ignoring spaces, case and thousands commas)."""
    if value is None or value == "":
        return True
    if isinstance(value, (list, dict)):
        return all(grounded(v, source) for v in (value.values() if isinstance(value, dict) else value))
    v, src = _norm(str(value)), _norm(source)
    if v in src:
        return True
    digits = re.sub(r"\D", "", str(value))
    return bool(digits) and len(digits) >= 3 and digits in re.sub(r"\D", "", source)


def extract_structured(client, model: str, data: bytes, fields: list[str], generate=None, types_mod=None) -> dict:
    """Returns {'values': {field: value}, 'ungrounded': [field...], 'source': 'text'|'images'}."""
    fields = [f.strip() for f in fields if f.strip()]
    if not fields:
        raise ValueError("Add at least one field to extract.")
    kind, content = doc_content(data)
    prompt = ("Extract these fields and return ONE JSON object whose keys are exactly these names, in this order:\n"
              + json.dumps(fields, ensure_ascii=False))
    if kind == "text":
        contents = f"{prompt}\n\nDOCUMENT:\n{content}"
        source_text = content
    else:
        t = types_mod or __import__("google.genai", fromlist=["types"]).types
        contents = [t.Part.from_bytes(data=png, mime_type="image/png") for png in content] + [prompt]
        source_text = ""
    raw = _gen(generate)(client, model, contents, system=EXTRACT_SYSTEM, temperature=0.0, json_out=True)
    obj = AI.parse_json(raw)
    if isinstance(obj, list) and obj:
        obj = obj[0]
    if not isinstance(obj, dict):
        raise ValueError("The AI didn't return a JSON object.")
    values = {f: obj.get(f) for f in fields}
    bad = [f for f, v in values.items() if source_text and not grounded(v, source_text)]
    return {"values": values, "ungrounded": bad, "source": kind}


def flatten(v) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return "; ".join(flatten(x) for x in v)
    if isinstance(v, dict):
        return ", ".join(f"{k}: {flatten(x)}" for k, x in v.items())
    return str(v)


def results_frame(rows: list[dict], fields: list[str]) -> pd.DataFrame:
    recs = []
    for r in rows:
        rec = {"File": r["file"]}
        rec.update({f: flatten(r["values"].get(f)) for f in fields})
        recs.append(rec)
    return pd.DataFrame(recs)


def results_xlsx(rows: list[dict], fields: list[str]) -> bytes:
    """Summary sheet (one row per document) + one extra sheet per list-valued field."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        results_frame(rows, fields).to_excel(xw, sheet_name="Summary", index=False)
        used = {"Summary"}
        for f in fields:
            recs = []
            for r in rows:
                v = r["values"].get(f)
                if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                    recs += [{"File": r["file"], **{k: flatten(x) for k, x in item.items()}} for item in v]
            if recs:
                name = re.sub(r"[\[\]:*?/\\]", "", f.split("(")[0].strip())[:28] or "List"
                while name in used:
                    name = name[:26] + "_2"
                used.add(name)
                pd.DataFrame(recs).to_excel(xw, sheet_name=name, index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, max(len(str(c.value or "")) for c in col) + 2))
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Compare two PDFs
# --------------------------------------------------------------------------- #
def _lines(data: bytes) -> list[tuple[int, str]]:
    out = []
    for pno, page in enumerate(P._open(data), 1):
        for ln in page.get_text("text", sort=True).splitlines():
            ln = " ".join(ln.split())
            if ln:
                out.append((pno, ln))
    return out


def compare_pdfs(a: bytes, b: bytes, ignore_case: bool = False, ignore_numbers: bool = False) -> dict:
    """Line-level alignment, then a word-level diff inside changed blocks.
    Returns {'changes': [{kind, page_a, page_b, old, new}], 'stats': {...}}."""
    la, lb = _lines(a), _lines(b)
    key = lambda s: (s.lower() if ignore_case else s) if not ignore_numbers else re.sub(r"\d+", "#", s.lower() if ignore_case else s)  # noqa: E731
    sm = difflib.SequenceMatcher(None, [key(t) for _, t in la], [key(t) for _, t in lb], autojunk=False)
    changes: list[dict] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        old = " ".join(t for _, t in la[i1:i2])
        new = " ".join(t for _, t in lb[j1:j2])
        pa = la[i1][0] if i1 < len(la) else (la[-1][0] if la else 1)
        pb = lb[j1][0] if j1 < len(lb) else (lb[-1][0] if lb else 1)
        if tag == "delete":
            changes.append({"kind": "removed", "page_a": pa, "page_b": pb, "old": old, "new": ""})
        elif tag == "insert":
            changes.append({"kind": "added", "page_a": pa, "page_b": pb, "old": "", "new": new})
        else:
            wa, wb = old.split(), new.split()
            wm = difflib.SequenceMatcher(None, [key(w) for w in wa], [key(w) for w in wb], autojunk=False)
            for t2, a1, a2, b1, b2 in wm.get_opcodes():
                if t2 == "equal":
                    continue
                o, n = " ".join(wa[a1:a2]), " ".join(wb[b1:b2])
                changes.append({"kind": "changed" if o and n else ("removed" if o else "added"),
                                "page_a": pa, "page_b": pb, "old": o, "new": n})
    words = lambda lines: sum(len(t.split()) for _, t in lines)  # noqa: E731
    stats = {"pages_a": P.page_count(a), "pages_b": P.page_count(b), "words_a": words(la), "words_b": words(lb),
             "added": sum(1 for c in changes if c["kind"] == "added"), "removed": sum(1 for c in changes if c["kind"] == "removed"),
             "changed": sum(1 for c in changes if c["kind"] == "changed"),
             "similarity": round(100 * sm.ratio(), 1)}
    return {"changes": changes, "stats": stats}


def mark_changes(data: bytes, marks: list[tuple[int, str]], kind: str) -> bytes:
    """Highlight (kind='new', green) or strike out (kind='old', red) fragments. Long fragments are searched in pieces."""
    doc = P._open(data)
    for pno, text in marks:
        if not text or pno < 1 or pno > len(doc):
            continue
        page, words = doc[pno - 1], text.split()
        for i in range(0, len(words), 6):
            frag = " ".join(words[i:i + 6])
            for q in page.search_for(frag, quads=True)[:3]:
                ann = page.add_highlight_annot(q) if kind == "new" else page.add_strikeout_annot(q)
                ann.set_colors(stroke=(0.2, 0.75, 0.3) if kind == "new" else (0.9, 0.15, 0.15))
                ann.update()
    return doc.tobytes(garbage=3, deflate=True)


def summarize_changes(client, model: str, changes: list[dict], generate=None) -> str:
    lines = []
    for c in changes[:80]:
        lines.append(f"- {c['kind']} (old p.{c['page_a']}, new p.{c['page_b']}): "
                     f"OLD: {c['old'][:200] or '-'} | NEW: {c['new'][:200] or '-'}")
    prompt = ("These are the differences between an OLD and a NEW version of a document. Summarise what changed in plain "
              "English as at most 8 short bullet points, most important first. Mention page numbers. Group trivial "
              "wording or formatting changes into one bullet. Do not invent changes.\n\n" + "\n".join(lines))
    return _gen(generate)(client, model, prompt, temperature=0.2).strip()


# --------------------------------------------------------------------------- #
# Quiz & flashcards
# --------------------------------------------------------------------------- #
QUIZ_SYSTEM = (
    "You write study material from a document. Use ONLY facts stated in the document. Questions must be clear and "
    "self-contained (never say 'according to the text'). Each multiple-choice question has exactly 4 options with one "
    "correct answer and three plausible wrong answers of similar length. Return JSON only."
)


def sample_text(data: bytes, max_chars: int = 45000) -> tuple[str, int]:
    """Text spread evenly over all pages so long documents are covered end to end."""
    doc = P._open(data)
    texts = [(i, p.get_text("text", sort=True).strip()) for i, p in enumerate(doc, 1)]
    texts = [(i, t) for i, t in texts if t]
    if not texts:
        return "", 0
    per = max(600, max_chars // len(texts))
    return "\n\n".join(f"[Page {i}]\n{t[:per]}" for i, t in texts)[:max_chars], len(texts)


def make_quiz(client, model: str, text: str, n_mcq: int = 8, n_cards: int = 10, difficulty: str = "Medium",
              language: str = "the document's language", generate=None, seed: int | None = None) -> dict:
    prompt = (f"Create {n_mcq} multiple-choice questions and {n_cards} flashcards. Difficulty: {difficulty}. "
              f"Write in {language}.\nJSON shape: {{\"title\": str, \"questions\": [{{\"q\": str, \"options\": [4 strings], "
              f"\"answer\": 0-3 index of the correct option, \"explanation\": str, \"page\": int or null}}], "
              f"\"flashcards\": [{{\"front\": str, \"back\": str}}]}}\n\nDOCUMENT:\n{text}")
    obj = AI.parse_json(_gen(generate)(client, model, prompt, system=QUIZ_SYSTEM, temperature=0.4, json_out=True))
    rng = random.Random(seed)
    questions, seen = [], set()
    for q in obj.get("questions", []) if isinstance(obj, dict) else []:
        try:
            opts = [str(o).strip() for o in q["options"]]
            ans = int(q["answer"])
            if len(opts) != 4 or len(set(opts)) != 4 or not 0 <= ans < 4 or not str(q["q"]).strip():
                continue
        except (KeyError, TypeError, ValueError):
            continue
        if q["q"].strip().lower() in seen:
            continue
        seen.add(q["q"].strip().lower())
        order = list(range(4)); rng.shuffle(order)            # models like putting the answer in the same slot
        questions.append({"q": q["q"].strip(), "options": [opts[i] for i in order], "answer": order.index(ans),
                          "explanation": str(q.get("explanation", "")).strip(), "page": q.get("page")})
    cards = [{"front": str(c["front"]).strip(), "back": str(c["back"]).strip()}
             for c in (obj.get("flashcards", []) if isinstance(obj, dict) else [])
             if isinstance(c, dict) and str(c.get("front", "")).strip() and str(c.get("back", "")).strip()]
    if not questions and not cards:
        raise ValueError("The AI didn't return any usable questions. Try again or use a document with more text.")
    return {"title": (obj.get("title") if isinstance(obj, dict) else None) or "Quiz", "questions": questions, "flashcards": cards}


def quiz_markdown(quiz: dict) -> str:
    out = [f"# {quiz['title']}", ""]
    for i, q in enumerate(quiz["questions"], 1):
        out.append(f"**{i}. {q['q']}**")
        out += [f"   {chr(65 + k)}. {o}" for k, o in enumerate(q["options"])]
        out.append("")
    if quiz["questions"]:
        out += ["## Answer key", ""]
        for i, q in enumerate(quiz["questions"], 1):
            out.append(f"{i}. **{chr(65 + q['answer'])}** - {q['explanation']}" + (f" (p.{q['page']})" if q.get("page") else ""))
        out.append("")
    if quiz["flashcards"]:
        out += ["## Flashcards", ""]
        out += [f"- **{c['front']}** - {c['back']}" for c in quiz["flashcards"]]
    return "\n".join(out) + "\n"


def anki_csv(quiz: dict) -> str:
    """Tab-separated front/back, importable in Anki (File > Import)."""
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    for c in quiz["flashcards"]:
        w.writerow([c["front"], c["back"]])
    for q in quiz["questions"]:
        opts = "<br>".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(q["options"]))
        w.writerow([f"{q['q']}<br><br>{opts}", f"{chr(65 + q['answer'])}. {q['options'][q['answer']]}<br><br>{q['explanation']}"])
    return buf.getvalue()


# =========================================================================== #
# Streamlit UI
# =========================================================================== #
def render(tool: str, cfg, to_pdf=None):
    import streamlit as st  # noqa: F401
    {"extract": render_extract, "compare": render_compare, "quiz": render_quiz}[tool](cfg)


def render_extract(cfg: dict):
    import streamlit as st
    import session_store

    st.write("Pull specific fields out of invoices, receipts, CVs, certificates and more - into a table, JSON or Excel. "
             "Values that can't be found in the document text are flagged so you can double-check them.")
    files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True, key="ex_up")
    kind = st.selectbox("Document type", list(TEMPLATES), key="ex_kind")
    default = "\n".join(TEMPLATES[kind])
    fields_txt = st.text_area("Fields to extract (one per line)", default, height=190, key=f"ex_fields_{kind}",
                              help="Put list-like fields in the form 'Items (name, quantity, price)'.")
    fields = [f.strip() for f in fields_txt.splitlines() if f.strip()]
    if st.button("Extract data", type="primary", icon=":material/data_object:", disabled=not (files and fields), key="ex_go"):
        rows, bar = [], st.progress(0.0)
        for i, f in enumerate(files, 1):
            bar.progress((i - 1) / len(files), text=f"Reading {f.name} ({i}/{len(files)})")
            try:
                r = extract_structured(cfg["client"], cfg["gen"], f.getvalue(), fields)
                rows.append({"file": f.name, **r})
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: {e}")
        bar.empty()
        st.session_state["ex_res"] = {"rows": rows, "fields": fields}
    res = st.session_state.get("ex_res")
    if not res or not res["rows"]:
        return
    df = results_frame(res["rows"], res["fields"])
    st.dataframe(df, width="stretch", hide_index=True)
    flagged = [(r["file"], f) for r in res["rows"] for f in r["ungrounded"]]
    if flagged:
        st.warning("Not found word-for-word in the document - please check: "
                   + "; ".join(f"**{f}** ({n})" for n, f in flagged), icon=":material/rule:")
    if any(r["source"] == "images" for r in res["rows"]):
        st.caption("Some files are scans and were read visually, so values could not be cross-checked against text.")
    c1, c2, c3 = st.columns(3)
    stem = "extracted"
    xlsx = results_xlsx(res["rows"], res["fields"])
    c1.download_button("Excel", xlsx, f"{stem}.xlsx", session_store.mime_for("x.xlsx"), icon=":material/download:", type="primary", key="ex_x")
    c2.download_button("CSV", df.to_csv(index=False).encode("utf-8-sig"), f"{stem}.csv", "text/csv", icon=":material/download:", key="ex_c")
    c3.download_button("JSON", json.dumps([{"file": r["file"], **r["values"]} for r in res["rows"]], ensure_ascii=False, indent=2).encode(),
                       f"{stem}.json", "application/json", icon=":material/download:", key="ex_j")


def render_compare(cfg):
    import streamlit as st
    import session_store

    st.write("Find exactly what changed between two versions of a PDF. The comparison runs locally; "
             "the plain-English summary uses Gemini and is optional.")
    c1, c2 = st.columns(2)
    fa = c1.file_uploader("Old version", type=["pdf"], key="cmp_a")
    fb = c2.file_uploader("New version", type=["pdf"], key="cmp_b")
    o1, o2 = st.columns(2)
    icase = o1.checkbox("Ignore upper/lower case")
    inum = o2.checkbox("Ignore differences in numbers")
    if st.button("Compare", type="primary", icon=":material/compare:", disabled=not (fa and fb), key="cmp_go"):
        a, b = fa.getvalue(), fb.getvalue()
        with st.spinner("Comparing…"):
            res = compare_pdfs(a, b, icase, inum)
            olds = [(c["page_a"], c["old"]) for c in res["changes"] if c["old"]]
            news = [(c["page_b"], c["new"]) for c in res["changes"] if c["new"]]
            res["old_pdf"], res["new_pdf"] = mark_changes(a, olds, "old"), mark_changes(b, news, "new")
        res["sig"] = (fa.name, fa.size, fb.name, fb.size)
        st.session_state["cmp_res"] = res
        session_store.add("Compare PDFs", [(f"{Path(fa.name).stem}_old_marked.pdf", res["old_pdf"]), (f"{Path(fb.name).stem}_new_marked.pdf", res["new_pdf"])])
    res = st.session_state.get("cmp_res")
    if not res or not (fa and fb) or res["sig"] != (fa.name, fa.size, fb.name, fb.size):
        return
    s = res["stats"]
    m = st.columns(4)
    m[0].metric("Similarity", f"{s['similarity']}%")
    m[1].metric("Added", s["added"]); m[2].metric("Removed", s["removed"]); m[3].metric("Changed", s["changed"])
    if s["pages_a"] != s["pages_b"]:
        st.info(f"Page count differs: {s['pages_a']} → {s['pages_b']}.")
    if not res["changes"]:
        st.success("The two documents have identical text.")
        return
    if cfg is not None and st.button("Summarise the changes with AI", icon=":material/auto_awesome:", key="cmp_ai"):
        with st.spinner("Summarising…"):
            try:
                res["summary"] = summarize_changes(cfg["client"], cfg["gen"], res["changes"])
            except Exception as e:  # noqa: BLE001
                st.error(f"Couldn't summarise: {e}")
    if res.get("summary"):
        st.markdown(res["summary"])
    icon = {"added": ":green[+ added]", "removed": ":red[− removed]", "changed": ":orange[~ changed]"}
    with st.expander(f"All {len(res['changes'])} differences", expanded=True):
        for c in res["changes"][:300]:
            st.markdown(f"{icon[c['kind']]} · old p.{c['page_a']} / new p.{c['page_b']}")
            if c["old"]:
                st.markdown(f"<span style='color:#c0392b;text-decoration:line-through'>{_h(c['old'][:400])}</span>", unsafe_allow_html=True)
            if c["new"]:
                st.markdown(f"<span style='color:#1e8e3e'>{_h(c['new'][:400])}</span>", unsafe_allow_html=True)
        if len(res["changes"]) > 300:
            st.caption("Showing the first 300. The marked-up PDFs contain every change.")
    d1, d2 = st.columns(2)
    d1.download_button("Old version, marked", res["old_pdf"], f"{Path(fa.name).stem}_marked.pdf", "application/pdf", icon=":material/download:", key="cmp_d1")
    d2.download_button("New version, marked", res["new_pdf"], f"{Path(fb.name).stem}_marked.pdf", "application/pdf", icon=":material/download:", type="primary", key="cmp_d2")


def _h(s: str) -> str:
    import html
    return html.escape(s)


def render_quiz(cfg: dict):
    import streamlit as st

    st.write("Turn a PDF into a multiple-choice quiz and flashcards for studying. Export to Anki or Markdown.")
    f = st.file_uploader("PDF file (notes, chapter, slides)", type=["pdf"], key="qz_up")
    c1, c2, c3, c4 = st.columns(4)
    n_mcq = c1.slider("Questions", 3, 25, 8, key="qz_n")
    n_cards = c2.slider("Flashcards", 0, 30, 10, key="qz_c")
    diff = c3.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1, key="qz_d")
    lang = c4.text_input("Language", "same as the document", key="qz_l")
    if st.button("Generate", type="primary", icon=":material/quiz:", disabled=not f, key="qz_go"):
        text, n_pages = sample_text(f.getvalue())
        if not text:
            st.error("No text found. Run **PDF OCR** first for scanned documents.")
        else:
            with st.spinner("Writing questions…"):
                try:
                    quiz = make_quiz(cfg["client"], cfg["gen"], text, n_mcq, n_cards, diff, lang if lang.strip() and not lang.startswith("same") else "the document's language")
                    st.session_state["qz"] = {"quiz": quiz, "sig": (f.name, f.size), "answers": {}, "checked": False, "card": 0, "flip": False}
                except Exception as e:  # noqa: BLE001
                    st.error(f"Couldn't create the quiz: {e}")
    S = st.session_state.get("qz")
    if not S or not f or S["sig"] != (f.name, f.size):
        return
    quiz = S["quiz"]
    t_quiz, t_cards, t_export = st.tabs([f":material/quiz: Quiz ({len(quiz['questions'])})", f":material/style: Flashcards ({len(quiz['flashcards'])})", ":material/download: Export"])
    with t_quiz:
        for i, q in enumerate(quiz["questions"]):
            st.markdown(f"**{i + 1}. {q['q']}**")
            pick = st.radio("Answer", range(4), format_func=lambda k, q=q: f"{chr(65 + k)}. {q['options'][k]}", index=None,
                            key=f"qz_a{i}", label_visibility="collapsed", disabled=S["checked"])
            S["answers"][i] = pick
            if S["checked"]:
                ok = pick == q["answer"]
                (st.success if ok else st.error)(("Correct. " if ok else f"Correct answer: {chr(65 + q['answer'])}. {q['options'][q['answer']]}. ") + q["explanation"]
                                                 + (f" *(page {q['page']})*" if q.get("page") else ""))
        if quiz["questions"]:
            if not S["checked"]:
                if st.button("Check answers", type="primary", key="qz_check"):
                    S["checked"] = True
                    st.rerun()
            else:
                score = sum(1 for i, q in enumerate(quiz["questions"]) if S["answers"].get(i) == q["answer"])
                st.metric("Score", f"{score} / {len(quiz['questions'])}")
                if st.button("Try again", key="qz_again"):
                    for i in range(len(quiz["questions"])):
                        st.session_state.pop(f"qz_a{i}", None)
                    S["checked"], S["answers"] = False, {}
                    st.rerun()
    with t_cards:
        cards = quiz["flashcards"]
        if not cards:
            st.caption("No flashcards were generated.")
        else:
            i = S["card"] % len(cards)
            st.caption(f"Card {i + 1} of {len(cards)}")
            with st.container(border=True):
                st.markdown(f"### {cards[i]['front']}")
                if S["flip"]:
                    st.divider()
                    st.markdown(cards[i]["back"])
            b1, b2, b3 = st.columns(3)
            if b1.button("Previous", key="qz_prev"):
                S["card"], S["flip"] = i - 1, False; st.rerun()
            if b2.button("Show answer" if not S["flip"] else "Hide answer", key="qz_flip", type="primary"):
                S["flip"] = not S["flip"]; st.rerun()
            if b3.button("Next", key="qz_next"):
                S["card"], S["flip"] = i + 1, False; st.rerun()
    with t_export:
        stem = Path(f.name).stem
        st.download_button("Markdown (quiz + answer key + cards)", quiz_markdown(quiz).encode(), f"{stem}_quiz.md", "text/markdown", icon=":material/download:", key="qz_md")
        st.download_button("Anki import file (.txt, tab-separated)", anki_csv(quiz).encode(), f"{stem}_anki.txt", "text/plain", icon=":material/download:", key="qz_anki")
        st.download_button("JSON", json.dumps(quiz, ensure_ascii=False, indent=2).encode(), f"{stem}_quiz.json", "application/json", icon=":material/download:", key="qz_json")
