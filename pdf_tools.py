"""
Core PDF logic (no Streamlit): metadata, redaction and editing, built on PyMuPDF.
All functions take and return PDF bytes so the UI can keep an undo stack.
"""
from __future__ import annotations

import io
import re
from collections.abc import Callable
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image


def _open(data: bytes) -> fitz.Document:
    return fitz.open(stream=data, filetype="pdf")


def _save(doc: fitz.Document) -> bytes:
    return doc.tobytes(garbage=3, deflate=True)


def hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def parse_pages(spec: str, n: int) -> list[int]:
    """'1-3, 7' -> [1,2,3,7]; blank or 'all' -> every page. Out-of-range pages are dropped."""
    spec = (spec or "").strip().lower()
    if spec in ("", "all"):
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


def page_count(data: bytes) -> int:
    return len(_open(data))


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_page(data: bytes, page_no: int, dpi: int = 70) -> bytes:
    return _open(data)[page_no - 1].get_pixmap(dpi=dpi, alpha=False).tobytes("png")


def thumbnails(data: bytes, dpi: int = 40, limit: int = 120) -> list[bytes]:
    doc = _open(data)
    return [doc[i].get_pixmap(dpi=dpi, alpha=False).tobytes("png") for i in range(min(len(doc), limit))]


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
EDITABLE_META = ["title", "author", "subject", "keywords", "creator", "producer"]


def get_metadata(data: bytes) -> dict:
    doc = _open(data)
    md = dict(doc.metadata or {})
    md["pages"] = len(doc)
    md["encrypted"] = bool(doc.is_encrypted)
    return md


def set_metadata(data: bytes, values: dict, clear_all: bool = False) -> bytes:
    doc = _open(data)
    if clear_all:
        doc.set_metadata({})
        try:
            doc.del_xml_metadata()
        except Exception:  # noqa: BLE001
            pass
    else:
        md = dict(doc.metadata or {})
        md.update({k: values.get(k, "") for k in EDITABLE_META})
        doc.set_metadata(md)
    return _save(doc)


# --------------------------------------------------------------------------- #
# Text search helper
# --------------------------------------------------------------------------- #
def search(page: fitz.Page, term: str, case: bool = False) -> list[fitz.Rect]:
    rects = page.search_for(term)
    if case:
        rects = [r for r in rects if term in page.get_textbox(r)]
    return rects


# --------------------------------------------------------------------------- #
# Redaction
# --------------------------------------------------------------------------- #
def _luhn(s: str) -> bool:
    d = [int(c) for c in re.sub(r"\D", "", s)]
    if not 13 <= len(d) <= 19:
        return False
    total = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x = x * 2 - 9 if x * 2 > 9 else x * 2
        total += x
    return total % 10 == 0


def _digits(lo: int, hi: int) -> Callable[[str], bool]:
    return lambda s: lo <= len(re.sub(r"\D", "", s)) <= hi


# name -> (regex, validator)
PRESETS: dict[str, tuple[str, Callable[[str], bool] | None]] = {
    "Email addresses": (r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", None),
    "Card numbers": (r"\b(?:\d[ -]?){13,19}\b", _luhn),
    "Pakistani CNIC": (r"\b\d{5}-\d{7}-\d\b", None),
    "US SSN": (r"\b\d{3}-\d{2}-\d{4}\b", None),
    "IBAN": (r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b", None),
    "Phone numbers": (r"(?<![\w])\+?\d[ \d().-]{7,}\d", _digits(9, 15)),  # last: broadest
}


def _add(found: list[dict], seen: set, page_no: int, rect: fitz.Rect, text: str, source: str):
    key = (page_no, round(rect.x0), round(rect.y0), round(rect.x1), round(rect.y1))
    if key not in seen:
        seen.add(key)
        found.append({"page": page_no, "rect": fitz.Rect(rect), "text": text.strip(), "source": source})


def text_layer_missing(data: bytes) -> list[int]:
    return [i for i, p in enumerate(_open(data), 1) if len(p.get_text().strip()) < 20]


def find_matches(data: bytes, terms: list[str] | None = None, regex: bool = False,
                 case: bool = False, presets: list[str] | None = None,
                 ai_items: dict[int, list[str]] | None = None) -> list[dict]:
    """Locate everything to redact. ai_items = {page_no: [exact strings]} from an LLM."""
    doc = _open(data)
    found: list[dict] = []
    seen: set = set()
    for pno, page in enumerate(doc, start=1):
        text = page.get_text()
        for term in terms or []:
            term = term.strip()
            if not term:
                continue
            if regex:
                flags = 0 if case else re.IGNORECASE
                try:
                    hits = {m.group(0) for m in re.finditer(term, text, flags) if m.group(0).strip()}
                except re.error as e:
                    raise ValueError(f"Invalid regular expression '{term}': {e}") from e
            else:
                hits = {term}
            for h in hits:
                for r in search(page, h, case):
                    _add(found, seen, pno, r, h, f"Term: {term}" if regex else "Term")
        for name in presets or []:
            pattern, validator = PRESETS[name]
            for m in re.finditer(pattern, text):
                s = m.group(0).strip()
                if validator and not validator(s):
                    continue
                for r in page.search_for(s):
                    _add(found, seen, pno, r, s, name)
        for s in (ai_items or {}).get(pno, []):
            rects = page.search_for(s) or [r for line in s.splitlines() if line.strip()
                                           for r in page.search_for(line.strip())]
            for r in rects:
                _add(found, seen, pno, r, s, "AI")
    return found


def apply_redactions(data: bytes, items: list[dict], scrub: bool = True, pad: float = 1.0) -> bytes:
    """Permanently remove the text/pixels under each item's rect and paint it black."""
    doc = _open(data)
    by_page: dict[int, list[fitz.Rect]] = {}
    for it in items:
        by_page.setdefault(it["page"], []).append(it["rect"])
    for pno, rects in by_page.items():
        page = doc[pno - 1]
        for r in rects:
            page.add_redact_annot(fitz.Rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad), fill=(0, 0, 0))
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)
    if scrub:
        try:
            doc.scrub(metadata=True, xml_metadata=True, thumbnails=True, remove_links=False,
                      hidden_text=False)
        except Exception:  # noqa: BLE001
            doc.set_metadata({})
    return doc.tobytes(garbage=4, deflate=True, clean=True)


def remaining(data: bytes, texts: list[str]) -> int:
    """How many of the redacted strings can still be found in the text layer (should be 0)."""
    doc = _open(data)
    full = "\n".join(p.get_text() for p in doc)
    return sum(1 for t in set(texts) if t and t in full)


def preview_boxes(data: bytes, page_no: int, rects: list[fitz.Rect], dpi: int = 80) -> bytes:
    doc = _open(data)
    page = doc[page_no - 1]
    for r in rects:
        page.draw_rect(r, color=(0.85, 0, 0), fill=(0.85, 0, 0), fill_opacity=0.35, width=1)
    return page.get_pixmap(dpi=dpi, alpha=False).tobytes("png")


# --------------------------------------------------------------------------- #
# Page operations
# --------------------------------------------------------------------------- #
def delete_pages(data: bytes, pages: list[int]) -> bytes:
    doc = _open(data)
    if len(set(pages)) >= len(doc):
        raise ValueError("You can't delete every page.")
    doc.delete_pages(sorted({p - 1 for p in pages}))
    return _save(doc)


def keep_pages(data: bytes, pages: list[int]) -> bytes:
    doc = _open(data)
    doc.select([p - 1 for p in sorted(set(pages))])
    return _save(doc)


def reorder_pages(data: bytes, order: list[int]) -> bytes:
    doc = _open(data)
    doc.select([p - 1 for p in order])
    return _save(doc)


def rotate_pages(data: bytes, pages: list[int], angle: int) -> bytes:
    doc = _open(data)
    for p in pages:
        doc[p - 1].set_rotation((doc[p - 1].rotation + angle) % 360)
    return _save(doc)


def insert_blank(data: bytes, after: int) -> bytes:
    doc = _open(data)
    ref = doc[max(after - 1, 0)]
    doc.new_page(pno=after, width=ref.rect.width, height=ref.rect.height)
    return _save(doc)


def append_pdfs(data: bytes, others: list[bytes]) -> bytes:
    doc = _open(data)
    for o in others:
        doc.insert_pdf(_open(o))
    return _save(doc)


# --------------------------------------------------------------------------- #
# Adding content
# --------------------------------------------------------------------------- #
FONTS = {"Helvetica": "helv", "Helvetica Bold": "hebo", "Times": "tiro", "Times Bold": "tibo",
         "Courier": "cour", "Courier Bold": "cobo"}


def add_text(data: bytes, pages: list[int], text: str, x_pct: float, y_pct: float, width_pct: float,
             size: float, color: str, font: str, align: int = 0) -> bytes:
    doc = _open(data)
    for p in pages:
        page = doc[p - 1]
        w, h = page.rect.width, page.rect.height
        x0, y0 = w * x_pct / 100, h * y_pct / 100
        rect = fitz.Rect(x0, y0, min(w, x0 + w * width_pct / 100), h - 10)
        page.insert_textbox(rect, text, fontsize=size, fontname=FONTS[font],
                            color=hex_to_rgb(color), align=align)
    return _save(doc)


def add_image(data: bytes, pages: list[int], image: bytes, x_pct: float, y_pct: float,
              width_pct: float) -> bytes:
    iw, ih = Image.open(io.BytesIO(image)).size
    doc = _open(data)
    for p in pages:
        page = doc[p - 1]
        w, h = page.rect.width, page.rect.height
        bw = w * width_pct / 100
        x0, y0 = w * x_pct / 100, h * y_pct / 100
        page.insert_image(fitz.Rect(x0, y0, min(w, x0 + bw), min(h, y0 + bw * ih / iw)), stream=image)
    return _save(doc)


def add_watermark(data: bytes, pages: list[int], text: str, size: float, color: str,
                  opacity: float, angle: float, font: str = "Helvetica Bold") -> bytes:
    doc = _open(data)
    fn = FONTS[font]
    for p in pages:
        page = doc[p - 1]
        c = fitz.Point(page.rect.width / 2, page.rect.height / 2)
        tw = fitz.get_text_length(text, fontname=fn, fontsize=size)
        start = fitz.Point(c.x - tw / 2, c.y + size / 3)
        page.insert_text(start, text, fontsize=size, fontname=fn, color=hex_to_rgb(color),
                         fill_opacity=opacity, morph=(c, fitz.Matrix(angle)), overlay=True)
    return _save(doc)


def add_page_numbers(data: bytes, pages: list[int], fmt: str, position: str, size: float,
                     start: int = 1, color: str = "#444444") -> bytes:
    doc = _open(data)
    total = len(doc)
    for p in pages:
        page = doc[p - 1]
        label = fmt.replace("{n}", str(p - pages[0] + start)).replace("{total}", str(total))
        tw = fitz.get_text_length(label, fontname="helv", fontsize=size)
        w, h = page.rect.width, page.rect.height
        x = {"left": 36, "center": (w - tw) / 2, "right": w - 36 - tw}[position.split("-")[1]]
        y = h - 24 if position.startswith("bottom") else 36
        page.insert_text(fitz.Point(x, y), label, fontsize=size, fontname="helv", color=hex_to_rgb(color))
    return _save(doc)


# --------------------------------------------------------------------------- #
# Editing existing text / annotating
# --------------------------------------------------------------------------- #
def _span_style(page: fitz.Page, rect: fitz.Rect) -> tuple[float, tuple, int, str]:
    """(size, rgb, pdf flags, font name) of the text under `rect`."""
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for sp in line["spans"]:
                if fitz.Rect(sp["bbox"]).intersects(rect) and sp["text"].strip():
                    c = sp["color"]
                    rgb = (((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255)
                    return sp["size"], rgb, int(sp["flags"]), sp.get("font", "")
    return 11.0, (0, 0, 0), 0, ""


def _bg_color(page: fitz.Page, rect: fitz.Rect) -> tuple[float, float, float]:
    """Page colour just outside `rect` (median of the four corners), so the patch blends in."""
    try:
        m = 1.5
        clip = fitz.Rect(rect.x0 - m, rect.y0 - m, rect.x1 + m, rect.y1 + m) & page.rect
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip, alpha=False)
        pts = [(0, 0), (pix.width - 1, 0), (0, pix.height - 1), (pix.width - 1, pix.height - 1)]
        px = [pix.pixel(x, y) for x, y in pts]
        med = lambda i: sorted(p[i] for p in px)[1] / 255  # noqa: E731
        return (med(0), med(1), med(2))
    except Exception:  # noqa: BLE001
        return (1, 1, 1)


class _Fonts:
    """Hands out (alias, fitz.Font) for the bundled Unicode fonts. Fonts are measured first and registered on the
    page with `register()` - call that after any redaction, because applying redactions rewrites the page."""

    def __init__(self, page: fitz.Page):
        self.page, self.paths, self.cache, self.done = page, {}, {}, set()

    def get(self, flags: int, name: str = ""):
        alias, path = _pick_font(flags, name)
        if path is None:
            return alias, None
        if alias not in self.cache:
            self.cache[alias] = fitz.Font(fontfile=str(path))
            self.paths[alias] = str(path)
        return alias, self.cache[alias]

    def register(self) -> None:
        for alias, path in self.paths.items():
            if alias not in self.done:
                self.page.insert_font(fontname=alias, fontfile=path)
                self.done.add(alias)


def _page_lines(page: fitz.Page) -> list[dict]:
    """Every text line with its characters (box, baseline origin and span style)."""
    out = []
    for b in page.get_text("rawdict")["blocks"]:
        for ln in b.get("lines", []):
            chars = []
            for sp in ln["spans"]:
                c = sp["color"]
                rgb = (((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255)
                for ch in sp["chars"]:
                    chars.append({"c": ch["c"], "bbox": fitz.Rect(ch["bbox"]), "origin": ch["origin"], "rgb": rgb,
                                  "flags": int(sp["flags"]), "font": sp.get("font", ""), "size": sp["size"], "span": id(sp)})
            if chars:
                out.append({"bbox": fitz.Rect(ln["bbox"]), "chars": chars})
    return out


def _replace_rects(page: fitz.Page, rects: list[fitz.Rect], repl: str) -> int:
    """Replace text matches with `repl`, in the same size, colour and a similar font.

    A PDF text run cannot be cut in the middle without the rest of the run sliding left, so for each line with a
    match the line is cut at the first match and everything after it is re-typed word by word. Words keep their
    own style and move by exactly the width difference, like a real text editor. The patch uses the page colour."""
    lines = _page_lines(page)
    fonts = _Fonts(page)
    by_line: dict[int, list[fitz.Rect]] = {}
    loose: list[fitz.Rect] = []
    for r in rects:
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        hit = next((i for i, l in enumerate(lines) if l["bbox"].x0 - 1 <= cx <= l["bbox"].x1 + 1
                    and l["bbox"].y0 - 1 <= cy <= l["bbox"].y1 + 1), None)
        (by_line.setdefault(hit, []) if hit is not None else loose).append(r)

    plan: list[tuple[float, float, str, str, float, tuple]] = []     # x, baseline y, text, font alias, size, rgb
    cuts: list[tuple[fitz.Rect, tuple]] = []

    def measure(text, flags, name, size):
        fn, font = fonts.get(flags, name)
        t, _ = _clean(text, font)
        w = font.text_length(t, fontsize=size) if font else fitz.get_text_length(t, fontname=fn, fontsize=size)
        return fn, t, w

    for li, rs in by_line.items():
        ln = lines[li]
        ch = ln["chars"]
        ranges = []
        for r in sorted(rs, key=lambda q: q.x0):
            idx = [i for i, c in enumerate(ch) if r.x0 - 0.5 <= (c["bbox"].x0 + c["bbox"].x1) / 2 <= r.x1 + 0.5]
            if idx:
                ranges.append((idx[0], idx[-1] + 1))
        if not ranges:
            continue
        first, last = ranges[0][0], ch[-1]
        cut = fitz.Rect(ch[first]["bbox"].x0 + 0.9, ln["bbox"].y0 + 0.4, last["bbox"].x1 - 0.9, ln["bbox"].y1 - 0.4)
        bg_rect = fitz.Rect(ch[first]["bbox"].x0, ln["bbox"].y0, last["bbox"].x1, ln["bbox"].y1)
        cuts.append((cut, _bg_color(page, bg_rect)))
        limit = page.rect.x1 - 12

        def build(scale: float):
            res, delta, prev = [], 0.0, first
            def words(seq, shift):
                cur = None
                for c in seq + [None]:
                    if c is None or c["c"].isspace() or (cur and c["span"] != cur["span"]):
                        if cur:
                            res.append((cur["x"] + shift, cur["y"], cur["t"], cur["flags"], cur["font"], cur["size"], cur["rgb"]))
                            cur = None
                        if c is None or c["c"].isspace():
                            continue
                    if cur is None:
                        cur = {"x": c["origin"][0], "y": c["origin"][1], "t": "", "span": c["span"], "flags": c["flags"],
                               "font": c["font"], "size": c["size"], "rgb": c["rgb"]}
                    cur["t"] += c["c"]
            for a, b in ranges:
                words(ch[prev:a], delta)
                st = ch[a]
                size = st["size"] * scale
                _, _, w_new = measure(repl, st["flags"], st["font"], size)
                res.append((st["origin"][0] + delta, st["origin"][1], repl, st["flags"], st["font"], size, st["rgb"]))
                delta += w_new - (ch[b - 1]["bbox"].x1 - ch[a]["bbox"].x0)
                prev = b
            words(ch[prev:], delta)
            end = max((x + measure(t, f, n, sz)[2] for x, _, t, f, n, sz, _ in res), default=0)
            return res, end

        scale = 1.0
        res, end = build(scale)
        while end > limit and scale > 0.6:
            scale -= 0.1
            res, end = build(scale)
        for x, y, t, flags, name, size, rgb in res:
            fn, text, _ = measure(t, flags, name, size)
            plan.append((x, y, text, fn, size, rgb))

    for r in loose:        # no line found (e.g. odd layouts): simple patch + text at the match
        size, rgb, flags, name = _span_style(page, r)
        fn, text, w = measure(repl, flags, name, size)
        if w > r.width:
            size = max(size * r.width / w, size * 0.5)
            fn, text, w = measure(repl, flags, name, size)
        cuts.append((fitz.Rect(r.x0 + 0.9, r.y0 + 0.4, max(r.x1, r.x0 + w) - 0.9, r.y1 - 0.4), _bg_color(page, r)))
        plan.append((r.x0, r.y1 - (r.height - size) / 2 - size * 0.2, text, fn, size, rgb))

    for rect, bg in cuts:
        page.add_redact_annot(rect, fill=bg)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=0)
    fonts.register()
    for x, y, text, fn, size, rgb in plan:
        page.insert_text((x, y), text, fontname=fn, fontsize=size, color=rgb)
    return len(rects)


def replace_text(data: bytes, find: str, repl: str, pages: list[int], case: bool = False) -> tuple[bytes, int]:
    """Cover each match with a patch in the page colour and write the replacement in a similar style."""
    doc = _open(data)
    count = 0
    for p in pages:
        page = doc[p - 1]
        rects = search(page, find, case)
        if rects:
            count += _replace_rects(page, rects, repl)
    return _save(doc), count


def find_all(data: bytes, term: str, pages: list[int], case: bool = False) -> list[dict]:
    """Every match with its page, box and the line of text it sits in (for the preview list)."""
    doc = _open(data)
    out: list[dict] = []
    if not term:
        return out
    for p in pages:
        page = doc[p - 1]
        for r in search(page, term, case):
            line = page.get_textbox(fitz.Rect(page.rect.x0, r.y0 + 1, page.rect.x1, r.y1 - 1)).replace("\n", " ").strip()
            out.append({"page": p, "rect": tuple(round(v, 2) for v in r), "context": " ".join(line.split())[:140]})
    return out


def replace_matches(data: bytes, matches: list[dict], repl: str) -> tuple[bytes, int]:
    """Replace only the given matches (as returned by find_all)."""
    doc = _open(data)
    by_page: dict[int, list[fitz.Rect]] = {}
    for m in matches:
        by_page.setdefault(m["page"], []).append(fitz.Rect(*m["rect"]))
    count = 0
    for p, rects in by_page.items():
        count += _replace_rects(doc[p - 1], rects, repl)
    return _save(doc), count


def count_matches(data: bytes, term: str, pages: list[int], case: bool = False) -> int:
    doc = _open(data)
    return sum(len(search(doc[p - 1], term, case)) for p in pages) if term else 0


def highlight(data: bytes, term: str, pages: list[int], kind: str, color: str,
              case: bool = False) -> tuple[bytes, int]:
    doc = _open(data)
    count = 0
    for p in pages:
        page = doc[p - 1]
        quads = page.search_for(term, quads=True)
        for q in quads:
            if case and term not in page.get_textbox(q.rect):
                continue
            ann = {"Highlight": page.add_highlight_annot, "Underline": page.add_underline_annot,
                   "Strikeout": page.add_strikeout_annot}[kind](q)
            ann.set_colors(stroke=hex_to_rgb(color))
            ann.update()
            count += 1
    return _save(doc), count


# --------------------------------------------------------------------------- #
# Visual editor support: page model for the browser + applying the edits made there
# --------------------------------------------------------------------------- #
_BASE14 = {  # family -> (regular, bold, italic, bold-italic)
    "he": ("helv", "hebo", "heit", "hebi"),
    "ti": ("tiro", "tibo", "tiit", "tibi"),
    "co": ("cour", "cobo", "coit", "cobi"),
}


def _style(flags: int, name: str = "") -> tuple[str, bool, bool]:
    n = name.lower()
    bold = bool(flags & 16) or "bold" in n
    ital = bool(flags & 2) or "italic" in n or "oblique" in n
    if flags & 8 or "courier" in n or "mono" in n:
        fam = "co"
    elif flags & 4 or "times" in n or ("serif" in n and "sans" not in n):
        fam = "ti"
    else:
        fam = "he"
    return fam, bold, ital


def _base14(flags: int, name: str = "") -> str:
    fam, bold, ital = _style(flags, name)
    return _BASE14[fam][(1 if bold else 0) + (2 if ital else 0)]


# Bundled Unicode fonts (Liberation: metric-compatible with Helvetica/Times/Courier). The built-in PDF fonts
# only cover Latin-1, so dashes, bullets, curly quotes etc. vanished or turned into "?" after an edit.
_FONT_DIR = Path(__file__).parent / "fonts"
_LIB = {"he": "LiberationSans", "ti": "LiberationSerif", "co": "LiberationMono"}
_STYLE_NAME = {(False, False): "Regular", (True, False): "Bold", (False, True): "Italic", (True, True): "BoldItalic"}

_CHAR_FIX = {ord(c): "-" for c in "\u00ad\u2010\u2011\u2012\u2043\ufe63\uff0d"}          # hyphen look-alikes
_CHAR_FIX.update({ord(c): " " for c in "\u00a0\u2007\u2009\u202f\u2002\u2003"})            # odd spaces
_CHAR_FIX.update({ord(c): None for c in "\u200b\u200c\u200d\u2060\ufeff"})                  # zero-width
_ASCII_FALLBACK = {0x2013: "-", 0x2014: "-", 0x2212: "-", 0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"',
                   0x2022: "*", 0x2026: "..."}                                               # only without bundled fonts


def _pick_font(flags: int, name: str = ""):
    """Return (pdf font name, fitz.Font or None). Falls back to the built-in font if the TTFs are missing."""
    fam, bold, ital = _style(flags, name)
    base = _BASE14[fam][(1 if bold else 0) + (2 if ital else 0)]
    path = _FONT_DIR / f"{_LIB[fam]}-{_STYLE_NAME[(bold, ital)]}.ttf"
    if path.exists():
        return "u" + base, path
    return base, None


def _clean(text: str, font) -> tuple[str, bool]:
    """Normalise look-alike characters and replace anything the font cannot draw with '?' (flagged)."""
    text = text.translate(_CHAR_FIX)
    if font is None:
        text = text.translate(_ASCII_FALLBACK)
        return _latin(text)
    out, lossy = [], False
    for c in text:
        if c == "\n" or font.has_glyph(ord(c)):
            out.append(c)
        else:
            out.append("?"); lossy = True
    return "".join(out), lossy


def page_model(data: bytes, index: int, zoom: float = 2.0) -> dict:
    """Everything the in-browser editor needs for one page: a picture plus its text lines."""
    import base64

    doc = _open(data)
    page = doc[index]
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = "data:image/jpeg;base64," + base64.b64encode(pix.tobytes("jpg", jpg_quality=88)).decode()
    lines = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for ln in block["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            main = max(spans, key=lambda s: len(s["text"]))
            lines.append({
                "id": len(lines),
                "rect": [round(v, 2) for v in ln["bbox"]],
                "origin": [round(ln["spans"][0]["origin"][0], 2), round(main["origin"][1], 2)],
                "text": "".join(s["text"] for s in ln["spans"]).rstrip(),
                "size": round(main["size"], 2),
                "color": "#%06x" % main["color"],
                "font": main["font"],
                "flags": main["flags"],
            })
    try:
        from pdf_extra import page_fields
        fields = page_fields(page)
    except Exception:  # noqa: BLE001
        fields = []
    return {"img": img, "pw": page.rect.width, "ph": page.rect.height, "zoom": zoom,
            "lines": lines, "rotation": page.rotation, "fields": fields}


def _latin(text: str) -> tuple[str, bool]:
    ok = "".join(c if (c == "\n" or 32 <= ord(c) <= 255) else "?" for c in text)
    return ok, ok != text


def _draw_shape(page: fitz.Page, e: dict) -> None:
    import math

    col, w = hex_to_rgb(e["color"]), float(e.get("width", 2))
    fill = col if e.get("fill") else None
    kind = e["kind"]
    if kind in ("rect", "ellipse"):
        r = fitz.Rect(*[float(v) for v in e["rect"]]).normalize()
        (page.draw_rect if kind == "rect" else page.draw_oval)(r, color=col, fill=fill, width=w,
                                                               fill_opacity=0.25 if fill else 1, lineJoin=1)
        return
    p0, p1 = fitz.Point(*[float(v) for v in e["p0"]]), fitz.Point(*[float(v) for v in e["p1"]])
    if kind == "arrow":
        ang = math.atan2(p1.y - p0.y, p1.x - p0.x)
        head = max(8.0, w * 4.5)
        a1 = fitz.Point(p1.x - head * math.cos(ang - 0.45), p1.y - head * math.sin(ang - 0.45))
        a2 = fitz.Point(p1.x - head * math.cos(ang + 0.45), p1.y - head * math.sin(ang + 0.45))
        base = fitz.Point((a1.x + a2.x) / 2, (a1.y + a2.y) / 2)   # stop the shaft at the head's base
        page.draw_line(p0, base, color=col, width=w, lineCap=1)
        page.draw_polyline([a1, p1, a2], color=col, fill=col, width=0.5, closePath=True)
    else:
        page.draw_line(p0, p1, color=col, width=w, lineCap=1)


def apply_edits(data: bytes, index: int, edits: list[dict]) -> tuple[bytes, list[str]]:
    """Apply edits drawn in the visual editor to page `index`. Coordinates are PDF points, top-left origin."""
    import base64

    doc = _open(data)
    page = doc[index]
    warnings: list[str] = []
    rect = lambda r: fitz.Rect(*[float(v) for v in r])  # noqa: E731

    removed = False
    fields: list[dict] = []
    for e in edits:
        if e["type"] == "replace":
            r = rect(e["rect"])
            inset = r.height * 0.15  # don't clip neighbouring lines
            r = fitz.Rect(r.x0 - 0.5, r.y0 + inset, r.x1 + 0.5, r.y1 - inset)
            page.add_redact_annot(r, fill=hex_to_rgb(e.get("bg", "#ffffff")))
            removed = True
        elif e["type"] == "cover":
            page.add_redact_annot(rect(e["rect"]), fill=hex_to_rgb(e["color"]))
            removed = True
    if removed:  # also deletes the covered text, so it can't be copied out of the file
        try:
            page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
        except (TypeError, AttributeError):
            page.apply_redactions()

    fonts = _Fonts(page)

    def font_for(flags: int, name: str):
        alias, font = fonts.get(flags, name)
        fonts.register()
        return alias, font

    for e in edits:
        kind = e["type"]
        if kind in ("replace", "text"):
            fn, font = font_for(int(e.get("flags", 0)), e.get("font", ""))
            text, lossy = _clean(e["text"], font)
            if lossy:
                warnings.append("Some characters aren't supported by the font and became '?'.")
            size = float(e["size"])
            if kind == "replace":
                x, y = float(e["origin"][0]), float(e["origin"][1])
            else:
                x, y = float(e["x"]), float(e["y"]) + size * 0.95
            for i, line in enumerate(text.split("\n")):
                page.insert_text((x, y + i * size * 1.2), line, fontname=fn, fontsize=size,
                                 color=hex_to_rgb(e["color"]))
        elif kind == "highlight":
            page.draw_rect(rect(e["rect"]), color=None, fill=hex_to_rgb(e["color"]), fill_opacity=0.4)
        elif kind == "image":
            raw = base64.b64decode(e["data"].split(",", 1)[-1])
            page.insert_image(rect(e["rect"]), stream=raw)
        elif kind == "pen":
            pts = [fitz.Point(float(x), float(y)) for x, y in e["pts"]]
            col, w = hex_to_rgb(e["color"]), float(e.get("width", 2))
            if len(pts) == 1:
                page.draw_circle(pts[0], w / 2, color=col, fill=col)
            elif len(pts) > 1:
                sh = page.new_shape()
                sh.draw_polyline(pts)
                sh.finish(color=col, fill=None, width=w, closePath=False, lineCap=1, lineJoin=1)
                sh.commit()
        elif kind == "shape":
            _draw_shape(page, e)
        elif kind == "note":
            ann = page.add_text_annot(fitz.Point(float(e["x"]), float(e["y"])), e.get("text", ""), icon="Note")
            ann.set_colors(stroke=hex_to_rgb(e.get("color", "#ffd60a")))
            ann.update()
        elif kind == "field":
            fields.append({"name": e["name"], "value": e["value"]})
    if fields:
        from pdf_extra import fill_fields
        if fill_fields(page, fields) < len({f["name"] for f in fields}):
            warnings.append("Some form fields couldn't be filled.")
    return _save(doc), sorted(set(warnings))
