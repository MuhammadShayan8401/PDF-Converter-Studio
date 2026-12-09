"""
Extra PDF tools (no Streamlit): compress, split, protect/unlock, image extraction,
PDF -> text / Markdown / HTML, crop & resize pages, and AcroForm field helpers.
Every function takes and returns plain bytes so it can be tested and reused (e.g. by server.py).
"""
from __future__ import annotations

import io
import re
from collections import Counter

import fitz  # PyMuPDF
from PIL import Image

import pdf_tools as P


# --------------------------------------------------------------------------- #
# Compress
# --------------------------------------------------------------------------- #
# preset -> (JPEG quality, max image DPI)
COMPRESS_PRESETS = {"Light": (85, 200), "Balanced": (70, 150), "Strong": (50, 110), "Maximum": (35, 80)}


def _image_dpi(page_w_pt: float, img_w_px: int, shown_w_pt: float) -> float:
    return img_w_px / max(shown_w_pt, 1.0) * 72.0


def compress(data: bytes, quality: int = 70, max_dpi: int = 150, grayscale: bool = False,
             strip_metadata: bool = False) -> bytes:
    """Re-encode large images as JPEG, downsample them above `max_dpi`, then clean and deflate the file.
    Never makes the file bigger: returns the original bytes if the result isn't smaller."""
    doc = P._open(data)
    done: set[int] = set()
    for page in doc:
        for info in page.get_images(full=True):
            xref, smask = info[0], info[1]
            if xref in done or smask:            # leave images with transparency alone
                continue
            done.add(xref)
            try:
                rects = page.get_image_rects(xref)
                shown_w = max((r.width for r in rects), default=0) or page.rect.width
                ex = doc.extract_image(xref)
                raw = ex["image"]
                im = Image.open(io.BytesIO(raw))
                im.load()
            except Exception:  # noqa: BLE001 - unsupported image: keep as is
                continue
            if im.mode in ("RGBA", "LA", "P") or ex.get("cs-name") == "DeviceCMYK" or im.mode == "CMYK":
                if im.mode == "CMYK":
                    im = im.convert("RGB")
                else:
                    continue
            dpi = _image_dpi(page.rect.width, im.width, shown_w)
            scale = min(1.0, max_dpi / dpi) if dpi > 0 else 1.0
            if scale < 0.98:
                im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
            im = im.convert("L" if grayscale else "RGB")
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=int(quality), optimize=True)
            if len(buf.getvalue()) < len(raw):   # only swap when it really is smaller
                try:
                    page.replace_image(xref, stream=buf.getvalue())
                except Exception:  # noqa: BLE001
                    pass
    if strip_metadata:
        doc.set_metadata({})
        try:
            doc.del_xml_metadata()
        except Exception:  # noqa: BLE001
            pass
    out = doc.tobytes(garbage=4, deflate=True, deflate_images=True, deflate_fonts=True, clean=True, use_objstms=1)
    return out if len(out) < len(data) else data


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def _extract(doc: fitz.Document, pages: list[int]) -> bytes:
    out = fitz.open()
    for p in pages:
        out.insert_pdf(doc, from_page=p - 1, to_page=p - 1)
    return out.tobytes(garbage=3, deflate=True)


def split_pdf(data: bytes, mode: str, stem: str = "document", spec: str = "", every: int = 1) -> list[tuple[str, bytes]]:
    """mode: 'ranges' (spec like '1-3, 5, 8-10' -> one file per comma group), 'every' (N pages per file),
    'single' (one file per page)."""
    doc = P._open(data)
    n = len(doc)
    pad = len(str(n))
    groups: list[list[int]] = []
    if mode == "single":
        groups = [[i] for i in range(1, n + 1)]
    elif mode == "every":
        k = max(1, int(every))
        groups = [list(range(i, min(i + k, n + 1))) for i in range(1, n + 1, k)]
    elif mode == "ranges":
        for part in (p.strip() for p in spec.split(",")):
            if not part:
                continue
            pages = P.parse_pages(part, n)
            if pages:
                groups.append(pages)
        if not groups:
            raise ValueError("No valid page ranges. Use something like 1-3, 5, 8-10.")
    else:
        raise ValueError(f"Unknown split mode: {mode}")
    out = []
    for g in groups:
        label = f"{g[0]:0{pad}d}" if len(g) == 1 else f"{g[0]:0{pad}d}-{g[-1]:0{pad}d}"
        out.append((f"{stem}_p{label}.pdf", _extract(doc, g)))
    return out


# --------------------------------------------------------------------------- #
# Password protect / unlock
# --------------------------------------------------------------------------- #
PERMISSIONS = {
    "print": ("Printing", fitz.PDF_PERM_PRINT | fitz.PDF_PERM_PRINT_HQ),
    "copy": ("Copying text and images", fitz.PDF_PERM_COPY | fitz.PDF_PERM_ACCESSIBILITY),
    "modify": ("Editing the document", fitz.PDF_PERM_MODIFY | fitz.PDF_PERM_ASSEMBLE),
    "annotate": ("Adding comments and filling forms", fitz.PDF_PERM_ANNOTATE | fitz.PDF_PERM_FORM),
}


def protection_info(data: bytes) -> dict:
    """{'needs_password': bool, 'encrypted': bool, 'restricted': [labels of blocked actions]}.
    A file with an empty open-password but restrictions opens fine, so 'encrypted' is read from the metadata."""
    doc = fitz.open(stream=data, filetype="pdf")
    enc = bool(doc.metadata and doc.metadata.get("encryption")) or doc.is_encrypted
    blocked = []
    if enc and not doc.needs_pass:
        perm = doc.permissions
        blocked = [label for _, (label, bits) in PERMISSIONS.items() if not (perm & (bits & ~int(fitz.PDF_PERM_ACCESSIBILITY)))]
    return {"needs_password": bool(doc.needs_pass), "encrypted": enc, "restricted": blocked}


def protect(data: bytes, user_pw: str, owner_pw: str = "", allow: dict[str, bool] | None = None,
            open_pw: str = "") -> bytes:
    """AES-256 encrypt. `user_pw` is needed to open the file (may be empty for permissions-only protection);
    `owner_pw` lifts the restrictions. `allow` maps PERMISSIONS keys to True/False."""
    doc = P._open(data) if not open_pw else _open_with(data, open_pw)
    allow = allow or {k: True for k in PERMISSIONS}
    perm = int(fitz.PDF_PERM_ACCESSIBILITY)
    for key, (_, bits) in PERMISSIONS.items():
        if allow.get(key, True):
            perm |= bits
    if not owner_pw:
        owner_pw = user_pw or "owner-" + str(abs(hash(data)))[:8]
    return doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw=user_pw, owner_pw=owner_pw,
                       permissions=perm, garbage=3, deflate=True)


def _open_with(data: bytes, password: str) -> fitz.Document:
    doc = fitz.open(stream=data, filetype="pdf")
    if doc.needs_pass and not doc.authenticate(password):
        raise ValueError("Wrong password.")
    return doc


def unlock(data: bytes, password: str = "") -> bytes:
    """Remove all passwords and restrictions (needs the open or owner password if the file has one)."""
    doc = _open_with(data, password)
    return doc.tobytes(encryption=fitz.PDF_ENCRYPT_NONE, garbage=3, deflate=True)


# --------------------------------------------------------------------------- #
# Extract images
# --------------------------------------------------------------------------- #
def extract_images(data: bytes, stem: str = "image", min_px: int = 50, fmt: str = "original") -> list[tuple[str, bytes]]:
    """All embedded images, de-duplicated, with transparency (soft masks) re-applied.
    fmt: 'original' keeps each image's own format; 'png' / 'jpg' converts."""
    doc = P._open(data)
    seen: set[int] = set()
    out: list[tuple[str, bytes]] = []
    for pno, page in enumerate(doc, 1):
        for i, info in enumerate(page.get_images(full=True), 1):
            xref, smask = info[0], info[1]
            if xref in seen:
                continue
            seen.add(xref)
            try:
                ex = doc.extract_image(xref)
            except Exception:  # noqa: BLE001
                continue
            if not ex or min(ex["width"], ex["height"]) < min_px:
                continue
            raw, ext = ex["image"], ("jpg" if ex["ext"] == "jpeg" else ex["ext"])
            name = f"{stem}_p{pno}_{i}"
            need_mask = bool(smask)
            if need_mask or fmt in ("png", "jpg") or ext in ("jb2", "jpx", "jp2"):
                try:
                    im = Image.open(io.BytesIO(raw))
                    im.load()
                    if need_mask:
                        m = Image.open(io.BytesIO(doc.extract_image(smask)["image"])).convert("L")
                        if m.size != im.size:
                            m = m.resize(im.size)
                        im = im.convert("RGB")
                        im.putalpha(m)
                    target = "png" if (need_mask or fmt == "png" or ext not in ("jpg", "jpeg", "png")) and fmt != "jpg" else fmt if fmt != "original" else ext
                    if target in ("jpg", "jpeg"):
                        im = im.convert("RGB")
                        buf = io.BytesIO(); im.save(buf, "JPEG", quality=92); raw, ext = buf.getvalue(), "jpg"
                    else:
                        if im.mode == "CMYK":
                            im = im.convert("RGB")
                        buf = io.BytesIO(); im.save(buf, "PNG"); raw, ext = buf.getvalue(), "png"
                except Exception:  # noqa: BLE001
                    pass
            out.append((f"{name}.{ext}", raw))
    return out


# --------------------------------------------------------------------------- #
# PDF -> text / Markdown / HTML
# --------------------------------------------------------------------------- #
def to_text(data: bytes, page_marks: bool = True, pages: list[int] | None = None) -> str:
    doc = P._open(data)
    parts = []
    for pno in pages or range(1, len(doc) + 1):
        t = doc[pno - 1].get_text("text", sort=True).strip()
        parts.append(f"--- Page {pno} ---\n{t}" if page_marks else t)
    return "\n\n".join(parts).strip() + "\n"


def _md_escape(s: str) -> str:
    return s.replace("|", "\\|")


def _table_to_md(rows: list[list]) -> str:
    rows = [[_md_escape((c or "").replace("\n", " ").strip()) for c in r] for r in rows if r]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [j for j in range(width) if any(r[j] for r in rows)]       # drop columns that are empty everywhere
    rows = [[r[j] for j in keep] for r in rows]
    width = len(keep)
    if not width:
        return ""
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


_BULLET = re.compile(r"^\s*([\u2022\u25cf\u25aa\u2023\u00b7\-\*\u2013])\s+")
_NUMBERED = re.compile(r"^\s*(\d{1,3}[.)])\s+")


def to_markdown(data: bytes, pages: list[int] | None = None, page_marks: bool = False) -> str:
    """Heuristic conversion: headings come from font size relative to the body text, bold/italic spans are kept,
    bullet and numbered lists are normalised and detected tables become Markdown tables."""
    doc = P._open(data)
    sizes: Counter = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []) if b.get("type") == 0 else []:
                for sp in ln["spans"]:
                    if sp["text"].strip():
                        sizes[round(sp["size"])] += len(sp["text"])
    body = sizes.most_common(1)[0][0] if sizes else 11
    heads = sorted({s for s in sizes if s >= body * 1.15}, reverse=True)[:3]
    level = {s: i + 1 for i, s in enumerate(heads)}

    out: list[str] = []
    for pno in pages or range(1, len(doc) + 1):
        page = doc[pno - 1]
        if page_marks:
            out.append(f"<!-- page {pno} -->")
        tables = []
        try:
            tables = list(page.find_tables().tables)
        except Exception:  # noqa: BLE001
            pass
        trects = [fitz.Rect(t.bbox) for t in tables]
        items: list[tuple[float, float, str]] = []
        for t, r in zip(tables, trects):
            try:
                items.append((r.y0, r.x0, _table_to_md(t.extract())))
            except Exception:  # noqa: BLE001
                pass
        for b in page.get_text("dict", sort=True)["blocks"]:
            if b.get("type") != 0:
                continue
            br = fitz.Rect(b["bbox"])
            if any(br.intersects(tr) and (br & tr).get_area() > 0.5 * br.get_area() for tr in trects):
                continue
            para: list[str] = []
            for ln in b["lines"]:
                pieces = []
                for sp in ln["spans"]:
                    t = sp["text"]
                    if not t.strip():
                        pieces.append(t)
                        continue
                    core = t.strip()
                    lead, trail = t[:len(t) - len(t.lstrip())], t[len(t.rstrip()):]
                    bold, ital = bool(sp["flags"] & 16), bool(sp["flags"] & 2)
                    if level.get(round(sp["size"])):
                        bold = ital = False  # headings carry their own weight
                    if bold:
                        core = f"**{core}**"
                    if ital:
                        core = f"*{core}*"
                    pieces.append(lead + core + trail)
                line = "".join(pieces).strip()
                if line:
                    para.append(line)
            if not para:
                continue
            main = max((sp for ln in b["lines"] for sp in ln["spans"] if sp["text"].strip()),
                       key=lambda s: len(s["text"]), default=None)
            lv = level.get(round(main["size"])) if main else None
            if lv and len(" ".join(para)) < 140:
                txt = re.sub(r"\*+", "", " ".join(para))
                items.append((br.y0, br.x0, "#" * lv + " " + txt))
                continue
            # lists keep one item per line; ordinary paragraphs are re-flowed
            if all(_BULLET.match(re.sub(r"\*+", "", l)) or _NUMBERED.match(re.sub(r"\*+", "", l)) for l in para):
                lines = []
                for l in para:
                    plain = re.sub(r"\*+", "", l)
                    if _BULLET.match(plain):
                        lines.append("- " + _BULLET.sub("", l, count=1))
                    else:
                        lines.append(_NUMBERED.sub(lambda m: m.group(1).replace(")", ".") + " ", l, count=1))
                items.append((br.y0, br.x0, "\n".join(lines)))
            else:
                items.append((br.y0, br.x0, " ".join(para)))
        items.sort(key=lambda t: (round(t[0], 0), t[1]))
        out += [t[2] for t in items if t[2].strip()]
    md = "\n\n".join(out)
    md = md.replace("** **", " ").replace("****", "")
    return re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"


def to_html(data: bytes, title: str = "Document", pages: list[int] | None = None, layout: bool = False) -> str:
    """layout=False: clean reflowable HTML built from the Markdown pass. layout=True: absolutely-positioned
    pages that look like the PDF."""
    import html as _h

    doc = P._open(data)
    css = ("body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;line-height:1.55;color:#1f2937}"
           "table{border-collapse:collapse;margin:1rem 0}td,th{border:1px solid #d1d5db;padding:.35rem .6rem}th{background:#f3f4f6}"
           "h1,h2,h3{line-height:1.25}")
    if layout:
        body = []
        for pno in pages or range(1, len(doc) + 1):
            body.append(f'<div class="page">{doc[pno - 1].get_text("html")}</div>')
        css += ".page{position:relative;margin:1rem auto;border:1px solid #ddd;overflow:hidden}body{max-width:none}"
        return f"<!doctype html><html><head><meta charset='utf-8'><title>{_h.escape(title)}</title><style>{css}</style></head><body>{''.join(body)}</body></html>"
    md = to_markdown(data, pages)
    html_parts, buf, mode = [], [], None

    def flush():
        nonlocal buf, mode
        if not buf:
            return
        if mode == "ul":
            html_parts.append("<ul>" + "".join(f"<li>{x}</li>" for x in buf) + "</ul>")
        elif mode == "ol":
            html_parts.append("<ol>" + "".join(f"<li>{x}</li>" for x in buf) + "</ol>")
        elif mode == "table":
            head, *rows = buf
            html_parts.append("<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
                              + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")
        buf, mode = [], None

    def inline(s: str) -> str:
        s = _h.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        return re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)

    for block in md.split("\n\n"):
        block = block.strip()
        if not block or block.startswith("<!--"):
            continue
        lines = block.split("\n")
        if lines[0].startswith("#"):
            flush()
            m = re.match(r"(#+)\s+(.*)", lines[0])
            html_parts.append(f"<h{len(m.group(1))}>{inline(m.group(2))}</h{len(m.group(1))}>")
        elif lines[0].startswith("|"):
            flush(); mode = "table"
            buf = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines if not re.match(r"^\|\s*-", l)]
            flush()
        elif lines[0].startswith("- "):
            flush(); mode = "ul"; buf = [inline(l[2:]) for l in lines]; flush()
        elif re.match(r"\d+\. ", lines[0]):
            flush(); mode = "ol"; buf = [inline(re.sub(r"^\d+\.\s+", "", l)) for l in lines]; flush()
        else:
            flush()
            html_parts.append("<p>" + inline(" ".join(lines)) + "</p>")
    flush()
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{_h.escape(title)}</title><style>{css}</style></head><body>{''.join(html_parts)}</body></html>"


# --------------------------------------------------------------------------- #
# Crop & resize
# --------------------------------------------------------------------------- #
PAPER = {  # points (portrait)
    "A3": (841.89, 1190.55), "A4": (595.28, 841.89), "A5": (419.53, 595.28),
    "Letter": (612, 792), "Legal": (612, 1008), "Tabloid": (792, 1224),
}


def content_bbox(page: fitz.Page) -> fitz.Rect | None:
    r = fitz.Rect()
    r.x0 = r.y0 = 1e9
    r.x1 = r.y1 = -1e9
    found = False
    for b in page.get_text("blocks"):
        if b[6] == 0 and b[4].strip():
            r |= fitz.Rect(b[:4]); found = True
    for info in page.get_image_info():
        r |= fitz.Rect(info["bbox"]); found = True
    for d in page.get_drawings():
        dr = fitz.Rect(d["rect"])
        if dr.width > 0.5 or dr.height > 0.5:
            r |= dr; found = True
    return (r & page.rect) if found else None


def crop_pages(data: bytes, pages: list[int], margins: tuple[float, float, float, float] = (0, 0, 0, 0),
               auto: bool = False, pad: float = 8.0) -> bytes:
    """Crop by margins (left, top, right, bottom) in points, or automatically to the content (+pad).
    Sets the page's visible box; nothing is deleted from the file."""
    doc = P._open(data)
    l, t, r, b = margins
    for p in pages:
        page = doc[p - 1]
        base = page.mediabox
        if auto:
            bb = content_bbox(page)
            if not bb:
                continue
            box = fitz.Rect(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad) & page.rect
        else:
            box = fitz.Rect(page.rect.x0 + l, page.rect.y0 + t, page.rect.x1 - r, page.rect.y1 - b)
        if box.width < 20 or box.height < 20:
            raise ValueError(f"Page {p}: the crop would leave almost nothing.")
        # cropbox is in unrotated PDF space (y up); set_cropbox takes that for us from the visible rect
        page.set_cropbox(box * page.derotation_matrix if page.rotation else box)
    return P._save(doc)


def resize_pages(data: bytes, pages: list[int], size: str | tuple[float, float], fit: str = "fit",
                 margin: float = 0.0) -> bytes:
    """Put each chosen page onto a new sheet of `size` ('A4', 'Letter', ... or (w, h) in points).
    fit: 'fit' (keep proportions, centred), 'fill' (cover the sheet, may crop), 'stretch'.
    The sheet keeps the page's orientation."""
    src = P._open(data)
    out = fitz.open()
    chosen = set(pages)
    for i in range(len(src)):
        page = src[i]
        if (i + 1) not in chosen:
            out.insert_pdf(src, from_page=i, to_page=i)
            continue
        w, h = PAPER[size] if isinstance(size, str) else size
        pw, ph = page.rect.width, page.rect.height
        if pw > ph:
            w, h = max(w, h), min(w, h)
        else:
            w, h = min(w, h), max(w, h)
        new = out.new_page(width=w, height=h)
        box = fitz.Rect(margin, margin, w - margin, h - margin)
        if fit == "stretch":
            target = box
        else:
            k = (max if fit == "fill" else min)(box.width / pw, box.height / ph)
            tw, th = pw * k, ph * k
            cx, cy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
            target = fitz.Rect(cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2)
        new.show_pdf_page(target, src, i)
        if fit == "fill":   # the page overflows the sheet: hide what sticks out by cropping to the sheet
            pass
    return P._save(out)


# --------------------------------------------------------------------------- #
# Form fields (AcroForm)
# --------------------------------------------------------------------------- #
_FTYPES = {"Text": "text", "CheckBox": "check", "RadioButton": "radio", "ComboBox": "combo", "ListBox": "list"}


def page_fields(page: fitz.Page) -> list[dict]:
    fields = []
    for w in page.widgets() or []:
        kind = _FTYPES.get(w.field_type_string)
        if not kind:
            continue
        f = {"name": w.field_name, "type": kind, "rect": [round(v, 2) for v in w.rect],
             "readonly": bool(w.field_flags & 1), "value": w.field_value if w.field_value is not None else "",
             "size": w.text_fontsize or 0, "multiline": bool(w.field_flags & (1 << 12))}
        if kind == "check":
            f["value"] = bool(w.field_value) and str(w.field_value).lower() not in ("off", "false", "0", "")
        elif kind == "radio":
            try:
                f["on"] = w.on_state()
            except Exception:  # noqa: BLE001
                f["on"] = "Yes"
            f["value"] = str(w.field_value or "") if str(w.field_value or "") not in ("Off", "") else ""
        elif kind in ("combo", "list"):
            f["choices"] = [str(c[1] if isinstance(c, (list, tuple)) else c) for c in (w.choice_values or [])]
            f["value"] = str(w.field_value or "")
        fields.append(f)
    return fields


def has_fields(data: bytes) -> bool:
    doc = P._open(data)
    return bool(doc.is_form_pdf)


def fill_fields(doc_or_page, values: list[dict]) -> int:
    """values: [{name, value}] (value: str | bool). Returns how many widgets changed. Works on one page."""
    page = doc_or_page
    want = {v["name"]: v["value"] for v in values}
    count = 0
    for w in page.widgets() or []:
        name = w.field_name
        if name not in want:
            continue
        val = want[name]
        t = w.field_type_string
        try:
            if t == "CheckBox":
                w.field_value = w.on_state() if val else "Off"
            elif t == "RadioButton":
                w.field_value = w.on_state() if str(val) == str(w.on_state()) else "Off"
            else:
                w.field_value = str(val)
            w.update()
            count += 1
        except Exception:  # noqa: BLE001
            continue
    return count
