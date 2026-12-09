import fitz
import pdf_tools as T
from make_pdfs import sample_pdf, form_pdf


def words(page):
    return [w[4] for w in page.get_text("words", sort=True)]


def test_replace_keeps_tail_and_punctuation():
    src = sample_pdf(2, False)
    ms = T.find_all(src, "page 2", [2])
    assert len(ms) == 12 and "Body text of" in ms[0]["context"]
    out, n = T.replace_matches(src, ms, "Seite \u2013 2")
    assert n == 12
    w = words(fitz.open(stream=out)[1])
    assert w.count("Seite") == 12 and w.count("\u2013") == 12 and w.count("Body") == 12
    assert "page" not in w                                    # the old text is really gone
    assert fitz.open(stream=out)[0].get_text() == fitz.open(stream=src)[0].get_text()   # other pages untouched


def test_replace_text_longer_than_match_shifts_tail():
    src = sample_pdf(1, False)
    out, n = T.replace_text(src, "Body", "A much longer replacement", [1])
    assert n >= 1
    pg = fitz.open(stream=out)[0]
    assert pg.search_for("replacement") and all(r.x1 <= pg.rect.x1 for r in pg.search_for("longer"))


def test_apply_edits_keeps_unicode_dashes():
    src = sample_pdf(1, False)
    m = T.page_model(src, 0)
    L = m["lines"][0]
    out, warns = T.apply_edits(src, 0, [{"type": "replace", "rect": L["rect"], "origin": L["origin"],
                                         "text": "2023F\u00adBSE\u2011081 \u2013 \u2022 \u2019", "size": L["size"],
                                         "color": "#000000", "font": "", "flags": L["flags"], "bg": "#ffffff"}])
    txt = fitz.open(stream=out)[0].get_text()
    assert "2023F-BSE-081" in txt and "\u2013" in txt and "\u2022" in txt and not warns


def test_drawing_items_and_notes():
    src = form_pdf()
    out, w = T.apply_edits(src, 0, [
        {"type": "pen", "pts": [[100, 300], [140, 320], [180, 300]], "color": "#d62828", "width": 3},
        {"type": "shape", "kind": "rect", "rect": [72, 360, 200, 420], "color": "#1d4ed8", "width": 2, "fill": True},
        {"type": "shape", "kind": "ellipse", "rect": [220, 360, 340, 420], "color": "#16a34a", "width": 2, "fill": False},
        {"type": "shape", "kind": "arrow", "p0": [80, 500], "p1": [260, 460], "color": "#000000", "width": 3},
        {"type": "shape", "kind": "line", "p0": [80, 520], "p1": [260, 540], "color": "#7c3aed", "width": 2},
        {"type": "note", "x": 400, "y": 100, "text": "Check this", "color": "#ffd60a"}])
    pg = fitz.open(stream=out)[0]
    assert not w and len(pg.get_drawings()) >= 5
    assert [a.info["content"] for a in pg.annots()] == ["Check this"]


def test_form_fill_through_editor():
    src = form_pdf()
    m = T.page_model(src, 0)
    assert {f["name"] for f in m["fields"]} == {"full_name", "agree", "country"}
    out, w = T.apply_edits(src, 0, [{"type": "field", "name": "full_name", "value": "Shayan"},
                                    {"type": "field", "name": "agree", "value": True},
                                    {"type": "field", "name": "country", "value": "UK"}])
    v = {f["name"]: f["value"] for f in T.page_model(out, 0)["fields"]}
    assert v["full_name"] == "Shayan" and v["agree"] is True and v["country"] == "UK" and not w
