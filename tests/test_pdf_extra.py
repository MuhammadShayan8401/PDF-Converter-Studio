import io, zipfile
import fitz, pytest
import pdf_extra as X
import pdf_tools as P
from make_pdfs import sample_pdf, form_pdf, noisy_jpeg


def test_compress_shrinks_and_keeps_pages():
    src = sample_pdf(4)
    out = X.compress(src, quality=40, max_dpi=72)
    assert len(out) < len(src) * 0.6
    assert P.page_count(out) == 4
    assert "Chapter 3" in fitz.open(stream=out)[2].get_text()


def test_compress_never_grows():
    tiny = sample_pdf(1, with_image=False)
    assert len(X.compress(tiny)) <= len(tiny)


def test_split_modes():
    src = sample_pdf(7, with_image=False)
    r = X.split_pdf(src, "ranges", "doc", "1-3, 5, 6-7")
    assert [P.page_count(b) for _, b in r] == [3, 1, 2]
    assert [n for n, _ in r][0] == "doc_p1-3.pdf"
    e = X.split_pdf(src, "every", "doc", every=3)
    assert [P.page_count(b) for _, b in e] == [3, 3, 1]
    s = X.split_pdf(src, "single", "doc")
    assert len(s) == 7 and "Chapter 4" in fitz.open(stream=s[3][1])[0].get_text()
    with pytest.raises(ValueError):
        X.split_pdf(src, "ranges", "doc", "99")


def test_protect_unlock_roundtrip():
    src = sample_pdf(2, with_image=False)
    enc = X.protect(src, user_pw="open", owner_pw="own", allow={"print": False, "copy": False, "modify": False, "annotate": True})
    info = X.protection_info(enc)
    assert info["needs_password"] and info["encrypted"]
    with pytest.raises(ValueError):
        X.unlock(enc, "wrong")
    dec = X.unlock(enc, "open")
    assert not X.protection_info(dec)["encrypted"] and P.page_count(dec) == 2
    d = fitz.open(stream=enc); d.authenticate("open")
    assert not (d.permissions & fitz.PDF_PERM_PRINT) and not (d.permissions & fitz.PDF_PERM_COPY)


def test_permissions_only_protection_opens_without_password():
    enc = X.protect(sample_pdf(1, False), user_pw="", owner_pw="own", allow={"copy": False})
    info = X.protection_info(enc)
    assert info["encrypted"] and not info["needs_password"] and info["restricted"] == ["Copying text and images"]
    assert not X.protection_info(X.unlock(enc))["encrypted"]


def test_extract_images():
    imgs = X.extract_images(sample_pdf(3))
    assert len(imgs) == 1 and imgs[0][0].endswith((".jpg", ".png"))
    png = X.extract_images(sample_pdf(3), fmt="png")
    assert png[0][0].endswith(".png")
    assert X.extract_images(sample_pdf(2, False)) == []


def test_text_markdown_html():
    src = sample_pdf(2, with_image=False)
    assert "Body text of page 2" in X.to_text(src)
    md = X.to_markdown(src)
    assert md.startswith("# Chapter 1") and "Body text of page 1" in md
    html = X.to_html(src, "T")
    assert "<h1>Chapter 1</h1>" in html and "<p>" in html
    assert "class=\"page\"" in X.to_html(src, layout=True)


def test_markdown_table_and_lists():
    d = fitz.open(); p = d.new_page()
    p.insert_text((72, 80), "Report", fontname="hebo", fontsize=22)
    y = 120
    for row in (["Name", "Qty"], ["Apple", "3"], ["Pear", "5"]):
        for j, c in enumerate(row):
            p.insert_text((80 + j * 150, y), c, fontsize=11)
        y += 22
    p.draw_rect(fitz.Rect(72, 105, 372, y - 12), color=(0, 0, 0), width=0.8)
    for k in range(1, 3): p.draw_line((72, 105 + 22 * k), (372, 105 + 22 * k)); 
    p.draw_line((222, 105), (222, y - 12))
    p.insert_text((72, 250), "\u2022 First", fontsize=11); p.insert_text((72, 266), "\u2022 Second", fontsize=11)
    md = X.to_markdown(d.tobytes())
    assert "# Report" in md and "| Name | Qty |" in md and "- First" in md


def test_crop_and_resize():
    src = sample_pdf(2, with_image=False)
    c = X.crop_pages(src, [1], margins=(50, 40, 50, 100))
    r = fitz.open(stream=c)[0].rect
    assert round(r.width) == 495 and round(r.height) == 702 and fitz.open(stream=c)[1].rect.width > 590
    a = X.crop_pages(src, [1, 2], auto=True)
    assert fitz.open(stream=a)[0].rect.height < 400
    L = X.resize_pages(src, [1, 2], "Letter")
    assert [round(v) for v in fitz.open(stream=L)[0].rect[2:]] == [612, 792]
    assert "Chapter 2" in fitz.open(stream=L)[1].get_text()
    land = fitz.open(); lp = land.new_page(width=800, height=500); lp.insert_text((50, 50), "wide")
    assert fitz.open(stream=X.resize_pages(land.tobytes(), [1], "A4"))[0].rect.width > 800 * 0 + 800


def test_forms():
    src = form_pdf()
    assert X.has_fields(src)
    f = {x["name"]: x for x in X.page_fields(fitz.open(stream=src)[0])}
    assert set(f) == {"full_name", "agree", "country"} and f["country"]["choices"] == ["Pakistan", "India", "UK"]
    d = fitz.open(stream=src); pg = d[0]
    n = X.fill_fields(pg, [{"name": "full_name", "value": "Shayan"}, {"name": "agree", "value": True}, {"name": "country", "value": "UK"}])
    assert n == 3
    out = fitz.open(stream=d.tobytes())
    v = {x["name"]: x["value"] for x in X.page_fields(out[0])}
    assert v["full_name"] == "Shayan" and v["agree"] is True and v["country"] == "UK"
