import io

import fitz
from PIL import Image

import page_tools as P


def pdf(*texts):
    doc = fitz.open()
    for t in texts:
        doc.new_page().insert_text((72, 72), t)
    return doc.tobytes()


def text(data):
    return [p.get_text().strip() for p in fitz.open(stream=data, filetype="pdf")]


def test_merge_and_organise():
    merged = P.merge([pdf("A", "B"), pdf("C")])
    assert text(merged) == ["A", "B", "C"]
    out = P.organise(merged, [(2, 90), (0, 0)])
    assert text(out) == ["C", "A"]
    assert fitz.open(stream=out, filetype="pdf")[0].rotation == 90


def test_sign_lands_bottom_right_on_rotated_page():
    buf = io.BytesIO()
    Image.new("RGB", (100, 40), "black").save(buf, "PNG")
    doc = fitz.open()
    doc.new_page().set_rotation(90)
    out = P.sign(doc.tobytes(), buf.getvalue(), 0, 1.0, 1.0, 0.25)
    pix = fitz.open(stream=out, filetype="pdf")[0].get_pixmap()
    assert pix.pixel(pix.width - 5, pix.height - 5) == (0, 0, 0)
    assert pix.pixel(5, 5) == (255, 255, 255)
