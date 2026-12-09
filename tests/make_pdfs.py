"""Builds small realistic PDFs for the tests."""
import io, random
import fitz
from PIL import Image


def noisy_jpeg(w=1600, h=1200, seed=1):
    random.seed(seed)
    im = Image.effect_noise((w, h), 60).convert("RGB")
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=95); return buf.getvalue()


def sample_pdf(pages=5, with_image=True) -> bytes:
    d = fitz.open()
    jpg = noisy_jpeg()
    for i in range(pages):
        p = d.new_page()
        p.insert_text((72, 90), f"Chapter {i+1}", fontname="hebo", fontsize=24)
        p.insert_textbox(fitz.Rect(72, 110, 520, 300), f"Body text of page {i+1}. " * 12, fontsize=11, fontname="helv")
        p.insert_text((72, 320), "\u2022 first point", fontname="helv", fontsize=11) if False else None
        if with_image and i == 0:
            p.insert_image(fitz.Rect(72, 340, 522, 640), stream=jpg)
    return d.tobytes()


def form_pdf() -> bytes:
    d = fitz.open(); p = d.new_page()
    p.insert_text((72, 70), "Application form", fontsize=16)
    def w(kind, name, rect, **kw):
        wd = fitz.Widget(); wd.field_type = kind; wd.field_name = name; wd.rect = fitz.Rect(*rect)
        for k, v in kw.items(): setattr(wd, k, v)
        p.add_widget(wd)
    w(fitz.PDF_WIDGET_TYPE_TEXT, "full_name", (72, 100, 300, 120), field_value="")
    w(fitz.PDF_WIDGET_TYPE_CHECKBOX, "agree", (72, 140, 90, 158))
    w(fitz.PDF_WIDGET_TYPE_COMBOBOX, "country", (72, 180, 250, 200), choice_values=["Pakistan", "India", "UK"], field_value="Pakistan")
    return d.tobytes()
