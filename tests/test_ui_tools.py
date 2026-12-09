"""Smoke-test every new Streamlit tool page with a fake upload (Streamlit's AppTest can't upload files)."""
import io, sys
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
from make_pdfs import sample_pdf

ROOT = str(Path(__file__).resolve().parent.parent)

SCRIPT = '''
import sys, io, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, {root!r}); sys.path.insert(0, {root!r} + "/tests")
import streamlit as st
from make_pdfs import sample_pdf
import ui_tools

class Up(io.BytesIO):
    def __init__(self, name, data): super().__init__(data); self.name = name; self.size = len(data)
    def getvalue(self): return super().getvalue()

_orig = st.file_uploader
def fake(label, type=None, accept_multiple_files=False, key=None, **k):
    f = Up("sample.pdf", sample_pdf(5))
    return [f] if accept_multiple_files else f
st.file_uploader = fake
ui_tools.{fn}()
'''


def run(fn):
    at = AppTest.from_string(SCRIPT.format(root=ROOT, fn=fn), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def click(at, key):
    btn = next(b for b in at.button if b.key == key)
    btn.click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_compress_page():
    at = click(run("compress_tool"), "cmp_go")
    assert any("Saved" in m.label for m in at.metric)


def test_split_page():
    at = run("split_tool")
    assert any("file(s)" in m.value for m in at.markdown)
    click(at, "spl_go")
    assert any("Created" in s.value for s in at.success)


def test_protect_page():
    at = run("protect_tool")
    at.text_input(key="pw_new").set_value("secret").run()
    at.text_input(key="pw_new2").set_value("secret").run()
    click(at, "pw_go")
    assert at.success


def test_images_page():
    at = click(run("images_tool"), "img_go")
    assert any("Found" in s.value for s in at.success)


def test_text_page():
    at = click(run("text_tool"), "txt_go")
    assert any("Done" in s.value for s in at.success)


def test_crop_page():
    at = run("crop_tool")
    click(at, "crop_go")
    assert any("Done" in s.value for s in at.success)
