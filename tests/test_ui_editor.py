"""Integration test of the Edit PDF page: the custom component is replaced by a scripted fake that returns what the
real editor would send (apply / undo / redo / AI requests)."""
import sys
from pathlib import Path
import fitz
from streamlit.testing.v1 import AppTest
from make_pdfs import sample_pdf

ROOT = str(Path(__file__).resolve().parent.parent)
SCRIPT = f'''
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, {ROOT!r}); sys.path.insert(0, {ROOT!r} + "/tests")
import streamlit as st
import ui_pages, ai_more
CALLS = st.session_state.setdefault("calls", [])
def fake_editor(**kw):
    CALLS.append({{k: v for k, v in kw.items() if k != "model"}})
    return st.session_state.get("fake_result")
ui_pages._page_editor = fake_editor
ai_more.quick_client = lambda: ("client", "model")
ai_more.rewrite_text = lambda c, m, text, mode, generate=None: text.upper() + "!"
ui_pages._ai_available = lambda: True
ui_pages.edit_tool()
'''


def make():
    at = AppTest.from_string(SCRIPT, default_timeout=60)
    at.session_state["edit_handoff"] = {"name": "t.pdf", "data": sample_pdf(4, False)}
    return at.run()


def ok(at):
    assert not at.exception, [e.value for e in at.exception]
    return at


def state(at):
    return at.session_state["edit"]


def send(at, **result):
    at.session_state["fake_result"] = {"nonce": result.pop("nonce", None) or str(len(str(result))) + str(id(result)), **result}
    return ok(at.run())


def test_apply_undo_redo_across_pages():
    at = ok(make())
    assert at.session_state["calls"][-1]["hostUndo"] is False and at.session_state["calls"][-1]["aiEnabled"] is True
    m = ui_pages_model(at)
    edit = {"type": "text", "x": 72, "y": 400, "text": "NEW NOTE", "size": 14, "color": "#000000", "flags": 0}
    at.number_input(key="ve_page").set_value(3).run()
    send(at, nonce="a1", page=3, edits=[edit])
    s = state(at)
    assert len(s["versions"]) == 2 and s["pages"] == [3] and "NEW NOTE" in fitz.open(stream=s["versions"][-1])[2].get_text()
    at.number_input(key="ve_page").set_value(1).run()
    assert at.session_state["calls"][-1]["hostUndo"] is True
    send(at, nonce="u1", action="undo")                          # Ctrl+Z in the editor on page 1 undoes the page-3 change...
    s = state(at)
    assert len(s["versions"]) == 1 and len(s["redo"]) == 1
    assert at.session_state["ve_page"] == 3                       # ...and jumps back to the page that changed
    assert at.session_state["calls"][-1]["hostRedo"] is True
    send(at, nonce="r1", action="redo")
    assert len(state(at)["versions"]) == 2 and not state(at)["redo"]
    ok(at.button(key="ed_undo").click().run())                    # bottom buttons share the same history
    assert len(state(at)["versions"]) == 1
    ok(at.button(key="ed_redo").click().run())
    assert len(state(at)["versions"]) == 2


def test_new_change_clears_redo():
    at = ok(make())
    e = lambda t: {"type": "text", "x": 72, "y": 400, "text": t, "size": 12, "color": "#000000", "flags": 0}
    send(at, nonce="a", page=1, edits=[e("one")]); send(at, nonce="u", action="undo")
    assert state(at)["redo"]
    send(at, nonce="b", page=1, edits=[e("two")])
    assert not state(at)["redo"] and len(state(at)["versions"]) == 2


def test_ai_request_is_answered_through_next_render():
    at = ok(make())
    send(at, nonce="ai1", action="ai", mode="grammar", text="teh text", reqId="req42")
    assert at.session_state["ve_ai"] == {"id": "req42", "text": "TEH TEXT!"}
    assert at.session_state["calls"][-1]["ai"] == {"id": "req42", "text": "TEH TEXT!"}   # passed to the component


def test_ai_errors_are_returned_not_raised():
    at = make()
    at.session_state["fake_result"] = None
    at.run()
    import ai_more
    src = SCRIPT.replace('ai_more.rewrite_text = lambda c, m, text, mode, generate=None: text.upper() + "!"',
                         'def boom(*a, **k): raise RuntimeError("quota exceeded")\nai_more.rewrite_text = boom')
    at2 = AppTest.from_string(src, default_timeout=60)
    at2.session_state["edit_handoff"] = {"name": "t.pdf", "data": sample_pdf(2, False)}
    ok(at2.run())
    send(at2, nonce="x", action="ai", mode="shorten", text="hello", reqId="r9")
    assert "quota exceeded" in at2.session_state["ve_ai"]["error"] and at2.session_state["ve_ai"]["id"] == "r9"


def test_find_replace_whole_document_preview():
    at = ok(make())
    at.radio(key="rep_scope").set_value("All pages").run()
    at.text_input(key="rep_find").set_value("page 2").run()
    ok(at)
    assert any("match(es)" in m.value and "page(s)" in m.value for m in at.markdown)
    at.text_input(key="rep_repl").set_value("Seite 2").run()
    ok(at.button(key="rep_apply").click().run())
    s = state(at)
    assert len(s["versions"]) == 2
    words = [w[4] for w in fitz.open(stream=s["versions"][-1])[1].get_text("words")]
    assert "Seite" in words and "page" not in words


def ui_pages_model(at):
    return None
