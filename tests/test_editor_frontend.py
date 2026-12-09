"""Drives the real editor_component/index.html in headless Chromium and checks what it sends back to Streamlit."""
import json
from pathlib import Path
import fitz, pytest
import pdf_tools as T

pw = pytest.importorskip("playwright.sync_api")
HTML = (Path(__file__).resolve().parent.parent / "editor_component" / "index.html").as_uri()


def build_pdf():
    d = fitz.open(); p = d.new_page(width=500, height=400)
    p.insert_font("r", fontfile=str(Path(T.__file__).parent / "fonts/LiberationSerif-Regular.ttf"))
    for i, t in enumerate(["First line of text", "Second line of text", "Third line of text"]):
        p.insert_text((40, 50 + i * 30), t, fontname="r", fontsize=12)
    def w(kind, name, rect, **kw):
        wd = fitz.Widget(); wd.field_type = kind; wd.field_name = name; wd.rect = fitz.Rect(*rect)
        for k, v in kw.items(): setattr(wd, k, v)
        p.add_widget(wd)
    w(fitz.PDF_WIDGET_TYPE_TEXT, "full_name", (40, 200, 260, 220))
    w(fitz.PDF_WIDGET_TYPE_CHECKBOX, "agree", (40, 240, 58, 258))
    w(fitz.PDF_WIDGET_TYPE_COMBOBOX, "country", (40, 280, 200, 300), choice_values=["Pakistan", "India", "UK"], field_value="Pakistan")
    return d.tobytes()


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


class Ed:
    def __init__(self, browser, **args):
        self.data = build_pdf()
        self.model = T.page_model(self.data, 0)
        self.pg = browser.new_page(viewport={"width": 1000, "height": 900})
        self.errors = []
        self.pg.on("pageerror", lambda e: self.errors.append(str(e)))
        self.pg.add_init_script("window.__sent=[];const _pm=window.postMessage.bind(window);window.postMessage=(m,o)=>{if(m&&m.type==='streamlit:setComponentValue')window.__sent.push(m.value);else _pm(m,o||'*')};")
        self.pg.goto(HTML)
        self.render(**args)

    def render(self, **args):
        a = {"token": "t1", "page": 1, "model": self.model, **args}
        self.pg.evaluate("a=>window.postMessage({type:'streamlit:render',args:a,theme:{base:'light'}},'*')", a)
        self.pg.wait_for_function("document.querySelector('#page').style.width!==''")
        self.pg.wait_for_timeout(200)
        self.box = self.pg.locator("#page").bounding_box()
        self.k = self.box["width"] / self.model["pw"]

    def xy(self, x, y):
        return self.box["x"] + x * self.k, self.box["y"] + y * self.k

    def line(self, i, fx=.3):
        r = self.model["lines"][i]["rect"]
        return self.xy(r[0] + (r[2] - r[0]) * fx, (r[1] + r[3]) / 2)

    def drag(self, a, b, shift=False):
        m = self.pg.mouse
        if shift: self.pg.keyboard.down("Shift")
        m.move(*self.xy(*a)); m.down(); m.move(*self.xy(*b), steps=6); m.up()
        if shift: self.pg.keyboard.up("Shift")

    def tool(self, name): self.pg.click(f"#tool_{name}")
    def label(self): return self.pg.inner_text("#apply")
    def state(self, expr): return self.pg.evaluate(expr)

    def apply(self):
        self.pg.click("#apply"); return self.pg.evaluate("window.__sent")[-1]


@pytest.fixture
def ed(browser):
    e = Ed(browser)
    yield e
    assert not e.errors, e.errors
    e.pg.close()


def test_marquee_select_then_bold_and_size(ed):
    ed.drag((30, 30), (300, 130))                                   # box over the three text lines
    assert ed.state("lineSel.size") == 3
    ed.pg.click("#bold")
    assert ed.label() == "Apply 3 changes" and ed.state("items.every(i=>i.type==='replace'&&(i.flags&16))")
    ed.pg.fill("#size", "18")
    sent = ed.apply()
    assert [e["size"] for e in sent["edits"]] == [18, 18, 18] and all(e["flags"] & 16 for e in sent["edits"])
    out, w = T.apply_edits(ed.data, 0, sent["edits"])
    assert "Second line of text" in fitz.open(stream=out)[0].get_text() and not w


def test_format_painter_group(ed):
    ed.drag((30, 30), (300, 45))                                    # select line 1
    ed.pg.click("#bold"); ed.pg.fill("#size", "20")
    ed.tool("painter")                                              # with a selection: copies its style
    assert "Style copied" in ed.pg.inner_text("#hint")
    ed.drag((30, 60), (300, 120))                                   # paint lines 2 and 3 with one drag
    sty = ed.state("items.map(i=>[i.lineId,i.size,i.flags&16])")
    assert sorted(sty) == [[0, 20, 16], [1, 20, 16], [2, 20, 16]]


def test_shift_click_and_group_drag_delete(ed):
    ed.tool("shape"); ed.drag((300, 100), (380, 150)); ed.drag((300, 200), (380, 250))
    ed.tool("edit")
    ed.pg.mouse.click(*ed.xy(300, 125)); ed.pg.keyboard.down("Shift"); ed.pg.mouse.click(*ed.xy(300, 225)); ed.pg.keyboard.up("Shift")
    assert ed.state("multi.size") == 2
    before = ed.state("items.map(i=>i.rect[0])")
    ed.drag((300, 125), (330, 125))
    after = ed.state("items.map(i=>i.rect[0])")
    assert all(abs(a - b - 30) < 1.5 for a, b in zip(after, before))
    ed.pg.keyboard.press("Delete"); assert ed.state("items.length") == 0


def test_pen_shapes_note(ed):
    ed.tool("pen"); ed.drag((300, 40), (420, 90))
    assert ed.state("items[0].type") == "pen" and ed.state("items[0].pts.length") > 3
    ed.tool("shape")
    for kind, a, b in (("rect", (300, 120), (380, 170)), ("ellipse", (300, 190), (380, 240)), ("arrow", (400, 120), (470, 170)), ("line", (400, 190), (470, 240))):
        ed.pg.select_option("#shapeKind", kind); ed.drag(a, b)
    assert ed.state("items.slice(1).map(i=>i.kind)") == ["rect", "ellipse", "arrow", "line"]
    ed.tool("note"); ed.pg.mouse.click(*ed.xy(300, 300)); ed.pg.keyboard.type("Check this"); ed.pg.keyboard.press("Control+Enter")
    sent = ed.apply()
    assert [e["type"] for e in sent["edits"]] == ["pen", "shape", "shape", "shape", "shape", "note"]
    out, w = T.apply_edits(ed.data, 0, sent["edits"])
    pg = fitz.open(stream=out)[0]
    assert not w and len(pg.get_drawings()) >= 5 and [a.info["content"] for a in pg.annots() if a.type[0] == 0] == ["Check this"]


def test_shift_constrains_shapes(ed):
    ed.tool("shape"); ed.pg.select_option("#shapeKind", "rect"); ed.drag((300, 100), (380, 140), shift=True)
    r = ed.state("items[0].rect"); assert abs((r[2] - r[0]) - (r[3] - r[1])) < 1


def test_form_fill_roundtrip(ed):
    assert ed.state("A.fields.length") == 3 and not ed.pg.is_disabled("#tool_form")
    ed.tool("form")
    ed.pg.fill(".ff input[type=text]", "Muhammad Shayan"); ed.pg.check(".ff input[type=checkbox]"); ed.pg.select_option(".ff select", "UK")
    sent = ed.apply()
    assert {e["name"]: e["value"] for e in sent["edits"]} == {"full_name": "Muhammad Shayan", "agree": True, "country": "UK"}
    out, w = T.apply_edits(ed.data, 0, sent["edits"])
    v = {f["name"]: f["value"] for f in T.page_model(out, 0)["fields"]}
    assert v == {"full_name": "Muhammad Shayan", "agree": True, "country": "UK"} and not w
    ed.pg.uncheck(".ff input[type=checkbox]")                       # back to the original value -> no edit left over
    assert ed.state("items.filter(i=>i.name==='agree').length") == 0


def test_signature_type_and_saved(ed):
    ed.pg.click("#tool_sig"); ed.pg.click("#sigTabType"); ed.pg.fill("#sigText", "Shayan"); ed.pg.click("#sigUse")
    ed.pg.wait_for_function("items.length===1")
    it = ed.state("items[0]"); assert it["type"] == "image" and it["data"].startswith("data:image/png")
    assert ed.pg.locator("#sigSaved .s").count() == 1
    ed.pg.click("#sigTabDraw"); ed.pg.click("#sigUse")              # empty canvas: nothing is placed
    assert "Draw your signature first" in ed.pg.inner_text("#sigMsg") and ed.state("items.length") == 1
    box = ed.pg.locator("#sigC").bounding_box(); m = ed.pg.mouse
    m.move(box["x"] + 40, box["y"] + 60); m.down(); m.move(box["x"] + 200, box["y"] + 100, steps=8); m.up()
    ed.pg.click("#sigUse"); ed.pg.wait_for_function("items.length===2")
    ed.pg.click("#sigSaved .s >> nth=0"); ed.pg.wait_for_function("items.length===3")


def test_undo_redo_and_host_undo(ed):
    ed.tool("shape"); ed.drag((300, 100), (380, 150)); ed.pg.fill("#width", "6")
    assert ed.state("items[0].width") == 6
    ed.pg.evaluate("document.activeElement.blur()")                 # leave the number box so Ctrl+Z reaches the editor history
    ed.pg.keyboard.press("Control+z"); assert ed.state("items[0].width") == 2
    ed.pg.keyboard.press("Control+z"); assert ed.state("items.length") == 0
    ed.pg.keyboard.press("Control+y"); assert ed.state("items.length") == 1
    ed.pg.evaluate("window.__sent.length=0")
    ed.render(hostUndo=True, hostRedo=False)                        # nothing pending but earlier applied changes exist
    for _ in range(ed.state("undoStack.length") + 1):               # walk the local history down, then one more
        ed.pg.keyboard.press("Control+z")
    sent = ed.pg.evaluate("window.__sent")
    assert sent and sent[-1]["action"] == "undo"


def test_ai_roundtrip(ed):
    ed.render(aiEnabled=True)
    ed.tool("edit"); ed.pg.mouse.click(*ed.line(1))
    assert ed.pg.locator(".aibar").count() == 1
    ed.pg.click(".aibar button[data-mode=grammar]")
    req = ed.pg.evaluate("window.__sent")[-1]
    assert req["action"] == "ai" and req["mode"] == "grammar" and req["text"] == "Second line of text"
    ed.render(aiEnabled=True, ai={"id": req["reqId"], "text": "The second line of text."})
    assert ed.pg.input_value("textarea.ed") == "The second line of text."
    ed.pg.keyboard.press("Enter")
    assert ed.state("items[0].text") == "The second line of text."


def test_clipboard_and_nudge(ed):
    ed.tool("shape"); ed.drag((300, 100), (380, 150)); ed.tool("edit"); ed.pg.mouse.click(*ed.xy(300, 125))
    ed.pg.keyboard.press("Control+c"); ed.pg.keyboard.press("Control+v")
    assert ed.state("items.length") == 2
    ed.pg.keyboard.press("Shift+ArrowRight"); r = ed.state("items.map(i=>i.rect[0])")
    assert abs(r[1] - r[0] - 22) < 1.5
    ed.pg.keyboard.press("Control+a"); assert ed.state("multi.size") == 2 and ed.state("lineSel.size") == len(ed.model["lines"])
