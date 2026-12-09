import io, json
import fitz, pytest
import ai_more as M
import pdf_tools as P


def pdf_with(lines_by_page):
    d = fitz.open()
    for lines in lines_by_page:
        p = d.new_page()
        for i, t in enumerate(lines):
            p.insert_text((72, 90 + i * 20), t, fontname="helv", fontsize=11)
    return d.tobytes()


class Fake:
    """Stands in for ai_tools.generate: records the prompt, returns a canned answer."""
    def __init__(self, reply): self.reply, self.calls = reply, []
    def __call__(self, client, model, contents, system=None, temperature=0.2, json_out=False):
        self.calls.append({"contents": contents, "system": system, "json": json_out})
        return self.reply


def test_rewrite_cleans_output_and_keeps_single_line():
    g = Fake('```\n"The second line of text."\n```')
    out = M.rewrite_text(None, "m", "Second line of text", "grammar", generate=g)
    assert out == "The second line of text." and "2023F-BSE-081" in g.calls[0]["system"]
    assert "Fix spelling" in g.calls[0]["contents"]
    with pytest.raises(ValueError): M.rewrite_text(None, "m", "  ", "grammar", generate=g)
    with pytest.raises(ValueError): M.rewrite_text(None, "m", "x", "nope", generate=g)
    assert M.rewrite_text(None, "m", "a b", "shorten", generate=Fake("a\n  b")) == "a b"


def test_extract_structured_grounding_flags_made_up_values():
    inv = pdf_with([["ACME Traders Ltd", "Invoice No: INV-1042", "Date: 12 March 2026", "Total: 1,250.00 USD"]])
    reply = json.dumps({"Vendor name": "ACME Traders Ltd", "Invoice number": "INV-1042", "Total": "1250.00", "Tax": "190.00",
                        "Due date": None})
    g = Fake(reply)
    r = M.extract_structured(None, "m", inv, ["Vendor name", "Invoice number", "Total", "Tax", "Due date"], generate=g)
    assert r["source"] == "text" and r["values"]["Vendor name"] == "ACME Traders Ltd" and g.calls[0]["json"]
    assert r["ungrounded"] == ["Tax"]                               # 190.00 is nowhere in the document; 1250.00 matches 1,250.00
    with pytest.raises(ValueError): M.extract_structured(None, "m", inv, ["", " "], generate=g)
    with pytest.raises(ValueError): M.extract_structured(None, "m", inv, ["x"], generate=Fake("[1,2]"))


def test_extract_excel_and_frame():
    rows = [{"file": "a.pdf", "values": {"Vendor": "ACME", "Items (name, qty)": [{"name": "Bolt", "qty": 3}, {"name": "Nut", "qty": 5}]}, "ungrounded": [], "source": "text"}]
    fields = ["Vendor", "Items (name, qty)"]
    df = M.results_frame(rows, fields)
    assert df.loc[0, "Vendor"] == "ACME" and "name: Bolt" in df.loc[0, "Items (name, qty)"]
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(M.results_xlsx(rows, fields)))
    assert wb.sheetnames == ["Summary", "Items"] and wb["Items"].max_row == 3


def test_scanned_pdf_is_sent_as_images():
    d = fitz.open(); d.new_page(); d.new_page()
    kind, content = M.doc_content(d.tobytes())
    assert kind == "images" and len(content) == 2 and content[0][:4] == b"\x89PNG"


def test_compare_finds_word_level_changes_and_marks_pdfs():
    old = pdf_with([["Payment is due in 30 days.", "Late fee is 2 percent.", "Signed by John."], ["Appendix A", "Delivery in May."]])
    new = pdf_with([["Payment is due in 45 days.", "Late fee is 2 percent.", "A new clause was added here.", "Signed by John."], ["Appendix A"]])
    r = M.compare_pdfs(old, new)
    kinds = {(c["kind"], c["old"], c["new"]) for c in r["changes"]}
    assert ("changed", "30", "45") in kinds
    assert any(c["kind"] == "added" and "new clause" in c["new"] for c in r["changes"])
    assert any(c["kind"] == "removed" and "Delivery in May." in c["old"] and c["page_a"] == 2 for c in r["changes"])
    assert 50 < r["stats"]["similarity"] < 100 and r["stats"]["changed"] == 1
    marked_old = M.mark_changes(old, [(c["page_a"], c["old"]) for c in r["changes"] if c["old"]], "old")
    marked_new = M.mark_changes(new, [(c["page_b"], c["new"]) for c in r["changes"] if c["new"]], "new")
    assert len(list(fitz.open(stream=marked_old)[1].annots())) >= 1 and len(list(fitz.open(stream=marked_new)[0].annots())) >= 2
    assert M.compare_pdfs(old, old)["changes"] == []
    assert M.compare_pdfs(old, pdf_with([["PAYMENT IS DUE IN 30 DAYS.", "Late fee is 2 percent.", "Signed by John."], ["Appendix A", "Delivery in May."]]), ignore_case=True)["changes"] == []


def test_compare_summary_prompt():
    g = Fake("- Payment term changed (p.1)")
    out = M.summarize_changes(None, "m", [{"kind": "changed", "page_a": 1, "page_b": 1, "old": "30", "new": "45"}], generate=g)
    assert out.startswith("- Payment") and "OLD: 30 | NEW: 45" in g.calls[0]["contents"]


def test_quiz_validation_shuffle_and_exports():
    raw = json.dumps({"title": "Chapter 1", "questions": [
        {"q": "What is 2+2?", "options": ["4", "3", "5", "6"], "answer": 0, "explanation": "Basic arithmetic.", "page": 1},
        {"q": "What is 2+2?", "options": ["4", "3", "5", "6"], "answer": 0, "explanation": "dup"},                 # duplicate -> dropped
        {"q": "Bad options", "options": ["a", "a", "b", "c"], "answer": 1, "explanation": ""},                    # repeated option -> dropped
        {"q": "Bad index", "options": ["a", "b", "c", "d"], "answer": 9, "explanation": ""},
        {"q": "Capital of France?", "options": ["Paris", "Rome", "Oslo", "Bern"], "answer": 0, "explanation": "Paris."}],
        "flashcards": [{"front": "Term", "back": "Definition"}, {"front": "", "back": "x"}]})
    quiz = M.make_quiz(None, "m", "text", generate=Fake(raw), seed=3)
    assert [q["q"] for q in quiz["questions"]] == ["What is 2+2?", "Capital of France?"] and len(quiz["flashcards"]) == 1
    for q in quiz["questions"]:
        assert q["options"][q["answer"]] in ("4", "Paris")                 # the shuffle kept the answer index correct
    md = M.quiz_markdown(quiz)
    assert "## Answer key" in md and "Chapter 1" in md and "## Flashcards" in md
    rows = [r.split("\t") for r in M.anki_csv(quiz).strip().split("\n")]
    assert rows[0] == ["Term", "Definition"] and len(rows) == 3
    with pytest.raises(ValueError): M.make_quiz(None, "m", "text", generate=Fake('{"questions": []}'))


def test_sample_text_covers_all_pages():
    pdf = pdf_with([[f"Page {i} content " * 40] for i in range(1, 31)])
    text, n = M.sample_text(pdf, max_chars=6000)
    assert n == 30 and "[Page 30]" in text and "[Page 1]" in text
