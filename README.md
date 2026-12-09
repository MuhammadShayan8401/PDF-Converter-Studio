# PDF Converter Studio

A Streamlit app that converts, edits and understands PDFs: Office and image conversions, OCR, a visual page editor,
a full set of PDF utilities, and Gemini-powered AI tools. Conversions and edits run on your own machine and files are
never stored. Only the AI tools send content to Google's Gemini API.

## Features

**Convert to PDF:** Images (JPG, PNG, WebP, BMP, GIF, TIFF), Word, PowerPoint, Excel.

**Convert from PDF:** JPG, Word, PowerPoint, Excel, and plain text / Markdown / HTML (headings, lists and tables detected).

**Edit PDF (visual editor)**
- Click a line to retype it. Dashes, bullets and other symbols are preserved (bundled Unicode fonts).
- Add text, highlight, cover (permanent removal), place images, draw with a pen, shapes and arrows, sticky notes.
- Fill in real form fields (text boxes, checkboxes, dropdowns).
- Signature pad: draw or type, save signatures, place with one click.
- Format painter and multi-select: drag a box over lines or items, then move, copy, restyle or paint a format onto the whole group.
- Shortcuts: `Ctrl+Z` / `Ctrl+Y` (also undoes changes you already applied, across pages), `Ctrl+C` / `X` / `V`,
  `Ctrl+D` duplicate, `Ctrl+A`, `Ctrl+Alt+C` / `V` copy and paste format, arrow keys nudge, `Delete`.
- Whole-document find & replace with a per-match preview.
- Page tools (reorder, rotate, delete), watermark and page numbers, version history with undo, redo and reset.

**PDF tools:** OCR (searchable PDFs), compress, split, password protect / unlock (AES-256, permission flags),
extract images, crop and resize pages, redact, edit metadata.

**AI tools (Gemini):** chat with PDFs (with citations), summarise and translate with export, smart table extraction,
data extraction to JSON / Excel / CSV (values not found in the document are flagged), compare two PDFs
(local word-level diff with marked-up copies and an optional AI summary), quiz and flashcards (Anki and Markdown export),
and an in-editor rewrite helper (fix grammar, shorten, more formal, rephrase).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

System packages (Linux / Streamlit Community Cloud list them in `packages.txt`):

| Package | Needed for |
|---|---|
| `libreoffice` | Word / PowerPoint / Excel to PDF |
| `tesseract-ocr` (+ language packs, e.g. `tesseract-ocr-urd`) | OCR |

On Windows install [Tesseract (UB-Mannheim build)](https://github.com/UB-Mannheim/tesseract/wiki) and LibreOffice,
and make sure both are on your `PATH`.

### Gemini key (AI tools)

Get a key at <https://aistudio.google.com/apikey>, then either copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and fill it in, or set the `GEMINI_API_KEY` environment variable. On Streamlit Community Cloud,
paste the same line under *App settings → Secrets*. Without a key everything except the AI tools works, and
*Compare two PDFs* still works (only its AI summary needs the key).

### Mobile / API server (optional)

```bash
uvicorn server:app --host 0.0.0.0 --port 8000      # optional: set API_TOKEN=yourtoken
```

Exposes the same conversion engine to the PDF Studio mobile app over your local network.

## Project layout

| File | Purpose |
|---|---|
| `app.py` | Navigation, home page, converter pages, history |
| `ui_pages.py` | Edit PDF page, redact tool, editor state and history |
| `ui_tools.py` | Pages for compress, split, password, image extraction, text export, crop & resize |
| `converters.py`, `ocr_tools.py` | Office / image / OCR conversion engine (shared with `server.py`) |
| `pdf_tools.py` | Page model, edit engine, find & replace, fonts |
| `pdf_extra.py` | Compress, split, protect, extract, Markdown / HTML, crop / resize, form helpers |
| `ai_tools.py`, `ai_more.py` | Gemini helpers and AI tools |
| `editor_component/index.html` | The visual editor (a Streamlit custom component, plain HTML/JS, no build step) |
| `fonts/` | Liberation fonts (SIL Open Font License) used when retyping text |
| `tests/` | pytest suite |

## Tests

```bash
pip install -r requirements-dev.txt
playwright install chromium        # the editor tests drive the real editor in headless Chromium
python -m pytest tests -q
```

The suite covers the PDF engine, the Streamlit pages and the editor front end. The AI features are tested with a
stand-in for Gemini, so try each once with a real key.

## Notes and limits

- Retyped text uses a metric-compatible substitute font (Liberation Serif / Sans / Mono), so it may not match the
  original typeface exactly.
- PDF to Word / PowerPoint / Excel is best on text-based PDFs; scans need OCR first.
- Form filling works on PDFs that contain real form fields. A flat PDF (text only) has none.
- Only remove protection from documents you own or are allowed to change.
- Keep API keys out of version control (`.streamlit/secrets.toml` is git-ignored).

## Licence

Add your licence here. Bundled fonts: Liberation fonts, SIL Open Font License 1.1 (see `fonts/LICENSE.txt`).