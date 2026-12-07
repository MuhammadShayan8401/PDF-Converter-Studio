"""Session history: every file the app produces stays downloadable until the session ends."""
from __future__ import annotations

import io
import time
from collections.abc import Callable
import zipfile

import streamlit as st

MAX_BYTES = 200 * 1024 * 1024  # oldest entries are dropped beyond this

MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "zip": "application/zip",
    "jpg": "image/jpeg",
    "png": "image/png",
    "md": "text/markdown",
    "txt": "text/plain",
}


def mime_for(name: str) -> str:
    return MIME.get(name.rsplit(".", 1)[-1].lower(), "application/octet-stream")


def _entries() -> list[dict]:
    return st.session_state.setdefault("history", [])


def count() -> int:
    return len(st.session_state.get("history", []))


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def add(tool: str, files: list[tuple[str, bytes]]) -> None:
    """Record produced files. Text results may be passed as str and are encoded."""
    clean = [(n, b.encode() if isinstance(b, str) else b) for n, b in files if b]
    if not clean:
        return
    entries = _entries()
    entries.insert(0, {"id": time.time_ns(), "time": time.strftime("%H:%M:%S"),
                       "tool": tool.strip(), "files": clean})
    total = lambda: sum(len(b) for e in entries for _, b in e["files"])  # noqa: E731
    while total() > MAX_BYTES and len(entries) > 1:
        entries.pop()


def render(on_edit: Callable[[str, bytes], None] | None = None) -> None:
    """on_edit(name, data), when given, adds an Edit button to every PDF in the list."""
    st.header(":material/history: History")
    entries = _entries()
    if not entries:
        st.info("Nothing here yet. Files you convert, edit or redact in this session will appear "
                "here so you can download them again.")
        return
    c1, c2 = st.columns([4, 1])
    total = sum(len(b) for e in entries for _, b in e["files"])
    c1.caption(f"{len(entries)} result(s) · {human(total)} kept in memory for this session only "
               f"(oldest are dropped beyond {human(MAX_BYTES)}).")
    if c2.button("Clear all", icon=":material/delete_sweep:", width="stretch"):
        st.session_state["history"] = []
        st.rerun()

    for e in list(entries):
        size = sum(len(b) for _, b in e["files"])
        title = f"{e['time']} · {e['tool']} · {len(e['files'])} file(s) · {human(size)}"
        with st.expander(title, expanded=e is entries[0]):
            for i, (name, data) in enumerate(e["files"]):
                a, b, c = st.columns([5, 2, 2])
                a.write(f"**{name}**  \n{human(len(data))}")
                b.download_button("Download", data, name, mime_for(name), icon=":material/download:",
                                  key=f"h_{e['id']}_{i}", width="stretch")
                if on_edit and name.lower().endswith(".pdf"):
                    if c.button("Edit", icon=":material/edit_document:", key=f"he_{e['id']}_{i}",
                                width="stretch"):
                        on_edit(name.rsplit("/", 1)[-1], data)
            r1, r2, _ = st.columns([2, 2, 3])
            if len(e["files"]) > 1:
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    for n, d in e["files"]:
                        z.writestr(n, d)
                r1.download_button("All as ZIP", buf.getvalue(), "files.zip", MIME["zip"],
                                   icon=":material/folder_zip:", key=f"hz_{e['id']}", width="stretch")
            if r2.button("Remove", icon=":material/delete:", key=f"hd_{e['id']}", width="stretch"):
                entries.remove(e)
                st.rerun()
