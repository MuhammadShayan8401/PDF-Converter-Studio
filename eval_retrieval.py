"""Compare embedding-only and hybrid retrieval.

Usage:  GEMINI_API_KEY=... python eval_retrieval.py document.pdf questions.csv [k]
questions.csv has a header row "question,page" (page = 1-based page holding the answer).
Scanned pages are not OCR'd, so use text-based PDFs.
"""
import csv
import os
import sys

from google import genai

import ai_tools as AI


def main(pdf: str, qfile: str, k: int = 6) -> None:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    with open(pdf, "rb") as f:
        pages, _ = AI.extract_pages(f.read())
    chunks = AI.chunk_pages(pages, os.path.basename(pdf))
    vecs = AI.embed_texts(client, AI.FALLBACK_EMB_MODEL, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    with open(qfile, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    hits = {"dense": 0, "hybrid": 0}
    for r in rows:
        qv = AI.embed_texts(client, AI.FALLBACK_EMB_MODEL, [r["question"]], "RETRIEVAL_QUERY")[0]
        found = {"dense": AI.retrieve(qv, vecs, k),
                 "hybrid": AI.hybrid_retrieve(r["question"], qv, vecs, chunks, k)}
        for name, idx in found.items():
            hits[name] += any(chunks[i]["page"] == int(r["page"]) for i in idx)
    for name, n in hits.items():
        print(f"{name:7s} hit@{k}: {n}/{len(rows)} = {n / len(rows):.0%}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6)
