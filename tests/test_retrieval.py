import numpy as np

import ai_tools as AI


def test_hybrid_finds_exact_id_that_embeddings_miss():
    chunks = [{"text": t} for t in ("general notes", "more notes", "student 2023F-BSE-081 record")]
    vecs = np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype="float32")
    assert AI.hybrid_retrieve("2023F-BSE-081", np.array([1, 0]), vecs, chunks, 1) == [2]


def test_first_question_is_not_rewritten():
    assert AI.standalone_question(None, "m", "What is the deadline?", []) == "What is the deadline?"
