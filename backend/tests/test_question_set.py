"""120-question set: routing accuracy (always) and retrieval relevance (when the index is built)."""
import pytest

from app.core.paths import active_index_dir
from tests.eval_questions import evaluate
from tests.question_set import Q


def test_question_set_size():
    assert len(Q) >= 100
    assert len({q for q, *_ in Q}) == len(Q), "duplicate questions"


def test_routing_accuracy():
    res = evaluate()
    assert res["routing_accuracy"] >= 0.85, res["routing_accuracy"]


@pytest.mark.skipif(not (active_index_dir() / "chunks.jsonl").exists(), reason="RAG index not built (run python -m rag.retrieval.engine --build)")
def test_retrieval_relevance():
    from rag.retrieval.engine import Retriever
    res = evaluate(Retriever())
    assert res["hit_at_5"] >= 0.8, res["hit_at_5"]
