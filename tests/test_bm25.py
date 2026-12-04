from src.bm25 import bm25_score, compute_corpus_statistics, rank_bm25
from src.vector_space_model import build_vocabulary


def test_bm25_scoring_and_ranking():
    corpus = {
        "D1": ["machine", "learning", "data"],
        "D2": ["information", "retrieval"],
        "D3": ["machine", "learning", "retrieval", "machine"],
    }
    vocab = build_vocabulary(corpus)
    stats = compute_corpus_statistics(corpus, vocab)

    assert stats["N"] == 3
    assert stats["avgdl"] > 0

    score_d3 = bm25_score(["machine", "retrieval"], corpus["D3"], stats, k1=1.5, b=0.75)
    score_d2 = bm25_score(["machine", "retrieval"], corpus["D2"], stats, k1=1.5, b=0.75)
    assert score_d3 > score_d2

    ranked = rank_bm25(["machine", "retrieval"], corpus, stats, k1=1.5, b=0.75)
    assert ranked[0][0] == "D3"