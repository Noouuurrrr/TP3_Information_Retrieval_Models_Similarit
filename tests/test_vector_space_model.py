from src.vector_space_model import (
    build_tfidf_vector,
    build_vocabulary,
    compute_df,
    compute_idf,
    rank_tfidf_cosine,
)


def test_tfidf_and_ranking():
    corpus = {
        "D1": ["machine", "learning", "data"],
        "D2": ["information", "retrieval"],
        "D3": ["machine", "learning", "retrieval"],
    }
    vocab = build_vocabulary(corpus)
    df = compute_df(corpus, vocab)
    idf = compute_idf(df, len(corpus))

    assert vocab == ["data", "information", "learning", "machine", "retrieval"]
    assert df["machine"] == 2
    assert idf["retrieval"] > idf["machine"]

    vec_d1 = build_tfidf_vector(corpus["D1"], vocab, idf)
    assert len(vec_d1) == len(vocab)

    ranked = rank_tfidf_cosine(["machine", "learning", "retrieval"], corpus, vocab, idf)
    assert ranked[0][0] == "D3"