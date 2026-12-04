import math
from collections import Counter


def compute_corpus_statistics(
    tokenized_corpus: dict[str, list[str]], vocabulary: list[str]
) -> dict:
    n_docs = len(tokenized_corpus)
    doc_lengths = {doc_id: len(tokens) for doc_id, tokens in tokenized_corpus.items()}
    avgdl = sum(doc_lengths.values()) / n_docs if n_docs > 0 else 0.0

    doc_sets = {doc_id: set(tokens) for doc_id, tokens in tokenized_corpus.items()}
    df = {
        term: sum(1 for d_set in doc_sets.values() if term in d_set)
        for term in vocabulary
    }
    idf = {
        term: math.log(1.0 + ((n_docs - df[term] + 0.5) / (df[term] + 0.5)))
        for term in vocabulary
    }

    return {
        "N": n_docs,
        "doc_lengths": doc_lengths,
        "avgdl": avgdl,
        "df": df,
        "idf": idf,
    }


def bm25_score(
    query_tokens: list[str],
    document_tokens: list[str],
    corpus_statistics: dict,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    doc_len = len(document_tokens)
    avgdl = corpus_statistics.get("avgdl", 0.0)
    idf_map = corpus_statistics.get("idf", {})

    if doc_len == 0 or avgdl == 0.0:
        return 0.0

    tf_doc = Counter(document_tokens)
    score = 0.0
    for term in query_tokens:
        if term not in idf_map:
            continue
        f_td = tf_doc.get(term, 0)
        idf_t = idf_map[term]
        denom = f_td + k1 * (1.0 - b + b * (doc_len / avgdl))
        if denom > 0.0:
            score += idf_t * ((f_td * (k1 + 1.0)) / denom)
    return score


def rank_bm25(
    query_tokens: list[str],
    tokenized_corpus: dict[str, list[str]],
    corpus_statistics: dict,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    scores = {
        doc_id: bm25_score(query_tokens, doc_tokens, corpus_statistics, k1=k1, b=b)
        for doc_id, doc_tokens in tokenized_corpus.items()
    }
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))