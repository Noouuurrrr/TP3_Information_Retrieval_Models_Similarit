import math
from collections import Counter
from src.similarity import cosine_similarity


def build_vocabulary(tokenized_corpus: dict[str, list[str]]) -> list[str]:
    return sorted({token for tokens in tokenized_corpus.values() for token in tokens})


def compute_df(tokenized_corpus: dict[str, list[str]], vocabulary: list[str]) -> dict[str, int]:
    doc_sets = {doc_id: set(tokens) for doc_id, tokens in tokenized_corpus.items()}
    return {
        term: sum(1 for d_set in doc_sets.values() if term in d_set)
        for term in vocabulary
    }


def compute_idf(df: dict[str, int], num_documents: int) -> dict[str, float]:
    if num_documents <= 0:
        return {term: 0.0 for term in df}
    return {
        term: math.log(num_documents / df[term]) if df[term] > 0 else 0.0
        for term in df
    }


def build_tfidf_vector(
    tokens: list[str], vocabulary: list[str], idf: dict[str, float]
) -> list[float]:
    counts = Counter(tokens)
    return [counts.get(term, 0) * idf.get(term, 0.0) for term in vocabulary]


def rank_tfidf_cosine(
    query_tokens: list[str],
    tokenized_corpus: dict[str, list[str]],
    vocabulary: list[str],
    idf: dict[str, float],
) -> list[tuple[str, float]]:
    query_vec = build_tfidf_vector(query_tokens, vocabulary, idf)
    scores = {
        doc_id: cosine_similarity(query_vec, build_tfidf_vector(doc_tokens, vocabulary, idf))
        for doc_id, doc_tokens in tokenized_corpus.items()
    }
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))