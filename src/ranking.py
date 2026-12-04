from src.boolean_model import bool_and, get_term_postings
from src.preprocessing import preprocess
from src.similarity import dice_similarity, jaccard_similarity
from src.vector_space_model import rank_tfidf_cosine
from src.bm25 import rank_bm25


def evaluate_query_all_models(
    query: str,
    tokenized_corpus: dict[str, list[str]],
    inverted_index: dict[str, set[str]],
    all_doc_ids: set[str],
    vocabulary: list[str],
    idf: dict[str, float],
    corpus_statistics: dict,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict:
    q_tokens = preprocess(query)
    q_set = set(q_tokens)

    bool_matches = set(all_doc_ids)
    for token in q_tokens:
        bool_matches = bool_and(bool_matches, get_term_postings(token, inverted_index))

    tfidf_ranking = rank_tfidf_cosine(q_tokens, tokenized_corpus, vocabulary, idf)
    bm25_ranking = rank_bm25(q_tokens, tokenized_corpus, corpus_statistics, k1=k1, b=b)

    doc_sets = {doc_id: set(tokens) for doc_id, tokens in tokenized_corpus.items()}
    jaccard_ranking = sorted(
        ((doc_id, jaccard_similarity(q_set, d_set)) for doc_id, d_set in doc_sets.items()),
        key=lambda item: (-item[1], item[0]),
    )
    dice_ranking = sorted(
        ((doc_id, dice_similarity(q_set, d_set)) for doc_id, d_set in doc_sets.items()),
        key=lambda item: (-item[1], item[0]),
    )

    return {
        "query": query,
        "boolean_matches": sorted(bool_matches),
        "tfidf_ranking": tfidf_ranking,
        "bm25_ranking": bm25_ranking,
        "jaccard_top3": jaccard_ranking[:3],
        "dice_top3": dice_ranking[:3],
    }