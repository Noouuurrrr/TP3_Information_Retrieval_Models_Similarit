from src.boolean_model import (
    bool_and,
    bool_not,
    bool_or,
    build_inverted_index,
    get_term_postings,
)


def test_boolean_operations_and_edge_cases():
    corpus = {
        "D1": ["machine", "learning"],
        "D2": ["information", "retrieval"],
        "D3": ["search", "retrieval"],
    }
    universe = set(corpus.keys())
    index = build_inverted_index(corpus)

    assert bool_and(get_term_postings("machine", index), get_term_postings("learning", index)) == {"D1"}
    assert bool_or(get_term_postings("machine", index), get_term_postings("search", index)) == {"D1", "D3"}
    assert bool_not(get_term_postings("learning", index), universe) == {"D2", "D3"}
    # Cas limite : terme absent du corpus
    assert get_term_postings("unknown_term", index) == set()