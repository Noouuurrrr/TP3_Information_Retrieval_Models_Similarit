from src.similarity import (
    cosine_similarity,
    dice_similarity,
    jaccard_similarity,
)


def test_set_similarities_and_empty_sets():
    a = {"machine", "learning", "data"}
    b = {"machine", "retrieval", "data"}

    assert round(jaccard_similarity(a, b), 4) == 0.5
    assert round(dice_similarity(a, b), 4) == 0.6667
    # Cas limite : deux ensembles vides
    assert jaccard_similarity(set(), set()) == 1.0
    assert dice_similarity(set(), set()) == 1.0


def test_cosine_and_zero_vectors():
    x = [1.0, 1.0, 0.0]
    y = [1.0, 0.0, 1.0]

    assert round(cosine_similarity(x, y), 4) == 0.5
    # Cas limites : vecteur nul
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [0.0, 0.0]) == 0.0