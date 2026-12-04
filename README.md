# TP3 — Information Retrieval Models and Similarity

Implémentation et comparaison de modèles classiques de recherche d'information (modèle booléen, mesures de similarité Jaccard / Dice / cosinus, modèle vectoriel TF-IDF et modèle probabiliste BM25) sur un corpus de 8 documents (`D1` à `D8`).

## Arborescence du projet

```text
TP3_Information_Retrieval_Models_Similarity/
├── README.md
├── requirements.txt
├── data/
│   └── corpus.csv
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── boolean_model.py
│   ├── similarity.py
│   ├── vector_space_model.py
│   ├── bm25.py
│   └── ranking.py
├── tests/
│   ├── test_boolean_model.py
│   ├── test_similarity.py
│   ├── test_vector_space_model.py
│   └── test_bm25.py
├── notebooks/
│   └── TP3_experiments.ipynb
└── report/
    ├── TP3_report.pdf
    └── results/
        ├── similarity_results.csv
        ├── tfidf_results.csv
        ├── bm25_parameter_comparison.csv
        └── full_model_comparison.csv