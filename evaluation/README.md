# Evaluation

| File | What it holds |
|---|---|
| `results.md` | Summary: Param 2 vs keyword search (BM25) vs char n-gram, emergency two-tier safety, cross-lingual check, Matryoshka table |
| `test_queries.csv` | Every test query with its gold label: 50 benchmark (6 languages), 20 messy held-out, 13 emergencies, 28 cross-lingual |
| `param2_outputs.csv` | What ArogyaDisha returned for each benchmark and messy query (top-1 OPD, routed OPD, score, margin, abstained) |
| `keyword_search_outputs.csv` | What the keyword-search and char n-gram baselines returned for the same queries |
| `eval_results.json` | Full raw output of `evaluate.py` |
| `export_evaluation.py` | Rebuilds this folder from `data/eval_results.json`. Offline: no API calls, no model |

Rebuild: `python evaluate.py` (served from the Param 2 cache), then `python evaluation/export_evaluation.py`.
