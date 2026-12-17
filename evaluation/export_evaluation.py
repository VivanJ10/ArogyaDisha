"""Export the evaluation for judges and compare Param 2 with keyword search.

Runs fully OFFLINE: it reads data/eval_results.json (written by evaluate.py)
and makes NO API calls and uses NO model. The two baselines are deterministic:

  * keyword search: BM25 over word tokens of the same knowledge base
    (OPD chunks + condition cards), top-scoring OPD wins
  * char n-gram: the project's CharNgramFallback (hashed 2-4 grams, no learning)

Usage (from the project folder):  python evaluation/export_evaluation.py
Writes: evaluation/test_queries.csv, evaluation/param2_outputs.csv,
        evaluation/keyword_search_outputs.csv, evaluation/results.md
"""
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from data import knowledge_base as kb  # noqa: E402
from embedder import CharNgramFallback, normalize_text  # noqa: E402

OUT = Path(__file__).resolve().parent
TOK = re.compile(r"\w+", re.UNICODE)


def toks(s):
    return [t.lower() for t in TOK.findall(normalize_text(s)) if len(t) > 1]


def opd_docs():
    """One list of (opd_id, text) docs: the same KB text Param 2 embeds."""
    docs = []
    for o in kb.OPD_DEPARTMENTS:
        docs += [(o["id"], t) for _, t in kb.opd_chunks(o)]
    for c in kb.CLINICAL_CONDITIONS:
        docs.append((c["opd_id"], " ".join([c["name_en"], c["name_hi"], " ".join(c["symptoms_en"]) if isinstance(c["symptoms_en"], list) else str(c["symptoms_en"]),
                                            " ".join(c["symptoms_hi"]) if isinstance(c["symptoms_hi"], list) else str(c["symptoms_hi"])])))
    return docs


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.ids = [d for d, _ in docs]
        self.tf = [Counter(toks(t)) for _, t in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = float(np.mean(self.len))
        df = Counter(w for c in self.tf for w in c)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def rank_opds(self, query):
        q = toks(query)
        best = {}
        for oid, tf, dl in zip(self.ids, self.tf, self.len):
            s = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * dl / self.avg))
                    for w in q if w in tf)
            best[oid] = max(best.get(oid, 0.0), s)
        return sorted(best.items(), key=lambda kv: -kv[1])


class NgramSearch:
    def __init__(self, docs):
        self.ng = CharNgramFallback()
        self.ids = [d for d, _ in docs]
        self.m = self.ng.embed([t for _, t in docs])

    def rank_opds(self, query):
        s = self.m @ self.ng.embed([query])[0]
        best = {}
        for oid, v in zip(self.ids, s):
            best[oid] = max(best.get(oid, -1.0), float(v))
        return sorted(best.items(), key=lambda kv: -kv[1])


def rank_of(ranking, gold):
    ids = [o for o, _ in ranking]
    return ids.index(gold) + 1 if gold in ids else len(ids) + 1


def metrics(ranks):
    r = np.array(ranks)
    return {"top1": float(np.mean(r == 1)), "recall3": float(np.mean(r <= 3)), "mrr": float(np.mean(1 / r))}


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    res_path = ROOT / "data" / "eval_results.json"
    if not res_path.exists():
        sys.exit("data/eval_results.json not found: run `python evaluate.py` first.")
    r = json.loads(res_path.read_text(encoding="utf-8"))

    # 1. Test queries (all splits, with gold labels)
    with open(OUT / "test_queries.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "id", "language", "query", "gold_opd", "gold_condition_or_red_flag"])
        for q in kb.EVAL_BENCHMARK:
            w.writerow(["benchmark", q["id"], q["lang"], q["query"], q["opd_id"], q.get("condition_id", "")])
        for q in kb.MESSY_HELDOUT:
            w.writerow(["messy_heldout", q["id"], q["lang"], q["query"], q.get("opd_id") or "(vague: expect General Medicine)",
                        q.get("condition_id") or ""])
        for q in kb.RED_FLAG_TESTS:
            w.writerow(["emergency", q["id"], "", q["query"], "", q["red_flag"]])
        for s in kb.CROSS_LINGUAL_SETS:
            for lang, t in s["texts"].items():
                w.writerow(["cross_lingual", s["condition_id"], lang, t, "", s["condition_id"]])

    # 2. What Param 2 returned (from evaluate.py's real run)
    rows = list(r.get("per_query", []))
    messy = (r.get("messy_heldout") or {}).get("rows", [])
    with open(OUT / "param2_outputs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "id", "language", "query", "gold_opd", "top1_opd", "routed_opd", "correct_top1",
                    "top_score", "margin", "abstained_to_general_medicine"])
        for split, rs in (("benchmark", rows), ("messy_heldout", messy)):
            for x in rs:
                w.writerow([split, x["id"], x.get("lang", ""), x["query"], x.get("gold_opd") or "", x.get("pred_opd"),
                            x.get("routed_opd"), x.get("opd_rank") == 1 if x.get("gold_opd") else "",
                            x.get("top_score"), x.get("margin"), x.get("abstained")])

    # 3. Keyword-search and char n-gram baselines on the same queries
    docs = opd_docs()
    bm25, ngram = BM25(docs), NgramSearch(docs)
    splits = {"benchmark": [(q["id"], q["query"], q["opd_id"]) for q in kb.EVAL_BENCHMARK],
              "messy_heldout": [(q["id"], q["query"], q["opd_id"]) for q in kb.MESSY_HELDOUT if q.get("opd_id") and not q.get("expect_abstain")]}
    base = {}
    with open(OUT / "keyword_search_outputs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "id", "query", "gold_opd", "keyword_top1", "keyword_correct", "ngram_top1", "ngram_correct"])
        for split, qs in splits.items():
            kr, nr = [], []
            for qid, text, gold in qs:
                a, b = bm25.rank_opds(text), ngram.rank_opds(text)
                no_hit = a[0][1] == 0.0
                ka = len(a) + 1 if no_hit else rank_of(a, gold)
                kr.append(ka); nr.append(rank_of(b, gold))
                w.writerow([split, qid, text, gold, "(no keyword match)" if no_hit else a[0][0], ka == 1, b[0][0], nr[-1] == 1])
            base[split] = {"keyword": metrics(kr), "ngram": metrics(nr), "n": len(qs)}

    # 4. Summary
    o = r["overall"]["opd"]
    m = (r.get("messy_heldout") or {}).get("opd") or {}
    cal = r.get("calibration") or {}
    tt = cal.get("two_tier") or {}
    cl = r.get("cross_lingual") or {}
    L = ["# Evaluation results", "",
         f"Generated by `evaluation/export_evaluation.py` from `data/eval_results.json` ({r.get('generated_at', '')}). "
         f"Param 2 space: `{r.get('space')}`, model `{r.get('model')}`.", "",
         "## OPD routing: Param 2 versus keyword search", "",
         "Same knowledge base, same queries. Keyword search = BM25 over word tokens; char n-gram = hashed 2-4 grams. "
         "Neither baseline uses a model.", "",
         "| Split | n | Method | Top-1 | Recall@3 | MRR |", "|---|---|---|---|---|---|"]
    for split, label, p2 in (("benchmark", "Benchmark (6 languages)", o), ("messy_heldout", "Messy held-out", m)):
        b = base[split]
        if p2:
            L.append(f"| {label} | {b['n']} | **Param 2** | **{pct(p2['top1'])}** | **{pct(p2['recall3'])}** | **{p2['mrr']:.3f}** |")
        L.append(f"| {label} | {b['n']} | Keyword search (BM25) | {pct(b['keyword']['top1'])} | {pct(b['keyword']['recall3'])} | {b['keyword']['mrr']:.3f} |")
        L.append(f"| {label} | {b['n']} | Char n-gram | {pct(b['ngram']['top1'])} | {pct(b['ngram']['recall3'])} | {b['ngram']['mrr']:.3f} |")
    if tt:
        L += ["", "## Emergency safety (two tiers)", "",
              f"- Red (cosine ≥ {tt['red']} or keyword rule): {pct(tt['emergency_red'])} of {cal.get('n_emergency')} emergencies; "
              f"red false alarms {pct(tt['routine_red'])} of {cal.get('n_routine')} routine queries.",
              f"- Red or amber (amber from {tt['caution']}): {pct(tt['emergency_red_or_amber'])} of emergencies; "
              f"routine queries shown amber: {pct(tt['routine_amber'])}."]
    if cl:
        L += ["", "## Cross-lingual", "",
              f"Same symptom in 7 languages: mean cosine {cl['mean_cos_same_symptom']:.3f} vs {cl['mean_cos_different_symptom']:.3f} "
              f"for different symptoms; nearest neighbour is the same symptom {pct(cl['nearest_neighbour_same_symptom'])} of the time."]
    if r.get("matryoshka"):
        L += ["", "## Matryoshka compression", "", "| Dim | Index size | Compression | OPD Top-1 |", "|---|---|---|---|"]
        L += [f"| {x['dim']} | {x['index_kb']} KB | {x['compression_vs_native']}x | {pct(x['opd_top1'])} |" for x in r["matryoshka"]]
    L += ["", "Files: `test_queries.csv` (all queries and gold labels), `param2_outputs.csv` (what the product returned), "
          "`keyword_search_outputs.csv` (baselines), `eval_results.json` (full raw results)."]
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "eval_results.json").write_text(res_path.read_text(encoding="utf-8"), encoding="utf-8")
    print("Wrote evaluation/results.md, test_queries.csv, param2_outputs.csv, keyword_search_outputs.csv, eval_results.json")


if __name__ == "__main__":
    main()
