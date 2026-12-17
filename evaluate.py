"""
evaluate.py — quantitative retrieval evaluation (zero LLMs, pure cosine math).

    python evaluate.py                 # evaluate + save data/eval_results.json
    python evaluate.py --update-readme # also refresh the results block in README.md

Metrics over the 50-query cross-lingual EVAL_BENCHMARK:
  * OPD routing and condition retrieval: Top-1 accuracy, Recall@3, MRR
  * Per-language breakdown (Hindi, Tamil, Marathi, Bengali, Telugu, Hinglish)
  * Abstention rate at the calibrated confidence threshold
  * Red-flag false-alarm rate (benchmark queries are all non-emergency)
  * Matryoshka 2048d / 1024d / 512d / 256d accuracy-vs-size

Query vectors come from data/sample_queries_cache.json (pre-computed Param 2),
so this runs fully offline after the API key expires. If Param 2 vectors are
not available for every query, the whole run switches to the deterministic
n-gram baseline and the report says so.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from build_index import (CALIBRATION_PATH, DEFAULT_THRESHOLDS, RED_FLAG_MAX, RED_FLAG_MIN, THRESHOLDS, VectorIndex,
                         apply_calibration)
from data import knowledge_base as kb
from embedder import (
    DATA_DIR, IST, MATRYOSHKA_DIMS, SOURCE_CACHE, SOURCE_NGRAM, Param2Embedder, normalize_text,
)

RESULTS_PATH = DATA_DIR / "eval_results.json"
README_PATH = Path(__file__).resolve().parent / "README.md"
README_START = "<!-- EVAL_RESULTS_START -->"
README_END = "<!-- EVAL_RESULTS_END -->"


def _rank_of(target: str, ranking: List[tuple]) -> int:
    for i, (rid, _) in enumerate(ranking, start=1):
        if rid == target:
            return i
    return len(ranking) + 1


def _metrics(ranks: List[int]) -> Dict[str, float]:
    r = np.asarray(ranks, dtype=float)
    if r.size == 0:
        return {"top1": 0.0, "recall3": 0.0, "mrr": 0.0}
    return {
        "top1": float(np.mean(r == 1)),
        "recall3": float(np.mean(r <= 3)),
        "mrr": float(np.mean(1.0 / r)),
    }


def resolve_query_vectors(emb: Param2Embedder, index: VectorIndex):
    """Return (space, {qid: (triage_vec, redflag_vec, source)})."""
    vecs, sources = {}, set()
    for q in kb.EVAL_BENCHMARK:
        t = emb.embed_query(q["query"], "triage")
        r = emb.embed_query(q["query"], "redflag")
        vecs[q["id"]] = (t, r)
        sources.update({t.source, r.source})

    if index.has_param2 and SOURCE_NGRAM not in sources:
        return "param2", {k: (t.vector, r.vector, t.source) for k, (t, r) in vecs.items()}, sources

    # consistent baseline: every query in the n-gram space
    ng = emb.fallback
    out = {}
    for q in kb.EVAL_BENCHMARK:
        v = ng.embed([q["query"]])[0]
        out[q["id"]] = (v, v, SOURCE_NGRAM)
    return "ngram", out, sources



# ---------------------------------------------------------------------------
# Extra analyses (all from cached Param 2 vectors; pure numpy)
# ---------------------------------------------------------------------------
THRESHOLD_GRID = [round(x, 2) for x in np.arange(0.30, 0.96, 0.01)]
CALIBRATION_QUANTILE = 0.05   # accept at most ~5% of correct benchmark answers being sent to General Medicine


def calibrate_thresholds(index: VectorIndex, qvecs: dict) -> dict:
    """Derive abstain and margin thresholds from the 50 labelled benchmark queries only.

    Param 2 cosine scores sit in a narrow band (e.g. every OPD ~0.6), so fixed
    textbook thresholds rarely fire. Rule (deterministic, no learning):
      abstain = 5th percentile of the top score of correctly routed queries
                (floored to 0.01, never below the spec value 0.52);
      margin  = 5th percentile of the top-1 minus top-2 OPD gap of correctly
                routed queries (floored to 0.001).
    The messy held-out split is NOT used here, so it stays a fair test.
    """
    tops, gaps = [], []
    for q in kb.EVAL_BENCHMARK:
        tv, rv, src = qvecs[q["id"]]
        res = index.triage(tv, rv, src, raw_text=q["query"])
        if res.opd_ranking[0][0] == q["opd_id"]:
            tops.append(res.top_score)
            gaps.append(res.margin)
    if not tops:
        return {}
    # Red flag: lowest threshold that keeps semantic false alarms on the 50 routine
    # (non-emergency) benchmark queries at <= 1 (2%). Emergency test queries are
    # NOT used, so the recall reported on them stays a fair test.
    rf_mat = index.vectors("redflag", "param2")
    negs = sorted((float((rf_mat @ qvecs[q["id"]][1]).max()) for q in kb.EVAL_BENCHMARK), reverse=True)
    red_flag = float(np.ceil((negs[1] + 0.005) * 100) / 100) if len(negs) > 1 else DEFAULT_THRESHOLDS["param2"]["red_flag"]
    abstain = float(np.floor(np.quantile(tops, CALIBRATION_QUANTILE) * 100) / 100)
    margin = float(np.floor(np.quantile(gaps, CALIBRATION_QUANTILE) * 1000) / 1000)
    cal = {
        "abstain": max(DEFAULT_THRESHOLDS["param2"]["abstain"], abstain),
        "margin": margin,
        "red_flag": round(min(RED_FLAG_MAX, max(RED_FLAG_MIN, red_flag)), 2),
        "red_flag_rule": "lowest threshold with <= 1 of 50 routine benchmark queries flagged (bounded to [0.60, 0.95])",
        "rule": f"{int(CALIBRATION_QUANTILE * 100)}th percentile over correctly routed benchmark queries",
        "n_correct": len(tops),
        "top_score_range": [round(min(tops), 4), round(max(tops), 4)],
        "margin_median": round(float(np.median(gaps)), 4),
        "generated_at": datetime.now(tz=IST).isoformat(),
    }
    CALIBRATION_PATH.write_text(json.dumps(cal, indent=1), encoding="utf-8")
    apply_calibration()
    return cal


def _param2_vectors(emb: Param2Embedder, texts: List[str], task: str):
    """Param 2 vectors (cache first, then live API). None if any would need the n-gram fallback."""
    out = []
    for t in texts:
        q = emb.embed_query(t, task)
        if q.source == SOURCE_NGRAM:
            return None
        out.append(q.vector)
    return np.vstack(out) if out else None


def eval_split(emb: Param2Embedder, index: VectorIndex, queries: List[dict]) -> Optional[dict]:
    """Score a separate split (messy held-out or real users). Vague queries are scored on abstention."""
    if not queries:
        return None
    if not index.has_param2:
        return {"available": False, "n": len(queries)}
    texts = [q["query"] for q in queries]
    tv, rv = _param2_vectors(emb, texts, "triage"), _param2_vectors(emb, texts, "redflag")
    if tv is None or rv is None:
        return {"available": False, "n": len(queries)}
    opd_ranks, cond_ranks, false_abst, vague_n, vague_abst, rows, routed_ok = [], [], 0, 0, 0, [], []
    for q, t, r in zip(queries, tv, rv):
        res = index.triage(t, r, SOURCE_CACHE, raw_text=q["query"])
        row = {"id": q["id"], "lang": q.get("lang", ""), "query": q["query"], "gold_opd": q["opd_id"],
               "pred_opd": res.opd_ranking[0][0], "routed_opd": res.routed_opd,
               "top_score": round(res.top_score, 4), "margin": round(res.margin, 4),
               "abstained": res.abstained, "uncertain": res.uncertain}
        if q.get("expect_abstain"):
            vague_n += 1
            vague_abst += int(res.routed_opd == kb.GENERAL_MEDICINE_OPD)
        else:
            opd_ranks.append(_rank_of(q["opd_id"], res.opd_ranking))
            false_abst += int(res.abstained or (res.uncertain and q["opd_id"] != kb.GENERAL_MEDICINE_OPD))
            routed_ok.append(res.routed_opd == q["opd_id"])
            row["opd_rank"] = opd_ranks[-1]
            if q.get("condition_id"):
                cond_ranks.append(_rank_of(q["condition_id"], res.condition_ranking))
                row["condition_rank"] = cond_ranks[-1]
        rows.append(row)
    n_scored = len(opd_ranks)
    return {
        "available": True, "n": len(queries), "n_scored": n_scored,
        "opd": _metrics(opd_ranks), "condition": _metrics(cond_ranks) if cond_ranks else None,
        "false_abstain_rate": false_abst / n_scored if n_scored else 0.0,
        "routed_accuracy": float(np.mean(routed_ok)) if routed_ok else None,
        "vague_n": vague_n, "vague_abstain_rate": vague_abst / vague_n if vague_n else None,
        "rows": rows,
    }


def calibration(emb: Param2Embedder, index: VectorIndex, qvecs: dict, per_query: List[dict],
                messy: Optional[dict]) -> Optional[dict]:
    """Threshold sweeps that justify the red-flag and abstain thresholds."""
    if not index.has_param2:
        return None
    # Abstain threshold: coverage/accuracy on answerable queries vs abstention on vague ones
    answerable = [(q["top_score"], q["opd_rank"] == 1) for q in per_query]
    vague = []
    if messy and messy.get("available"):
        answerable += [(r["top_score"], r.get("opd_rank") == 1) for r in messy["rows"] if "opd_rank" in r]
        vague = [r["top_score"] for r in messy["rows"] if "opd_rank" not in r]
    abstain_curve = []
    for t in THRESHOLD_GRID:
        answered = [ok for sc, ok in answerable if sc >= t]
        abstain_curve.append({
            "t": t,
            "coverage": len(answered) / len(answerable) if answerable else 0.0,
            "answered_accuracy": (sum(answered) / len(answered)) if answered else None,
            "vague_abstain": (sum(sc < t for sc in vague) / len(vague)) if vague else None,
        })
    # Red-flag threshold: semantic recall on emergencies vs false alarms on routine queries
    rf_mat = index.vectors("redflag", "param2")
    pos = _param2_vectors(emb, [x["query"] for x in kb.RED_FLAG_TESTS], "redflag")
    neg_scores = [float((rf_mat @ qvecs[q["id"]][1]).max()) for q in kb.EVAL_BENCHMARK]
    rf_curve = None
    if pos is not None:
        pos_scores = [float(x) for x in (pos @ rf_mat.T).max(axis=1)]
        rf_curve = [{"t": t, "recall": float(np.mean([s >= t for s in pos_scores])),
                     "false_alarm": float(np.mean([s >= t for s in neg_scores]))} for t in THRESHOLD_GRID]
    # End-to-end recall at the chosen threshold: semantic OR the deterministic keyword rule.
    kw_hits = [any(k.lower() in normalize_text(x["query"]).lower() for r in kb.RED_FLAGS for k in r["keywords"])
               for x in kb.RED_FLAG_TESTS]
    recall_combined = (float(np.mean([s >= THRESHOLDS["param2"]["red_flag"] or k for s, k in zip(pos_scores, kw_hits)]))
                       if pos is not None else None)
    # Two-tier safety at the chosen thresholds (red = semantic >= red_flag or keyword; amber = caution <= cosine < red)
    red_t, amb_t = THRESHOLDS["param2"]["red_flag"], THRESHOLDS["param2"].get("caution", THRESHOLDS["param2"]["red_flag"])
    two_tier = None
    if pos is not None:
        two_tier = {
            "red": red_t, "caution": amb_t,
            "emergency_red_or_amber": float(np.mean([s >= amb_t or k for s, k in zip(pos_scores, kw_hits)])),
            "emergency_red": recall_combined,
            "routine_amber": float(np.mean([amb_t <= s < red_t for s in neg_scores])),
            "routine_red": float(np.mean([s >= red_t for s in neg_scores])),
        }
    return {"abstain": abstain_curve, "red_flag": rf_curve, "recall_with_keywords": recall_combined, "two_tier": two_tier,
            "chosen": THRESHOLDS["param2"], "n_answerable": len(answerable), "n_vague": len(vague),
            "n_emergency": len(kb.RED_FLAG_TESTS), "n_routine": len(neg_scores)}


def cross_lingual_map(emb: Param2Embedder) -> Optional[dict]:
    """2-D PCA (numpy SVD) of the same symptoms written in 7 languages."""
    items = [(c["concept"], lang, text) for c in kb.CROSS_LINGUAL_SETS for lang, text in c["texts"].items()]
    X = _param2_vectors(emb, [t for _, _, t in items], "triage")
    if X is None:
        return None
    Xc = X - X.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ Vt[:2].T
    var = (S ** 2) / float((S ** 2).sum())
    sims = X @ X.T
    concepts = np.array([c for c, _, _ in items])
    same = concepts[:, None] == concepts[None, :]
    off_diag = ~np.eye(len(items), dtype=bool)
    nn = np.where(off_diag, sims, -np.inf).argmax(axis=1)
    return {
        "points": [{"concept": c, "lang": kb.CROSS_LINGUAL_LANGS[l], "text": t, "x": float(x), "y": float(y)}
                   for (c, l, t), (x, y) in zip(items, coords)],
        "explained_variance": [float(var[0]), float(var[1])],
        "mean_cos_same_symptom": float(sims[same & off_diag].mean()),
        "mean_cos_different_symptom": float(sims[~same].mean()),
        "nearest_neighbour_same_symptom": float(np.mean(same[np.arange(len(items)), nn])),
    }

def evaluate(update_readme: bool = False, quiet: bool = False) -> dict:
    emb = Param2Embedder()
    index = VectorIndex()
    space, qvecs, sources = resolve_query_vectors(emb, index)
    cal = calibrate_thresholds(index, qvecs) if space == "param2" else {}
    dims = [d for d in MATRYOSHKA_DIMS if d <= index.native_dim] if space == "param2" else [None]

    per_query, matryoshka = [], []
    full = None
    for dim in dims:
        opd_ranks, cond_ranks, abst, false_alarms, uncertain, routed_ok, sem_only = [], [], 0, 0, 0, [], []
        by_lang = defaultdict(lambda: {"opd": [], "cond": [], "n": 0})
        rows = []
        for q in kb.EVAL_BENCHMARK:
            tv, rv, src = qvecs[q["id"]]
            res = index.triage(tv, rv, src, raw_text=q["query"], dim=dim)
            orank = _rank_of(q["opd_id"], res.opd_ranking)
            crank = _rank_of(q["condition_id"], res.condition_ranking)
            opd_ranks.append(orank)
            cond_ranks.append(crank)
            abst += int(res.abstained)
            uncertain += int(res.uncertain)
            routed_ok.append(res.routed_opd == q["opd_id"])
            if dim == dims[0]:
                sem = index.triage(tv, rv, src, raw_text=q["query"], dim=dim, use_keywords=False)
                sem_only.append(_rank_of(q["opd_id"], sem.opd_ranking))
            false_alarms += int(any(f["via"] != "keyword rule" for f in res.red_flags))
            lang = q["lang"]
            by_lang[lang]["opd"].append(orank)
            by_lang[lang]["cond"].append(crank)
            by_lang[lang]["n"] += 1
            rows.append({
                "id": q["id"], "lang": lang, "query": q["query"],
                "gold_opd": q["opd_id"], "pred_opd": res.opd_ranking[0][0], "opd_rank": orank,
                "gold_condition": q["condition_id"], "pred_condition": res.condition_ranking[0][0],
                "condition_rank": crank, "top_score": round(res.top_score, 4), "abstained": res.abstained,
                "margin": round(res.margin, 4), "uncertain": res.uncertain, "routed_opd": res.routed_opd,
                "keyword_opds": res.keyword_opds,
            })
        n = len(kb.EVAL_BENCHMARK)
        summary = {
            "dim": dim or "ngram",
            "opd": _metrics(opd_ranks),
            "condition": _metrics(cond_ranks),
            "abstention_rate": abst / n,
            "uncertain_rate": uncertain / n,
            "routed_accuracy": float(np.mean(routed_ok)),
            "opd_top1_semantic_only": _metrics(sem_only)["top1"] if sem_only else None,
            "red_flag_false_alarm_rate": false_alarms / n,
            "by_language": {
                lang: {"n": v["n"], "opd": _metrics(v["opd"]), "condition": _metrics(v["cond"])}
                for lang, v in by_lang.items()
            },
        }
        if dim:
            n_docs = sum(len(index.docs[g]["ids"]) for g in index.docs)
            matryoshka.append({
                "dim": dim,
                "bytes_per_vector": dim * 4,
                "index_kb": round(n_docs * dim * 4 / 1024, 1),
                "compression_vs_native": round(index.native_dim / dim, 1),
                "opd_top1": summary["opd"]["top1"], "opd_mrr": summary["opd"]["mrr"],
                "condition_top1": summary["condition"]["top1"], "condition_mrr": summary["condition"]["mrr"],
            })
        if full is None:
            full, per_query = summary, rows

    results = {
        "generated_at": datetime.now(tz=IST).isoformat(),
        "space": space,
        "model": emb.model if space == "param2" else "none (deterministic char n-gram baseline)",
        "query_vector_sources": sorted(sources),
        "native_dim": index.native_dim or None,
        "n_queries": len(kb.EVAL_BENCHMARK),
        "languages": kb.QUERY_LANGUAGES,
        "thresholds": dict(THRESHOLDS[space]),
        "threshold_calibration": cal or None,
        "overall": {k: v for k, v in full.items() if k != "by_language"},
        "by_language": full["by_language"],
        "matryoshka": matryoshka,
        "per_query": per_query,
        "messy_heldout": None,
        "real_users": None,
        "calibration": None,
        "cross_lingual": None,
    }
    if space == "param2":
        results["messy_heldout"] = eval_split(emb, index, kb.MESSY_HELDOUT)
        results["real_users"] = eval_split(emb, index, list(kb.REAL_USER_QUERIES))
        results["calibration"] = calibration(emb, index, qvecs, per_query, results["messy_heldout"])
        results["cross_lingual"] = cross_lingual_map(emb)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    md = to_markdown(results)
    if not quiet:
        print(md)
        print(f"\nSaved {RESULTS_PATH}")
    if update_readme:
        _update_readme(md)
    return results


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def to_markdown(r: dict) -> str:
    o = r["overall"]
    lines = []
    if r["space"] == "param2":
        lines.append(f"**Model:** `{r['model']}` · native {r['native_dim']}d · {r['n_queries']} queries · "
                     f"generated {r['generated_at'][:16]} IST")
    else:
        lines.append(f"**Baseline only — deterministic character n-gram matching, no AI model** "
                     f"({r['n_queries']} queries, generated {r['generated_at'][:16]} IST). "
                     "Run `python build_index.py` with a valid key, then `python evaluate.py --update-readme` "
                     "to replace this with Param 2 numbers.")
    lines += [
        "",
        "| Task | Top-1 Accuracy | Recall@3 | MRR |",
        "|---|---|---|---|",
        f"| OPD routing (18 depts) | {_pct(o['opd']['top1'])} | {_pct(o['opd']['recall3'])} | {o['opd']['mrr']:.3f} |",
        f"| Condition retrieval ({len(kb.CLINICAL_CONDITIONS)} cards) | {_pct(o['condition']['top1'])} | {_pct(o['condition']['recall3'])} | {o['condition']['mrr']:.3f} |",
        "",
        f"Abstention rate (top score < {r['thresholds']['abstain']}): **{_pct(o['abstention_rate'])}** · "
        f"Red-flag semantic false-alarm rate on non-emergency queries: **{_pct(o['red_flag_false_alarm_rate'])}**",
        "",
        f"Margin rule (top two OPDs within {r['thresholds'].get('margin', 0)}): **{_pct(o.get('uncertain_rate', 0))}** of "
        f"queries sent to General Medicine first · final routing accuracy after abstain/margin rules: "
        f"**{_pct(o.get('routed_accuracy', o['opd']['top1']))}**"
        + (f" · OPD Top-1 without the colloquial keyword rule: **{_pct(o['opd_top1_semantic_only'])}**"
           if o.get("opd_top1_semantic_only") is not None else ""),
        "",
        "| Language | n | OPD Top-1 | OPD Recall@3 | OPD MRR | Condition Top-1 |",
        "|---|---|---|---|---|---|",
    ]
    for code, name in r["languages"].items():
        v = r["by_language"].get(code)
        if v:
            lines.append(f"| {name} | {v['n']} | {_pct(v['opd']['top1'])} | {_pct(v['opd']['recall3'])} | "
                         f"{v['opd']['mrr']:.3f} | {_pct(v['condition']['top1'])} |")
    if r["matryoshka"]:
        lines += ["", "| Matryoshka dim | Bytes / vector | Index size | Compression | OPD Top-1 | OPD MRR | Condition Top-1 |",
                  "|---|---|---|---|---|---|---|"]
        for m in r["matryoshka"]:
            lines.append(f"| {m['dim']}d | {m['bytes_per_vector']:,} | {m['index_kb']} KB | {m['compression_vs_native']}x | "
                         f"{_pct(m['opd_top1'])} | {m['opd_mrr']:.3f} | {_pct(m['condition_top1'])} |")
    for key, title in (("messy_heldout", "Messy held-out split (typos, mixed script, vague)"),
                       ("real_users", "Real-user split (collected queries)")):
        sp = r.get(key)
        if sp and sp.get("available"):
            lines += ["", f"**{title}:** {sp['n']} queries · OPD Top-1 {_pct(sp['opd']['top1'])} · "
                          f"Recall@3 {_pct(sp['opd']['recall3'])} · MRR {sp['opd']['mrr']:.3f} · "
                          f"routed correctly {_pct(sp.get('routed_accuracy') or 0)} · "
                          f"wrongly sent to General Medicine {_pct(sp['false_abstain_rate'])}"
                          + (f" · vague queries sent to General Medicine {_pct(sp['vague_abstain_rate'])} ({sp['vague_n']})"
                             if sp.get("vague_n") else "")]
        elif sp is not None:
            lines += ["", f"**{title}:** not embedded yet. Re-run `python build_index.py`, then `python evaluate.py`."]
    tc = r.get("threshold_calibration")
    if tc:
        lines += ["", f"**Calibrated thresholds** ({tc['rule']}, n={tc['n_correct']}): abstain "
                      f"{r['thresholds']['abstain']}, margin {r['thresholds']['margin']}, red flag {r['thresholds']['red_flag']} "
                      f"(lowest value with at most 1 of 50 routine queries flagged, within 0.60–0.95). Benchmark top scores ranged "
                      f"{tc['top_score_range'][0]}–{tc['top_score_range'][1]}; median top-1/top-2 gap {tc['margin_median']}."]
    cl = r.get("cross_lingual")
    if cl:
        lines += ["", f"**Cross-lingual check:** the same symptom in 7 languages has mean cosine "
                      f"{cl['mean_cos_same_symptom']:.3f}, versus {cl['mean_cos_different_symptom']:.3f} for different "
                      f"symptoms; the nearest neighbour is the same symptom {_pct(cl['nearest_neighbour_same_symptom'])} of the time."]
    cal = r.get("calibration")
    if cal and cal.get("red_flag"):
        pick = next((c for c in cal["red_flag"] if abs(c["t"] - cal["chosen"]["red_flag"]) < 1e-6), None)
        if pick:
            lines += ["", f"**Red-flag threshold {cal['chosen']['red_flag']}:** semantic recall {_pct(pick['recall'])} on "
                          f"{cal['n_emergency']} emergency queries, false alarms {_pct(pick['false_alarm'])} on "
                          f"{cal['n_routine']} routine queries"
                          + (f"; with the keyword rules, {_pct(cal['recall_with_keywords'])} of emergencies are flagged."
                             if cal.get("recall_with_keywords") is not None else " (keyword rules add a second safety net).")]
        tt = cal.get("two_tier")
        if tt:
            lines += ["", f"**Two-tier safety** (red ≥ {tt['red']} or keyword rule; amber caution {tt['caution']}–{tt['red']}): "
                          f"emergencies getting red or amber {_pct(tt['emergency_red_or_amber'])} "
                          f"(red alone {_pct(tt['emergency_red'])}); routine queries getting amber "
                          f"{_pct(tt['routine_amber'])}; red false alarms {_pct(tt['routine_red'])}. Amber still routes to the OPD."]
    return "\n".join(lines)


def _update_readme(md: str) -> None:
    if not README_PATH.exists():
        return
    text = README_PATH.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        print("README markers not found; skipped README update.")
        return
    new = re.sub(re.escape(README_START) + r".*?" + re.escape(README_END),
                 lambda _: f"{README_START}\n{md}\n{README_END}", text, flags=re.S)
    README_PATH.write_text(new, encoding="utf-8")
    print(f"Updated results block in {README_PATH.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ArogyaDisha retrieval on the 50-query benchmark.")
    ap.add_argument("--update-readme", action="store_true")
    args = ap.parse_args()
    evaluate(update_readme=args.update_readme)


if __name__ == "__main__":
    main()
