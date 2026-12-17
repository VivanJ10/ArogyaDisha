"""
build_index.py — pre-compute every Param 2 embedding the app will ever need.

Run once while the event API key is valid (before 17 Dec 2026, 18:00 IST):

    python build_index.py

It writes:
    data/vector_index.npz          L2-normalised document vectors (no instruction)
    data/metadata.json             ids, doc texts, model, dims, build time
    data/knowledge_base.json       full knowledge base export (for audit)
    data/sample_queries_cache.json query vectors (WITH instruction) for every
                                   1-click sample pill and all 50 benchmark queries

This module also holds ``VectorIndex``: loading the frozen index and the
deterministic retrieval math (cosine similarity, thresholds, rule filters)
used by app.py and evaluate.py. No model is called at retrieval time.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from data import knowledge_base as kb
from embedder import (
    CACHE_PATH, DATA_DIR, IST, INSTRUCTIONS, MATRYOSHKA_DIMS, SOURCE_NGRAM,
    CharNgramFallback, Param2APIError, Param2Embedder, QueryCache, l2_normalize,
    matryoshka_slice, normalize_text,
)

INDEX_PATH = DATA_DIR / "vector_index.npz"
META_PATH = DATA_DIR / "metadata.json"
KB_JSON_PATH = DATA_DIR / "knowledge_base.json"

# Calibrated decision thresholds per vector space.
# param2: values specified for Param 2 cosine scores (hackathon spec).
# ngram : the hashed n-gram space has a lower cosine scale; calibrated on the
#         50-query benchmark with evaluate.py.
# margin: if the top two OPDs are closer than this (and neither is General
#         Medicine, and no colloquial keyword backs the top one), the result is
#         "uncertain" and the patient is sent to General Medicine first.
THRESHOLDS = {
    "param2": {"red_flag": 0.76, "caution": 0.76, "abstain": 0.52, "margin": 0.01},
    "ngram": {"red_flag": 0.40, "caution": 0.40, "abstain": 0.24, "margin": 0.015},
}
DEFAULT_THRESHOLDS = json.loads(json.dumps(THRESHOLDS))
CALIBRATION_PATH = DATA_DIR / "calibration.json"


RED_FLAG_MIN, RED_FLAG_MAX = 0.60, 0.95


def apply_calibration(path: Path = CALIBRATION_PATH) -> Optional[dict]:
    """Load abstain/margin values that evaluate.py derived from the labelled benchmark.

    Only within safe bounds: abstain never drops below the spec value 0.52 or
    rises above 0.75; margin stays in [0, 0.05]; the red-flag threshold stays in
    [RED_FLAG_MIN, RED_FLAG_MAX] = [0.60, 0.95]. The amber "caution" tier starts at
    min(0.76, red_flag - 0.03), never below 0.60 (two-tier safety, see README §4.9).
    """
    if not path.exists():
        return None
    cal = json.loads(path.read_text(encoding="utf-8"))
    p2 = THRESHOLDS["param2"]
    if "abstain" in cal:
        p2["abstain"] = round(min(0.75, max(DEFAULT_THRESHOLDS["param2"]["abstain"], float(cal["abstain"]))), 2)
    if "margin" in cal:
        p2["margin"] = round(min(0.05, max(0.0, float(cal["margin"]))), 3)
    if "red_flag" in cal:
        p2["red_flag"] = round(min(RED_FLAG_MAX, max(RED_FLAG_MIN, float(cal["red_flag"]))), 2)
        p2["caution"] = round(max(RED_FLAG_MIN, min(DEFAULT_THRESHOLDS["param2"]["red_flag"], p2["red_flag"] - 0.03)), 2)
    return cal


CALIBRATION = apply_calibration()

GROUPS = ("redflag", "opd", "condition", "lab")


def collect_documents() -> Dict[str, Dict[str, list]]:
    return {
        # each red flag is stored as short single-language chunks; a flag scores as its best chunk
        "redflag": {"ids": [cid for r in kb.RED_FLAGS for cid, _ in kb.red_flag_chunks(r)],
                    "texts": [t for r in kb.RED_FLAGS for _, t in kb.red_flag_chunks(r)]},
        # each OPD is stored as short single-language chunks; an OPD scores as its best chunk
        "opd": {"ids": [cid for o in kb.OPD_DEPARTMENTS for cid, _ in kb.opd_chunks(o)],
                "texts": [t for o in kb.OPD_DEPARTMENTS for _, t in kb.opd_chunks(o)]},
        "condition": {"ids": [c["id"] for c in kb.CLINICAL_CONDITIONS],
                      "texts": [kb.condition_doc(c) for c in kb.CLINICAL_CONDITIONS]},
        "lab": {"ids": [lab["id"] for lab in kb.LAB_TERMS], "texts": [kb.lab_doc(lab) for lab in kb.LAB_TERMS]},
    }


def collect_queries() -> Dict[str, List[str]]:
    """Every query text that must work offline, grouped by instruction task."""
    symptom = ([s["query"] for s in kb.SAMPLE_SYMPTOM_QUERIES] + [q["query"] for q in kb.EVAL_BENCHMARK]
               + [q["query"] for q in kb.MESSY_HELDOUT] + [q["query"] for q in kb.REAL_USER_QUERIES]
               + [t["query"] for t in kb.RED_FLAG_TESTS]
               + [t for c in kb.CROSS_LINGUAL_SETS for t in c["texts"].values()])
    symptom = list(dict.fromkeys(normalize_text(t) for t in symptom))
    labs = list(dict.fromkeys(normalize_text(t) for t in kb.SAMPLE_LAB_QUERIES))
    return {"redflag": symptom, "triage": symptom, "lab": labs}


# ---------------------------------------------------------------------------
# Loading + deterministic retrieval
# ---------------------------------------------------------------------------

@dataclass
class TriageResult:
    space: str
    top_score: float
    abstained: bool
    red_flags: List[dict]                    # [{id, score, via}]
    opd_ranking: List[tuple]                 # [(opd_id, score)]
    condition_ranking: List[tuple]           # [(cond_id, score)]
    thresholds: dict = field(default_factory=dict)
    uncertain: bool = False                  # top two OPDs too close to call -> General Medicine first
    margin: float = 1.0                      # score gap between the top two OPDs
    keyword_opds: List[str] = field(default_factory=list)  # OPDs backed by a colloquial keyword
    cautions: List[dict] = field(default_factory=list)      # amber tier: caution <= cosine < red_flag

    @property
    def routed_opd(self) -> str:
        """The OPD the patient is sent to before age rules."""
        if self.abstained or self.uncertain:
            return kb.GENERAL_MEDICINE_OPD
        return self.opd_ranking[0][0]


def _phrase_re(phrase: str):
    return re.compile(r"(?<!\w)" + re.escape(phrase.lower()) + r"(?!\w)")


_OPD_KEYWORD_RES = {oid: [_phrase_re(p) for p in phrases] for oid, phrases in kb.OPD_COLLOQUIAL.items()}


def keyword_opds(raw_text: str) -> List[str]:
    """OPDs whose colloquial phrases appear verbatim in the text (deterministic rule)."""
    lowered = normalize_text(raw_text).lower()
    return [oid for oid, pats in _OPD_KEYWORD_RES.items() if any(p.search(lowered) for p in pats)]


class VectorIndex:
    """Frozen Param 2 document vectors + an always-available n-gram twin."""

    def __init__(self, index_path: Path = INDEX_PATH, meta_path: Path = META_PATH):
        self.docs = collect_documents()
        self.meta: dict = {}
        self.param2: Dict[str, np.ndarray] = {}
        if index_path.exists() and meta_path.exists():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            with np.load(index_path, allow_pickle=False) as z:
                for g in GROUPS:
                    ids = [str(x) for x in z[f"{g}_ids"]]
                    if ids != self.docs[g]["ids"]:
                        raise RuntimeError(
                            f"Index is stale for '{g}' (knowledge base changed). Re-run build_index.py.")
                    self.param2[g] = l2_normalize(z[g])
        ng = CharNgramFallback()
        self.ngram: Dict[str, np.ndarray] = {g: ng.embed(self.docs[g]["texts"]) for g in GROUPS}
        self._sliced: Dict[tuple, np.ndarray] = {}
        self._cond_opd = np.array([kb.condition_by_id()[c]["opd_id"] for c in self.docs["condition"]["ids"]])
        self.opd_ids = [o["id"] for o in kb.OPD_DEPARTMENTS]
        rf_of_chunk = np.array([c.split("::")[0] for c in self.docs["redflag"]["ids"]])
        self._rf_masks = [rf_of_chunk == r["id"] for r in kb.RED_FLAGS]
        chunk_opd = np.array([c.split("::")[0] for c in self.docs["opd"]["ids"]])
        self._chunk_masks = [chunk_opd == oid for oid in self.opd_ids]

    @property
    def has_param2(self) -> bool:
        return bool(self.param2)

    @property
    def native_dim(self) -> int:
        return int(self.param2["opd"].shape[1]) if self.has_param2 else 0

    def space_for(self, source: str) -> str:
        """Param 2 query vectors go to the Param 2 index; n-gram ones to the n-gram twin."""
        if source != SOURCE_NGRAM and self.has_param2:
            return "param2"
        return "ngram"

    def vectors(self, group: str, space: str, dim: Optional[int] = None) -> np.ndarray:
        if space == "ngram":
            return self.ngram[group]
        key = (group, dim)
        if key not in self._sliced:
            self._sliced[key] = matryoshka_slice(self.param2[group], dim) if dim else self.param2[group]
        return self._sliced[key]

    @staticmethod
    def _prep_query(q: np.ndarray, space: str, dim: Optional[int]) -> np.ndarray:
        return matryoshka_slice(q, dim) if (space == "param2" and dim) else l2_normalize(q)

    # -- Module 1 -------------------------------------------------------------
    def triage(self, q_triage: np.ndarray, q_redflag: np.ndarray, source: str, raw_text: str = "",
               dim: Optional[int] = None, use_keywords: bool = True) -> TriageResult:
        space = self.space_for(source)
        thr = THRESHOLDS[space]
        qt = self._prep_query(q_triage, space, dim)
        qr = self._prep_query(q_redflag, space, dim)

        # Step 1: red flags — cosine threshold + deterministic keyword rule
        rf_chunk = self.vectors("redflag", space, dim) @ qr
        rf_scores = [float(rf_chunk[m].max()) for m in self._rf_masks]
        flags = []
        lowered = normalize_text(raw_text).lower()
        for i, rf in enumerate(kb.RED_FLAGS):
            sem = float(rf_scores[i]) >= thr["red_flag"]
            kw = any(k.lower() in lowered for k in rf["keywords"]) if lowered else False
            if sem or kw:
                flags.append({"id": rf["id"], "score": float(rf_scores[i]),
                              "via": "semantic+keyword" if (sem and kw) else ("semantic" if sem else "keyword rule")})
        flags.sort(key=lambda f: -f["score"])
        # Amber tier: close to an emergency pattern but below the calibrated red threshold
        flagged = {f["id"] for f in flags}
        cautions = sorted(({"id": rf["id"], "score": float(rf_scores[i])} for i, rf in enumerate(kb.RED_FLAGS)
                           if rf["id"] not in flagged and float(rf_scores[i]) >= thr.get("caution", thr["red_flag"])),
                          key=lambda f: -f["score"])

        # Step 2: OPD + condition retrieval
        chunk_s = self.vectors("opd", space, dim) @ qt
        cond_s = self.vectors("condition", space, dim) @ qt
        kw = keyword_opds(raw_text) if (use_keywords and raw_text) else []
        opd_best = {}
        for oid, cmask in zip(self.opd_ids, self._chunk_masks):
            dept = float(chunk_s[cmask].max())            # best-matching language chunk
            mask = self._cond_opd == oid
            best_cond = float(cond_s[mask].max()) if mask.any() else -1.0
            score = 0.50 * dept + 0.50 * best_cond if best_cond > 0 else dept
            if oid in kw:
                score += kb.OPD_KEYWORD_BOOST           # colloquial keyword rule
            opd_best[oid] = score
        opd_rank = sorted(opd_best.items(), key=lambda kv: -kv[1])
        cond_rank = sorted(zip(self.docs["condition"]["ids"], map(float, cond_s)), key=lambda kv: -kv[1])
        top = max(opd_rank[0][1], cond_rank[0][1])

        # Step 3: responsible abstention (low score) and margin rule (two unrelated OPDs tie)
        abstained = top < thr["abstain"]
        margin = opd_rank[0][1] - opd_rank[1][1]
        gm = kb.GENERAL_MEDICINE_OPD
        uncertain = (not abstained and margin < thr["margin"] and opd_rank[0][0] not in kw
                     and gm not in (opd_rank[0][0], opd_rank[1][0]))
        return TriageResult(space=space, top_score=top, abstained=abstained, red_flags=flags,
                            opd_ranking=opd_rank, condition_ranking=cond_rank, thresholds=dict(thr),
                            uncertain=uncertain, margin=margin, keyword_opds=kw, cautions=cautions)

    # -- Module 2 -------------------------------------------------------------
    def decode_lab(self, q_lab: np.ndarray, source: str, dim: Optional[int] = None) -> List[tuple]:
        space = self.space_for(source)
        q = self._prep_query(q_lab, space, dim)
        s = self.vectors("lab", space, dim) @ q
        return sorted(zip(self.docs["lab"]["ids"], map(float, s)), key=lambda kv: -kv[1])


# ---------------------------------------------------------------------------
# Build CLI
# ---------------------------------------------------------------------------

def export_knowledge_base() -> None:
    payload = {
        "content_status": kb.DRAFT,
        "red_flags": kb.RED_FLAGS,
        "opd_departments": kb.OPD_DEPARTMENTS,
        "clinical_conditions": kb.CLINICAL_CONDITIONS,
        "lab_terms": kb.LAB_TERMS,
        "eval_benchmark": kb.EVAL_BENCHMARK,
        "sample_symptom_queries": kb.SAMPLE_SYMPTOM_QUERIES,
        "sample_lab_queries": kb.SAMPLE_LAB_QUERIES,
    }
    KB_JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def build(batch_size: int, dimensions: Optional[int], skip_queries: bool) -> int:
    emb = Param2Embedder()
    ok, why = emb.live_status()
    print(f"Model    : {emb.model}")
    print(f"Endpoint : {emb.endpoint or '(not set)'}")
    if not ok:
        print(f"ERROR: {why}\nCopy .env.example to .env and add your key, then re-run.", file=sys.stderr)
        export_knowledge_base()
        print(f"Wrote {KB_JSON_PATH.relative_to(DATA_DIR.parent)} only (no embeddings).")
        return 2

    docs = collect_documents()
    arrays = {}
    t0 = time.time()
    try:
        for g in GROUPS:
            print(f"Embedding {len(docs[g]['texts']):>3} {g} documents (no instruction)...", flush=True)
            vecs = emb.embed_documents(docs[g]["texts"], batch_size=batch_size, dimensions=dimensions)
            arrays[g] = l2_normalize(vecs).astype(np.float32)
            arrays[f"{g}_ids"] = np.array(docs[g]["ids"])
    except Param2APIError as exc:
        print(f"ERROR while embedding documents: {exc}", file=sys.stderr)
        return 1

    dim = int(arrays["opd"].shape[1])
    np.savez_compressed(INDEX_PATH, **arrays)
    meta = {
        "model": emb.model,
        "endpoint": emb.endpoint,
        "dim": dim,
        "matryoshka_dims": [d for d in MATRYOSHKA_DIMS if d <= dim],
        "built_at": datetime.now(tz=IST).isoformat(),
        "document_instruction": None,
        "counts": {g: len(docs[g]["ids"]) for g in GROUPS},
        "ids": {g: docs[g]["ids"] for g in GROUPS},
        "doc_texts": {g: docs[g]["texts"] for g in GROUPS},
        "thresholds": THRESHOLDS,
        "opd_chunks_per_department": len(kb.OPD_CHUNK_LANGS),
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    export_knowledge_base()
    print(f"Saved {INDEX_PATH.name} ({dim}d) + {META_PATH.name} + {KB_JSON_PATH.name}")

    if not skip_queries:
        cache = QueryCache(CACHE_PATH)
        cache._vectors.clear()   # rebuild from scratch so it matches this index
        try:
            for task, texts in collect_queries().items():
                print(f"Embedding {len(texts):>3} queries for task '{task}' (with instruction)...", flush=True)
                vecs = emb.embed_queries_live(texts, task, batch_size=batch_size, dimensions=dimensions)
                for t, v in zip(texts, vecs):
                    cache.put(task, t, v)
        except Param2APIError as exc:
            print(f"ERROR while embedding queries: {exc}", file=sys.stderr)
            return 1
        cache.save(emb.model, {"index_built_at": meta["built_at"]})
        print(f"Saved {CACHE_PATH.name} with {len(cache)} query vectors")

    print(f"Done in {time.time() - t0:.1f}s using {len(emb.call_log)} API calls "
          f"(all through Param2Embedder._post_embeddings).")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-compute ArogyaDisha Param 2 embeddings.")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dimensions", type=int, default=None,
                    help="Optional 'dimensions' parameter sent to the API (default: model native).")
    ap.add_argument("--skip-queries", action="store_true", help="Only embed documents.")
    args = ap.parse_args()
    sys.exit(build(args.batch_size, args.dimensions, args.skip_queries))


if __name__ == "__main__":
    main()
