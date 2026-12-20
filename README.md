# आरोग्य-दिशा | ArogyaDisha
### Multilingual Citizen Health & OPD Triage Portal

**Entry for the BharatGen Embeddathon, Techfest 2026 (IIT Bombay)**

Powered exclusively by **`bharatgenai/Param2-Embedding-1.4B`** (BharatGen Param 2 Embedding). No LLM, no other model.

|Resources|Link |
|---|---|
| **Demo video** | [Watch on Google Drive](https://drive.google.com/drive/folders/1LV-FhAvO2geW84p56d1Tu4WT1yQ0UPVU?usp=sharing) |
| **Pitch slides** | [`extra/ArogyaDisha_pitch.pptx`](extra/ArogyaDisha_pitch.pptx) |
| **Evaluation** | [`evaluation/results.md`](evaluation/results.md) |
| **Model call audit** | [Section 4](#4-complete-model-api-call-audit-log) |
| **Run it** | [Section 6](#6-local-setup-and-deployment) |

> **Hackathon prototype.** ArogyaDisha is not an official Government of India, NHA or ABDM service and does not give medical advice or a diagnosis. All clinical and translated content in `data/knowledge_base.py` is a draft pending review by a clinician and by native speakers (`verification_status = "draft_pending_clinician_review"`). In an emergency, dial **108 / 112**.

---

## At a glance

A patient types symptoms in their own language. ArogyaDisha checks for an emergency first, then finds the closest pre-written, reviewable guidance card and the right hospital OPD. Nothing is generated.

| Measure (50 queries, 6 languages) | Result |
|---|---|
| OPD routing Top-1 / Recall@3 / MRR | **92.0%** / **98.0%** / **0.952** |
| Same queries, keyword search (BM25) | 64.0% Top-1 |
| Final routing accuracy after the abstain and margin safety rules | 84.0% |
| Emergencies flagged red or amber (13 test queries) | 100%, of which red alone 76.9% |
| False red alarms on routine queries | 2.0% |
| Index at 256 dimensions | 8x smaller (298 KB), OPD Top-1 86.0% |

Full tables, per-language results and the method are in [Section 5](#5-quantitative-evaluation-and-matryoshka-dimension-analysis).

---

## 1. Problem statement and impact for Indian citizens

Every day, millions of patients stand in the wrong government-hospital OPD queue. A migrant worker from Bihar in a Chennai hospital says *"seene mein jalan hoti hai"*; the counter works in Tamil and English; the protocol sheet is in English. The result is a wrong queue, a lost day's wage, and sometimes a missed emergency.

The same gap exists in the other direction. Lab reports arrive in dense English (*"Microcytic Hypochromic Anaemia"*, *"Elevated Serum Creatinine"*, *"Grade 1 Fatty Liver"*), and patients cannot tell whether the finding is routine or urgent, or which doctor to see.

ArogyaDisha bridges both directions with a single multilingual embedding model:

| Module | Direction | What the citizen gets |
|---|---|---|
| **1. Symptom → OPD triage + emergency guardrail** | Citizen → Hospital | Emergency warning first (108/112), then the right OPD out of 18, the closest of 40 condition cards, dos and don'ts, PM-JAY coverage and the Jan Aushadhi medicine category |
| **2. Lab report decoder** | Hospital → Citizen | A plain-language explanation in 9 languages (Hindi, Marathi, Tamil, Bengali, Telugu, Gujarati, Kannada, Malayalam, English), how urgent it is, and which OPD to visit |
| **3. Benchmark and Matryoshka explorer** | For judges | Top-1, Recall@3 and MRR by language on 50 cross-lingual queries, plus 2048d → 256d accuracy against memory size |

## 2. Why pure embeddings beat LLMs for clinical triage (zero-hallucination safety)

1. **Nothing is generated.** Every sentence the citizen sees was written into the knowledge base in advance and can be reviewed. The model only decides *which* reviewed card is closest. An LLM could invent a dose or a diagnosis; this system cannot.
2. **It abstains instead of guessing.** If the best cosine similarity is below `0.67`, the portal declines to route and sends the patient to General Medicine for an examination.
3. **Safety comes first and is easy to inspect.** Red-flag matching (12 emergency patterns, calibrated cosine threshold) runs before any routine suggestion. A deterministic multilingual keyword rule backs it up, so an emergency is still flagged when the semantic score falls short.
4. **The behaviour can be audited and repeated.** The same input always gives the same output. Thresholds are numbers in `build_index.py`, not prompts.
5. **It is cheap and runs offline.** All documents are embedded once. After that, retrieval is a matrix product that runs on a laptop or a PHC desktop, and at 256d the index is 8x smaller.

## 3. System architecture and data flow

```
                ┌───────────────────── build time (once, key valid) ─────────────────────┐
 knowledge_base.py ──► build_index.py ──► Param2Embedder._post_embeddings ──► Param 2 API
   12 red flags          docs: NO instruction          (single call site)
   18 OPDs (126 chunks)  queries: WITH instruction
   40 conditions                │
   36 lab terms                 ▼
   50 benchmark   data/vector_index.npz  data/metadata.json  data/knowledge_base.json
                  data/sample_queries_cache.json (all 1-click samples + 50 benchmark queries)
                └────────────────────────────────────────────────────────────────────────┘

                ┌───────────────────────────── run time (app.py) ───────────────────────────┐
 citizen text ──► embed_query(task)                                                        │
                   1. sample_queries_cache.json  (pre-computed Param 2)                    │
                   2. live Param 2 API           (if key valid; retry + backoff)           │
                   3. char n-gram fallback       (deterministic, no model, labelled in UI) │
                        │                                                                  │
                        ▼  numpy only                                                      │
   Step 1  red-flag cosine ≥ thr   OR keyword rule  ──► EMERGENCY banner (108/112)         │
           caution ≤ cosine < thr  ──► amber "see a doctor today", still routed      │
   Step 2  cosine vs 126 OPD chunks + 40 conditions ──► OPD = ½·best chunk + ½·best cond  │
           (+0.03 if a fixed colloquial phrase matches, e.g. "loose motion" → Gastro)    │
   Step 3  top score < abstain, or top-2 OPDs within margin ──► General Medicine first    │
                └──────────────────────────────────────────────────────────────────────────┘
```

**Asymmetric retrieval:** documents are embedded *without* an instruction. Queries are embedded *with* one of three task instructions, which are defined once in `embedder.INSTRUCTIONS`:

| Task key | Instruction |
|---|---|
| `redflag` | Given a patient symptom description in any Indian language, match against acute medical emergency warning signs |
| `triage` | Given a patient symptom description in any Indian language, retrieve the matching hospital OPD department and doctor-verified Indian clinical guidance |
| `lab` | Given a clinical lab test or diagnosis term, retrieve its verified patient-friendly explanation and specialist referral |

**After the API key expires (17 Dec 2026, 18:00 IST):** the embedder stops trying the API (`embedder.API_KEY_EXPIRY`). A 401/403 also turns live calls off for the session. Every 1-click sample and every benchmark query is served from the pre-computed Param 2 cache, so judges see no errors. Free-text queries that are not in the cache use the n-gram fallback, which is clearly labelled *"Offline n-gram fallback (no AI)"*, and never compare against Param 2 vectors.

**Files**

| File | Role |
|---|---|
| `embedder.py` | `Param2Embedder`: the **only** network code. L2 normalisation, Matryoshka slicing, cache, retry/backoff, fallback |
| `data/knowledge_base.py` | `RED_FLAGS`, `OPD_DEPARTMENTS`, `CLINICAL_CONDITIONS`, `LAB_TERMS`, `EVAL_BENCHMARK`, sample pills |
| `build_index.py` | Builds and saves the vector index and query cache. `VectorIndex` holds the deterministic retrieval math |
| `evaluate.py` | Top-1, Recall@3, MRR, per-language results, abstention, false alarms, Matryoshka table → `data/eval_results.json` |
| `app.py` | Streamlit portal told as a storybook (English/हिन्दी): **1. Welcome** (illustrated story of the wrong-queue problem), **2. About you** (patient or ASHA worker, details stay in the session), **3. Guidance** (Symptom Check, ASHA Mode with bilingual referral slip, Lab Report, Benchmark, About, plus an overview Home with 1-tap demos). A 4-step first-visit guide opens in a dialog and can be reopened from the **Guide** button. Flat, minimal white-and-blue design with bright accents; icons and animation are inline SVG + CSS. Only UI-only extra: the optional `streamlit-option-menu` navbar, which has no AI |
| `ui_art.py` | Original flat SVG illustrations drawn for this project (hospital queue, OPD doors, phone guidance, ASHA village, lab report). No stock photos, no scraped images, no AI-generated art, so there are no licence or attribution issues |
| `evaluation/` | Test queries, what the product returned, results, and a comparison with keyword search (BM25) and char n-gram baselines. `evaluation/export_evaluation.py` rebuilds it offline from `data/eval_results.json` (no API calls, no model). Start with [`evaluation/results.md`](evaluation/results.md) |
| `extra/` | Presentation slides ([`ArogyaDisha_pitch.pptx`](extra/ArogyaDisha_pitch.pptx)) |

The Python modules stay at the repository root rather than in `src/`, because `app.py`, `build_index.py` and `evaluate.py` import each other and `data/` by relative path.

## 4. Complete model API call audit log

**Model:** `bharatgenai/Param2-Embedding-1.4B` — the only AI/ML model in this repository. No LLM, chatbot, generative API, translation API, re-ranker, classifier or other embedding model is used or imported.

### 4.1 Endpoint

| Endpoint | Method | Headers | JSON body parameters | Response used |
|---|---|---|---|---|
| `{BHARATGEN_API_BASE}/embeddings` | `POST` | `Authorization: Bearer {BHARATGEN_API_KEY}`, `Content-Type: application/json` | `model` (= `BHARATGEN_MODEL`), `input` (list of strings), `instruction` (optional string; queries only), `dimensions` (optional int; only if `--dimensions` is passed to `build_index.py`) | `data[i].embedding` (sorted by `data[i].index`) |

### 4.2 The single HTTP call site

| File | Line | Code |
|---|---|---|
| `embedder.py` | 286 | `def _post_embeddings(self, texts, instruction=None, dimensions=None)` |
| `embedder.py` | 311 | `resp = requests.post(self.endpoint, json=payload, headers=headers, timeout=self.timeout)` — **the only HTTP request in the project** |

`requests` is imported only inside that function (`embedder.py:298`). You can check this with:
```bash
grep -rn "requests\.\|urllib\|http\.client\|openai\|transformers\|sentence_transformers" --include=*.py .
```

### 4.3 Every path that reaches `_post_embeddings`

| # | Caller (file:line) | Wrapper (embedder.py line) | When | `instruction` | Inputs per run |
|---|---|---|---|---|---|
| 1 | `build_index.py:302` | `embed_documents` → `_post_embeddings` (350) | Build time | none | 96 red-flag chunks (12 red flags × 8 single-language chunks) + 126 OPD chunks (18 OPDs × 7) + 40 conditions + 36 lab terms = **298 docs** (batches of 16 → 20 calls) |
| 2 | `build_index.py:334` | `embed_queries_live` → `_post_embeddings` (361) | Build time | `redflag` | 114 unique symptom queries (14 samples, 50 benchmark, 20 messy held-out, 13 red-flag tests, 28 cross-lingual, plus any real-user queries; deduplicated) → 8 calls |
| 3 | `build_index.py:334` | `embed_queries_live` → `_post_embeddings` (361) | Build time | `triage` | the same 114 queries → 8 calls |
| 4 | `build_index.py:334` | `embed_queries_live` → `_post_embeddings` (361) | Build time | `lab` | 8 lab sample terms → 1 call |
| 5 | `app.py:2022` | `embed_query` → `_post_embeddings` (376) | Run time, only on a cache miss, key valid | `triage` | 1 per free-text symptom query |
| 6 | `app.py:2023` | `embed_query` → `_post_embeddings` (376) | Run time, only on a cache miss, key valid | `redflag` | 1 per free-text symptom query |
| 7 | `app.py:2206` | `embed_query` → `_post_embeddings` (376) | Run time, only on a cache miss, key valid | `lab` | 1 per free-text lab term |
| 8 | `evaluate.py:67-68` | `embed_query` → `_post_embeddings` (376) | Evaluation, only if a benchmark query is missing from the cache | `triage`, `redflag` | normally **0** (all 50 are cached) |
| 9 | `evaluate.py:140` (`_param2_vectors`) | `embed_query` → `_post_embeddings` (376) | Evaluation of the messy, real-user, calibration and cross-lingual splits, only on a cache miss | `triage`, `redflag` | normally **0** (all are cached by `build_index.py`) |

A full `build_index.py` run makes **37 API calls** at batch size 16, plus retries if any are needed. Retries happen on network errors, HTTP 429 and HTTP 5xx, with exponential backoff (1 s, 2 s, 4 s, 8 s; at most 4 retries). Every call this process makes is recorded in `Param2Embedder.call_log`, and the app shows it under **Benchmark → Model call audit**.

### 4.4 Post-embedding operations (all deterministic, no model)

`l2_normalize` (`v / ‖v‖`), `matryoshka_slice` (keep the first *d* dimensions and re-normalise), cosine similarity as a dot product of normalised vectors, thresholds (red flag calibrated as in §4.9; abstain and margin calibrated as in §4.8), OPD scoring as `0.5 × best-matching chunk of the department + 0.5 × best score among its conditions` (department score alone if no condition scores above 0), a fixed `+0.03` colloquial-phrase rule (`OPD_COLLOQUIAL`, exact phrase match), a margin rule that sends near-ties between two unrelated departments to General Medicine, deterministic age-routing rules, and substring keyword rules for red flags. The offline `CharNgramFallback` is a fixed md5-hashing function with no learned parameters.

### 4.5 Patient details and privacy

The Symptom Check page asks for the patient's name, age and location (state/UT, district/city). These values are kept only in Streamlit `st.session_state` for the open browser session. They are never written to disk and never passed to `Param2Embedder`: only the symptom or lab text is embedded. Age drives three deterministic rules in `app.py` (`apply_age_rules`): patients under 14 are routed to Paediatrics, except for Dental, Eye, ENT and Orthopaedics; adults (18+) matched to Paediatrics are routed to General Medicine; patients aged 60+ are shown a senior-citizen queue note. The pre-visit summary is built in the browser session and offered only as a download.

### 4.6 ASHA worker mode

The **ASHA Mode** page is the same triage pipeline for a frontline health worker. The worker enters their name (and optional ID and village/sub-centre) and the patient's name, age, sex and location, then the patient's complaint. The result ends in a **bilingual (English + हिन्दी) referral slip**: patient details, suggested OPD in both languages, any red flags with their fixed English/Hindi actions, emergency numbers and the disclaimer. The slip is filled from fixed templates (no generated text) and offered only as a downloadable, printable HTML file. As in §4.5, nothing is stored and only the complaint text is embedded.

### 4.7 Extra evaluation splits (Benchmark page)

All of these are computed by `evaluate.py` from cached Param 2 vectors with plain numpy, and appear on the Benchmark page once `build_index.py` has embedded them:

- **Messy held-out split** (`MESSY_HELDOUT`, 20 queries; mx_14–mx_20 were added in v5 after a reported mis-route, so treat them as a regression set): typos, mixed script, SMS-style Hinglish and 3 deliberately vague queries that *should* abstain. Never used to tune anything.
- **Real-user split** (`REAL_USER_QUERIES`, empty by default): paste anonymised queries from real users here, in the format shown in `data/knowledge_base.py`, then re-run `build_index.py` and `evaluate.py`.
- **Threshold calibration**: abstain coverage / accuracy-when-answered / vague-abstain rate, and semantic red-flag recall (`RED_FLAG_TESTS`, 13 emergencies) versus false alarms on the 50 routine benchmark queries, swept from 0.30 to 0.95. The chosen thresholds are marked on the curves.
- **Cross-lingual map** (`CROSS_LINGUAL_SETS`, 4 symptoms × 7 languages): query vectors projected to 2D with PCA (numpy SVD), plus mean cosine for same-symptom vs different-symptom pairs and how often a query's nearest neighbour is the same symptom in another language.

### 4.8 v5 routing fixes: short chunks, colloquial phrases, margin rule, calibrated thresholds

A live test, *"2 din se loose motion ho rahe hain"*, was routed to Pulmonology (0.614) with Physiotherapy close behind (0.604). Three causes, three deterministic fixes:

1. **Diluted documents.** Each OPD was one long string mixing six languages, so a short colloquial query matched every OPD at about 0.6. Each OPD is now 7 short single-language chunks (`kb.opd_chunks`: en, hi, mr, ta, bn, te, colloquial) and scores as its best chunk.
2. **Missing cards and everyday words.** There was no adult diarrhoea card, so Gastroenterology's condition half scored low. v5 adds 4 cards (acute gastroenteritis, UTI, viral fever/cold, neck pain) and the colloquial words people actually type (`OPD_COLLOQUIAL`, `CONDITION_COLLOQUIAL`: *loose motion, dast, julab, pet kharab, peshab me jalan, gardan akad…*). An exact match of one of these phrases adds a fixed `+0.03` to that OPD. The benchmark reports OPD Top-1 with and without this rule.
3. **Thresholds that never fire.** Param 2 scores sit in a narrow band, so `0.52` almost never abstains, and two unrelated OPDs can tie. `evaluate.py` now derives two values from the 50 labelled benchmark queries only (`data/calibration.json`): **abstain** = 5th percentile of correctly-routed top scores (never below the spec value 0.52, never above 0.75), and **margin** = 5th percentile of their top-1 minus top-2 gap. If the top two OPDs are closer than the margin, neither is General Medicine, and no colloquial phrase backs the top one, the patient is sent to General Medicine first and both candidates are shown. The red-flag threshold can only be lowered (see §4.9).

### 4.9 v8: emergency recall

With the real index, semantic red-flag recall was 46.2% on 13 emergency queries at `0.76` (keyword rules caught more). Two deterministic fixes, same pattern as §4.8:

1. **Short red-flag chunks.** Each red flag's multilingual description is split into one chunk per language plus one keyword chunk (`kb.red_flag_chunks`, 96 chunks). A red flag scores as its best chunk.
2. **Calibrated red-flag threshold.** `evaluate.py` picks the lowest threshold at which at most 1 of the 50 routine (non-emergency) benchmark queries is flagged, bounded to `[0.60, 0.95]`. An earlier version also capped it at the spec value 0.76; with chunked red flags, Param 2 scores routine queries above 0.76 too (26% false alarms at 0.76), so the cap was removed. The deterministic keyword rule is independent of this threshold, and the results line reports recall both for the semantic match alone and with the keyword rule. The 13 emergency test queries are not used for this, so the recall reported on them is a fair test.
3. **Two-tier safety (no re-embedding).** Above the calibrated threshold (or on a keyword match) the app shows the red EMERGENCY banner. Between `caution = min(0.76, red − 0.03)` (never below 0.60) and the red threshold it shows an amber notice, "This could be urgent: see a doctor today, call 108 if it worsens", and still routes to the OPD. `evaluate.py` reports the share of the 13 emergencies that get red or amber, the share of the 50 routine queries that get amber, and red false alarms. The keyword lists were not tuned on the 13 emergency test queries, so those numbers stay a fair test.

## 5. Quantitative evaluation and Matryoshka dimension analysis

**Per-query outputs and the keyword-search comparison are in [`evaluation/results.md`](evaluation/results.md).**

`python evaluate.py --update-readme` regenerates the block below from `data/eval_results.json`. The 50 benchmark queries are split Hindi 9, Tamil 8, Marathi 8, Bengali 8, Telugu 8, Hinglish 9. Each has a ground-truth `opd_id` and `condition_id`.

<!-- EVAL_RESULTS_START -->
**Model:** `param2-embedding` · native 2048d · 50 queries · generated 2026-12-17T12:36 IST

| Task | Top-1 Accuracy | Recall@3 | MRR |
|---|---|---|---|
| OPD routing (18 depts) | 92.0% | 98.0% | 0.952 |
| Condition retrieval (40 cards) | 92.0% | 98.0% | 0.953 |

Abstention rate (top score < 0.67): **6.0%** · Red-flag semantic false-alarm rate on non-emergency queries: **2.0%**

Margin rule (top two OPDs within 0.015): **4.0%** of queries sent to General Medicine first · final routing accuracy after abstain/margin rules: **84.0%** · OPD Top-1 without the colloquial keyword rule: **90.0%**

| Language | n | OPD Top-1 | OPD Recall@3 | OPD MRR | Condition Top-1 |
|---|---|---|---|---|---|
| Hindi | 9 | 100.0% | 100.0% | 1.000 | 100.0% |
| Tamil | 8 | 87.5% | 87.5% | 0.906 | 87.5% |
| Marathi | 8 | 75.0% | 100.0% | 0.854 | 87.5% |
| Bengali | 8 | 100.0% | 100.0% | 1.000 | 100.0% |
| Telugu | 8 | 87.5% | 100.0% | 0.938 | 87.5% |
| Hinglish | 9 | 100.0% | 100.0% | 1.000 | 88.9% |

| Matryoshka dim | Bytes / vector | Index size | Compression | OPD Top-1 | OPD MRR | Condition Top-1 |
|---|---|---|---|---|---|---|
| 2048d | 8,192 | 2384.0 KB | 1.0x | 92.0% | 0.952 | 92.0% |
| 1024d | 4,096 | 1192.0 KB | 2.0x | 92.0% | 0.953 | 94.0% |
| 512d | 2,048 | 596.0 KB | 4.0x | 92.0% | 0.957 | 92.0% |
| 256d | 1,024 | 298.0 KB | 8.0x | 86.0% | 0.923 | 94.0% |

**Messy held-out split (typos, mixed script, vague):** 20 queries · OPD Top-1 88.2% · Recall@3 100.0% · MRR 0.931 · routed correctly 82.4% · wrongly sent to General Medicine 11.8% · vague queries sent to General Medicine 100.0% (3)

**Calibrated thresholds** (5th percentile over correctly routed benchmark queries, n=46): abstain 0.67, margin 0.015, red flag 0.81 (lowest value with at most 1 of 50 routine queries flagged, within 0.60–0.95). Benchmark top scores ranged 0.6335–0.8176; median top-1/top-2 gap 0.0894.

**Cross-lingual check:** the same symptom in 7 languages has mean cosine 0.837, versus 0.567 for different symptoms; the nearest neighbour is the same symptom 100.0% of the time.

**Red-flag threshold 0.81:** semantic recall 23.1% on 13 emergency queries, false alarms 2.0% on 50 routine queries; with the keyword rules, 76.9% of emergencies are flagged.

**Two-tier safety** (red ≥ 0.81 or keyword rule; amber caution 0.76–0.81): emergencies getting red or amber 100.0% (red alone 76.9%); routine queries getting amber 24.0%; red false alarms 2.0%. Amber still routes to the OPD.
<!-- EVAL_RESULTS_END -->

**How to read the Matryoshka table:** Param 2 Embedding supports Matryoshka truncation, so the first 256 of 2048 dimensions still carry most of the meaning. At 256d each vector takes 1 KB instead of 8 KB, an 8x saving. That lets a rural Primary Health Centre keep a much larger knowledge base in memory on modest hardware. Compare the OPD Top-1 column across rows to choose the smallest safe dimension.

**Metric definitions:** *Top-1* is the share of queries whose correct item ranks first. *Recall@3* is the share where it is in the top 3. *MRR* is the mean of 1/rank. *OPD rank* uses `0.5 × best department chunk + 0.5 × best score among its conditions` plus the colloquial-phrase rule. *Routing accuracy* counts the department the patient is actually sent to after the abstain and margin rules. *Abstention rate* is the share of benchmark queries whose top score is below the abstain threshold. *False-alarm rate* is the share of these non-emergency queries that set off a semantic red flag.

### Known limitations

* **Small, self-written benchmark.** 50 queries (8 to 9 per language) and a 20-query messy split, written for this project. The numbers show the approach works. They are not a clinical validation.
* **Draft clinical content.** All guidance cards and translations are paraphrased from public NHM / ICMR / MoHFW material and are pending clinician and native-speaker review.
* **Emergency detection uses two layers.** The semantic match alone flags 23.1% of the 13 test emergencies at the calibrated threshold. A deterministic keyword rule (no model) lifts this to 76.9%, and the amber tier brings it to 100%, at the cost of 24.0% amber notices on routine queries.
* **Cache and fallback.** Queries not in the pre-computed cache need a valid API key. Without one, the app uses a labelled, deterministic n-gram fallback that involves no AI.

## 6. Local setup and deployment

```bash
# 1. Create an environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Add your event credentials
cp .env.example .env                 # then edit BHARATGEN_API_BASE and BHARATGEN_API_KEY

# 3. Pre-compute ALL embeddings (do this BEFORE 17 Dec 2026, 18:00 IST)
python build_index.py
#   -> data/vector_index.npz, data/metadata.json, data/knowledge_base.json,
#      data/sample_queries_cache.json

# 4. Evaluate and write the results into this README
python evaluate.py --update-readme

# 5. Run the portal
streamlit run app.py                 # http://localhost:8501
```

**Before the deadline:** commit the four generated files in `data/`, which `.gitignore` does not exclude. The deployed app then runs fully offline. Never commit `.env`.

**Deploying (e.g. Streamlit Community Cloud or any VM):** push the repository with the `data/` artefacts and use `app.py` as the entry point. No secrets are required after the deadline. If you set them before it, add `BHARATGEN_API_BASE`, `BHARATGEN_API_KEY` and `BHARATGEN_MODEL` as app secrets or environment variables. Set `AROGYADISHA_OFFLINE=1` to force the demo never to call the API.

**Troubleshooting**

| Symptom | Fix |
|---|---|
| `Index is stale for '…'` | The knowledge base changed after the build. Run `python build_index.py` again |
| Banner says "Param 2 index not built yet" | Run `python build_index.py` with a valid key |
| API returns 401/403 | The key has expired. The app switches to cache + fallback automatically |
| The endpoint rejects `instruction` | Your event endpoint may expect a different field name. Change the payload in `embedder.py` `_post_embeddings` (the single call site) |

## 7. Who it is for

- **Patients and families** at district hospitals, CHCs and PHCs who know their symptoms but not the department name.
- **ASHA and ANM workers** referring villagers to hospital (ASHA mode, bilingual referral slip).
- **Hospital help-desk staff** routing long morning OPD queues.

## 8. Languages tested

Measured, with results in §5 and [`evaluation/`](evaluation/): **Hindi, Marathi, Tamil, Bengali, Telugu, Hinglish** (50-query benchmark, 8–9 queries each, plus a 20-query messy held-out split) and **English** (cross-lingual check across 7 languages). That is 7 languages across 5 scripts. Lab-term explanations are written in 9 languages, but only the 7 above were evaluated.

## 9. Credits

- **Model:** [BharatGen Param 2 Embedding](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B) (`bharatgenai/Param2-Embedding-1.4B`), the only AI model used, via the event API.
- **Libraries:** Streamlit, streamlit-option-menu, NumPy, pandas, Plotly, requests, python-dotenv.
- **Clinical content:** paraphrased from public NHM / ICMR / MoHFW programme material (see the note below). Marked draft pending clinician review.
- **Illustrations:** original SVG drawn for this project (`ui_art.py`). No stock or scraped images.
- **Event:** BharatGen Embeddathon, Techfest 2026, IIT Bombay. Hackathon prototype, not medical advice.

---

*Content status: clinical guidance paraphrases public NHM / ICMR / MoHFW programme material (NTEP, NP-NCD, Anemia Mukt Bharat, Tele-MANAS, PM National Dialysis Programme, PM-JAY) for demonstration only. PM-JAY facts are kept general: it covers hospitalisation at empanelled hospitals, not routine OPD visits. No package codes or rates are claimed. The UI shows a "VERIFIED NHM/ICMR GUIDANCE" badge only for records whose `verification_status` a qualified reviewer has set to `"verified"`.*


