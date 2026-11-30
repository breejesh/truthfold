<p align="center">
  <img src="docs/images/logo.svg" width="100" height="100" alt="TruthFold logo">
</p>

<h1 align="center">TruthFold</h1>
<p align="center"><strong>Community Notes, one verdict per claim instead of one per copy.</strong></p>

<p align="center">
  Copies of the same scam or rumor each wait for their own note and their own ratings on X.<br>
  TruthFold folds them into one claim cluster, earns rater trust from outside audits, and holds verdicts during rating surges.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-1d9bf0?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/API-FastAPI-00ba7c?style=flat-square" alt="FastAPI">
  <img src="https://img.shields.io/badge/tests-11%20passing-00ba7c?style=flat-square" alt="11 tests passing">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-7856ff?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <a href="https://truthfold-live.web.app"><b>Live demo</b></a> ·
  <a href="https://youtu.be/ZW1n6Myxf1g"><b>Video walkthrough</b></a> ·
  <a href="docs/TruthFold-Final-Report.pdf"><b>Final report (PDF)</b></a>
</p>

<p align="center">
  <a href="https://youtu.be/ZW1n6Myxf1g"><img src="docs/images/video-thumbnail.jpg" alt="Watch the 3-minute TruthFold walkthrough on YouTube" width="760"></a><br>
  <sub>▶ 3-minute walkthrough: the problem, the architecture, a live demo and the results</sub>
</p>

---

## 💡 The problem

[Community Notes](https://github.com/twitter/communitynotes) scores every post on its own. A false claim is rarely one
post, though. The same giveaway scam lands on hundreds of accounts, and every copy needs its own note and its own ratings
from a scarce pool of volunteer raters. In the public data dump of 3,203,927 notes, **165,548 pending notes sat next to a
twin that was already rated Helpful**. On a real snapshot slice the deployed system spent **296 ratings per resolved
post**, and **74%** of copy clusters disagreed with themselves.

Two more weaknesses compound it. Rater credit is circular, since raters earn helpfulness by agreeing with statuses the
raters themselves set. And a small coordinated group can push a note through the lenient branch of the promotion rule
during a rating surge.

## ✨ How TruthFold fixes it

TruthFold joins three designs into one pipeline and leaves the bridging matrix factorization core untouched.

- **ClaimFold** groups posts that make the same claim. Each post is shingled (word 3-grams, or character 5-grams for
  Japanese), MinHashed with k = 128 and split into 32 bands of 4 rows. A new post costs exactly 32 point reads against the
  Band Index. **Rep Verify** checks exact Jaccard on the post text (τ ≥ 0.50) plus a stance signature, so a post that
  quotes a scam to debunk it never inherits the scam's warning.
- **AnchorTrust** earns rater trust from sampled outside audits (ClaimReview labels), not from agreement with the crowd.
  A VRF-style sampler picks closed clusters nobody can steer, a Horvitz-Thompson ledger corrects for oversampling, and each
  rater gets a shrinkage gate w<sub>i</sub> that weights their votes.
- **Burst guard** compares each cluster's rating rate with its own trailing median. During a surge it turns off the
  lenient 4-vote branch and raises the floor (14 net helpful votes per side at 500 ratings/min for a singleton).

Single posts with uniform weights score exactly as in the baseline, and every status change carries a reason code
such as `REP_VERIFIED_INHERITANCE`, `BURST_GUARD_HOLD` or `MERGE_CONFLICT_AUDIT_HOLD`.

## 🏗️ Architecture

<p align="center">
  <img src="docs/images/architecture.png" alt="TruthFold architecture: online path per post and audit plane per epoch" width="900">
</p>

The **online path** runs per post: shingle, MinHash LSH, Band Index lookup (Cassandra in the design, SQLite in the
prototype, 30-day TTL, `put_if_absent` writes), Rep Verify, then the Cluster Table. The **audit plane** runs once per epoch:
sample closed clusters, resolve them against ClaimReview, update the reliability ledger and gates, fit the cluster-level
bridging MF with gate-weighted votes, and apply the burst-guarded promotion rule. The batch LSH job runs on PySpark.

## 🖥️ Demo console

The same interface runs locally on the FastAPI service (`/ui`) and as a zero-backend browser port at
**[truthfold-live.web.app](https://truthfold-live.web.app)**. Toggle **Standard X** against **TruthFold** to watch
duplicate scam copies go unlabeled under per-post scoring and inherit the verified note in about 0.2 ms under TruthFold.

<p align="center">
  <img src="docs/images/console.png" alt="TruthFold console: inherited scam notes and stance guard" width="420">
  <img src="docs/images/console-burst.png" alt="Burst guard holding a note at 500 ratings per minute" width="420">
</p>
<p align="center">
  <img src="docs/images/engine-lab.png" alt="Engine Lab: 32-band MinHash inspector and live bridging matrix factorization" width="420">
</p>

The composer tests live posts (scam copies, debunk quotes, unrelated photos, Japanese scams), the right rail replays a
500/min surge and runs four failed audits that damp a colluding clique from w<sub>i</sub> = 0.70 to 0.23, and the Engine
Lab shows band hits and the in-browser MF solve.

## 📊 Results

| Question | Baseline | TruthFold |
| --- | --- | --- |
| Ratings per resolved claim (real snapshot slice, 505 clusters, 1.89M ratings) | 296 | **13** (lower bound), Wilcoxon p < 0.001 |
| False carry-over on 1,196 CheckThat! 2021 tweets | n/a | **0** false matches, precision 1.000 |
| Same-claim pair recall with word shingles | n/a | 0.020 (paraphrase defeats shingles) |
| Recall with a `bge-small` embedding ablation (cos ≥ 0.85) | n/a | 0.271, F1 0.424, precision 0.973 |
| Online insert latency (15,021 inserts, SQLite) | n/a | p50 0.82 ms, **p99 1.97 ms** |
| Band reads on Cassandra 4.1 (32 reads per post) | sequential p50 498 ms | async p50 **22.5 ms**, 0 candidate mismatches |

**Planted-clique sweep (H2), share of target notes flipped by camouflaged colluders:**

| Colluders | Agreement credit (baseline) | Global trust weighting (v1) | Per-rater gate w<sub>i</sub> (final) |
| --- | --- | --- | --- |
| 5 | 1% | 94% | **1%** |
| 10 | 26% | 78% | **4%** |
| 20 | 98% | 100% | 64% |

My first trust weighting failed: global EigenTrust rewarded the colluders' rating volume inside their closed loop.
Weighting each vote by the rater's own audit gate fixed it at 5 and 10 colluders. **Twenty colluders still win**, and
paraphrased claims still slip past word shingles. Those are the open problems for the next design round. Full numbers
live in [`evaluation/`](evaluation) and the [report](docs/TruthFold-Final-Report.pdf).

## 🚀 Quick start

Requires **Python 3.10+**.

```bash
git clone https://github.com/breejesh/truthfold.git
cd truthfold
pip install -r requirements.txt

python run_demo.py        # FastAPI on http://127.0.0.1:8000, opens the console at /ui
python -m pytest          # 11 unit, integration and API tests
```

Swagger docs are at `http://127.0.0.1:8000/docs`. The browser-only port needs no backend: open `web/index.html`.

## 🔌 API

| Endpoint | What it does |
| --- | --- |
| `POST /posts` | ClaimFold online path: returns the cluster, inherited verdict, Jaccard, band hits and reason code |
| `POST /posts/inspect` | Shingles, 32 band keys and stance tokens for any text, without inserting |
| `GET /clusters`, `GET /clusters/{post_id}` | Cluster Table reads |
| `POST /ratings`, `POST /ratings/batch` | Append ratings to the store |
| `POST /score` | Cluster-level bridging MF with gate-weighted votes and the burst guard; writes verdicts back |
| `POST /audits` | Resolve a closed cluster against an outside label in the Reliability Ledger |
| `GET /raters`, `GET /raters/{rater_id}` | Audit counts, gate w<sub>i</sub> and trust per rater |
| `POST /reset`, `GET /health` | Reset the in-memory state, liveness check |

A recorded session is in [`evaluation/api_walkthrough.txt`](evaluation/api_walkthrough.txt).

## 🧪 Reproduce the evaluation

The datasets are public but not redistributed here. Put them under `eval-data/` and `cn-data/` (both git-ignored).

- **CheckThat! 2021 Task 2A (English)** from the
  [CLEF CheckThat! Lab](https://gitlab.com/checkthat_lab/clef2021-checkthat-lab), extracted to
  `eval-data/checkthat2021/ext/train/` (`tweets-train-dev.tsv`, `qrels-*.tsv`, `vclaims/`).
- **Community Notes public data** (notes, note status history, ratings) from the
  [Community Notes download page](https://x.com/i/communitynotes/download-data).

```bash
pip install -r requirements-eval.txt

# Claim matching, carry-over safety, insert latency and the planted-clique sweep (~4 min)
python evaluation/eval_checkin3.py

# Baseline fidelity and ratings-per-resolved-post replay on the Community Notes dump
cd evaluation
python baseline_measure.py ../cn-data/notes-00000.tsv ../cn-data/noteStatusHistory-00000.tsv "../cn-data/ratings-*.tsv"
cd ..

# SQLite vs Cassandra band index (needs a local node)
docker run -d --name tf-cass -p 9042:9042 -e MAX_HEAP_SIZE=1G -e HEAP_NEWSIZE=200M cassandra:4.1
python evaluation/cassandra_bench.py
```

Each script writes its JSON results and LaTeX tables next to itself in `evaluation/`. The checked-in files are the
outputs behind the report.

## 📁 Repository structure

```text
truthfold/
├── truthfold/                  # The prototype package
│   ├── shingle.py              # NFKC normalization, word 3-gram / CJK 5-gram shingles, exact Jaccard
│   ├── claimfold.py            # MinHash LSH, leader-collapsed verify, union-find, PySpark batch job
│   ├── band_index.py           # SQLite and Cassandra band indexes, consistent-hash ring partitioning
│   ├── stance.py               # Negation and warning tokens, long-quote flag (debunk guard)
│   ├── anchortrust.py          # VRF-style audit sampler, Horvitz-Thompson ledger, gated trust iteration
│   ├── scorer.py               # Bridging MF, promotion rule, size-normalized burst guard
│   ├── replay_demo.py          # Polarized rating generator used by the demo and tests
│   ├── api.py                  # FastAPI service
│   └── static/console.html     # Moderator console served at /ui
├── tests/                      # pytest: unit, integration and API walkthrough
├── evaluation/                 # Evaluation scripts and their recorded outputs
├── web/                        # Zero-backend browser port (Firebase Hosting)
├── docs/
│   ├── TruthFold-Final-Report.pdf
│   ├── figures/                # Report figures (HLD diagrams, charts, screenshots)
│   └── images/                 # README images
├── run_demo.py                 # One-command launcher for the API and console
├── requirements.txt            # Core dependencies
└── requirements-eval.txt       # Extras for the evaluation scripts
```

## 🎓 Context

Final project for **CS6675 Advanced Internet Computing Systems and Application Development** (Georgia Tech OMSCS).
It combines three of my design assignments: the burst-guarded promotion rule, AnchorTrust and ClaimFold. Community Notes,
X and ClaimReview are referenced for research purposes only, and this project is not affiliated with X Corp.

## 📄 License

[MIT](LICENSE)
