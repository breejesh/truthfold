"""TruthFold proof-of-concept REST API (FastAPI).

Handlers are async so they run one at a time on the event loop; the single SQLite
connection is never touched by two requests at once.

Run:  python -m uvicorn truthfold.api:app --port 8000
Docs: http://127.0.0.1:8000/docs  (Swagger UI, used for the report screenshots)
UI:   http://127.0.0.1:8000/ui    (Interactive TruthFold Demo Console)

Endpoints map one-to-one onto the architecture in Figure 2:
  POST /posts                 ClaimFold online path (32 band reads + Rep Verify + stance guard)
  GET  /clusters/{post_id}    Cluster Table lookup: verdict, audit hold, members
  POST /ratings               Append a rating to the Ratings Store
  POST /score                 Cluster MF Scorer + size-normalized burst guard, writes verdicts back
  POST /audits                Resolve one closed cluster against an outside label (Reliability Ledger)
  GET  /raters/{rater_id}     Ledger counts, forwarding gate w_i / beta_i and reason log
  GET  /clusters, GET /raters List views used by the moderator console
  GET  /posts/inspect         Inspect shingles, stance signature, and 32 MinHash band keys for a text
  GET  /ui                    Moderator console (static page that calls the endpoints above)
"""

import os
import time

from typing import Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field

from .anchortrust import AnchorTrustConfig, AnchorTrustEngine
from .band_index import SQLiteBandIndex, ring_partition
from .claimfold import ClaimFoldConfig, ClaimFoldEngine
from .scorer import effective_burst_rate, burst_floor, run_truthfold_scoring
from .shingle import exact_jaccard, normalize_text, shingle_text
from .stance import stance_signature

app = FastAPI(
    title="TruthFold API",
    version="0.4",
    description="One crowd verdict per claim, with audit-anchored rater trust (CS6675 project prototype).",
)

_index = SQLiteBandIndex(":memory:")
_claimfold = ClaimFoldEngine(ClaimFoldConfig(), index=_index)
_anchor = AnchorTrustEngine(AnchorTrustConfig(s_min_anchors=1))
_ratings: List[Tuple[str, str, float]] = []  # (rater_id, post_id, value)
_post_texts: Dict[str, str] = {}
_note_texts: Dict[str, str] = {}
_cluster_reasons: Dict[str, str] = {}
_cluster_metrics: Dict[str, Dict[str, object]] = {}
_rpm: Dict[str, float] = {}
_baseline_rpm: Dict[str, float] = {}


class PostIn(BaseModel):
    post_id: str = Field(..., examples=["p_scam_new"])
    text: str = Field(..., examples=["Claim your free BTC giveaway, send 0.1 BTC and get 0.2 back https://btc-x2.test"])
    note_text: Optional[str] = Field(None, description="Stored for display only; never used to match (F3).")


class InspectIn(BaseModel):
    text: str = Field(..., examples=["Claim your free BTC giveaway, send 0.1 BTC and get 0.2 back https://btc-x2.test"])
    compare_post_id: Optional[str] = Field(None, description="Optional existing post_id to compute exact Jaccard against.")


class RatingIn(BaseModel):
    rater_id: str = Field(..., examples=["L01"])
    post_id: str = Field(..., examples=["p_scam_new"])
    helpful: float = Field(..., ge=0.0, le=1.0, examples=[1.0])


class ScoreIn(BaseModel):
    ratings_per_min: Dict[str, float] = Field(default_factory=dict, description="Current rate per cluster id.")
    trailing_rpm: Dict[str, float] = Field(default_factory=dict, description="Trailing 24h median rate per cluster id.")
    enable_burst_guard: bool = Field(True, description="Whether to enforce the M3 size-normalized burst guard.")


class AuditIn(BaseModel):
    cluster_id: str
    label: Literal["ACCURATE", "MISLEADING", "UNRESOLVED"]
    epoch_seed: str = "epoch-demo"


@app.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/ui")


@app.get("/health")
async def health() -> Dict[str, object]:
    st = _index.stats()
    non_cal = [p for p in _post_texts if not p.startswith("cal_")]
    return {
        "status": "ok",
        **st,
        "ratings": len(_ratings),
        "visible_posts": len(non_cal),
        "pending_merges": len(_claimfold.pending_merges),
        "stance_splits": _claimfold.stance_splits,
    }


@app.post("/posts")
async def insert_post(post: PostIn) -> Dict[str, object]:
    if _index.get_cluster(post.post_id) is not None:
        raise HTTPException(409, f"post {post.post_id} already clustered")
    t0 = time.perf_counter()
    res = _claimfold.insert_post(post.post_id, post.text, note_text=post.note_text)
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _post_texts[post.post_id] = post.text
    if post.note_text:
        _note_texts[post.post_id] = post.note_text
    cid = str(res["cluster_id"])
    if cid not in _cluster_reasons:
        _cluster_reasons[cid] = str(res["reason_code"])
    sh = shingle_text(post.text)
    st_sig = sorted(stance_signature(post.text))
    rep_sh = _index.load_shingles(cid)
    jacc = round(exact_jaccard(sh, rep_sh), 3) if rep_sh else 1.0
    return {
        **res,
        "latency_ms": lat_ms,
        "shingle_count": len(sh),
        "stance_tokens": st_sig,
        "jaccard_with_rep": jacc,
        "text": post.text,
        "note_text": post.note_text,
    }


@app.post("/posts/inspect")
async def inspect_post(body: InspectIn) -> Dict[str, object]:
    norm = normalize_text(body.text)
    sh = shingle_text(body.text)
    st_sig = sorted(stance_signature(body.text))
    sig = _claimfold.minhash_signature(sh)
    bkeys = _claimfold.band_keys(sig)
    band_hits = []
    candidate_reps = set()
    for b_idx, b_key in bkeys:
        rep = _index.get(b_idx, b_key)
        if rep is not None:
            candidate_reps.add(rep)
        band_hits.append({
            "band": b_idx,
            "band_key": str(b_key),
            "vnode": ring_partition(b_idx, b_key),
            "hit_rep": rep,
        })
    comparisons = []
    for rep in sorted(candidate_reps):
        rep_sh = _index.load_shingles(rep)
        rep_text = _post_texts.get(rep, "")
        rep_stance = sorted(stance_signature(rep_text))
        j = exact_jaccard(sh, rep_sh)
        info = _index.get_cluster(rep)
        comparisons.append({
            "rep_id": rep,
            "cluster_id": info["cluster_id"] if info else rep,
            "verdict": info["verdict"] if info else "NMR",
            "jaccard": round(j, 3),
            "passes_tau": j >= _claimfold.cfg.tau,
            "rep_stance": rep_stance,
            "stance_compatible": st_sig == rep_stance,
        })
    if body.compare_post_id and body.compare_post_id in _post_texts:
        other_sh = shingle_text(_post_texts[body.compare_post_id])
        other_st = sorted(stance_signature(_post_texts[body.compare_post_id]))
        direct_jaccard = round(exact_jaccard(sh, other_sh), 3)
    else:
        direct_jaccard = None
        other_st = None
    return {
        "normalized": norm,
        "shingle_count": len(sh),
        "stance_tokens": st_sig,
        "tau": _claimfold.cfg.tau,
        "bands": band_hits,
        "candidates": comparisons,
        "direct_jaccard": direct_jaccard,
        "compare_stance": other_st,
    }


@app.get("/clusters/{post_id}")
async def get_cluster(post_id: str) -> Dict[str, object]:
    info = _index.get_cluster(post_id)
    if info is None:
        raise HTTPException(404, "unknown post")
    cid = str(info["cluster_id"])
    members = _index.cluster_members(cid)
    return {
        **info,
        "members": members,
        "member_details": [
            {
                "post_id": m,
                "text": _post_texts.get(m, ""),
                "note_text": _note_texts.get(m, ""),
                "stance": sorted(stance_signature(_post_texts.get(m, ""))),
            }
            for m in members
        ],
        "reason_code": _cluster_reasons.get(cid, "NEW_SINGLETON_CLUSTER"),
        "metrics": _cluster_metrics.get(cid, {}),
    }


@app.post("/ratings")
async def add_rating(r: RatingIn) -> Dict[str, object]:
    if _index.get_cluster(r.post_id) is None:
        raise HTTPException(404, "rate a post that has been inserted")
    _ratings.append((r.rater_id, r.post_id, r.helpful))
    return {"stored": len(_ratings)}


@app.post("/ratings/batch")
async def add_ratings(rs: List[RatingIn]) -> Dict[str, object]:
    for r in rs:
        if _index.get_cluster(r.post_id) is None:
            raise HTTPException(404, f"unknown post {r.post_id}")
    _ratings.extend((r.rater_id, r.post_id, r.helpful) for r in rs)
    return {"stored": len(_ratings)}


@app.post("/score")
async def score(body: ScoreIn) -> Dict[str, object]:
    _rpm.update(body.ratings_per_min)
    _baseline_rpm.update(body.trailing_rpm)
    note_to_cluster = {
        pid: str(_index.get_cluster(pid)["cluster_id"]) for _, pid, _ in _ratings if _index.get_cluster(pid)
    }
    holds = {cid for pid, cid in note_to_cluster.items() if _index.get_cluster(pid)["audit_hold"]}
    raters = sorted({u for u, _, _ in _ratings})
    weights = _anchor.vote_weights(raters) if _anchor.ledger.entries else None
    out = run_truthfold_scoring(
        note_to_cluster,
        _ratings,
        rater_weights=weights,
        cluster_rpm=body.ratings_per_min,
        cluster_baseline_rpm=body.trailing_rpm,
        audit_holds=holds,
        enable_burst_guard=body.enable_burst_guard,
    )
    fit = out["fit"]
    for cid, status in out["cluster_statuses"].items():
        _index.set_cluster_verdict(cid, status, audit_hold=cid in holds)
        _cluster_reasons[cid] = out["cluster_reasons"][cid]
        rpm_val = body.ratings_per_min.get(cid, 0.0)
        base_val = body.trailing_rpm.get(cid, 0.0)
        nu_eff = effective_burst_rate(rpm_val, base_val)
        _cluster_metrics[cid] = {
            "b_n": round(fit["b_n"].get(cid, 0.0), 3),
            "p_n": round(fit["p_n"].get(cid, 0.0), 3),
            "rpm": rpm_val,
            "trailing_rpm": base_val,
            "nu_eff": round(nu_eff, 1),
            "n_min": burst_floor(nu_eff) if nu_eff > 50.0 else 4,
        }
    return {
        "cluster_statuses": out["cluster_statuses"],
        "reasons": out["cluster_reasons"],
        "metrics": _cluster_metrics,
    }


@app.post("/audits")
async def audit(a: AuditIn) -> Dict[str, object]:
    members = set(_index.cluster_members(a.cluster_id))
    if not members:
        raise HTTPException(404, "unknown cluster")
    c_ratings = [(u, v) for u, pid, v in _ratings if pid in members]
    closed = [{"cluster_id": a.cluster_id, "promoted": True, "ratings_per_min": _rpm.get(a.cluster_id, 0.0)}]
    stats = _anchor.ingest_epoch_audits(
        a.epoch_seed, closed, {a.cluster_id: c_ratings}, {a.cluster_id: a.label}, force_sample_all=True
    )
    raters = sorted({u for u, _, _ in _ratings})
    _anchor.compute_trust_epoch(raters, {u: {} for u in raters})
    return stats


@app.get("/raters/{rater_id}")
async def rater(rater_id: str) -> Dict[str, object]:
    e = _anchor.ledger.entries.get(rater_id)
    w_i, beta_i, code = _anchor.ledger.forwarding_gate(rater_id)
    return {
        "rater_id": rater_id,
        "c_i": round(e.c_i, 2) if e else 0.0,
        "m_i": round(e.m_i, 2) if e else 0.0,
        "audits": e.audit_count if e else 0,
        "w_i": round(w_i, 4),
        "beta_i": round(beta_i, 4),
        "trust": round(_anchor.last_trust.get(rater_id, 0.0), 4),
        "reason_code": code,
        "reason_log": e.reason_log[-5:] if e else [],
    }


@app.get("/clusters")
async def list_clusters() -> List[Dict[str, object]]:
    rows = _index.conn.execute(
        "SELECT cluster_id, MAX(verdict), MAX(audit_hold), COUNT(*) FROM cluster_table GROUP BY cluster_id ORDER BY COUNT(*) DESC, cluster_id"
    ).fetchall()
    result = []
    for c, v, h, n in rows:
        members = _index.cluster_members(c)
        c_ratings = [val for _, pid, val in _ratings if pid in set(members)]
        result.append({
            "cluster_id": c,
            "verdict": v,
            "audit_hold": bool(h),
            "size": n,
            "members": members,
            "rep_text": _post_texts.get(c, ""),
            "note_text": _note_texts.get(c, ""),
            "stance": sorted(stance_signature(_post_texts.get(c, ""))),
            "ratings_count": len(c_ratings),
            "reason_code": _cluster_reasons.get(c, "NEW_SINGLETON_CLUSTER"),
            "metrics": _cluster_metrics.get(c, {}),
        })
    return result


@app.get("/raters")
async def list_raters() -> List[Dict[str, object]]:
    all_u = sorted({u for u, _, _ in _ratings} | set(_anchor.ledger.entries.keys()))
    return [await rater(u) for u in all_u]


@app.post("/reset")
async def reset() -> Dict[str, str]:
    global _index, _claimfold, _anchor, _ratings, _post_texts, _note_texts, _cluster_reasons, _cluster_metrics, _rpm, _baseline_rpm
    _index.close()
    _index = SQLiteBandIndex(":memory:")
    _claimfold = ClaimFoldEngine(ClaimFoldConfig(), index=_index)
    _anchor = AnchorTrustEngine(AnchorTrustConfig(s_min_anchors=1))
    _ratings = []
    _post_texts = {}
    _note_texts = {}
    _cluster_reasons = {}
    _cluster_metrics = {}
    _rpm = {}
    _baseline_rpm = {}
    return {"status": "reset"}


@app.get("/ui", response_class=HTMLResponse)
async def ui() -> str:
    with open(os.path.join(os.path.dirname(__file__), "static", "console.html"), encoding="utf-8") as f:
        return f.read()
