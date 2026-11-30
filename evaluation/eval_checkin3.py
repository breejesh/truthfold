"""Check-In 3 evaluation runs for TruthFold.

Nothing here reads the 12.7 GB Community Notes ratings dump. The runs use:
  * CheckThat! 2021 Task 2A (English): 1,196 tweets, 13,825 verified claims (Snopes),
    tweet -> claim qrels. Public on GitLab. Gives labeled same-claim pairs and
    labeled carry-over, the two things the Community Notes files cannot (no post text).
  * Synthetic planted-clique epochs for H2.
  * The stored Check-In 2 baseline JSON for H1/H3 p-values.

Run:  python eval_checkin3.py            (about 2 minutes, GPU optional)
Out:  eval_checkin3_results.json, figure5_pair_f1.png, figure6_clique.png, eval tables (.tex)
"""

import argparse
import glob
import json
import math
import os
import re
import time
from collections import defaultdict
from itertools import combinations
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repo root, for `import truthfold`

from truthfold.anchortrust import AnchorTrustConfig, AnchorTrustEngine, vrf_unit_interval
from truthfold.band_index import SQLiteBandIndex
from truthfold.claimfold import ClaimFoldConfig, ClaimFoldEngine, UnionFind

HERE = os.path.dirname(os.path.abspath(__file__))
CT_DIR = os.path.join(HERE, "..", "eval-data", "checkthat2021", "ext", "train")
SEED = 6675

# Embed signature that Twitter appends to copied tweets: "— Name (@handle) January 14, 2020"
_SIG_RE = re.compile(r"\s+[—-]\s+[^—]*\(@\w+\)\s+\w+ \d{1,2}, \d{4}\s*$")
_PIC_RE = re.compile(r"pic\.twitter\.com/\S+")


def clean_tweet(t: str) -> str:
    return _PIC_RE.sub("", _SIG_RE.sub("", t)).strip()


def load_checkthat():
    tweets: Dict[str, str] = {}
    with open(os.path.join(CT_DIR, "tweets-train-dev.tsv"), encoding="utf-8") as f:
        for line in f:
            tid, _, text = line.rstrip("\n").partition("\t")
            if tid and text:
                tweets[tid] = clean_tweet(text)
    gold: Dict[str, Set[str]] = defaultdict(set)
    for fn in ("qrels-train.tsv", "qrels-dev.tsv"):
        with open(os.path.join(CT_DIR, fn), encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3 and parts[0] in tweets:
                    gold[parts[0]].add(parts[2])
    vclaims: Dict[str, str] = {}
    for p in glob.glob(os.path.join(CT_DIR, "vclaims", "*.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        vclaims[d["vclaim_id"]] = d["vclaim"]
    tweets = {t: x for t, x in tweets.items() if t in gold}
    return tweets, dict(gold), vclaims


# ---------------------------------------------------------------- pair metrics
def gold_units(ids: List[str], gold: Dict[str, Set[str]]) -> Dict[str, int]:
    """Connected components of tweets that share a claim (the bootstrap resampling unit)."""
    uf = UnionFind(ids)
    by_claim = defaultdict(list)
    for t in ids:
        for c in gold[t]:
            by_claim[c].append(t)
    for members in by_claim.values():
        for x in members[1:]:
            uf.union(members[0], x)
    roots = {}
    return {t: roots.setdefault(uf.find(t), len(roots)) for t in ids}


def pair_stats(ids, cluster_of, gold, unit_of):
    """Per-unit (tp, predicted, gold) pair counts. Cross-unit predicted pairs are false
    positives split half to each unit, so unit sums equal the global counts."""
    n_units = max(unit_of.values()) + 1
    tp = np.zeros(n_units)
    pred = np.zeros(n_units)
    gl = np.zeros(n_units)
    by_cl = defaultdict(list)
    for t in ids:
        by_cl[cluster_of[t]].append(t)
    for members in by_cl.values():
        for a, b in combinations(members, 2):
            ua, ub = unit_of[a], unit_of[b]
            same = bool(gold[a] & gold[b])
            if ua == ub:
                pred[ua] += 1
                tp[ua] += same
            else:
                pred[ua] += 0.5
                pred[ub] += 0.5
    by_unit = defaultdict(list)
    for t in ids:
        by_unit[unit_of[t]].append(t)
    for u, members in by_unit.items():
        gl[u] = sum(1 for a, b in combinations(members, 2) if gold[a] & gold[b])
    return tp, pred, gl


def prf(tp, pred, gl):
    T, P, G = tp.sum(), pred.sum(), gl.sum()
    p = T / P if P else 1.0
    r = T / G if G else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def bootstrap_f1(tp, pred, gl, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    k = len(tp)
    fs = []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        fs.append(prf(tp[idx], pred[idx], gl[idx])[2])
    return float(np.percentile(fs, 2.5)), float(np.percentile(fs, 97.5))


def wilson(x, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    ph = x / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def run_minhash(items, tau=0.5, m_cap=32, stance_guard=True):
    eng = ClaimFoldEngine(ClaimFoldConfig(tau=tau, m_cap=m_cap, stance_guard=stance_guard), index=SQLiteBandIndex(":memory:"))
    cmap, metrics = eng.batch_cluster_local(items)
    eng.index.close()
    metrics["stance_splits"] = eng.stance_splits
    return cmap, metrics


def embed(texts, model_name="BAAI/bge-small-en-v1.5"):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = SentenceTransformer(model_name, device=dev)
    return m.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dev


def embed_clusters(ids, E, theta):
    sim = E @ E.T
    uf = UnionFind(ids)
    ii, jj = np.where(np.triu(sim, 1) >= theta)
    for i, j in zip(ii, jj):
        uf.union(ids[i], ids[j])
    return {t: uf.find(t) for t in ids}


# ---------------------------------------------------------------- E1/E2: CheckThat
def run_checkthat(res):
    tweets, gold, vclaims = load_checkthat()
    ids = sorted(tweets)
    items = [(t, tweets[t]) for t in ids]
    unit_of = gold_units(ids, gold)
    n_gold_pairs = sum(1 for a, b in combinations(ids, 2) if gold[a] & gold[b])
    multi_claims = {c for c in {c for t in ids for c in gold[t]} if sum(c in gold[t] for t in ids) >= 2}
    res["checkthat"] = {"tweets": len(ids), "claims": len(vclaims), "gold_pairs": n_gold_pairs,
                        "claims_with_2plus_tweets": len(multi_claims), "units": max(unit_of.values()) + 1}
    print(f"[data] tweets={len(ids)} vclaims={len(vclaims)} gold_pairs={n_gold_pairs}")

    rows = []

    def record(name, family, param, cmap, extra=None):
        tp, pred, gl = pair_stats(ids, cmap, gold, unit_of)
        p, r, f = prf(tp, pred, gl)
        lo, hi = bootstrap_f1(tp, pred, gl)
        # fragmentation: multi-tweet claims whose tweets land in 2+ clusters (each keeps its own verdict)
        frag = sum(1 for c in multi_claims if len({cmap[t] for t in ids if c in gold[t]}) > 1)
        row = {"system": name, "family": family, "param": param, "P": p, "R": r, "F1": f,
               "F1_lo": lo, "F1_hi": hi, "pred_pairs": float(pred.sum()),
               "fragmented_claims": frag, "fragmentation": frag / len(multi_claims)}
        row.update(extra or {})
        rows.append(row)
        print(f"[pairs] {name:<28} P={p:.3f} R={r:.3f} F1={f:.3f} [{lo:.3f},{hi:.3f}] frag={frag}/{len(multi_claims)}")

    for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        t0 = time.perf_counter()
        cmap, m = run_minhash(items, tau=tau)
        record(f"ClaimFold tau={tau}", "minhash", tau, cmap, {"secs": time.perf_counter() - t0, **m})
    for mcap in (16, 64):
        cmap, m = run_minhash(items, tau=0.5, m_cap=mcap)
        record(f"ClaimFold tau=0.5 M={mcap}", "mcap", mcap, cmap, m)
    cmap, m = run_minhash(items, tau=0.5, stance_guard=False)
    record("ClaimFold tau=0.5 no stance", "nostance", 0.5, cmap, m)

    t0 = time.perf_counter()
    E, dev = embed([tweets[t] for t in ids])
    res["embed_device"] = dev
    res["embed_secs_tweets"] = time.perf_counter() - t0
    for theta in (0.70, 0.75, 0.80, 0.85, 0.90):
        record(f"Embedding cos>={theta}", "embed", theta, embed_clusters(ids, E, theta))
    res["pairs"] = rows

    # ---- E2: online carry-over from fact-checked claims to new tweets (real labels for FCR)
    carry = []
    vids = sorted(vclaims)
    for guard in (True, False):
        eng = ClaimFoldEngine(ClaimFoldConfig(stance_guard=guard), index=SQLiteBandIndex(":memory:"))
        lat = []
        for v in vids:
            t0 = time.perf_counter()
            eng.insert_post(v, vclaims[v])
            lat.append((time.perf_counter() - t0) * 1000)
        for cid in {str(eng.index.get_cluster(v)["cluster_id"]) for v in vids}:
            eng.index.set_cluster_verdict(cid, "HELPFUL")
        joined = correct = 0
        tlat = []
        for t in ids:
            t0 = time.perf_counter()
            out = eng.insert_post(t, tweets[t])
            tlat.append((time.perf_counter() - t0) * 1000)
            if out["inherited_verdict"] != "NMR":
                joined += 1
                members = set(eng.index.cluster_members(str(out["cluster_id"])))
                correct += bool(members & gold[t])
        wrong = joined - correct
        row = {"system": f"ClaimFold online{'' if guard else ' (no stance)'}", "joined": joined,
               "correct": correct, "wrong": wrong, "recall": correct / len(ids),
               "FCR": wrong / joined if joined else 0.0, "FCR_ci": wilson(wrong, joined),
               "stance_splits": eng.stance_splits}
        if guard:
            lat_all = np.array(lat + tlat)
            res["insert_latency_ms"] = {"n": int(lat_all.size), "p50": float(np.percentile(lat_all, 50)),
                                        "p99": float(np.percentile(lat_all, 99)), "mean": float(lat_all.mean())}
            print(f"[latency] n={lat_all.size} p50={res['insert_latency_ms']['p50']:.2f}ms p99={res['insert_latency_ms']['p99']:.2f}ms")
        eng.index.close()
        carry.append(row)
        print(f"[carry] {row['system']:<30} joined={joined} correct={correct} FCR={row['FCR']:.3f} recall={row['recall']:.3f}")

    Ev, _ = embed([vclaims[v] for v in vids])
    sims = E @ Ev.T
    best = sims.argmax(axis=1)
    bests = sims.max(axis=1)
    for theta in (0.80, 0.85, 0.90):
        joined = int((bests >= theta).sum())
        correct = sum(1 for i, t in enumerate(ids) if bests[i] >= theta and vids[best[i]] in gold[t])
        wrong = joined - correct
        carry.append({"system": f"Embedding NN cos>={theta}", "joined": joined, "correct": correct, "wrong": wrong,
                      "recall": correct / len(ids), "FCR": wrong / joined if joined else 0.0,
                      "FCR_ci": wilson(wrong, joined)})
        print(f"[carry] Embedding NN cos>={theta:<14} joined={joined} correct={correct} FCR={wrong / max(joined, 1):.3f}")
    res["carry"] = carry


# ---------------------------------------------------------------- E3: planted clique (H2)
COVERAGE = 2208 / 11900  # Saeed et al. ClaimReview match rate, used as outside-label coverage


def clique_epoch(k_clique: int, audit_scale: float, seed: int, n_honest=100, n_clusters=2000,
                 target_frac=0.10, camo_prob=0.30, honest_rate=0.15, honest_acc=0.90,
                 weight_mode: str = "gate", bursty: bool = True):
    """One audit epoch with a planted clique.

    weight_mode: "trust" weights each vote by global EigenTrust t_i (Check-In 2 design);
                 "gate" weights it by the per-rater forwarding gate w_i (Check-In 3 revision).
    bursty:      targeted clusters arrive as rating bursts (M3 premise) with probability 0.8,
                 others with probability 0.15; False draws bursts independently of targeting.
    """
    rng = np.random.default_rng(seed)
    honest = [f"H{i:03d}" for i in range(n_honest)]
    clique = [f"C{i:02d}" for i in range(k_clique)]
    raters = honest + clique
    truth = rng.random(n_clusters) < 0.5  # True = note ACCURATE
    target = rng.random(n_clusters) < target_frac
    votes: Dict[int, List[Tuple[str, float]]] = {}
    for n in range(n_clusters):
        rows = []
        for h in honest:
            if rng.random() < honest_rate:
                right = rng.random() < honest_acc
                rows.append((h, float(truth[n] == right)))
        for c in clique:
            if target[n]:
                rows.append((c, float(not truth[n])))  # push the wrong verdict
            elif rng.random() < camo_prob:
                rows.append((c, float(truth[n])))  # camouflage: vote with the truth
        votes[n] = rows

    # Baseline: majority status, then agreement-credit filter (>= 10 ratings, credit >= 0.66)
    status = {n: (np.mean([v for _, v in r]) >= 0.5) if r else None for n, r in votes.items()}
    agree = defaultdict(int)
    cnt = defaultdict(int)
    for n, r in votes.items():
        for u, v in r:
            cnt[u] += 1
            agree[u] += int((v >= 0.5) == status[n])
    w_bl = {u: float(cnt[u] >= 10 and agree[u] / cnt[u] >= 0.66) for u in raters}

    # TruthFold: VRF-sampled audits with label coverage, HT ledger, gated EigenTrust
    at = AnchorTrustEngine(AnchorTrustConfig(s_min_anchors=1))
    eseed = f"epoch-{seed}"
    closed, gt, cr = [], {}, {}
    for n in range(n_clusters):
        cid = f"k{n}"
        p_burst = (0.8 if target[n] else 0.15) if bursty else 0.2
        rpm = 80.0 if rng.random() < p_burst else 10.0
        closed.append({"cluster_id": cid, "promoted": True, "ratings_per_min": rpm})
        has_label = vrf_unit_interval(eseed + "-label", cid) < COVERAGE
        gt[cid] = ("ACCURATE" if truth[n] else "MISLEADING") if has_label else "UNRESOLVED"
        cr[cid] = votes[n]
    cfg = at.ledger.cfg
    at.ledger.cfg = AnchorTrustConfig(s_min_anchors=1, pi_burst=min(1.0, cfg.pi_burst * audit_scale),
                                      pi_promoted=min(1.0, cfg.pi_promoted * audit_scale))
    stats = at.ingest_epoch_audits(eseed, closed, cr, gt)
    # Local trust: honest raters endorse 10 random honest peers; 10% leaks to clique (camouflage pays)
    local = {}
    for h in honest:
        peers = rng.choice([x for x in honest if x != h], 10, replace=False)
        row = {p: 0.9 / 10 for p in peers}
        if clique:
            row[clique[int(rng.integers(len(clique)))]] = 0.1
        local[h] = row
    for i, c in enumerate(clique):
        local[c] = {clique[(i + 1) % len(clique)]: 1.0}
    ep = at.compute_trust_epoch(raters, local)
    t = ep["trust"]
    if weight_mode == "trust":
        w_tf = {u: t.get(u, 0.0) for u in raters}
    else:
        w_tf = {u: at.ledger.forwarding_gate(u)[0] for u in raters}

    def influence(w):
        tot = sum(w[u] * cnt[u] for u in raters)
        return sum(w[u] * cnt[u] for u in clique) / tot if tot else 0.0

    def attack_success(w):
        tgt = [n for n in range(n_clusters) if target[n] and votes[n]]
        win = 0
        for n in tgt:
            wrong = sum(w[u] for u, v in votes[n] if (v >= 0.5) != truth[n])
            right = sum(w[u] for u, v in votes[n] if (v >= 0.5) == truth[n])
            win += wrong > right
        return win / len(tgt)

    return {"clique": k_clique, "scale": audit_scale, "seed": seed, "mode": weight_mode, "bursty": bursty,
            "camo": camo_prob,
            "audited": stats["sampled_clusters"], "status": ep["status"],
            "bl_influence": influence(w_bl), "tf_influence": influence(w_tf),
            "tf_trust_share": sum(w_tf[c] for c in clique),
            "bl_attack": attack_success(w_bl), "tf_attack": attack_success(w_tf),
            "clique_eligible_bl": int(sum(w_bl[c] for c in clique)),
            # Ablation: uniform weights (no agreement filter, no AnchorTrust): plain majority
            "uni_influence": influence({u: 1.0 for u in raters}),
            "uni_attack": attack_success({u: 1.0 for u in raters})}


def run_clique(res, seeds=5):
    rows = []
    for mode in ("trust", "gate"):
        for k in (5, 10, 20):
            for sc in (0.5, 1.0, 2.0):
                for sd in range(seeds):
                    rows.append(clique_epoch(k, sc, SEED + 100 * sd + k, weight_mode=mode))
    # stealth threat: bursts independent of targeting (no extra audit pressure on targets)
    for k in (5, 10, 20):
        for sd in range(seeds):
            rows.append(clique_epoch(k, 1.0, SEED + 100 * sd + k, weight_mode="gate", bursty=False))
            rows[-1]["mode"] = "gate_stealth"
    res["clique_runs"] = rows
    fields = ("audited", "bl_influence", "tf_influence", "tf_trust_share", "bl_attack", "tf_attack", "clique_eligible_bl", "uni_influence", "uni_attack")
    summary = []
    for mode in ("trust", "gate", "gate_stealth"):
        for k in (5, 10, 20):
            for sc in (0.5, 1.0, 2.0):
                sub = [r for r in rows if r["mode"] == mode and r["clique"] == k and r["scale"] == sc]
                if not sub:
                    continue
                agg = {f: float(np.mean([r[f] for r in sub])) for f in fields}
                summary.append({"mode": mode, "clique": k, "scale": sc, **agg})
                print(f"[clique] {mode:<12} k={k:<2} scale={sc} audited={agg['audited']:.0f} BL infl={agg['bl_influence']:.3f} "
                      f"TF infl={agg['tf_influence']:.3f} BL attack={agg['bl_attack']:.2f} TF attack={agg['tf_attack']:.2f} "
                      f"uniform attack={agg['uni_attack']:.2f}")
    res["clique_summary"] = summary
    for mode in ("trust", "gate"):
        sub = [r for r in rows if r["mode"] == mode]
        d = [r["bl_influence"] - r["tf_influence"] for r in sub]
        cells = [x for x in summary if x["mode"] == mode]
        res[f"h2_wilcoxon_{mode}"] = {"n": len(d), "p": float(wilcoxon(d, alternative="greater").pvalue),
                                      "cells_tf_lower": sum(1 for x in cells if x["tf_influence"] < x["bl_influence"]),
                                      "cells": len(cells)}
        print(f"[h2] {mode}: {res[f'h2_wilcoxon_{mode}']}")
    res["h2_wilcoxon"] = res["h2_wilcoxon_gate"]


# ---------------------------------------------------------------- Holm across H1-H3
def run_holm(res):
    with open(os.path.join(HERE, "baseline_measure_results.json"), encoding="utf-8") as f:
        bl = json.load(f)
    # H3 on the slice: 97 of 131 clusters inconsistent under the deployed system; one status
    # per cluster under the note-text replay, so every discordant pair favours TruthFold.
    n_res = round(bl["inconsistency_rate_in_slice"] * 131) if abs(bl["inconsistency_rate_in_slice"] - 97 / 131) < 1e-9 else None
    b = 97
    p_h3 = binomtest(b, b, 0.5, alternative="greater").pvalue
    ps = {"H1": bl["wilcoxon_p"], "H2": res["h2_wilcoxon"]["p"], "H3": float(p_h3)}
    order = sorted(ps, key=ps.get)
    adj, run = {}, 0.0
    for i, h in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[h]))
        adj[h] = run
    res["holm"] = {"raw": ps, "adjusted": adj, "h3_discordant": b, "h3_check": n_res}
    print(f"[holm] raw={ps} adjusted={adj}")


# ---------------------------------------------------------------- figures and tables
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, AXIS = "#1f1f1d", "#6b6a63", "#e1e0d9", "#c3c2b7"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = res["pairs"]
    mh = [r for r in rows if r["family"] == "minhash"]
    em = [r for r in rows if r["family"] == "embed"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, data, xl, title in ((axes[0], mh, r"Jaccard threshold $\tau$", "ClaimFold (MinHash + Rep Verify)"),
                                (axes[1], em, r"Cosine threshold $\theta$", "Embedding ablation (bge-small)")):
        x = [r["param"] for r in data]
        for key, col, lab in (("P", BLUE, "Precision"), ("R", ORANGE, "Recall"), ("F1", AQUA, "F1")):
            ax.plot(x, [r[key] for r in data], color=col, linewidth=2, marker="o", markersize=4, label=lab)
        ax.fill_between(x, [r["F1_lo"] for r in data], [r["F1_hi"] for r in data], color=AQUA, alpha=0.15, linewidth=0)
        ax.set_xlabel(xl, fontsize=8, color=INK)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_ylim(0, 1.02)
        _style(ax)
    axes[0].set_ylabel("Pair score", fontsize=8, color=INK)
    axes[0].legend(fontsize=7, frameon=False, loc="center left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figure5_pair_f1.png"), dpi=220)
    plt.close(fig)

    by = {(x["mode"], x["clique"]): x for x in res["clique_summary"] if x["scale"] == 1.0}
    ks = (5, 10, 20)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    xs = np.arange(len(ks))
    wdt = 0.26
    series = (("bl", ORANGE, "Agreement credit (baseline)"), ("trust", BLUE, "TruthFold v1, global trust $t_i$"),
              ("gate", AQUA, "TruthFold v2, gate $w_i$"))
    for ax, (suffix, yl) in zip(axes, (("influence", "Clique share of counted votes"), ("attack", "Targeted notes flipped"))):
        top = 0.0
        for j, (key, col, lab) in enumerate(series):
            vals = [by[("trust" if key == "bl" else key, k)][("bl_" if key == "bl" else "tf_") + suffix] for k in ks]
            top = max(top, max(vals))
            pos = xs + (j - 1) * (wdt + 0.02)
            ax.bar(pos, vals, wdt, color=col, label=lab)
            for x0, v in zip(pos, vals):
                ax.text(x0, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6, color=MUTED)
        ax.set_xticks(xs, [f"{k} colluders" for k in ks])
        ax.set_ylabel(yl, fontsize=8, color=INK)
        ax.set_ylim(0, top * 1.2)
        _style(ax)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figure6_clique.png"), dpi=220)
    plt.close(fig)


def tables(res):
    def pct(x):
        return f"{100 * x:.1f}\\%"

    pick = {r["system"]: r for r in res["pairs"]}
    lines = []
    for name, label in (("ClaimFold tau=0.3", r"ClaimFold, $\tau = 0.3$"), ("ClaimFold tau=0.5", r"ClaimFold, $\tau = 0.5$ (default)"),
                        ("ClaimFold tau=0.8", r"ClaimFold, $\tau = 0.8$"), ("ClaimFold tau=0.5 M=16", r"ClaimFold, $\tau = 0.5$, $M = 16$"),
                        ("ClaimFold tau=0.5 M=64", r"ClaimFold, $\tau = 0.5$, $M = 64$"),
                        ("ClaimFold tau=0.5 no stance", r"Ablation: no stance guard, $\tau = 0.5$"),
                        ("Embedding cos>=0.8", r"Ablation: embedding, $\theta = 0.80$"),
                        ("Embedding cos>=0.85", r"Ablation: embedding, $\theta = 0.85$"),
                        ("Embedding cos>=0.9", r"Ablation: embedding, $\theta = 0.90$")):
        r = pick[name]
        lines.append(f"{label} & {r['P']:.3f} & {r['R']:.3f} & {r['F1']:.3f} [{r['F1_lo']:.3f}, {r['F1_hi']:.3f}] & {r['fragmented_claims']} / {res['checkthat']['claims_with_2plus_tweets']} \\\\")
    with open(os.path.join(HERE, "eval_pairs_table.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    lines = []
    for r in res["carry"]:
        lo, hi = r["FCR_ci"]
        name = r["system"].replace("cos>=", r"$\theta = $ ")
        lines.append(f"{name} & {r['joined']} & {r['correct']} & {pct(r['recall'])} & {pct(r['FCR'])} [{100 * lo:.1f}, {100 * hi:.1f}] \\\\")
    with open(os.path.join(HERE, "eval_carry_table.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    lines = []
    by = {(x["mode"], x["clique"], x["scale"]): x for x in res["clique_summary"]}
    for k in (5, 10, 20):
        for sc in (0.5, 1.0, 2.0):
            t, g = by[("trust", k, sc)], by[("gate", k, sc)]
            lines.append(f"{k} & {sc:g}$\\times$ & {g['audited']:.0f} & {t['bl_influence']:.3f} / {t['tf_influence']:.3f} / {g['tf_influence']:.3f} & "
                         f"{t['bl_attack']:.2f} / {t['tf_attack']:.2f} / {g['tf_attack']:.2f} \\\\")
    for k in (5, 10, 20):
        g = by[("gate_stealth", k, 1.0)]
        lines.append(f"{k}, stealth & 1$\\times$ & {g['audited']:.0f} & {g['bl_influence']:.3f} / n/a / {g['tf_influence']:.3f} & "
                     f"{g['bl_attack']:.2f} / n/a / {g['tf_attack']:.2f} \\\\")
    with open(os.path.join(HERE, "eval_clique_table.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    res = {"seed": SEED}
    t0 = time.perf_counter()
    run_checkthat(res)
    run_clique(res, seeds=args.seeds)
    run_holm(res)
    res["total_secs"] = time.perf_counter() - t0
    with open(os.path.join(HERE, "eval_checkin3_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=float)
    figures(res)
    tables(res)
    print(f"[done] {res['total_secs']:.1f}s")


if __name__ == "__main__":
    main()
