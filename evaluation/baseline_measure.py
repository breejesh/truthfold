"""Baseline measurement on real Community Notes data (final report, Section 3).

Runs my baseline reimplementation (truthfold.scorer.run_baseline_scoring) on a reproducible
slice of the public snapshot, checks how often it reproduces the real statuses (fidelity),
and replays each cross-post cluster's pooled ratings in time order to get the counterfactual
ratings-per-resolved-post (RPR) for TruthFold. Outputs:
  baseline_measure_results.json   every number
  baseline_measure_table.tex      LaTeX rows that the report \\input{}s

Usage:
  python baseline_measure.py notes-00000.tsv noteStatusHistory-00000.tsv "ratings-*.tsv"
      [--top 5] [--clusters 500] [--singletons 2000] [--seed 6675]

Slice: the --top largest cross-post clusters, --clusters random cross-post clusters, and
--singletons random single-post notes. Ratings files are streamed in chunks and filtered to
the slice, so the multi-GB ratings dump never has to fit in memory.
"""

import argparse
import glob
import json
import re
import zlib
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repo root, for `import truthfold`

from truthfold.scorer import ScoringConfig, evaluate_promotion_rule, fit_bridging_mf

HELPFUL = "CURRENTLY_RATED_HELPFUL"
NOT_HELPFUL = "CURRENTLY_RATED_NOT_HELPFUL"
NMR = "NEEDS_MORE_RATINGS"
STATUS_MAP = {"HELPFUL": HELPFUL, "NOT_HELPFUL": NOT_HELPFUL, "NMR": NMR}
LEVEL = {"HELPFUL": 1.0, "SOMEWHAT_HELPFUL": 0.5, "NOT_HELPFUL": 0.0}

# ---------------------------------------------------------------- clustering (same as CI1)
URL = re.compile(r"https?://\S+")
TOK = re.compile(r"[a-z0-9]+")
TAU, K, B, R, MCAP = 0.5, 64, 16, 4, 32


def shingles(text: str):
    t = text.lower()
    urls = [u.rstrip(").,") for u in URL.findall(t)]
    toks = TOK.findall(URL.sub(" ", t)) + urls
    if len(toks) < 3:
        return None
    return {zlib.crc32(" ".join(toks[i:i + 3]).encode()) for i in range(len(toks) - 2)}


def cluster_notes(texts: List[str], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    P = (1 << 31) - 1
    A = rng.integers(1, P, size=K, dtype=np.int64)
    C = rng.integers(0, P, size=K, dtype=np.int64)
    sh = [shingles(t) for t in texts]
    ok = np.array([s is not None for s in sh])
    sigs = np.full((len(texts), K), P, dtype=np.int64)
    for i in np.flatnonzero(ok):
        x = np.fromiter(sh[i], dtype=np.int64)
        sigs[i] = ((A[:, None] * x[None, :] + C[:, None]) % P).min(axis=1)
    parent = np.arange(len(texts))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    idx = np.flatnonzero(ok)
    for band in range(B):
        key = np.zeros(len(idx), dtype=np.int64)
        for r in range(R):
            key = (key * 1000003 + sigs[idx, band * R + r]) % ((1 << 61) - 1)
        order = np.argsort(key, kind="stable")
        ks = key[order]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        ends = np.r_[starts[1:], len(ks)]
        for s0, e0 in zip(starts, ends):
            if e0 - s0 < 2:
                continue
            mem = np.sort(idx[order[s0:e0]])
            pairs = ((mem[0], m) for m in mem[1:]) if len(mem) > MCAP else \
                ((mem[x], mem[y]) for x in range(len(mem)) for y in range(x + 1, len(mem)))
            for a, b in pairs:
                ra, rb = find(a), find(b)
                if ra == rb:
                    continue
                inter = len(sh[a] & sh[b])
                if inter / (len(sh[a]) + len(sh[b]) - inter) >= TAU:
                    parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(len(texts))])


# ---------------------------------------------------------------- cluster-level refit
def cluster_fit(rows: List[Tuple[str, float]], fit: Dict, cfg: ScoringConfig) -> Tuple[float, float]:
    """Fit (b_k, p_k) for one cluster with the users' (mu, b_u, p_u) held fixed.

    This is the exact per-item subproblem of the bridging MF objective: a 2-parameter ridge
    regression of r - mu - b_u on [1, p_u] with penalties lam_i (intercept) and lam_f (factor).
    """
    mu = fit["mu"]
    y = np.array([r - mu - fit["b_u"].get(u, 0.0) for u, r in rows])
    p = np.array([fit["p_u"].get(u, 0.0) for u, _ in rows])
    X = np.stack([np.ones_like(p), p], axis=1)
    lhs = X.T @ X + np.diag([cfg.lam_i, cfg.lam_f])
    b_k, p_k = np.linalg.solve(lhs, X.T @ y)
    return float(b_k), float(p_k)


def first_resolution(rows_sorted: List[Tuple[str, float]], fit: Dict, cfg: ScoringConfig) -> int:
    """Smallest prefix length (on a doubling grid, as at scoring-run boundaries) that leaves NMR; -1 if none."""
    n = len(rows_sorted)
    grid = sorted({min(n, 5 * 2 ** i) for i in range(30) if 5 * 2 ** i < 2 * n} | {n})
    seen = set()
    for g in grid:
        pref = []
        seen.clear()
        for u, r in rows_sorted[:g]:
            if u not in seen:  # one vote per rater per cluster, as in run_truthfold_scoring
                seen.add(u)
                pref.append((u, r))
        b_k, p_k = cluster_fit(pref, fit, cfg)
        st, _ = evaluate_promotion_rule(pref, b_k, p_k, fit["p_u"], enable_burst_guard=False, cfg=cfg)
        if st != "NMR":
            return g
    return -1


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("notes")
    ap.add_argument("status_history")
    ap.add_argument("ratings_glob")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--clusters", type=int, default=500)
    ap.add_argument("--singletons", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=6675)
    ap.add_argument("--cluster-only", action="store_true", help="cluster the notes, cache, and stop")
    ap.add_argument("--extract-only", action="store_true", help="read the ratings once, cache the slice, and stop")
    args = ap.parse_args()
    cfg = ScoringConfig()
    rng = np.random.default_rng(args.seed)

    notes = pd.read_csv(args.notes, sep="\t", dtype=str, quoting=3, on_bad_lines="skip",
                        usecols=lambda c: c in {"noteId", "tweetId", "summary"})
    nsh = pd.read_csv(args.status_history, sep="\t", dtype=str, quoting=3, on_bad_lines="skip",
                      usecols=lambda c: c in {"noteId", "currentStatus"})
    df = notes.merge(nsh, on="noteId", how="left")
    df = df[df["summary"].notna() & df["tweetId"].notna()].reset_index(drop=True)
    cache = f"cluster_cache_{args.seed}.npz"
    try:
        z = np.load(cache, allow_pickle=True)
        assert list(z["noteId"]) == df["noteId"].tolist()
        df["cluster"] = z["cluster"]
        print(f"clusters loaded from {cache}")
    except (OSError, AssertionError, KeyError):
        df["cluster"] = cluster_notes(df["summary"].tolist(), args.seed)
        np.savez(cache, noteId=df["noteId"].to_numpy(dtype=object), cluster=df["cluster"].to_numpy())
    if args.cluster_only:
        print(f"notes: {len(df)}; clusters cached to {cache}")
        return
    posts_per = df.groupby("cluster")["tweetId"].nunique()
    cross = posts_per[posts_per >= 2]
    # Dataset visual for Section 5: posts per cross-post cluster on log-log axes
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vals = cross.values
    bins = np.unique(np.logspace(np.log10(2), np.log10(max(vals.max(), 3)), 30).astype(int))
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    ax.hist(vals, bins=bins, color="#4C72B0")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("posts per cross-post cluster"); ax.set_ylabel("clusters")
    ax.set_title(f"{len(vals):,} cross-post clusters (median {np.median(vals):.0f}, max {vals.max():,})", fontsize=9)
    fig.tight_layout(); fig.savefig("figure4_cluster_sizes.png", dpi=200); plt.close(fig)
    top = list(cross.sort_values(ascending=False).head(args.top).index)
    rest = [c for c in cross.index if c not in set(top)]
    pick = list(rng.choice(rest, size=min(args.clusters, len(rest)), replace=False)) if rest else []
    single_notes = df[df["cluster"].map(posts_per) == 1]["noteId"].tolist()
    singles = list(rng.choice(single_notes, size=min(args.singletons, len(single_notes)), replace=False))
    slice_clusters = set(top) | set(pick)
    slice_df = df[df["cluster"].isin(slice_clusters) | df["noteId"].isin(set(singles))]
    keep = set(slice_df["noteId"])
    print(f"slice: {len(slice_clusters)} cross-post clusters, {len(singles)} singletons, {len(keep)} notes")

    # stream ratings once: keep slice rows, and accumulate each rater's agreement credit over the
    # WHOLE snapshot (the deployed filter uses a rater's full history, not just the slice)
    tgt_all = df.drop_duplicates("noteId").set_index("noteId")["currentStatus"].map({HELPFUL: 1.0, NOT_HELPFUL: 0.0}).dropna()
    parts, agg = [], []
    rcache = f"slice_ratings_cache_{args.seed}.pkl"
    try:
        rat, credit = pd.read_pickle(rcache)
        print(f"slice ratings loaded from {rcache}")
        paths = []
    except (OSError, ValueError):
        paths = sorted(glob.glob(args.ratings_glob))
    for path in paths:
        for chunk in pd.read_csv(path, sep="\t", dtype=str, quoting=3, on_bad_lines="skip", chunksize=2_000_000,
                                 usecols=lambda c: c in {"noteId", "raterParticipantId", "createdAtMillis",
                                                         "helpfulnessLevel"}):
            parts.append(chunk[chunk["noteId"].isin(keep)])
            tv = chunk["noteId"].map(tgt_all)
            vv = chunk["helpfulnessLevel"].map(LEVEL)
            m = tv.notna() & vv.notna()
            a = pd.DataFrame({"u": chunk["raterParticipantId"][m], "agree": ((vv[m] - tv[m]).abs() < 0.5).astype(np.int32)})
            agg.append(a.groupby("u")["agree"].agg(["sum", "count"]))
        print(f"streamed {path}", flush=True)
    if paths:
        rat = pd.concat(parts, ignore_index=True)
        credit = pd.concat(agg).groupby(level=0).sum()
        pd.to_pickle((rat, credit), rcache)
        print(f"cached {len(rat):,} slice ratings and {len(credit):,} rater credits to {rcache}", flush=True)
    if args.extract_only:
        return
    del agg
    rat["v"] = rat["helpfulnessLevel"].map(LEVEL)
    rat = rat.dropna(subset=["v"])
    rat["t"] = pd.to_numeric(rat["createdAtMillis"], errors="coerce")
    print(f"ratings in slice: {len(rat)} from {rat['raterParticipantId'].nunique()} raters")

    # baseline: agreement-credit rater filter computed from the snapshot statuses, then bridging fit
    status = dict(zip(slice_df["noteId"], slice_df["currentStatus"]))
    target = {HELPFUL: 1.0, NOT_HELPFUL: 0.0}
    ok = (credit["count"] >= cfg.baseline_min_rater_ratings) & (credit["sum"] / credit["count"] >= cfg.baseline_min_helpfulness)
    eligible = set(credit.index[ok])
    print(f"raters with credit: {len(credit)}; eligible: {len(eligible)}", flush=True)
    triples = list(zip(rat["raterParticipantId"], rat["noteId"], rat["v"]))
    omega = [x for x in triples if x[0] in eligible]
    fit = fit_bridging_mf(omega, cfg=cfg)
    by_note = defaultdict(list)
    for u, n, v in omega:
        by_note[n].append((u, v))
    pred = {}
    for n in keep:
        st, _ = evaluate_promotion_rule(by_note[n], fit["b_n"].get(n, 0.0), fit["p_n"].get(n, 0.0),
                                        fit["p_u"], enable_burst_guard=False, cfg=cfg)
        pred[n] = STATUS_MAP[st]
    scored = [n for n in keep if isinstance(status.get(n), str)]
    fidelity = float(np.mean([pred[n] == status[n] for n in scored])) if scored else float("nan")
    ct = pd.crosstab(pd.Series([status[n] for n in scored], name="real"),
                     pd.Series([pred[n] for n in scored], name="baseline"))
    conf = {r: {c: int(ct.loc[r, c]) if c in ct.columns else 0 for c in (HELPFUL, NOT_HELPFUL, NMR)} for r in ct.index}
    real_counts = ct.sum(axis=1)
    always_nmr = float(real_counts.get(NMR, 0) / real_counts.sum()) if len(scored) else float("nan")
    recall = {r: conf[r][r] / real_counts[r] for r in conf if real_counts[r]}

    # per-cluster baseline RPR, inconsistency, and counterfactual TruthFold RPR
    rows = []
    rat_sorted = rat[rat["raterParticipantId"].isin(eligible)].sort_values("t")
    by_cluster_ratings = defaultdict(list)
    note_cluster = dict(zip(slice_df["noteId"], slice_df["cluster"]))
    for u, n, v in zip(rat_sorted["raterParticipantId"], rat_sorted["noteId"], rat_sorted["v"]):
        c = note_cluster.get(n)
        if c in slice_clusters:
            by_cluster_ratings[c].append((u, v))
    for c in slice_clusters:
        sub = slice_df[slice_df["cluster"] == c]
        n_posts = sub["tweetId"].nunique()
        total = len(by_cluster_ratings[c])
        resolved_bl = sum(1 for n in sub["noteId"] if status.get(n) in target)
        sts = set(sub["currentStatus"].dropna())
        inconsistent = HELPFUL in sts and len(sts - {HELPFUL}) > 0
        g = first_resolution(by_cluster_ratings[c], fit, cfg) if total else -1
        rows.append({
            "cluster": int(c), "posts": int(n_posts), "ratings": total, "resolved_bl": resolved_bl,
            "rpr_bl": total / resolved_bl if resolved_bl else float("nan"),
            "consumed_tf": g if g > 0 else total, "resolved_tf": n_posts if g > 0 else 0,
            "rpr_tf": (g / n_posts) if g > 0 else float("nan"),
            "inconsistent": bool(inconsistent), "top": c in set(top),
        })
    res = pd.DataFrame(rows)
    both = res.dropna(subset=["rpr_bl", "rpr_tf"])
    w = wilcoxon(both["rpr_bl"], both["rpr_tf"], alternative="greater") if len(both) >= 10 else None
    rpr_bl_all = res["ratings"].sum() / max(res["resolved_bl"].sum(), 1)
    rpr_tf_all = res["consumed_tf"].sum() / max(res["resolved_tf"].sum(), 1)

    out = {
        "slice_clusters": len(slice_clusters), "slice_singletons": len(singles), "slice_notes": len(keep),
        "ratings": int(len(rat)), "raters": int(rat["raterParticipantId"].nunique()), "eligible_raters": len(eligible),
        "fidelity": fidelity, "fidelity_n": len(scored), "confusion_real_to_pred": conf,
        "always_nmr_reference": always_nmr, "recall_by_real_status": recall,
        "rpr_bl": rpr_bl_all, "rpr_tf_upper_bound": rpr_tf_all,
        "inconsistency_rate_in_slice": float(res.loc[res["resolved_bl"] > 0, "inconsistent"].mean()) if len(res) else float("nan"),
        "wilcoxon_n": int(len(both)), "wilcoxon_stat": float(w.statistic) if w else None,
        "wilcoxon_p": float(w.pvalue) if w else None,
        "top_clusters": res[res["top"]].sort_values("posts", ascending=False).to_dict("records"),
    }
    json.dump(out, open("baseline_measure_results.json", "w"), indent=2, default=str)

    def f(x, d=1):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"

    pval = "n/a" if not w else ("$p < 0.001$" if w.pvalue < 0.001 else f"$p = {w.pvalue:.3f}$")
    tex = [
        f"Slice: cross-post clusters / singleton notes / ratings & {len(slice_clusters):,} / {len(singles):,} / {len(rat):,} \\\\",
        f"Deployed statuses in slice: Helpful / Not Helpful / NMR ($n = {len(scored):,}$) & "
        f"{int(real_counts.get(HELPFUL, 0)):,} / {int(real_counts.get(NOT_HELPFUL, 0)):,} / {int(real_counts.get(NMR, 0)):,} \\\\",
        f"Inconsistency $I$ in slice (clusters with a resolved note) & {f(100 * out['inconsistency_rate_in_slice'])}\\% \\\\",
        f"RPR, deployed baseline / TruthFold lower bound & {f(rpr_bl_all)} / {f(rpr_tf_all)} \\\\",
        f"Wilcoxon signed-rank, RPR$_{{BL}} >$ RPR$_{{TF}}$ ($n = {len(both)}$ clusters) & {pval} \\\\",
    ]
    open("baseline_measure_table.tex", "w", encoding="utf-8").write("\n".join(tex) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("top_clusters", "confusion_real_to_pred")}, indent=2, default=str))


if __name__ == "__main__":
    main()
