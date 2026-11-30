"""Bridging Matrix Factorization and Burst-Guarded Cluster Promotion (M3 + CN Baseline).

Preserves the open-source Community Notes bridging MF objective exactly on singleton
clusters (Requirement N1), while adding:
  1. Cluster-level rating pooling (Requirement F2).
  2. AnchorTrust rater weighting in place of circular agreement credit (Requirement F4).
  3. M3 burst-guarded promotion rule when a cluster's arrival rate jumps above both the
     50 ratings/min floor and gamma times its own trailing rate (Requirement N2). Pooling
     raises organic per-cluster traffic, so the guard compares a cluster against itself.
  4. Explicit reason codes on every status transition (Requirement N3).
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class ScoringConfig:
    lam_i: float = 0.15
    lam_f: float = 0.03
    min_ratings: int = 5
    helpful_intercept: float = 0.40
    helpful_factor_cap: float = 0.50
    not_helpful_intercept: float = -0.05
    not_helpful_slope: float = 0.80
    burst_rate_threshold: float = 50.0
    burst_gamma: float = 3.0  # surge must exceed gamma x the cluster's trailing 24h rate
    baseline_min_helpfulness: float = 0.66
    baseline_min_rater_ratings: int = 10


def fit_bridging_mf(
    ratings: Sequence[Tuple[str, str, float]],
    rater_weights: Optional[Dict[str, float]] = None,
    cfg: Optional[ScoringConfig] = None,
    maxiter: int = 250,
) -> Dict[str, object]:
    """Fit Community Notes bridging matrix factorization via L-BFGS-B.

    Objective:
        sum_{(u,n)} w_u * (r_un - (mu + b_u + b_n + p_u * p_n))^2
        + lam_i * (mu^2 + sum b_u^2 + sum b_n^2)
        + lam_f * (sum p_u^2 + sum p_n^2)
    """
    cfg = cfg or ScoringConfig()
    if not ratings:
        return {"mu": 0.0, "b_u": {}, "b_n": {}, "p_u": {}, "p_n": {}}

    users = sorted({u for u, _, _ in ratings})
    items = sorted({n for _, n, _ in ratings})
    u_idx = {u: i for i, u in enumerate(users)}
    n_idx = {n: i for i, n in enumerate(items)}
    n_u, n_i = len(users), len(items)

    u_arr = np.array([u_idx[u] for u, _, _ in ratings], dtype=np.int64)
    i_arr = np.array([n_idx[n] for _, n, _ in ratings], dtype=np.int64)
    r_arr = np.array([float(r) for _, _, r in ratings], dtype=np.float64)

    if rater_weights is None:
        w_arr = np.ones(len(ratings), dtype=np.float64)
    else:
        raw_w = np.array([max(0.0, float(rater_weights.get(u, 0.0))) for u, _, _ in ratings], dtype=np.float64)
        mean_w = raw_w.mean() if raw_w.mean() > 0 else 1.0
        w_arr = raw_w / mean_w  # keep regularization scale invariant

    # Deterministic small initialization for latent factors so symmetry breaks cleanly
    rng = np.random.default_rng(6675)
    x0 = np.zeros(1 + 2 * n_u + 2 * n_i, dtype=np.float64)
    x0[0] = float(r_arr.mean())
    x0[1 + n_u + n_i : 1 + 2 * n_u + n_i] = rng.normal(0.0, 0.05, size=n_u)
    x0[1 + 2 * n_u + n_i :] = rng.normal(0.0, 0.05, size=n_i)

    lam_i, lam_f = cfg.lam_i, cfg.lam_f

    def loss_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
        mu = x[0]
        b_u = x[1 : 1 + n_u]
        b_n = x[1 + n_u : 1 + n_u + n_i]
        p_u = x[1 + n_u + n_i : 1 + 2 * n_u + n_i]
        p_n = x[1 + 2 * n_u + n_i :]

        pred = mu + b_u[u_arr] + b_n[i_arr] + p_u[u_arr] * p_n[i_arr]
        err = pred - r_arr
        w_err = w_arr * err

        loss = (
            float(np.sum(w_arr * err * err))
            + lam_i * (mu * mu + float(np.sum(b_u * b_u)) + float(np.sum(b_n * b_n)))
            + lam_f * (float(np.sum(p_u * p_u)) + float(np.sum(p_n * p_n)))
        )

        g = np.zeros_like(x)
        g[0] = 2.0 * float(np.sum(w_err)) + 2.0 * lam_i * mu
        g_bu = np.bincount(u_arr, weights=2.0 * w_err, minlength=n_u) + 2.0 * lam_i * b_u
        g_bn = np.bincount(i_arr, weights=2.0 * w_err, minlength=n_i) + 2.0 * lam_i * b_n
        g_pu = np.bincount(u_arr, weights=2.0 * w_err * p_n[i_arr], minlength=n_u) + 2.0 * lam_f * p_u
        g_pn = np.bincount(i_arr, weights=2.0 * w_err * p_u[u_arr], minlength=n_i) + 2.0 * lam_f * p_n

        g[1 : 1 + n_u] = g_bu
        g[1 + n_u : 1 + n_u + n_i] = g_bn
        g[1 + n_u + n_i : 1 + 2 * n_u + n_i] = g_pu
        g[1 + 2 * n_u + n_i :] = g_pn
        return loss, g

    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    xf = res.x
    return {
        "mu": float(xf[0]),
        "b_u": {u: float(xf[1 + u_idx[u]]) for u in users},
        "b_n": {n: float(xf[1 + n_u + n_idx[n]]) for n in items},
        "p_u": {u: float(xf[1 + n_u + n_i + u_idx[u]]) for u in users},
        "p_n": {n: float(xf[1 + 2 * n_u + n_i + n_idx[n]]) for n in items},
        "converged": bool(res.success), "iterations": int(res.nit), "solver_message": str(res.message),
    }


def burst_floor(ratings_per_min: float) -> int:
    """M3 burst-guarded net-helpful floor per ideological sign."""
    return 4 + math.ceil(2.7 * math.log2(1.0 + ratings_per_min / 50.0))


def effective_burst_rate(
    ratings_per_min: float, baseline_rpm: float = 0.0, cfg: Optional[ScoringConfig] = None
) -> float:
    """Size-normalized arrival rate fed to the M3 burst guard.

    theta_k = max(50, gamma * nu_bar_k) is the cluster's own burst threshold, where nu_bar_k
    is its trailing 24h median rate. nu_eff = 50 * nu_k / theta_k, so a new or singleton
    cluster (nu_bar_k = 0) sees the unchanged M3 rule, while a large pooled cluster is held
    only when it surges relative to its own organic traffic.
    """
    cfg = cfg or ScoringConfig()
    theta = max(cfg.burst_rate_threshold, cfg.burst_gamma * max(0.0, baseline_rpm))
    return cfg.burst_rate_threshold * ratings_per_min / theta


def evaluate_promotion_rule(
    item_ratings: Sequence[Tuple[str, float]],
    b_n: float,
    p_n: float,
    p_u: Dict[str, float],
    ratings_per_min: float = 0.0,
    enable_burst_guard: bool = True,
    cfg: Optional[ScoringConfig] = None,
    baseline_rpm: float = 0.0,
) -> Tuple[str, str]:
    """Return (status, reason_code) for a note or claim cluster."""
    cfg = cfg or ScoringConfig()
    nu_eff = effective_burst_rate(ratings_per_min, baseline_rpm, cfg)
    n = len(item_ratings)
    if n < cfg.min_ratings:
        return "NMR", f"BELOW_MIN_RATINGS:{n}<{cfg.min_ratings}"

    left = [r for u, r in item_ratings if p_u.get(u, 0.0) < 0.0]
    right = [r for u, r in item_ratings if p_u.get(u, 0.0) > 0.0]
    left_net = sum(1 for r in left if r >= 0.99) - sum(1 for r in left if r <= 0.01)
    right_net = sum(1 for r in right if r >= 0.99) - sum(1 for r in right if r <= 0.01)

    if enable_burst_guard and nu_eff > cfg.burst_rate_threshold:
        req = burst_floor(nu_eff)
        bridged = left_net >= req and right_net >= req
        if not bridged and b_n >= cfg.helpful_intercept and abs(p_n) < cfg.helpful_factor_cap:
            return "NMR", (
                f"BURST_GUARD_HOLD:nu={ratings_per_min:.1f},nu_eff={nu_eff:.1f},"
                f"req={req},nets=({left_net},{right_net})"
            )
    else:
        bridged = (left_net >= 10 and right_net >= 10) or (
            min(left_net, right_net) >= 4 and (min(left_net, right_net) / n) >= 0.05
        )

    if b_n >= cfg.helpful_intercept and abs(p_n) < cfg.helpful_factor_cap and bridged:
        return "HELPFUL", f"BRIDGING_HELPFUL:b={b_n:.2f},p={p_n:.2f}"
    if b_n < cfg.not_helpful_intercept - cfg.not_helpful_slope * abs(p_n):
        return "NOT_HELPFUL", f"LOW_INTERCEPT_NOT_HELPFUL:b={b_n:.2f},p={p_n:.2f}"
    return "NMR", f"BRIDGING_THRESHOLD_UNMET:b={b_n:.2f},p={p_n:.2f},nets=({left_net},{right_net})"


def run_baseline_scoring(
    notes: Sequence[str],
    ratings: Sequence[Tuple[str, str, float]],
    rater_helpfulness: Dict[str, Tuple[float, int]],
    cfg: Optional[ScoringConfig] = None,
) -> Dict[str, object]:
    """Deployed Community Notes baseline: per-post notes + agreement-credit rater filter."""
    cfg = cfg or ScoringConfig()
    eligible: Set[str] = {
        u
        for u, (h, cnt) in rater_helpfulness.items()
        if h >= cfg.baseline_min_helpfulness and cnt >= cfg.baseline_min_rater_ratings
    }
    omega = [(u, n, r) for (u, n, r) in ratings if u in eligible]
    fit = fit_bridging_mf(omega, rater_weights=None, cfg=cfg)

    by_note: Dict[str, List[Tuple[str, float]]] = {n: [] for n in notes}
    for u, n, r in omega:
        if n in by_note:
            by_note[n].append((u, r))

    statuses: Dict[str, str] = {}
    reasons: Dict[str, str] = {}
    for n in notes:
        b_val = fit["b_n"].get(n, 0.0)
        p_val = fit["p_n"].get(n, 0.0)
        st, rc = evaluate_promotion_rule(
            by_note[n], b_val, p_val, fit["p_u"], ratings_per_min=0.0, enable_burst_guard=False, cfg=cfg
        )
        statuses[n] = st
        reasons[n] = rc

    return {"statuses": statuses, "reasons": reasons, "fit": fit, "eligible_raters": len(eligible)}


def run_truthfold_scoring(
    note_to_cluster: Dict[str, str],
    ratings: Sequence[Tuple[str, str, float]],
    rater_weights: Optional[Dict[str, float]] = None,
    cluster_rpm: Optional[Dict[str, float]] = None,
    cluster_baseline_rpm: Optional[Dict[str, float]] = None,
    audit_holds: Optional[Set[str]] = None,
    enable_burst_guard: bool = True,
    cfg: Optional[ScoringConfig] = None,
) -> Dict[str, object]:
    """TruthFold cluster-level scoring with AnchorTrust weights and M3 burst guard.

    When every note is its own singleton cluster, rater_weights is uniform over
    eligible raters, and ratings_per_min <= 50, outputs match the baseline identically (N1).
    """
    cfg = cfg or ScoringConfig()
    cluster_rpm = cluster_rpm or {}
    cluster_baseline_rpm = cluster_baseline_rpm or {}
    audit_holds = audit_holds or set()

    # Pool ratings by cluster_id (deduplicating multiple votes by same rater on same cluster)
    seen_uc: Set[Tuple[str, str]] = set()
    cluster_omega: List[Tuple[str, str, float]] = []
    by_cluster: Dict[str, List[Tuple[str, float]]] = {}
    for cid in set(note_to_cluster.values()):
        by_cluster[cid] = []

    for u, n, r in ratings:
        cid = note_to_cluster.get(n)
        if cid is None or (u, cid) in seen_uc:
            continue
        seen_uc.add((u, cid))
        cluster_omega.append((u, cid, r))
        by_cluster[cid].append((u, r))

    fit = fit_bridging_mf(cluster_omega, rater_weights=rater_weights, cfg=cfg)

    cluster_status: Dict[str, str] = {}
    cluster_reason: Dict[str, str] = {}
    for cid, c_ratings in by_cluster.items():
        if cid in audit_holds:
            cluster_status[cid] = "NMR"
            cluster_reason[cid] = "MERGE_CONFLICT_AUDIT_HOLD"
            continue
        b_val = fit["b_n"].get(cid, 0.0)
        p_val = fit["p_n"].get(cid, 0.0)
        rpm = cluster_rpm.get(cid, 0.0)
        st, rc = evaluate_promotion_rule(
            c_ratings,
            b_val,
            p_val,
            fit["p_u"],
            ratings_per_min=rpm,
            enable_burst_guard=enable_burst_guard,
            cfg=cfg,
            baseline_rpm=cluster_baseline_rpm.get(cid, 0.0),
        )
        cluster_status[cid] = st
        cluster_reason[cid] = rc

    note_status = {n: cluster_status[cid] for n, cid in note_to_cluster.items()}
    note_reason = {n: cluster_reason[cid] for n, cid in note_to_cluster.items()}
    return {
        "cluster_statuses": cluster_status,
        "cluster_reasons": cluster_reason,
        "note_statuses": note_status,
        "note_reasons": note_reason,
        "fit": fit,
    }
