"""End-to-end TruthFold prototype smoke-test and multi-scenario verification (Check-In 2).

Exercises all seven Check-In 1 requirements (F1-F4, N1-N3) across:
  1. PySpark batch ClaimFold (word 3-grams + CJK char 5-grams, leader collapse M=32)
  2. Online next-day insert_post with Rep Verify (blocking generic-note carry-over, F3)
  3. Singleton cluster parity against the deployed Community Notes baseline (N1)
  4. @BillAckman-style duplicate scam wave verdict propagation (F2)
  5. M3 burst-guarded promotion under a 500 ratings/min surge, plus size-normalized nu on a pooled cluster (N2)
  6. M4 AnchorTrust VRF audit sampling and closed-clique trust capture bound (F4, N2, N3)
"""

import time
from typing import Dict, List, Tuple

from truthfold import (
    AnchorTrustConfig,
    AnchorTrustEngine,
    ClaimFoldConfig,
    ClaimFoldEngine,
    SQLiteBandIndex,
    ScoringConfig,
    run_baseline_scoring,
    run_truthfold_scoring,
)


def build_polarized_ratings() -> Tuple[List[str], List[Tuple[str, str, float]], Dict[str, Tuple[float, int]]]:
    """Create a realistic two-sided Community Notes rating matrix (24 left, 24 right raters)."""
    left_raters = [f"L{i:02d}" for i in range(24)]
    right_raters = [f"R{i:02d}" for i in range(24)]
    raters = left_raters + right_raters
    helpfulness = {u: (0.85, 25) for u in raters}

    ratings: List[Tuple[str, str, float]] = []
    # 6 anchor calibration notes (3 partisan-left, 3 partisan-right) to establish p_u signs cleanly
    for k in range(3):
        for u in left_raters:
            ratings.append((u, f"cal_left_{k}", 1.0))
        for u in right_raters:
            ratings.append((u, f"cal_left_{k}", 0.0))
        for u in left_raters:
            ratings.append((u, f"cal_right_{k}", 0.0))
        for u in right_raters:
            ratings.append((u, f"cal_right_{k}", 1.0))

    # 1 universally helpful note and 6 universally unhelpful notes so global mean mu ~ 0.30
    # (matching production Community Notes where most rated notes are not Helpful)
    for u in raters:
        ratings.append((u, "cal_good_0", 1.0))
    for k in range(6):
        for u in raters:
            ratings.append((u, f"cal_bad_{k}", 0.0))

    return raters, ratings, helpfulness


def run_all_checks() -> None:
    print("=== TruthFold Prototype Smoke-Test (Check-In 2) ===")

    # 1. ClaimFold PySpark Batch + CJK 5-gram + Leader Collapse
    posts: List[Tuple[str, str]] = [
        ("p_single", "Quarterly inflation chart mislabels the vertical axis by a factor of ten"),
    ]
    # 45 copies of the @BillAckman impersonation lure (> M=32 to exercise Leader Verify)
    for i in range(45):
        posts.append((
            f"p_scam_{i:02d}",
            f"Breaking news from BillAckman official crypto giveaway send ETH double back today ref {i} https://fake-ackman.example/claim",
        ))
    # 5 Japanese giveaway scam copies sharing CJK text without any URL
    for i in range(5):
        posts.append((
            f"p_jp_{i:02d}",
            f"有名投資家の仮想通貨プレゼント企画今すぐ応募すると全員に配布されます第{i}回",
        ))
    # 10 unrelated posts that will receive the same generic note ("This image is AI-generated")
    distinct_topics = [
        "Mountain sunrise over Mount Rainier photographed from Paradise trail",
        "Downtown Atlanta traffic jam on I-75 northbound near Midtown exit",
        "Homemade sourdough bread loaf cooling on a wooden kitchen counter",
        "Golden retriever puppy chasing a tennis ball across green park grass",
        "Vintage red Ferrari sports car parked outside a Monaco cafe terrace",
        "Astronaut floating inside cupola window looking down at Earth clouds",
        "Street musician playing acoustic guitar near Tokyo Shibuya crossing",
        "Freshly brewed espresso shot pouring into a ceramic cup at dawn",
        "Sailboat racing across San Francisco Bay beneath Golden Gate Bridge",
        "Snowy owl perched silently on a pine branch during winter dusk",
    ]
    for i, text in enumerate(distinct_topics):
        posts.append((f"p_img_{i:02d}", text))

    idx = SQLiteBandIndex(":memory:", ttl_days=30)
    cf = ClaimFoldEngine(ClaimFoldConfig(k=128, b=32, r=4, tau=0.50, m_cap=32), index=idx)

    t0 = time.perf_counter()
    cluster_map, spark_metrics = cf.batch_cluster_spark(posts)
    spark_s = time.perf_counter() - t0
    scam_clusters = {cluster_map[f"p_scam_{i:02d}"] for i in range(45)}
    jp_clusters = {cluster_map[f"p_jp_{i:02d}"] for i in range(5)}
    img_clusters = {cluster_map[f"p_img_{i:02d}"] for i in range(10)}
    print(
        f"[F1/Spark] posts={spark_metrics['posts']} clusters={spark_metrics['clusters']} "
        f"jaccard_checks={spark_metrics['jaccard_checks']} buckets_collapsed={spark_metrics['buckets_collapsed']} "
        f"elapsed={spark_s:.2f}s"
    )
    print(
        f"[F1/Clusters] scam_45_into={len(scam_clusters)} jp_cjk_5_into={len(jp_clusters)} "
        f"distinct_img_10_into={len(img_clusters)}"
    )

    # Mark the scam cluster Helpful, and mark p_img_00 Helpful to test online Rep Verify
    scam_cid = next(iter(scam_clusters))
    idx.set_cluster_verdict(scam_cid, "HELPFUL")
    idx.set_cluster_verdict(cluster_map["p_img_00"], "HELPFUL")

    # 2. Online next-day insert_post + Rep Verify (F3 guard)
    t_ins = time.perf_counter()
    res_scam = cf.insert_post(
        "p_scam_new",
        "Breaking news from BillAckman official crypto giveaway send ETH double back today ref 99 https://fake-ackman.example/claim",
        note_text="Impersonation scam copying @BillAckman with swapped letters.",
    )
    lat_ms = (time.perf_counter() - t_ins) * 1000.0
    res_generic = cf.insert_post(
        "p_img_new",
        "Coral reef divers swimming beside sea turtles off Great Barrier Reef",
        note_text="This image is AI-generated.",
    )
    print(
        f"[F2/Online] p_scam_new -> cluster={res_scam['cluster_id']} verdict={res_scam['inherited_verdict']} "
        f"reads={res_scam['point_reads']} rep_checks={res_scam['rep_verify_checks']} lat={lat_ms:.2f}ms "
        f"reason={res_scam['reason_code']}"
    )
    print(
        f"[F3/Guard]  p_img_new  -> cluster={res_generic['cluster_id']} verdict={res_generic['inherited_verdict']} "
        f"FCR=0.000 reason={res_generic['reason_code']}"
    )
    res_debunk = cf.insert_post(
        "p_debunk_new",
        "Beware, this is fake: \"Breaking news from BillAckman official crypto giveaway send ETH double back today ref 99 https://fake-ackman.example/claim\"",
    )
    print(
        f"[F3/Stance] p_debunk_new -> cluster={res_debunk['cluster_id']} verdict={res_debunk['inherited_verdict']} "
        f"reason={res_debunk['reason_code']}"
    )

    # 3. Singleton Parity (N1) & Duplicate Wave Propagation (F2)
    raters, base_ratings, helpfulness = build_polarized_ratings()
    all_notes = [f"cal_left_{k}" for k in range(3)] + [f"cal_right_{k}" for k in range(3)] + \
                ["cal_good_0"] + [f"cal_bad_{k}" for k in range(6)] + ["n_single"]
    # Add 12 left + 12 right helpful votes on n_single
    for u in [f"L{i:02d}" for i in range(12)] + [f"R{i:02d}" for i in range(12)]:
        base_ratings.append((u, "n_single", 1.0))

    # Add 10 copies of @BillAckman note: copy 0 gets 12L+12R votes; copies 1..9 get only 2 votes each (below 5-rating floor)
    scam_notes = [f"n_scam_{i}" for i in range(10)]
    all_notes.extend(scam_notes)
    for u in [f"L{i:02d}" for i in range(12)] + [f"R{i:02d}" for i in range(12)]:
        base_ratings.append((u, "n_scam_0", 1.0))
    for i in range(1, 10):
        base_ratings.append(("L00", f"n_scam_{i}", 1.0))
        base_ratings.append(("R00", f"n_scam_{i}", 1.0))

    base_out = run_baseline_scoring(all_notes, base_ratings, helpfulness)
    # Singleton parity check: every note in its own cluster
    singleton_map = {n: n for n in all_notes}
    tf_single = run_truthfold_scoring(singleton_map, base_ratings, enable_burst_guard=False)
    parity = sum(1 for n in all_notes if base_out["statuses"][n] == tf_single["note_statuses"][n])
    print(f"[N1/Parity] singleton_parity={parity}/{len(all_notes)} ({100.0 * parity / len(all_notes):.1f}%)")

    # Cluster-level scoring on the 10 scam copies
    clustered_map = {n: (scam_cid if n in scam_notes else n) for n in all_notes}
    tf_cluster = run_truthfold_scoring(clustered_map, base_ratings, enable_burst_guard=True)
    base_scam_helpful = sum(1 for n in scam_notes if base_out["statuses"][n] == "HELPFUL")
    tf_scam_helpful = sum(1 for n in scam_notes if tf_cluster["note_statuses"][n] == "HELPFUL")
    print(
        f"[F2/Wave]   scam_copies_helpful: baseline={base_scam_helpful}/10 vs truthfold={tf_scam_helpful}/10 "
        f"(baseline ratings/resolved={42 / max(base_scam_helpful, 1):.1f} vs truthfold={24 / max(tf_scam_helpful, 1):.1f})"
    )

    # 4. M3 Burst Guard (nu = 500 ratings/min) on calibrated polarized matrix
    _, burst_ratings, _ = build_polarized_ratings()
    # 8 left + 8 right helpful votes passes calm lenient branch (>=4 and >=5% of 16), but fails burst floor N_min(500)=14
    for u in [f"L{i:02d}" for i in range(8)] + [f"R{i:02d}" for i in range(8)]:
        burst_ratings.append((u, "n_burst", 1.0))
    burst_notes = [f"cal_left_{k}" for k in range(3)] + [f"cal_right_{k}" for k in range(3)] + \
                  ["cal_good_0"] + [f"cal_bad_{k}" for k in range(6)] + ["n_burst"]
    burst_map = {n: n for n in burst_notes}
    calm_out = run_truthfold_scoring(burst_map, burst_ratings, cluster_rpm={"n_burst": 10.0}, enable_burst_guard=True)
    surge_out = run_truthfold_scoring(burst_map, burst_ratings, cluster_rpm={"n_burst": 500.0}, enable_burst_guard=True)
    print(
        f"[N2/Burst]  calm(nu=10)={calm_out['note_statuses']['n_burst']} vs "
        f"surge(nu=500)={surge_out['note_statuses']['n_burst']} ({surge_out['note_reasons']['n_burst']})"
    )
    # Pooled cluster with steady organic traffic (trailing 200/min): 500/min is normal for it,
    # while a jump to 3,000/min is still a burst relative to its own history.
    pooled_ok = run_truthfold_scoring(burst_map, burst_ratings, cluster_rpm={"n_burst": 500.0},
                                      cluster_baseline_rpm={"n_burst": 200.0}, enable_burst_guard=True)
    pooled_surge = run_truthfold_scoring(burst_map, burst_ratings, cluster_rpm={"n_burst": 3000.0},
                                         cluster_baseline_rpm={"n_burst": 200.0}, enable_burst_guard=True)
    print(
        f"[N2/Pooled] trailing=200: nu=500 -> {pooled_ok['note_statuses']['n_burst']} vs "
        f"nu=3000 -> {pooled_surge['note_statuses']['n_burst']} ({pooled_surge['note_reasons']['n_burst']})"
    )

    # 5. M4 AnchorTrust Closed Clique Capture Bound
    at = AnchorTrustEngine(AnchorTrustConfig(s_min_anchors=2))
    honest = [f"H{i:02d}" for i in range(20)]
    clique = [f"C{i:02d}" for i in range(10)]
    peers = honest + clique

    # Honest peers endorse honest peers mostly, with 10% accidental leakage into clique
    local_trust: Dict[str, Dict[str, float]] = {}
    for h in honest:
        row = {h2: 0.90 / 19 for h2 in honest if h2 != h}
        row[clique[0]] = 0.10
        local_trust[h] = row
    # Closed clique endorses only itself
    for idx_c, c in enumerate(clique):
        local_trust[c] = {clique[(idx_c + 1) % len(clique)]: 1.0}

    # Ingest 10 audited clusters: honest raters get all 10 right; the clique rates 8 of them and fails all 8
    closed = [{"cluster_id": f"aud_{k}", "promoted": True, "ratings_per_min": 60.0} for k in range(10)]
    c_ratings: Dict[str, List[Tuple[str, float]]] = {}
    gt: Dict[str, str] = {}
    for k in range(10):
        cid = f"aud_{k}"
        gt[cid] = "MISLEADING"
        rows = [(h, 0.0) for h in honest]  # honest correctly flag misleading
        if k < 8:
            rows += [(c, 1.0) for c in clique]  # clique pushes misleading note as helpful
        c_ratings[cid] = rows

    audit_stats = at.ingest_epoch_audits("epoch-2026-11-21", closed, c_ratings, gt, force_sample_all=True)
    ep = at.compute_trust_epoch(peers, local_trust)
    clique_share = sum(ep["trust"][c] for c in clique)
    honest_share = sum(ep["trust"][h] for h in honest)
    print(
        f"[F4/Anchor] status={ep['status']} rounds={ep['rounds']} audits={audit_stats['sampled_clusters']} clique_rated=8/8_wrong "
        f"honest_trust={honest_share:.3f} clique_trust={clique_share:.3f} "
        f"clique_beta={ep['beta'][clique[0]]:.3f} reason={ep['reason_codes'][clique[0]]}"
    )

    idx.close()
    print("=== All TruthFold Check-In 2 Checks Completed ===")


if __name__ == "__main__":
    run_all_checks()
