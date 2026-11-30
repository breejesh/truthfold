"""Unit and integration tests for the TruthFold Check-In 2 prototype (F1-F4, N1-N3)."""

import time

from truthfold import (
    AnchorTrustConfig,
    AnchorTrustEngine,
    ClaimFoldConfig,
    ClaimFoldEngine,
    SQLiteBandIndex,
    exact_jaccard,
    run_baseline_scoring,
    run_truthfold_scoring,
    shingle_text,
)
from truthfold.replay_demo import build_polarized_ratings
from truthfold.scorer import burst_floor, effective_burst_rate


def test_shingling_latin_and_cjk():
    s1 = shingle_text("Breaking crypto scam warning https://fake.example/x")
    s2 = shingle_text("Breaking crypto scam warning https://fake.example/x!")
    assert exact_jaccard(s1, s2) == 1.0

    # CJK character 5-grams cluster Japanese posts even without shared URLs
    jp1 = shingle_text("有名投資家の仮想通貨プレゼント企画今すぐ応募すると全員に配布されます")
    jp2 = shingle_text("有名投資家の仮想通貨プレゼント企画今すぐ応募すると全員に配布されます本日限定")
    assert len(jp1) > 10
    assert exact_jaccard(jp1, jp2) >= 0.70


def test_band_index_put_if_absent_and_ttl():
    idx = SQLiteBandIndex(":memory:", ttl_days=30)
    t0 = 1_700_000_000.0
    assert idx.put_if_absent([(0, 12345, "rep_A")], now=t0) == 1
    assert idx.put_if_absent([(0, 12345, "rep_B")], now=t0 + 10) == 0
    assert idx.get(0, 12345, now=t0 + 10) == "rep_A"
    # After 30 days + 1 second, key expires and new rep can claim it
    t_exp = t0 + 30 * 86400 + 1
    assert idx.get(0, 12345, now=t_exp) is None
    assert idx.put_if_absent([(0, 12345, "rep_B")], now=t_exp) == 1
    assert idx.get(0, 12345, now=t_exp + 1) == "rep_B"
    idx.close()


def test_claimfold_local_and_f3_rep_verify_guard():
    idx = SQLiteBandIndex(":memory:")
    cf = ClaimFoldEngine(ClaimFoldConfig(k=128, b=32, r=4, tau=0.50, m_cap=32), index=idx)
    posts = [
        (f"scam_{i}", f"Fake MetaMask wallet recovery phrase phishing site grassfoundations.com copy {i}")
        for i in range(40)
    ] + [
        ("img_a", "Golden sunset photograph over the Grand Canyon south rim cliff"),
        ("img_b", "Subway train arriving at Manhattan station during morning rush hour"),
    ]
    cmap, metrics = cf.batch_cluster_local(posts)
    assert metrics["buckets_collapsed"] > 0
    assert len({cmap[f"scam_{i}"] for i in range(40)}) == 1
    assert cmap["img_a"] != cmap["img_b"]

    # Mark img_a Helpful and insert unrelated img_c with identical generic note text
    idx.set_cluster_verdict(cmap["img_a"], "HELPFUL")
    res = cf.insert_post(
        "img_c",
        "Acoustic guitar resting on a wooden stage before an evening concert",
        note_text="This image is AI-generated.",
    )
    # Requirement F3: must NOT inherit img_a's Helpful verdict
    assert res["inherited_verdict"] == "NMR"
    assert res["cluster_id"] == "img_c"
    assert res["reason_code"] == "NEW_SINGLETON_CLUSTER"
    idx.close()


def test_claimfold_spark_batch_parity():
    posts = [
        (f"dup_{i}", f"Impersonation scam copying BillAckman official crypto giveaway link https://scam.test/{i % 2}")
        for i in range(12)
    ] + [
        ("uniq_1", "Georgia Tech spring semester final exam schedule published by registrar"),
        ("uniq_2", "Local Atlanta weather forecast predicts light rain on Friday evening"),
    ]
    cf_local = ClaimFoldEngine(ClaimFoldConfig(k=128, b=32, r=4, tau=0.50, m_cap=32))
    cf_spark = ClaimFoldEngine(ClaimFoldConfig(k=128, b=32, r=4, tau=0.50, m_cap=32))
    c_local, _ = cf_local.batch_cluster_local(posts)
    c_spark, _ = cf_spark.batch_cluster_spark(posts)
    assert c_local == c_spark


def test_singleton_parity_and_burst_guard():
    _, ratings, helpfulness = build_polarized_ratings()
    notes = [f"cal_left_{k}" for k in range(3)] + [f"cal_right_{k}" for k in range(3)] + \
            ["cal_good_0"] + [f"cal_bad_{k}" for k in range(6)] + ["n_burst"]
    for u in [f"L{i:02d}" for i in range(8)] + [f"R{i:02d}" for i in range(8)]:
        ratings.append((u, "n_burst", 1.0))

    base = run_baseline_scoring(notes, ratings, helpfulness)
    smap = {n: n for n in notes}
    tf_calm = run_truthfold_scoring(smap, ratings, enable_burst_guard=False)
    # Requirement N1: 100% status parity on singleton clusters
    assert base["statuses"] == tf_calm["note_statuses"]

    # Requirement N2: Burst guard holds promotion at nu = 500/min (N_min(500) = 14)
    assert burst_floor(500.0) == 14
    tf_burst = run_truthfold_scoring(smap, ratings, cluster_rpm={"n_burst": 500.0}, enable_burst_guard=True)
    assert tf_burst["note_statuses"]["n_burst"] == "NMR"
    assert tf_burst["note_reasons"]["n_burst"].startswith("BURST_GUARD_HOLD")


def test_anchortrust_clique_suppression_and_reason_codes():
    at = AnchorTrustEngine(AnchorTrustConfig(s_min_anchors=2))
    honest = [f"H{i}" for i in range(10)]
    clique = [f"C{i}" for i in range(6)]
    peers = honest + clique

    local_trust = {}
    for h in honest:
        row = {h2: 0.9 / 9 for h2 in honest if h2 != h}
        row[clique[0]] = 0.1
        local_trust[h] = row
    for i, c in enumerate(clique):
        local_trust[c] = {clique[(i + 1) % len(clique)]: 1.0}

    closed = [{"cluster_id": f"c{k}", "promoted": True, "ratings_per_min": 80.0} for k in range(8)]
    c_ratings = {f"c{k}": [(h, 0.0) for h in honest] + [(c, 1.0) for c in clique] for k in range(8)}
    gt = {f"c{k}": "MISLEADING" for k in range(8)}

    at.ingest_epoch_audits("seed-1", closed, c_ratings, gt, force_sample_all=True)
    res = at.compute_trust_epoch(peers, local_trust)
    assert res["status"] == "CONVERGED"
    clique_mass = sum(res["trust"][c] for c in clique)
    assert clique_mass < 0.15  # Bounded tightly near honest inflow F
    assert res["reason_codes"][clique[0]] == "AUDIT_GATE_DAMPED"
    assert len(at.ledger.entries[clique[0]].reason_log) == 8


def test_burst_guard_normalizes_pooled_cluster_rate():
    """Pooling raises organic per-cluster traffic; the guard must compare a cluster to itself."""
    # New or singleton cluster: unchanged M3 rule
    assert effective_burst_rate(500.0, baseline_rpm=0.0) == 500.0
    # Large pooled cluster at steady 200/min: theta = max(50, 3 * 200) = 600
    assert abs(effective_burst_rate(500.0, baseline_rpm=200.0) - 500.0 * 50 / 600) < 1e-9
    assert burst_floor(effective_burst_rate(3000.0, baseline_rpm=200.0)) == 11

    _, ratings, _ = build_polarized_ratings()
    notes = [f"cal_left_{k}" for k in range(3)] + [f"cal_right_{k}" for k in range(3)] +             ["cal_good_0"] + [f"cal_bad_{k}" for k in range(6)] + ["n_burst"]
    for u in [f"L{i:02d}" for i in range(8)] + [f"R{i:02d}" for i in range(8)]:
        ratings.append((u, "n_burst", 1.0))
    smap = {n: n for n in notes}
    organic = run_truthfold_scoring(smap, ratings, cluster_rpm={"n_burst": 500.0},
                                    cluster_baseline_rpm={"n_burst": 200.0})
    assert organic["note_statuses"]["n_burst"] == "HELPFUL"
    surge = run_truthfold_scoring(smap, ratings, cluster_rpm={"n_burst": 3000.0},
                                  cluster_baseline_rpm={"n_burst": 200.0})
    assert surge["note_statuses"]["n_burst"] == "NMR"
    assert surge["note_reasons"]["n_burst"].startswith("BURST_GUARD_HOLD")


def test_stance_guard_blocks_quote_to_debunk():
    """Borderline case: a post quoting a scam to debunk it must not join the scam's cluster."""
    idx = SQLiteBandIndex(":memory:")
    cf = ClaimFoldEngine(ClaimFoldConfig(k=128, b=32, r=4, tau=0.50, m_cap=32), index=idx)
    scam = "Claim your free BTC giveaway from Elon today send 0.1 BTC and receive 0.2 BTC back at https://btc-x2.test"
    cmap, _ = cf.batch_cluster_local([("scam_0", scam), ("scam_1", scam + " now")])
    assert cmap["scam_0"] == cmap["scam_1"]
    idx.set_cluster_verdict(cmap["scam_0"], "HELPFUL")

    copy = cf.insert_post("scam_2", scam + " hurry")
    assert copy["reason_code"] == "REP_VERIFIED_INHERITANCE"

    debunk = cf.insert_post("debunk_0", "Beware, this is fake: \"" + scam + "\"")
    assert debunk["inherited_verdict"] == "NMR"
    assert debunk["reason_code"] == "STANCE_MISMATCH_SINGLETON"

    # With the guard off, the same debunk post would inherit the scam cluster's note
    idx2 = SQLiteBandIndex(":memory:")
    cf2 = ClaimFoldEngine(ClaimFoldConfig(k=128, b=32, r=4, tau=0.50, m_cap=32, stance_guard=False), index=idx2)
    cmap2, _ = cf2.batch_cluster_local([("scam_0", scam), ("scam_1", scam + " now")])
    idx2.set_cluster_verdict(cmap2["scam_0"], "HELPFUL")
    naive = cf2.insert_post("debunk_0", "Beware, this is fake: \"" + scam + "\"")
    assert naive["reason_code"] == "REP_VERIFIED_INHERITANCE"
    idx.close(); idx2.close()


def test_conflicting_bridge_post_does_not_freeze_clusters():
    """A bridge post matching two clusters with different verdicts is held alone.

    b=64, r=2 makes LSH recall near 1 at J~0.45 so the test is about the hold rule, not LSH luck.
    """
    idx = SQLiteBandIndex(":memory:")
    cf = ClaimFoldEngine(ClaimFoldConfig(k=128, b=64, r=2, tau=0.50, m_cap=32, stance_guard=False), index=idx)
    a = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima"
    b = "india juliet kilo lima mike november oscar papa quebec romeo sierra tango"
    cmap, _ = cf.batch_cluster_local([("a0", a), ("b0", b)])
    assert cmap["a0"] != cmap["b0"]
    idx.set_cluster_verdict(cmap["a0"], "HELPFUL")
    idx.set_cluster_verdict(cmap["b0"], "NOT_HELPFUL")
    cf.cfg = ClaimFoldConfig(k=128, b=64, r=2, tau=0.30, m_cap=32, stance_guard=False)
    res = cf.insert_post("bridge", a + " " + b)
    assert res["reason_code"] == "MERGE_CONFLICT_AUDIT_HOLD"
    assert res["cluster_id"] == "bridge" and res["audit_hold"]
    assert idx.get_cluster("a0")["verdict"] == "HELPFUL" and not idx.get_cluster("a0")["audit_hold"]
    assert idx.get_cluster("b0")["verdict"] == "NOT_HELPFUL" and not idx.get_cluster("b0")["audit_hold"]
    assert cf.pending_merges == [("bridge", (cmap["a0"], cmap["b0"]))]
    idx.close()


def test_gate_weights_resist_camouflaged_clique():
    """Check-In 3 revision: scorer weights come from the per-rater gate, not global trust.

    Ten colluders vote with the truth on camouflage clusters and against it on targets.
    Under global EigenTrust weights they flip most targets; under gate weights they flip
    fewer than the agreement-credit baseline does.
    """
    from eval_checkin3 import clique_epoch

    seeds = [6675 + 100 * sd + 10 for sd in range(5)]  # the five seeds used in eval_checkin3.py
    mean = lambda rows, f: sum(r[f] for r in rows) / len(rows)
    trust = [clique_epoch(10, 1.0, s, weight_mode="trust") for s in seeds]
    gate = [clique_epoch(10, 1.0, s, weight_mode="gate") for s in seeds]
    assert mean(trust, "tf_attack") > mean(trust, "bl_attack")
    assert mean(gate, "tf_attack") < mean(gate, "bl_attack")
    assert mean(gate, "tf_influence") < mean(gate, "bl_influence")
