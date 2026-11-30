"""ClaimFold: MinHash LSH clustering with leader-collapsed buckets, PySpark batch,
and online Rep Verify insert path (Requirements F1, F2, F3).
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .band_index import SQLiteBandIndex
from .shingle import exact_jaccard, shingle_text
from .stance import stance_compatible, stance_signature

MERSENNE_P = (1 << 31) - 1
MOD61 = (1 << 61) - 1


@dataclass(frozen=True)
class ClaimFoldConfig:
    k: int = 128
    b: int = 32
    r: int = 4
    tau: float = 0.50
    m_cap: int = 32
    seed: int = 6675
    ttl_days: int = 30
    stance_guard: bool = True

    def __post_init__(self) -> None:
        if self.b * self.r != self.k:
            raise ValueError(f"b*r ({self.b}*{self.r}) must equal k ({self.k})")


class UnionFind:
    """Path-compressed union-find that always picks the lexicographically smallest ID as root."""

    def __init__(self, items: Sequence[str]):
        self.parent: Dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def same(self, a: str, b: str) -> bool:
        return self.find(a) == self.find(b)

    def union(self, a: str, b: str) -> str:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        low, high = (ra, rb) if ra < rb else (rb, ra)
        self.parent[high] = low
        return low


def _band_key(band_vals: Sequence[int]) -> int:
    key = 0
    for v in band_vals:
        key = (key * 1000003 + int(v)) % MOD61
    return key


class ClaimFoldEngine:
    """ClaimFold batch (local or PySpark) and online Rep Verify insert engine."""

    def __init__(
        self,
        config: Optional[ClaimFoldConfig] = None,
        index: Optional[SQLiteBandIndex] = None,
    ):
        self.cfg = config or ClaimFoldConfig()
        self.index = index or SQLiteBandIndex(ttl_days=self.cfg.ttl_days)
        rng = np.random.default_rng(self.cfg.seed)
        self.A = rng.integers(1, MERSENNE_P, size=self.cfg.k, dtype=np.int64)
        self.C = rng.integers(0, MERSENNE_P, size=self.cfg.k, dtype=np.int64)
        # Stance signature per post (borderline case: quote-to-debunk and negation)
        self.stance: Dict[str, frozenset] = {}
        self.stance_splits = 0
        # Merges blocked by conflicting verdicts, resolved by an audit: (bridge post, cluster ids)
        self.pending_merges: List[Tuple[str, Tuple[str, ...]]] = []

    def _verified(self, a_sh: Set[int], b_sh: Set[int], a_id: str, b_id: str) -> bool:
        """Rep Verify predicate: post-text Jaccard >= tau AND matching stance signature."""
        if exact_jaccard(a_sh, b_sh) < self.cfg.tau:
            return False
        if self.cfg.stance_guard and not stance_compatible(
            self.stance.get(a_id, frozenset()), self.stance.get(b_id, frozenset())
        ):
            self.stance_splits += 1
            return False
        return True

    def minhash_signature(self, shingles: Set[int]) -> np.ndarray:
        """Compute k universal MinHash values over Mersenne prime 2^31 - 1."""
        if not shingles:
            return np.full(self.cfg.k, MERSENNE_P, dtype=np.int64)
        x = np.fromiter(shingles, dtype=np.int64)
        return ((self.A[:, None] * x[None, :] + self.C[:, None]) % MERSENNE_P).min(axis=1)

    def band_keys(self, sig: np.ndarray) -> List[Tuple[int, int]]:
        """Hash each r-row band into a (band_idx, band_key) pair."""
        r = self.cfg.r
        return [(b_idx, _band_key(sig[b_idx * r : (b_idx + 1) * r])) for b_idx in range(self.cfg.b)]

    def batch_cluster_local(
        self, posts: Sequence[Tuple[str, str]]
    ) -> Tuple[Dict[str, str], Dict[str, int]]:
        """Run banded LSH + leader-collapsed verification + union-find locally.

        Args:
            posts: sequence of (post_id, post_text) tuples.
        Returns:
            (post_to_cluster map, metrics dict with jaccard_checks and buckets_collapsed).
        """
        shingle_map: Dict[str, Set[int]] = {}
        buckets: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        all_band_entries: List[Tuple[int, int, str]] = []

        for pid, text in posts:
            sh = shingle_text(text)
            shingle_map[pid] = sh
            self.stance[pid] = stance_signature(text)
            if not sh:
                continue
            sig = self.minhash_signature(sh)
            for b_idx, b_key in self.band_keys(sig):
                buckets[(b_idx, b_key)].append(pid)
                all_band_entries.append((b_idx, b_key, pid))

        uf = UnionFind([pid for pid, _ in posts])
        jaccard_checks = 0
        buckets_collapsed = 0

        for (_, _), members in buckets.items():
            if len(members) < 2:
                continue
            mem = sorted(set(members))
            if len(mem) > self.cfg.m_cap:
                buckets_collapsed += 1
                pairs = [(mem[0], x) for x in mem[1:]]
            else:
                pairs = list(combinations(mem, 2))
            for a, c in pairs:
                if uf.same(a, c):
                    continue
                jaccard_checks += 1
                if self._verified(shingle_map[a], shingle_map[c], a, c):
                    uf.union(a, c)

        cluster_map = {pid: uf.find(pid) for pid, _ in posts}
        self._persist_batch(cluster_map, shingle_map, buckets)
        metrics = {
            "posts": len(posts),
            "clusters": len(set(cluster_map.values())),
            "jaccard_checks": jaccard_checks,
            "buckets_collapsed": buckets_collapsed,
        }
        return cluster_map, metrics

    def batch_cluster_spark(
        self, posts: Sequence[Tuple[str, str]], spark=None
    ) -> Tuple[Dict[str, str], Dict[str, int]]:
        """Run ClaimFold batch clustering using PySpark DataFrame band-key shuffle (M5).

        Computes MinHash band keys and shuffles buckets across Spark partitions via
        groupBy('band', 'band_key').agg(collect_list('post_id')), avoiding Python
        cloudpickle UDF overhead while exercising Spark's native shuffle engine.
        """
        from pyspark.sql import SparkSession, functions as F

        own_spark = spark is None
        if own_spark:
            spark = (
                SparkSession.builder.master("local[2]")
                .appName("TruthFold-ClaimFold")
                .config("spark.ui.enabled", "false")
                .config("spark.sql.shuffle.partitions", "4")
                .getOrCreate()
            )

        shingle_map: Dict[str, Set[int]] = {}
        band_rows: List[Tuple[int, int, str]] = []
        for pid, text in posts:
            sh = shingle_text(text)
            shingle_map[pid] = sh
            self.stance[pid] = stance_signature(text)
            if not sh:
                continue
            sig = self.minhash_signature(sh)
            for b_idx, b_key in self.band_keys(sig):
                band_rows.append((int(b_idx), int(b_key), pid))

        uf = UnionFind([pid for pid, _ in posts])
        total_checks = 0
        total_collapsed = 0
        first_reps: List[Tuple[int, int, str]] = []

        if band_rows:
            import csv
            import os
            import tempfile

            with tempfile.TemporaryDirectory() as tmpdir:
                csv_path = os.path.join(tmpdir, "band_keys.csv")
                with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["band", "band_key", "post_id"])
                    w.writerows(band_rows)

                df = spark.read.csv(csv_path, header=True, inferSchema=False)
                grouped = (
                    df.groupBy("band", "band_key")
                    .agg(
                        F.collect_set("post_id").alias("members"),
                        F.min("post_id").alias("first_rep"),
                    )
                    .collect()
                )
            for row in grouped:
                first_reps.append((int(row["band"]), int(row["band_key"]), str(row["first_rep"])))
                mem = sorted(row["members"])
                if len(mem) < 2:
                    continue
                if len(mem) > self.cfg.m_cap:
                    total_collapsed += 1
                    pairs = [(mem[0], x) for x in mem[1:]]
                else:
                    pairs = list(combinations(mem, 2))
                for a, c in pairs:
                    if uf.same(a, c):
                        continue
                    total_checks += 1
                    if self._verified(shingle_map[a], shingle_map[c], a, c):
                        uf.union(a, c)

        self.index.put_if_absent(first_reps)
        cluster_map = {pid: uf.find(pid) for pid, _ in posts}
        for pid, cid in cluster_map.items():
            self.index.upsert_cluster_member(pid, cid, cid)
            if pid == cid:
                self.index.save_shingles(cid, shingle_map[pid])

        if own_spark:
            spark.stop()

        return cluster_map, {
            "posts": len(posts),
            "clusters": len(set(cluster_map.values())),
            "jaccard_checks": total_checks,
            "buckets_collapsed": total_collapsed,
        }

    def _persist_batch(
        self,
        cluster_map: Dict[str, str],
        shingle_map: Dict[str, Set[int]],
        buckets: Dict[Tuple[int, int], List[str]],
    ) -> None:
        first_entries = [
            (b_idx, b_key, min(members)) for (b_idx, b_key), members in buckets.items()
        ]
        self.index.put_if_absent(first_entries)
        for pid, cid in cluster_map.items():
            self.index.upsert_cluster_member(pid, cid, cid)
            if pid == cid:
                self.index.save_shingles(cid, shingle_map[pid])

    def insert_post(
        self,
        post_id: str,
        post_text: str,
        note_text: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Dict[str, object]:
        """Online next-day path: b point reads + Rep Verify on post_text (Requirement F3).

        Note text is intentionally NOT used for verdict carry-over so generic notes
        like 'This image is AI-generated' on unrelated posts never trigger false
        inheritance (FCR guard).
        """
        sh = shingle_text(post_text)
        self.stance[post_id] = stance_signature(post_text)
        splits_before = self.stance_splits
        sig = self.minhash_signature(sh)
        keys = self.band_keys(sig)

        candidate_reps: Set[str] = set()
        for b_idx, b_key in keys:
            rep = self.index.get(b_idx, b_key, now=now)
            if rep is not None and rep != post_id:
                candidate_reps.add(rep)

        matched_clusters: List[Dict[str, object]] = []
        checks = 0
        for rep in sorted(candidate_reps):
            rep_shingles = self.index.load_shingles(rep)
            checks += 1
            if self._verified(rep_shingles, sh, rep, post_id):
                info = self.index.get_cluster(rep)
                if info is not None:
                    matched_clusters.append(info)

        audit_hold = False
        inherited_verdict = "NMR"
        if not matched_clusters:
            target_cid = post_id
            self.index.save_shingles(post_id, sh)
            self.index.upsert_cluster_member(post_id, target_cid, target_cid, verdict="NMR")
            reason = (
                "STANCE_MISMATCH_SINGLETON" if self.stance_splits > splits_before else "NEW_SINGLETON_CLUSTER"
            )
        else:
            # Distinct matched cluster IDs
            by_cid = {str(m["cluster_id"]): m for m in matched_clusters}
            sorted_cids = sorted(by_cid.keys())
            target_cid = sorted_cids[0]
            non_nmr_verdicts = {
                str(m["verdict"]) for m in by_cid.values() if m["verdict"] != "NMR"
            }
            if len(non_nmr_verdicts) > 1:
                # Conflicting verdicts: hold the BRIDGE post for audit and leave both clusters and
                # their verdicts untouched. Merging and holding both clusters would let one crafted
                # bridge post freeze two large verdicts at once (a verdict-freeze attack).
                audit_hold = True
                inherited_verdict = "NMR"
                reason = "MERGE_CONFLICT_AUDIT_HOLD"
                self.pending_merges.append((post_id, tuple(sorted_cids)))
                self.index.save_shingles(post_id, sh)
                self.index.upsert_cluster_member(post_id, post_id, post_id, verdict="NMR", audit_hold=True)
                self.index.put_if_absent([(b_idx, b_key, post_id) for b_idx, b_key in keys], now=now)
                return {
                    "post_id": post_id,
                    "cluster_id": post_id,
                    "inherited_verdict": inherited_verdict,
                    "audit_hold": audit_hold,
                    "point_reads": self.cfg.b,
                    "rep_verify_checks": checks,
                    "reason_code": reason,
                    "pending_merge": list(sorted_cids),
                }
            elif len(non_nmr_verdicts) == 1:
                inherited_verdict = next(iter(non_nmr_verdicts))
                reason = "REP_VERIFIED_INHERITANCE"
            else:
                reason = "REP_VERIFIED_JOIN_NMR"

            for other_cid in sorted_cids[1:]:
                self.index.merge_clusters(other_cid, target_cid, audit_hold=audit_hold)
            self.index.upsert_cluster_member(
                post_id,
                target_cid,
                target_cid,
                verdict=inherited_verdict,
                audit_hold=audit_hold,
            )

        self.index.put_if_absent([(b_idx, b_key, target_cid) for b_idx, b_key in keys], now=now)
        return {
            "post_id": post_id,
            "cluster_id": target_cid,
            "inherited_verdict": inherited_verdict,
            "audit_hold": audit_hold,
            "point_reads": self.cfg.b,
            "rep_verify_checks": checks,
            "reason_code": reason,
        }
