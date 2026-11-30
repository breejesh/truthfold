"""AnchorTrust: VRF Audit Sampler, Horvitz-Thompson Reliability Ledger,
and Reliability-Gated Forwarding (M4 Refinements + Requirements F4, N2, N3).
"""

import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class AnchorTrustConfig:
    teleport_a: float = 0.15
    w0_prior: float = 0.70
    kappa: float = 2.0
    tol: float = 1e-6
    max_rounds: int = 20
    s_min_anchors: int = 1  # set to 500 at production scale (N=50k); configurable for small replays
    pi_burst: float = 0.10
    pi_promoted: float = 0.05
    pi_unpromoted: float = 0.02
    burst_rate_threshold: float = 50.0


@dataclass
class LedgerEntry:
    c_i: float = 0.0  # HT-weighted accurate audited ratings
    m_i: float = 0.0  # HT-weighted total audited ratings
    audit_count: int = 0
    reason_log: List[str] = field(default_factory=list)


def vrf_unit_interval(epoch_seed: str, item_id: str) -> float:
    """HMAC-SHA256 stand-in for a VRF, mapping (epoch_seed, item_id) to [0, 1).

    An HMAC is deterministic and unpredictable without the key, but only the key holder can
    check it. A production deployment would swap in ECVRF (RFC 9381) so any contributor can
    verify the audit draw against the committed epoch public key.
    """
    mac = hmac.new(epoch_seed.encode("utf-8"), item_id.encode("utf-8"), hashlib.sha256).digest()
    val = int.from_bytes(mac[:8], "big")
    return val / float(1 << 64)


class ReliabilityLedger:
    """Stores Horvitz-Thompson weighted audit outcomes per rater with reason codes (N3)."""

    def __init__(self, cfg: Optional[AnchorTrustConfig] = None):
        self.cfg = cfg or AnchorTrustConfig()
        self.entries: Dict[str, LedgerEntry] = {}

    def sampling_prob(self, promoted: bool, ratings_per_min: float) -> float:
        if promoted and ratings_per_min > self.cfg.burst_rate_threshold:
            return self.cfg.pi_burst
        if promoted:
            return self.cfg.pi_promoted
        return self.cfg.pi_unpromoted

    def record_audit(
        self,
        rater_id: str,
        agreed_with_audit: bool,
        ht_weight: float,
        cluster_id: str,
    ) -> None:
        entry = self.entries.setdefault(rater_id, LedgerEntry())
        entry.m_i += ht_weight
        if agreed_with_audit:
            entry.c_i += ht_weight
            code = f"AUDIT_MATCH:{cluster_id}:w={ht_weight:.2f}"
        else:
            code = f"AUDIT_MISS:{cluster_id}:w={ht_weight:.2f}"
        entry.audit_count += 1
        entry.reason_log.append(code)

    def posterior_mean(self, rater_id: str) -> float:
        e = self.entries.get(rater_id)
        if not e:
            return 0.5
        return (1.0 + e.c_i) / (2.0 + e.m_i)

    def raw_anchor_mass(self, rater_id: str) -> float:
        e = self.entries.get(rater_id)
        if not e or e.m_i <= 0.0:
            return 0.0
        mu_i = (1.0 + e.c_i) / (2.0 + e.m_i)
        return e.m_i * max(0.0, 2.0 * mu_i - 1.0)

    def forwarding_gate(self, rater_id: str) -> Tuple[float, float, str]:
        """Compute (w_i, beta_i, reason_code) using M4 shrinkage gate."""
        e = self.entries.get(rater_id)
        if not e or e.m_i <= 0.0:
            w_i = self.cfg.w0_prior
            return w_i, (1.0 - self.cfg.teleport_a) * w_i, "PRIOR_UNAUDITED_GATE"
        rho_i = max(0.0, 2.0 * (e.c_i / e.m_i) - 1.0)
        w_i = (self.cfg.kappa * self.cfg.w0_prior + e.m_i * rho_i) / (self.cfg.kappa + e.m_i)
        beta_i = (1.0 - self.cfg.teleport_a) * w_i
        code = "AUDIT_GATE_BOOST" if w_i >= self.cfg.w0_prior else "AUDIT_GATE_DAMPED"
        return w_i, beta_i, code


class AnchorTrustEngine:
    """Runs VRF audit sampling and warm-started reliability-gated power iteration."""

    def __init__(self, cfg: Optional[AnchorTrustConfig] = None):
        self.cfg = cfg or AnchorTrustConfig()
        self.ledger = ReliabilityLedger(self.cfg)
        self.last_trust: Dict[str, float] = {}

    def ingest_epoch_audits(
        self,
        epoch_seed: str,
        closed_clusters: Sequence[Dict[str, object]],
        cluster_ratings: Dict[str, List[Tuple[str, float]]],
        ground_truth: Dict[str, Optional[str]],
        force_sample_all: bool = False,
    ) -> Dict[str, object]:
        """Sample closed clusters by VRF, apply Horvitz-Thompson weights, update ledger.

        ground_truth maps cluster_id -> 'ACCURATE' | 'MISLEADING' | 'UNRESOLVED' | None.
        """
        sampled = []
        inv_pis = []
        for c in closed_clusters:
            cid = str(c["cluster_id"])
            promoted = bool(c.get("promoted", False))
            rpm = float(c.get("ratings_per_min", 0.0))
            pi_n = self.ledger.sampling_prob(promoted, rpm)
            if force_sample_all or vrf_unit_interval(epoch_seed, cid) < pi_n:
                label = ground_truth.get(cid)
                if label in ("ACCURATE", "MISLEADING"):
                    sampled.append((cid, pi_n, label))
                    inv_pis.append(1.0 / pi_n)

        if not sampled:
            return {"sampled_clusters": 0, "updated_ratings": 0}

        mean_inv_pi = sum(inv_pis) / len(inv_pis)
        updates = 0
        for cid, pi_n, label in sampled:
            omega_n = (1.0 / pi_n) / mean_inv_pi
            for rater_id, vote in cluster_ratings.get(cid, []):
                # vote >= 0.5 endorses note as helpful/accurate; vote < 0.5 flags misleading
                agreed = (vote >= 0.5 and label == "ACCURATE") or (
                    vote < 0.5 and label == "MISLEADING"
                )
                self.ledger.record_audit(rater_id, agreed, omega_n, cid)
                updates += 1

        return {"sampled_clusters": len(sampled), "updated_ratings": updates}

    def vote_weights(self, raters: Sequence[str]) -> Dict[str, float]:
        """Per-rater scorer weights (Check-In 3 revision).

        Check-In 2 fed global EigenTrust t_i to the scorer. A camouflaged clique that rates
        often banks audited volume, and its closed loop keeps the mass, so t_i let five
        colluders flip 94% of targeted notes in the planted-clique sweep. The forwarding
        gate w_i is per rater, bounded in [0, 1] and shrunk toward W0, so volume cannot buy
        weight. EigenTrust t_i still ranks raters and routes forwarding.
        """
        return {u: self.ledger.forwarding_gate(u)[0] for u in raters}

    def compute_trust_epoch(
        self,
        peers: Sequence[str],
        local_trust: Dict[str, Dict[str, float]],
    ) -> Dict[str, object]:
        """Run warm-started reliability-gated power iteration (M4 Eq. 5)."""
        peer_list = list(peers)
        raw_p = {i: self.ledger.raw_anchor_mass(i) for i in peer_list}
        nonzero_anchors = sum(1 for v in raw_p.values() if v > 0.0)
        if nonzero_anchors < self.cfg.s_min_anchors:
            return {
                "status": "ANCHOR_THIN",
                "rounds": 0,
                "trust": dict(self.last_trust),
                "beta": {},
                "reason_codes": {i: "ANCHOR_THIN_HOLD" for i in peer_list},
            }

        p_sum = sum(raw_p.values())
        p = {i: raw_p[i] / p_sum for i in peer_list}

        beta: Dict[str, float] = {}
        reasons: Dict[str, str] = {}
        for i in peer_list:
            _, b_i, code = self.ledger.forwarding_gate(i)
            beta[i] = b_i
            reasons[i] = code

        # Warm-start from previous snapshot if available, else start at anchor p
        if self.last_trust and set(self.last_trust.keys()) == set(peer_list):
            t = dict(self.last_trust)
        else:
            t = dict(p)

        # Normalize outgoing rows of local_trust
        norm_c: Dict[str, Dict[str, float]] = {}
        for i in peer_list:
            row = local_trust.get(i, {})
            s = sum(v for v in row.values() if v > 0.0)
            norm_c[i] = {j: v / s for j, v in row.items() if v > 0.0} if s > 0.0 else {}

        status = "UNCONVERGED"
        rounds_run = 0
        for k in range(1, self.cfg.max_rounds + 1):
            rounds_run = k
            inbox = {j: 0.0 for j in peer_list}
            forwarded_mass = 0.0
            for i in peer_list:
                out = norm_c[i]
                if not out:
                    continue
                mass = beta[i] * t[i]
                forwarded_mass += mass
                for j, c_ij in out.items():
                    if j in inbox:
                        inbox[j] += mass * c_ij
            lam = max(0.0, 1.0 - forwarded_mass)
            new_t = {j: inbox[j] + lam * p[j] for j in peer_list}
            l1 = sum(abs(new_t[j] - t[j]) for j in peer_list)
            t = new_t
            if l1 < self.cfg.tol:
                status = "CONVERGED"
                break

        self.last_trust = dict(t)
        return {
            "status": status,
            "rounds": rounds_run,
            "trust": t,
            "beta": beta,
            "anchor_p": p,
            "reason_codes": reasons,
        }
