"""TruthFold prototype package (CS6675 Project Check-In 2)."""

from .shingle import normalize_text, shingle_text, exact_jaccard
from .band_index import SQLiteBandIndex, CassandraBandIndex, CASSANDRA_DDL
from .claimfold import ClaimFoldConfig, ClaimFoldEngine
from .anchortrust import AnchorTrustConfig, ReliabilityLedger, AnchorTrustEngine
from .scorer import (
    ScoringConfig,
    fit_bridging_mf,
    evaluate_promotion_rule,
    run_baseline_scoring,
    run_truthfold_scoring,
)

__all__ = [
    "normalize_text",
    "shingle_text",
    "exact_jaccard",
    "SQLiteBandIndex",
    "CassandraBandIndex",
    "CASSANDRA_DDL",
    "ClaimFoldConfig",
    "ClaimFoldEngine",
    "AnchorTrustConfig",
    "ReliabilityLedger",
    "AnchorTrustEngine",
    "ScoringConfig",
    "fit_bridging_mf",
    "evaluate_promotion_rule",
    "run_baseline_scoring",
    "run_truthfold_scoring",
]
