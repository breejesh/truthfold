"""Incremental LSH Band Index and Cluster Table storage.

Provides:
  1. SQLiteBandIndex: zero-dependency local implementation with 30-day TTL,
     consistent-hash ring partition IDs, and atomic put-if-absent semantics.
  2. CassandraBandIndex: drop-in Apache Cassandra adapter matching the exact
     CQL schema (INSERT ... IF NOT EXISTS USING TTL 2592000).
"""

import hashlib
import json
import sqlite3
import time
from typing import Dict, Iterable, List, Optional, Set, Tuple


CASSANDRA_DDL = """
CREATE KEYSPACE IF NOT EXISTS truthfold
  WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 3};

CREATE TABLE IF NOT EXISTS truthfold.band_index (
    band      int,
    band_key  bigint,
    rep_id    text,
    created_s bigint,
    PRIMARY KEY ((band, band_key))
) WITH default_time_to_live = 2592000;

CREATE TABLE IF NOT EXISTS truthfold.cluster_table (
    post_id    text PRIMARY KEY,
    cluster_id text,
    rep_id     text,
    verdict    text,
    audit_hold boolean,
    updated_s  bigint
);

CREATE TABLE IF NOT EXISTS truthfold.shingle_store (
    rep_id     text PRIMARY KEY,
    shingles   blob,
    updated_s  bigint
);
""".strip()


def ring_partition(band: int, band_key: int, num_vnodes: int = 256) -> int:
    """Consistent-hash partition ID for (band, band_key) matching Dynamo/Cassandra placement."""
    digest = hashlib.blake2b(f"{band}:{band_key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_vnodes


class SQLiteBandIndex:
    """Local persistent Band Index + Cluster Table + Shingle Store with 30-day TTL."""

    def __init__(self, db_path: str = ":memory:", ttl_days: int = 30):
        self.db_path = db_path
        self.ttl_seconds = ttl_days * 86400
        self.conn = sqlite3.connect(db_path, check_same_thread=False)  # API serves from a worker thread pool
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS band_index (
                band       INTEGER NOT NULL,
                band_key   TEXT NOT NULL,
                partition  INTEGER NOT NULL,
                rep_id     TEXT NOT NULL,
                expires_at REAL NOT NULL,
                PRIMARY KEY (band, band_key)
            );
            CREATE TABLE IF NOT EXISTS cluster_table (
                post_id    TEXT PRIMARY KEY,
                cluster_id TEXT NOT NULL,
                rep_id     TEXT NOT NULL,
                verdict    TEXT NOT NULL DEFAULT 'NMR',
                audit_hold INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS shingle_store (
                rep_id     TEXT PRIMARY KEY,
                shingles   TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def get(self, band: int, band_key: int, now: Optional[float] = None) -> Optional[str]:
        """Point read for (band, band_key), honoring TTL expiration."""
        ts = time.time() if now is None else now
        row = self.conn.execute(
            "SELECT rep_id, expires_at FROM band_index WHERE band = ? AND band_key = ?",
            (band, str(band_key)),
        ).fetchone()
        if row is None:
            return None
        if row[1] < ts:
            self.conn.execute(
                "DELETE FROM band_index WHERE band = ? AND band_key = ?",
                (band, str(band_key)),
            )
            self.conn.commit()
            return None
        return row[0]

    def put_if_absent(
        self,
        entries: Iterable[Tuple[int, int, str]],
        now: Optional[float] = None,
    ) -> int:
        """Insert (band, band_key) -> rep_id only if absent or expired."""
        ts = time.time() if now is None else now
        exp = ts + self.ttl_seconds
        inserted = 0
        cur = self.conn.cursor()
        for band, band_key, rep_id in entries:
            key_s = str(band_key)
            part = ring_partition(band, band_key)
            cur.execute(
                "DELETE FROM band_index WHERE band = ? AND band_key = ? AND expires_at < ?",
                (band, key_s, ts),
            )
            cur.execute(
                "INSERT OR IGNORE INTO band_index (band, band_key, partition, rep_id, expires_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (band, key_s, part, rep_id, exp),
            )
            inserted += cur.rowcount
        self.conn.commit()
        return inserted

    def save_shingles(self, rep_id: str, shingles: Set[int]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO shingle_store (rep_id, shingles) VALUES (?, ?)",
            (rep_id, json.dumps(sorted(shingles))),
        )
        self.conn.commit()

    def load_shingles(self, rep_id: str) -> Set[int]:
        row = self.conn.execute(
            "SELECT shingles FROM shingle_store WHERE rep_id = ?", (rep_id,)
        ).fetchone()
        return set(json.loads(row[0])) if row else set()

    def upsert_cluster_member(
        self,
        post_id: str,
        cluster_id: str,
        rep_id: str,
        verdict: str = "NMR",
        audit_hold: bool = False,
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO cluster_table (post_id, cluster_id, rep_id, verdict, audit_hold) "
            "VALUES (?, ?, ?, ?, ?)",
            (post_id, cluster_id, rep_id, verdict, int(audit_hold)),
        )
        self.conn.commit()

    def get_cluster(self, post_id: str) -> Optional[Dict[str, object]]:
        row = self.conn.execute(
            "SELECT post_id, cluster_id, rep_id, verdict, audit_hold "
            "FROM cluster_table WHERE post_id = ?",
            (post_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "post_id": row[0],
            "cluster_id": row[1],
            "rep_id": row[2],
            "verdict": row[3],
            "audit_hold": bool(row[4]),
        }

    def set_cluster_verdict(self, cluster_id: str, verdict: str, audit_hold: bool = False) -> None:
        self.conn.execute(
            "UPDATE cluster_table SET verdict = ?, audit_hold = ? WHERE cluster_id = ?",
            (verdict, int(audit_hold), cluster_id),
        )
        self.conn.commit()

    def merge_clusters(self, src_cid: str, dst_cid: str, audit_hold: bool) -> None:
        """Merge src_cid into dst_cid; if conflicting verdicts exist, set audit_hold=True."""
        self.conn.execute(
            "UPDATE cluster_table SET cluster_id = ?, audit_hold = CASE WHEN ? = 1 THEN 1 ELSE audit_hold END "
            "WHERE cluster_id = ?",
            (dst_cid, int(audit_hold), src_cid),
        )
        if audit_hold:
            self.conn.execute(
                "UPDATE cluster_table SET audit_hold = 1 WHERE cluster_id = ?",
                (dst_cid,),
            )
        self.conn.commit()

    def cluster_members(self, cluster_id: str) -> List[str]:
        rows = self.conn.execute(
            "SELECT post_id FROM cluster_table WHERE cluster_id = ? ORDER BY post_id",
            (cluster_id,),
        ).fetchall()
        return [r[0] for r in rows]

    def stats(self) -> Dict[str, int]:
        band_rows = self.conn.execute("SELECT COUNT(*) FROM band_index").fetchone()[0]
        posts = self.conn.execute("SELECT COUNT(*) FROM cluster_table").fetchone()[0]
        clusters = self.conn.execute("SELECT COUNT(DISTINCT cluster_id) FROM cluster_table").fetchone()[0]
        reps = self.conn.execute("SELECT COUNT(*) FROM shingle_store").fetchone()[0]
        return {
            "band_index_rows": band_rows,
            "clustered_posts": posts,
            "distinct_clusters": clusters,
            "stored_representatives": reps,
        }

    def close(self) -> None:
        self.conn.close()


class CassandraBandIndex:
    """Drop-in Cassandra CQL adapter for production deployment (cassandra-driver)."""

    def __init__(self, session, ttl_days: int = 30):
        self.session = session
        self.ttl_seconds = ttl_days * 86400
        self._get_stmt = session.prepare(
            "SELECT rep_id FROM truthfold.band_index WHERE band = ? AND band_key = ?"
        )
        self._put_stmt = session.prepare(
            f"INSERT INTO truthfold.band_index (band, band_key, rep_id, created_s) "
            f"VALUES (?, ?, ?, ?) IF NOT EXISTS USING TTL {self.ttl_seconds}"
        )

    def get(self, band: int, band_key: int) -> Optional[str]:
        row = self.session.execute(self._get_stmt, (band, band_key)).one()
        return row.rep_id if row else None

    def put_if_absent(self, entries: Iterable[Tuple[int, int, str]]) -> int:
        ts = int(time.time())
        applied = 0
        for band, band_key, rep_id in entries:
            res = self.session.execute(self._put_stmt, (band, band_key, rep_id, ts)).one()
            if res and getattr(res, "applied", False):
                applied += 1
        return applied
