"""Band-index benchmark: SQLiteBandIndex vs CassandraBandIndex on the same insert stream.

Needs a local Cassandra node (Docker):
  docker run -d --name tf-cass --cpus 2 -m 2g -p 9042:9042 -e MAX_HEAP_SIZE=1G -e HEAP_NEWSIZE=200M cassandra:4.1

For each of N verified-claim texts (CheckThat! 2021) the script computes the 32 band keys,
reads all 32 band rows (the online candidate lookup), then writes the bands with
INSERT ... IF NOT EXISTS USING TTL (Paxos lightweight transaction). It records per-post
latency for the read path (sequential and pipelined with execute_async) and the write path,
checks that both stores return identical candidate sets, and reads back the TTL.

Single node, replication factor 1: this measures driver, CQL and LWT cost, not cross-node
quorum latency.
"""

import json
import os
import time

import numpy as np

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repo root, for `import truthfold`

from eval_checkin3 import load_checkthat
from truthfold.band_index import SQLiteBandIndex
from truthfold.claimfold import ClaimFoldConfig, ClaimFoldEngine
from truthfold.shingle import shingle_text

N_POSTS = int(os.environ.get("TF_BENCH_POSTS", "2000"))
HERE = os.path.dirname(os.path.abspath(__file__))


def pct(a):
    a = np.asarray(a)
    return {"p50": float(np.percentile(a, 50)), "p99": float(np.percentile(a, 99)), "mean": float(a.mean())}


def main():
    from cassandra.cluster import Cluster
    from cassandra.query import SimpleStatement

    from truthfold.band_index import CassandraBandIndex

    _, _, vclaims = load_checkthat()
    ids = sorted(vclaims)[:N_POSTS]
    eng = ClaimFoldEngine(ClaimFoldConfig())
    keys = {i: eng.band_keys(eng.minhash_signature(shingle_text(vclaims[i]))) for i in ids}

    cluster = Cluster(["127.0.0.1"], port=9042)
    s = cluster.connect()
    s.execute("DROP KEYSPACE IF EXISTS truthfold")
    s.execute("CREATE KEYSPACE truthfold WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1}")
    s.execute("CREATE TABLE truthfold.band_index (band int, band_key bigint, rep_id text, created_s bigint, "
              "PRIMARY KEY ((band, band_key))) WITH default_time_to_live = 2592000")
    cas = CassandraBandIndex(s)
    lite = SQLiteBandIndex(":memory:")

    res = {"posts": len(ids), "bands": eng.cfg.b}
    lat = {k: [] for k in ("sqlite_read", "sqlite_write", "cass_read_seq", "cass_read_async", "cass_write_lwt")}
    mismatches = 0
    applied_c = applied_s = 0
    for pid in ids:
        ks = keys[pid]
        t0 = time.perf_counter()
        cand_s = {r for r in (lite.get(b, k) for b, k in ks) if r}
        lat["sqlite_read"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        cand_c = {r for r in (cas.get(b, k) for b, k in ks) if r}
        lat["cass_read_seq"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        futs = [s.execute_async(cas._get_stmt, (b, k)) for b, k in ks]
        cand_a = set()
        for f in futs:
            row = f.result().one()
            if row:
                cand_a.add(row.rep_id)
        lat["cass_read_async"].append((time.perf_counter() - t0) * 1000)
        mismatches += int(not (cand_s == cand_c == cand_a))

        entries = [(b, k, pid) for b, k in ks]
        t0 = time.perf_counter()
        applied_s += lite.put_if_absent(entries)
        lat["sqlite_write"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        applied_c += cas.put_if_absent(entries)
        lat["cass_write_lwt"].append((time.perf_counter() - t0) * 1000)

    res["latency_ms_per_post"] = {k: pct(v) for k, v in lat.items()}
    res["candidate_mismatches"] = mismatches
    res["rows_applied"] = {"sqlite": applied_s, "cassandra": applied_c}
    b0, k0 = keys[ids[0]][0]
    ttl = s.execute(SimpleStatement(f"SELECT TTL(rep_id) FROM truthfold.band_index WHERE band={b0} AND band_key={k0}")).one()[0]
    res["ttl_seconds_remaining"] = int(ttl)
    res["cassandra_version"] = s.execute("SELECT release_version FROM system.local").one()[0]
    cluster.shutdown()
    lite.close()
    with open(os.path.join(HERE, "cassandra_bench_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
