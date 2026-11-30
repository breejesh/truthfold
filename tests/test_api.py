"""End-to-end API walkthrough used for the report screenshots."""

from fastapi.testclient import TestClient

from truthfold.api import app


def test_api_walkthrough():
    c = TestClient(app)
    c.post("/reset")
    scam = "Claim your free BTC giveaway from Elon today send 0.1 BTC and receive 0.2 BTC back at https://btc-x2.test"
    assert c.post("/posts", json={"post_id": "s0", "text": scam}).json()["reason_code"] == "NEW_SINGLETON_CLUSTER"
    r1 = c.post("/posts", json={"post_id": "s1", "text": scam + " now"}).json()
    assert r1["cluster_id"] == "s0" and r1["reason_code"] == "REP_VERIFIED_JOIN_NMR"
    assert r1["jaccard_with_rep"] >= 0.50
    deb = c.post("/posts", json={"post_id": "d0", "text": "Beware, this is fake: \"" + scam + "\""}).json()
    assert deb["reason_code"] == "STANCE_MISMATCH_SINGLETON"
    assert "fake" in deb["stance_tokens"]

    insp = c.post("/posts/inspect", json={"text": scam + " hurry"}).json()
    assert insp["shingle_count"] > 5
    assert len(insp["bands"]) == 32
    assert any(cand["rep_id"] == "s0" and cand["passes_tau"] for cand in insp["candidates"])

    for i in range(6):
        c.post("/ratings", json={"rater_id": f"H{i}", "post_id": "s1", "helpful": 0.0})
    c.post("/ratings", json={"rater_id": "X0", "post_id": "s0", "helpful": 1.0})
    sc = c.post("/score", json={}).json()
    assert "s0" in sc["cluster_statuses"]

    au = c.post("/audits", json={"cluster_id": "s0", "label": "ACCURATE"}).json()
    assert au["sampled_clusters"] == 1
    assert c.get("/raters/X0").json()["audits"] == 1
    assert c.get("/clusters/s1").json()["members"] == ["s0", "s1"]
    assert c.get("/ui").status_code == 200

