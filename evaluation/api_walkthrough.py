"""Drive a running TruthFold API (default http://127.0.0.1:8765) through one scam wave and save the transcript."""
import json
import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"
SCAM = "Claim your free BTC giveaway from Elon today send 0.1 BTC and receive 0.2 BTC back at https://btc-x2.test"
lines = []


def call(method, path, body=None):
    r = httpx.request(method, BASE + path, json=body, timeout=30)
    shown = json.dumps(body) if body else ""
    lines.append(f"$ {method} {path} {shown}".rstrip())
    lines.append("  -> " + json.dumps(r.json()))
    return r.json()


call("POST", "/posts", {"post_id": "s0", "text": SCAM})
call("POST", "/posts", {"post_id": "s1", "text": SCAM + " now"})
call("POST", "/posts", {"post_id": "d0", "text": 'Beware, this is fake: "' + SCAM + '"'})
for i in range(3):
    call("POST", "/ratings", {"rater_id": f"H{i}", "post_id": "s1", "helpful": 0.0})
call("POST", "/score", {})
call("POST", "/audits", {"cluster_id": "s0", "label": "MISLEADING"})
call("GET", "/raters/H0")
call("GET", "/clusters/s1")
open("api_walkthrough.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
