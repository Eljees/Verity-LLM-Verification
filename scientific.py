"""SciFact dev. Evaluate each cited document separately, without gold sentence hints."""

import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

import app

path = Path(sys.argv[1] if len(sys.argv) > 1 else "sci.tar.gz")
if not path.exists():
    urllib.request.urlretrieve(
        "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz", path
    )
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
)
labels = ["Supported", "Unknown", "Contradicted", "Conflict", "Error"]
matrix = [[0] * 5 for _ in range(3)]
with tarfile.open(path) as tar:
    docs = {
        r["doc_id"]: r["abstract"]
        for r in map(json.loads, tar.extractfile("data/corpus.jsonl"))
    }
    claims = list(map(json.loads, tar.extractfile("data/claims_dev.jsonl")))
out = []
for claim in claims:
    for doc in claim["cited_doc_ids"]:
        gold = {e["label"] for e in claim["evidence"].get(str(doc), [])}
        assert len(gold) <= 1
        y = {"SUPPORT": 0, "CONTRADICT": 2, None: 1}[next(iter(gold), None)]
        try:
            rows = app.audit(dict(source="\n".join(docs[doc]), draft=claim["claim"]))[
                "rows"
            ]
            vals = {r["verdict"] for r in rows}
            pred = (
                next(iter(vals))
                if len(vals) == 1
                else "Contradicted"
                if "Contradicted" in vals
                else "Unknown"
            )
        except ValueError:
            pred = "Error"
        matrix[y][labels.index(pred)] += 1
        out.append([claim["id"], doc, labels[y], pred])
n = len(out)
report = dict(
    dataset="SciFact dev cited pairs",
    claims=len(claims),
    n=n,
    labels=labels,
    matrix=matrix,
    accuracy=sum(matrix[i][i] for i in range(3)) / n,
    precision=matrix[0][0] / max(1, sum(r[0] for r in matrix)),
)
print(report)
Path("scifact.json").write_text(json.dumps(dict(report, predictions=out), indent=2))
