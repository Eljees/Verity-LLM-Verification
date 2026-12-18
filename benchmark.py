"""Evaluate the actual audit path, including sentence splitting."""

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

import app

path = Path(sys.argv[1] if len(sys.argv) > 1 else "test.parquet")
if not path.exists():
    urllib.request.urlretrieve(
        "https://huggingface.co/datasets/stanfordnlp/snli/resolve/main/plain_text/test-00000-of-00001.parquet",
        path,
    )
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "4696deda851c4d2385f26b58f2e13f9ed9f08ea7b42a3f4c2b97a9d08448878c"
)
labels = ["Supported", "Unknown", "Contradicted", "Conflict", "Error"]
matrix = [[0] * 5 for _ in range(3)]
start = time.monotonic()
with open("predictions.csv", "w") as file:
    print("row,gold,prediction", file=file)
    for i, row in enumerate(pq.read_table(path).to_pylist()):
        y = row["label"]
        if y < 0:
            continue
        try:
            verdicts = {
                r["verdict"]
                for r in app.audit(
                    dict(source=row["premise"], draft=row["hypothesis"])
                )["rows"]
            }
            pred = (
                next(iter(verdicts))
                if len(verdicts) == 1
                else "Contradicted"
                if "Contradicted" in verdicts
                else "Unknown"
            )
        except ValueError:
            pred = "Error"
        matrix[y][labels.index(pred)] += 1
        print(i, labels[y], pred, sep=",", file=file)
        if i % 1000 == 0:
            print(i, round(time.monotonic() - start), flush=True)
n = sum(map(sum, matrix))
out = dict(
    dataset="stanfordnlp/snli test",
    n=n,
    columns=labels,
    rows=labels[:3],
    matrix=matrix,
    accuracy=sum(matrix[i][i] for i in range(3)) / n,
)
f = []
for i in range(3):
    tp = matrix[i][i]
    p = tp / max(1, sum(r[i] for r in matrix))
    r = tp / sum(matrix[i])
    f.append(2 * p * r / max(1e-10, p + r))
    out[labels[i]] = dict(precision=p, recall=r, f1=f[-1])
out["macro_f1"] = sum(f) / 3
print(out)
Path("metrics.json").write_text(json.dumps(out, indent=2))
