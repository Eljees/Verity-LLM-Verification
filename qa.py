import hashlib
import json
import os
import random
import re
import statistics
import string
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "dev-v1.1.json")
if not path.exists():
    urllib.request.urlretrieve(
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json", path
    )
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
)
pairs = [
    (p["context"], q)
    for a in json.loads(path.read_bytes())["data"]
    for p in a["paragraphs"]
    for q in p["qas"]
]


def norm(s):
    return re.sub(
        r"\b(a|an|the)\b",
        " ",
        s.lower().translate(str.maketrans("", "", string.punctuation)),
    ).split()


def score(x, y):
    overlap = sum((Counter(x) & Counter(y)).values())
    return 2 * overlap / (len(x) + len(y)) if overlap else 0


url = "http://127.0.0.1:" + os.getenv("PORT", "8080") + "/audit"
rows = []
for source, q in random.Random(42).sample(pairs, 30):
    req = urllib.request.Request(
        url,
        json.dumps(dict(source=source, draft=q["question"], ask=True)).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=160) as res:
            out = json.load(res)
        pred = out["short_answer"]
        status = "accepted" if pred else "withheld"
    except OSError as e:
        pred = ""
        status = str(e)
    gold = [norm(a["text"]) for a in q["answers"]]
    rows.append(
        dict(
            id=q["id"],
            prediction=pred,
            status=status,
            seconds=round(time.monotonic() - start, 3),
            em=int(bool(pred) and norm(pred) in gold),
            f1=max(score(norm(pred), a) for a in gold),
        )
    )
    print(len(rows), rows[-1], flush=True)
    Path("qa_results.json").write_text(json.dumps(rows, indent=2))
print(
    {k: statistics.mean(r[k] for r in rows) for k in ["em", "f1", "seconds"]},
    Counter(r["status"] for r in rows),
)
