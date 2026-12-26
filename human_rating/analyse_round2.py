"""Round 2 agreement and candidate precision, from ratings_round2.csv and sample_round2.csv.

Run from any folder: python analyse_round2.py
Prints the round 2 numbers of the paper and writes round2_results.json.
"""
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261223
DRAWS = 2000


def read(name):
    with open(HERE / name, newline="", encoding="utf-8") as f:
        return {r["pair_id"]: r for r in csv.DictReader(f)}


def kappa(a, b):
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in set(a) | set(b))
    return (np.mean(a == b) - pe) / (1 - pe) if pe < 1 else float("nan")


def ac1(a, b):
    cats = set(a) | set(b)
    share = [(np.mean(a == c) + np.mean(b == c)) / 2 for c in cats]
    pe = sum(x * (1 - x) for x in share) / (len(cats) - 1)
    return (np.mean(a == b) - pe) / (1 - pe)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [k, n, p, c - h, c + h]


def bootstrap(stat, a, b, rng):
    draws = []
    for _ in range(DRAWS):
        s = rng.randint(0, len(a), len(a))
        draws.append(stat(a[s], b[s]))
    return [float(np.nanpercentile(draws, q)) for q in (2.5, 97.5)]


sample, ratings = read("sample_round2.csv"), read("ratings_round2.csv")
assert sorted(sample) == sorted(ratings), "pair identifiers differ"
ids = sorted(ratings)
q1 = [np.array([ratings[i][f"rater{r}_q1"] for i in ids]) for r in (1, 2)]
q2 = [np.array([ratings[i][f"rater{r}_q2"] for i in ids]) for r in (1, 2)]
same = [np.where(x == "SAMA", "SAMA", "other") for x in q1]
stratum = np.array([sample[i]["stratum"] for i in ids])
dataset = np.array([sample[i]["dataset"] for i in ids])
gold = np.array([sample[i]["dataset_labels_equal"] == "1" for i in ids])
rng = np.random.RandomState(SEED)


def counts(values):
    return {str(k): int(v) for k, v in sorted(collections.Counter(values).items())}


out = {
    "n_pairs": len(ids),
    "q1": {
        "percent_agreement": float(np.mean(q1[0] == q1[1])),
        "kappa_four_classes": kappa(*q1),
        "kappa_four_classes_ci95": bootstrap(kappa, *q1, rng),
        "kappa_same_vs_other": kappa(*same),
        "ac1": ac1(*q1),
        "ac1_ci95": bootstrap(ac1, *q1, rng),
        "rater1": counts(q1[0]),
        "rater2": counts(q1[1]),
        "disagreements_by_stratum": counts(stratum[q1[0] != q1[1]]),
        "disagreements_by_dataset": counts(dataset[q1[0] != q1[1]]),
    },
    "q2": {
        "percent_agreement": float(np.mean(q2[0] == q2[1])),
        "kappa": kappa(*q2),
        "ac1": ac1(*q2),
        "dataset_labels_equal": {
            f"rater{r + 1}": {
                a: [int(gold[q2[r] == a].sum()), int((q2[r] == a).sum())]
                for a in sorted(set(q2[r]))
            }
            for r in (0, 1)
        },
    },
    "controls": {
        s: {f"rater{r + 1}": counts(q1[r][stratum == s]) for r in (0, 1)}
        for s in ("EXACT", "NEG")
    },
    "candidate_precision_cosine_090": {},
}
high = np.isin(stratum, ["B90", "B95"])
for d in sorted(set(dataset)):
    m = high & (dataset == d)
    n = int(m.sum())
    row = {"both_raters_same": int((m & (q1[0] == "SAMA") & (q1[1] == "SAMA")).sum()), "pairs": n}
    for r in (0, 1):
        row[f"rater{r + 1}_same"] = wilson(int((q1[r][m] == "SAMA").sum()), n)
        row[f"rater{r + 1}_same_or_similar"] = wilson(int(np.isin(q1[r][m], ["SAMA", "MIRIP"]).sum()), n)
    out["candidate_precision_cosine_090"][d] = row

text = json.dumps(out, indent=1)
(HERE / "round2_results.json").write_text(text + "\n", encoding="utf-8")
print(text)
