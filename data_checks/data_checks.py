"""CPU checks on the pinned data: truncation at 64 and 256 tokens, texts without character features, twins per class,
cluster sizes, tied nearest neighbours, solver convergence, and a cluster bootstrap for Indonesian SA.
Prints one 'CHECK <json>' line per dataset; aggregates only, no texts."""
import json, warnings, collections
import numpy as np
import validate as v
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from scipy.sparse import hstack
from transformers import AutoTokenizer
from threadpoolctl import threadpool_limits

BERT, BERT_REV = "indobenchmark/indobert-base-p1", "7270394e53843b37dbccc5788a0001bb2ce8f469"
SA = {"id": "DGurgurov/indonesian_sa", "rev": {"parquet_branch_sha": "081e3445013f2a84322b7f707b0f0c99c701bf19"}, "config": "default", "cols": ["text"], "label": "label", "split": "test", "f1": 0.9052347876924252}
toks = {"indobert": AutoTokenizer.from_pretrained(BERT, revision=BERT_REV), "xlmr": AutoTokenizer.from_pretrained("xlm-roberta-base")}

def lengths(tok, xs):
    return np.array([len(i) for i in tok(xs, add_special_tokens=False, verbose=False)["input_ids"]])

def truncation(df, cols):
    out = {}
    for name, tok in toks.items():
        n = lengths(tok, v.texts(df, cols)); r = {"n": len(n), "median_tokens": float(np.median(n) + 2), "over_64": int((n > 62).sum()), "over_256": int((n > 254).sum())}
        if len(cols) == 2:
            q = lengths(tok, (df[cols[0]].astype(str) + " [SEP]").tolist()); h = lengths(tok, df[cols[1]].astype(str).tolist())
            r["second_field_lost"] = int((q >= 62).sum()); r["second_field_cut"] = int(((q < 62) & (n > 62)).sum())
            r["pair_over_256"] = int((lengths(tok, df[cols[0]].astype(str).tolist()) + h + tok.num_special_tokens_to_add(pair=True) > 256).sum())
        out[name] = r
    return out

def fit(Ntr, ytr, Nte, iters):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000); c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=200000)
    X = hstack([w.fit_transform(Ntr), c.fit_transform(Ntr)]).tocsr()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always"); m = LogisticRegression(max_iter=iters, C=4.0).fit(X, ytr)
    return m.predict(hstack([w.transform(Nte), c.transform(Nte)]).tocsr()), int(m.n_iter_.max()), any(issubclass(x.category, ConvergenceWarning) for x in W)

for s in v.SPECS + [SA]:
    data, _ = v.load(s); tr, te = data["train"], data[s["split"]]
    Ntr, Nte, ytr, yte, _ = v.prep(s, data); r = {"dataset": s["id"], "n_train": len(Ntr), "n_eval": len(Nte)}
    r["tokens_eval"] = truncation(te, s["cols"]); r["tokens_train"] = truncation(tr, s["cols"])
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=2, sublinear_tf=True, max_features=300000).fit(Ntr + Nte); A, B = cv.transform(Ntr), cv.transform(Nte)
    known = collections.defaultdict(set)
    for t, y in zip(Ntr, ytr): known[t].add(y)
    exact = np.array([t in known for t in Nte]); zero = np.diff(B.indptr) == 0; empty = np.array([t == "" for t in Nte])
    r["features"] = {"empty_eval": int(empty.sum()), "empty_train": sum(t == "" for t in Ntr), "zero_vector_eval": int(zero.sum()), "exact": int(exact.sum()), "exact_zero_vector": int((exact & zero).sum()), "exact_empty": int((exact & empty).sum()), "labels_of_empty_train": len(known.get("", ()))}
    mx = np.zeros(len(Nte)); near_tr = np.zeros(len(Ntr)); tie = collections.Counter()
    for i in range(0, len(Nte), 200):
        S = (B[i:i + 200] @ A.T).toarray(); m = S.max(1); mx[i:i + 200] = m; near_tr = np.maximum(near_tr, S.max(0))
        for k in np.flatnonzero(m >= .99):
            j = np.flatnonzero(S[k] >= m[k] - 1e-9); same = ytr[j] == yte[i + k]
            tie["items"] += 1; tie["tied"] += len(j) > 1; tie["first_same"] += bool(ytr[S[k].argmax()] == yte[i + k]); tie["any_same"] += bool(same.any()); tie["all_same"] += bool(same.all())
    near, twin = mx >= .9, near_tr >= .9; r["ties_0.99"] = dict(tie)
    ex, ne = v.groups(Nte, B); g = np.bincount(ne); r["clusters"] = {"exact": int(ex.max() + 1), "near": len(g), "largest_exact": int(np.bincount(ex).max()), "largest_near": int(g.max()), "singletons": int((g == 1).sum())}
    nc = int(ytr.max() + 1); r["classes"] = {"train": np.bincount(ytr, minlength=nc).tolist(), "train_twins": np.bincount(ytr[twin], minlength=nc).tolist(), "eval": np.bincount(yte, minlength=nc).tolist(), "eval_near": np.bincount(yte[near], minlength=nc).tolist()}
    L = np.array([len(t) for t in Ntr]); r["length_train_median"] = {"twins": float(np.median(L[twin])), "others": float(np.median(L[~twin]))}
    f1 = lambda p: float(f1_score(yte, p, average="macro")); free = np.flatnonzero(~twin)
    p, it, w = fit(Ntr, ytr, Nte, 300); p2, it2, w2 = fit([Ntr[i] for i in free], ytr[free], Nte, 300)
    r["fit"] = {"f1": f1(p), "f1_free": f1(p2), "iterations": [it, it2], "warning": [w, w2]}
    if w or w2:
        q, a, b = fit(Ntr, ytr, Nte, 5000); q2, a2, b2 = fit([Ntr[i] for i in free], ytr[free], Nte, 5000)
        r["fit_5000"] = {"f1": f1(q), "f1_free": f1(q2), "iterations": [a, a2], "warning": [b, b2]}
    if s is SA:
        r["f1_original"] = s["f1"]; r["n_near"] = int(near.sum()); r["n_twins"] = int(twin.sum())
        r["exact_cluster"] = v.cluster_boot(yte, p, p2, near, ex); r["near_cluster"] = v.cluster_boot(yte, p, p2, near, ne)
    print("CHECK", json.dumps(r), flush=True)
