"""Audit of public Indonesian text-classification datasets on the Hugging Face hub:
exact/near duplicates, train-test leakage, label conflicts, licence tag, and the effect on a TF-IDF baseline.
Public data only, no secrets. Prints one 'DS <json>' line per dataset and writes results.json."""
import argparse, io, json, re, sys, time, urllib.request, collections, unicodedata
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from scipy.sparse import hstack

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/o"); ap.add_argument("--only", default=""); ap.add_argument("--cap_train", type=int, default=60000); ap.add_argument("--cap_test", type=int, default=6000); ap.add_argument("--cols", action="store_true"); ap.add_argument("--threads", type=int, default=6)
a = ap.parse_args()
SPECS = [
 ("mteb/NusaX-senti", "ind", None, None, None), ("mteb/IndonesianMongabayConservationClassification", None, None, None, None),
 ("jakartaresearch/google-play-review", None, None, None, None), ("jakartaresearch/indonews", None, None, None, None),
 ("intanm/indonesian-financial-topic-classification-dataset", None, None, None, None),
 ("sekarmulyani/ulasan-beauty-products", None, ["Review"], "ONEHOT", None), ("sekarmulyani/ulasan-ecommerce-classification", None, ["Review"], "ONEHOT", None),
 ("DGurgurov/indonesian_sa", None, None, None, None),
 ("genta-tech/snli_indo", None, ["premise", "hyphothesis"], "label", None),
 ("genta-tech/qnli-id", None, ["question", "sentence"], "label", "validation"),
 ("muhammadravi251001/idkmrc-nli", None, ["premise", "hypothesis"], "label", None),
 ("muhammadravi251001/squadid-nli", None, ["premise", "hypothesis"], "label", None),
 ("muhammadravi251001/tydiqaid-nli", None, ["premise", "hypothesis"], "label", None),
 ("KidzRizal/twitter-sentiment-analysis", None, ["original_text"], "sentiment", None),
 ("firqaaa/setfit-absa-semeval-restaurants-id", None, ["text", "span"], "label", None),
 ("firqaaa/setfit-absa-semeval-laptops-id", None, ["text", "span"], "label", None),
 ("nadhifikbarw/id_ohsuhmed", None, ["sentence1"], "label", None),
]
if a.only: SPECS = [x for x in SPECS if x[0] in a.only.split(",")]

REV = {}
def get(u, hdr=None):
    return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "benchmark-audit"}), timeout=120).read()

def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"https?://\S+", " url ", s); s = re.sub(r"@\w+", " @u ", s)
    s = re.sub(r"[^\w\s]", " ", s); return re.sub(r"\s+", " ", s).strip()

def load(did, cfg):
    info = json.loads(get("https://huggingface.co/api/datasets/%s" % did))
    lic = [t[8:] for t in info.get("tags", []) if t.startswith("license:")]
    cardlic = (info.get("cardData") or {}).get("license")
    try: psha = json.loads(get("https://huggingface.co/api/datasets/%s/revision/refs%%2Fconvert%%2Fparquet" % did)).get("sha")
    except Exception as e: psha = "unavailable: " + str(e)[:40]
    REV[did] = {"main_sha": info.get("sha"), "parquet_branch_sha": psha, "last_modified": info.get("lastModified")}
    pq = json.loads(get("https://huggingface.co/api/datasets/%s/parquet" % did))
    c = cfg if cfg in pq else (cfg if cfg else (list(pq)[0]))
    if c not in pq: c = list(pq)[0]
    sp = {}
    for split, urls in pq[c].items():
        sp[split] = pd.concat([pd.read_parquet(io.BytesIO(get(u))) for u in urls], ignore_index=True)
    return sp, c, lic, cardlic

def schema(df):
    txt, lab = [], None
    for col in df.columns:
        s = df[col]
        if (s.dtype == object or pd.api.types.is_string_dtype(s)) and s.map(lambda x: isinstance(x, str)).mean() > 0.9:
            nu = s.nunique(); ml = s.str.len().mean()
            if ml > 25 or nu > 0.05 * len(s): txt.append((ml, col))
            elif lab is None and nu <= 60: lab = col
        elif pd.api.types.is_integer_dtype(s) and s.nunique() <= 60 and col.lower() not in ("id", "index", "idx") and lab is None: lab = col
    txt = [c for _, c in sorted(txt, reverse=True)]
    return txt[:2], lab

def key(df, tc):
    return (df[tc[0]].astype(str) if len(tc) == 1 else df[tc[0]].astype(str) + " [SEP] " + df[tc[1]].astype(str)).tolist()

def vec_fit(train_txt):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=200000)
    w.fit(train_txt); c.fit(train_txt)
    return lambda t: hstack([w.transform(t), c.transform(t)]).tocsr()

def boot_ci(y, p, n=300, seed=0):
    r = np.random.RandomState(seed); y = np.asarray(y); p = np.asarray(p); out = []
    for _ in range(n):
        i = r.randint(0, len(y), len(y)); out.append(f1_score(y[i], p[i], average="macro"))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

def audit(did, cfg, tcols=None, lcol=None, tsplit=None):
    t0 = time.time(); sp, c, lic, cardlic = load(did, cfg)
    names = {k.lower(): k for k in sp}
    tr_n = names.get("train"); te_n = (names.get(tsplit) if tsplit else None) or names.get("test") or names.get("validation") or names.get("valid") or names.get("val")
    res = {"dataset": did, "revision": REV.get(did), "config": c, "license_tags": lic, "license_card": cardlic, "splits": {k: len(v) for k, v in sp.items()}}
    if not tr_n or not te_n: res["skip"] = "no train/test"; return res
    tr, te = sp[tr_n], sp[te_n]
    if a.cols:
        res["columns"] = {c: str(tr[c].dtype) + " | " + str(tr[c].iloc[0])[:50] for c in tr.columns}
        for c in tr.columns:
            if tr[c].nunique() <= 30: res.setdefault("lab_cands", {})[c] = {"train": {str(k): int(v) for k, v in tr[c].value_counts().items()}, "test": {str(k): int(v) for k, v in te[c].value_counts().items()} if c in te else None}
        return res
    tc, lab = schema(tr)
    if tcols: tc = tcols
    if lcol == "ONEHOT":
        bc = [c for c in tr.columns if c.startswith("Bintang")]
        for df in (tr, te): df["stars"] = df[bc].values.argmax(1) + 1
        lab = "stars"
    elif lcol: lab = lcol
    for df in (tr, te):
        pass
    tr = tr[tr[lab].astype(str) != "-1"]; te = te[te[lab].astype(str) != "-1"]
    res["text_cols"] = tc; res["label_col"] = lab; res["test_split"] = te_n
    if not tc or not lab or not set(tc + [lab]) <= set(te.columns): res["skip"] = "schema not detected"; return res
    if len(tr) > a.cap_train: tr = tr.sample(a.cap_train, random_state=0)
    if len(te) > a.cap_test: te = te.sample(a.cap_test, random_state=0)
    res["n_train_used"], res["n_test_used"] = len(tr), len(te)
    Xtr, Xte = key(tr, tc), key(te, tc); ytr, yte = tr[lab].astype(str).values, te[lab].astype(str).values
    Ntr, Nte = [norm(s) for s in Xtr], [norm(s) for s in Xte]
    res["classes"] = int(len(set(ytr))); res["majority_share_train"] = float(pd.Series(ytr).value_counts(normalize=True).iloc[0])
    # within-train duplicates and conflicts
    d = collections.defaultdict(list)
    for t, y in zip(Ntr, ytr): d[t].append(y)
    dup_rows = sum(len(v) - 1 for v in d.values() if len(v) > 1)
    conf_groups = [v for v in d.values() if len(set(v)) > 1]
    res["train_exact_dup_rows"] = int(dup_rows); res["train_exact_dup_share"] = dup_rows / len(tr)
    res["train_conflict_groups"] = len(conf_groups); res["train_conflict_rows"] = int(sum(len(v) for v in conf_groups))
    # exact train-test overlap
    leak_exact = np.array([t in d for t in Nte])
    conflict_te = np.array([(t in d) and (y not in set(d[t])) for t, y in zip(Nte, yte)])
    res["test_exact_in_train"] = int(leak_exact.sum()); res["test_exact_in_train_share"] = float(leak_exact.mean())
    res["test_exact_label_conflict"] = int(conflict_te.sum())
    dte = collections.Counter(Nte); res["test_internal_dup_share"] = float(sum(v - 1 for v in dte.values()) / len(Nte))
    # conflict diagnostics (is a repeated text with several labels a multi-label expansion?)
    lens = {t: len(t) for t in d}
    cg = {t: v for t, v in d.items() if len(set(v)) > 1}
    if cg:
        nl = [len(set(v)) for v in cg.values()]
        rep_pairs = sum(len(v) - len(set(v)) for v in cg.values())
        res["conflict_diag"] = {"groups": len(cg), "labels_per_group_mean": float(np.mean(nl)), "labels_per_group_max": int(max(nl)),
            "rows_in_conflict_groups": int(sum(len(v) for v in cg.values())), "repeated_identical_text_label_pairs_inside_conflict_groups": int(rep_pairs),
            "median_chars_conflicting_texts": float(np.median([lens[t] for t in cg])), "median_chars_other_texts": float(np.median([lens[t] for t in d if t not in cg])) if len(cg) < len(d) else None}
    # near duplicates (char tf-idf cosine); also the train items that have a near twin in the test set
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=2, sublinear_tf=True, max_features=300000).fit(Ntr + Nte)
    A, B = cv.transform(Ntr), cv.transform(Nte); maxsim = np.zeros(len(Nte)); arg = np.zeros(len(Nte), int); colmax = np.zeros(len(Ntr))
    for i in range(0, len(Nte), 500):
        S = (B[i:i + 500] @ A.T).toarray(); maxsim[i:i + 500] = S.max(1); arg[i:i + 500] = S.argmax(1); colmax = np.maximum(colmax, S.max(0))
    ths = (0.8, 0.9, 0.95, 0.99)
    for th in (0.9, 0.8): res["test_near_ge_%d" % int(th * 100)] = float((maxsim >= th).mean())
    res["test_near_shares"] = {str(t): float((maxsim >= t).mean()) for t in ths}
    near = maxsim >= 0.9
    res["test_near_label_conflict_share_of_near"] = float((yte[near] != ytr[arg[near]]).mean()) if near.any() else None
    # second, independent similarity (difflib ratio on normalised text) on sampled near pairs per band
    import difflib
    rng = np.random.RandomState(1); band = {}
    for lo, hi in ((0.9, 0.95), (0.95, 0.99), (0.99, 1.01)):
        idx = np.where((maxsim >= lo) & (maxsim < hi))[0]
        if len(idx) == 0: band["%.2f-%.2f" % (lo, min(hi, 1.0))] = {"n_pairs": 0}; continue
        sm = rng.choice(idx, min(200, len(idx)), replace=False)
        rat = [difflib.SequenceMatcher(None, Nte[i], Ntr[arg[i]], autojunk=False).ratio() for i in sm]
        same_len = [abs(len(Nte[i]) - len(Ntr[arg[i]])) / max(len(Nte[i]), len(Ntr[arg[i]]), 1) for i in sm]
        band["%.2f-%.2f" % (lo, min(hi, 1.0))] = {"n_pairs": int(len(idx)), "n_sampled": int(len(sm)), "difflib_ratio_mean": float(np.mean(rat)), "share_difflib_ge_0.9": float(np.mean(np.array(rat) >= 0.9)), "share_difflib_ge_0.8": float(np.mean(np.array(rat) >= 0.8)), "mean_rel_length_diff": float(np.mean(same_len)), "same_label_share": float(np.mean([yte[i] == ytr[arg[i]] for i in sm]))}
    res["near_pair_validation"] = band
    # baseline, all items; sensitivity to threshold with paired bootstrap on the difference
    f = vec_fit(Ntr); mdl = LogisticRegression(max_iter=300, C=4.0, n_jobs=a.threads).fit(f(Ntr), ytr); P = mdl.predict(f(Nte))
    res["f1_all"] = float(f1_score(yte, P, average="macro")); res["acc_all"] = float(accuracy_score(yte, P)); res["f1_all_ci"] = boot_ci(yte, P)
    R_ = np.random.RandomState(7); NB = 400; boots = R_.randint(0, len(yte), (NB, len(yte)))
    def paired(mask_keep):
        d_ = []
        for bi in boots:
            kb = bi[mask_keep[bi]]
            if len(kb) < 50: continue
            d_.append(f1_score(yte[kb], P[kb], average="macro") - f1_score(yte[bi], P[bi], average="macro"))
        return [float(np.mean(d_)), float(np.percentile(d_, 2.5)), float(np.percentile(d_, 97.5))] if d_ else None
    res["removal_effect_by_threshold"] = {}
    for t in ths:
        keep = maxsim < t; row = {"n_removed": int((~keep).sum())}
        if keep.sum() >= 100 and (~keep).any():
            row["f1_without"] = float(f1_score(yte[keep], P[keep], average="macro")); row["delta_paired_mean_ci95"] = paired(keep)
        res["removal_effect_by_threshold"][str(t)] = row
    clean = ~near
    if clean.sum() >= 100 and near.sum() >= 1:
        res["n_clean"] = int(clean.sum()); res["f1_clean"] = float(f1_score(yte[clean], P[clean], average="macro")); res["f1_clean_ci"] = boot_ci(yte[clean], P[clean])
        res["acc_clean"] = float(accuracy_score(yte[clean], P[clean])); res["n_near"] = int(near.sum()); res["acc_leaked"] = float(accuracy_score(yte[near], P[near])); res["f1_inflation"] = res["f1_all"] - res["f1_clean"]
    # fixed test set: train without items that are near/exact twins of any test item (>=0.9), same full test set
    keep_tr = np.where(colmax < 0.9)[0]; res["train_removed_as_test_twins"] = int(len(Ntr) - len(keep_tr)); res["train_kept_after_twin_removal"] = int(len(keep_tr))
    if len(keep_tr) >= 200 and len(set(ytr[keep_tr])) == len(set(ytr)) and len(keep_tr) < len(Ntr):
        t2 = [Ntr[i] for i in keep_tr]; f2 = vec_fit(t2); m2 = LogisticRegression(max_iter=300, C=4.0, n_jobs=a.threads).fit(f2(t2), ytr[keep_tr]); P2 = m2.predict(f2(Nte))
        res["f1_fixed_test_train_without_twins"] = float(f1_score(yte, P2, average="macro")); res["acc_fixed_test_train_without_twins"] = float(accuracy_score(yte, P2))
        dd = [f1_score(yte[bi], P2[bi], average="macro") - f1_score(yte[bi], P[bi], average="macro") for bi in boots]
        res["fixed_test_delta_f1_paired_mean_ci95"] = [float(np.mean(dd)), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
        res["fixed_test_delta_f1_point"] = res["f1_fixed_test_train_without_twins"] - res["f1_all"]
    elif len(keep_tr) == len(Ntr): res["fixed_test_note"] = "no train item has a test twin at cosine >= 0.9"
    # train cleaned of duplicates and conflicts, evaluated on all test items (as in v1)
    seen, keep = set(), []
    for i, (t, y) in enumerate(zip(Ntr, ytr)):
        if t in seen or len(set(d[t])) > 1: continue
        seen.add(t); keep.append(i)
    res["train_after_dedup_conflict_removal"] = len(keep)
    if len(keep) >= 200 and len(set(ytr[keep])) == len(set(ytr)):
        f3 = vec_fit([Ntr[i] for i in keep]); m3 = LogisticRegression(max_iter=300, C=4.0, n_jobs=a.threads).fit(f3([Ntr[i] for i in keep]), ytr[keep]); P3 = m3.predict(f3(Nte))
        res["f1_trained_on_cleaned_train"] = float(f1_score(yte, P3, average="macro"))
    res["seconds"] = round(time.time() - t0)
    return res

out = []
print("IMPORTS ok", flush=True)
for did, cfg, tcols, lcol, tsplit in SPECS:
    try: r = audit(did, cfg, tcols, lcol, tsplit)
    except Exception as e: r = {"dataset": did, "error": str(e)[:200]}
    print("DS " + json.dumps(r), flush=True); out.append(r)
json.dump({"datasets": out}, open(a.out + "/results.json", "w"))
