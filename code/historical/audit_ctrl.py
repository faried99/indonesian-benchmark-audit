"""CONTROL (11 Dec 2026): matched-size random removal of training rows vs removal of test-twin rows. Based on audit_v2.py; same data, caps, baseline.
Audit of public Indonesian text-classification datasets on the Hugging Face hub:
exact/near duplicates, train-test leakage, label conflicts, licence tag, and the effect on a TF-IDF baseline.
Public data only, no secrets. Prints one 'DS <json>' line per dataset and writes results.json."""
import argparse, io, json, re, sys, time, urllib.request, collections, unicodedata
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from scipy.sparse import hstack

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/o"); ap.add_argument("--only", default=""); ap.add_argument("--cap_train", type=int, default=60000); ap.add_argument("--cap_test", type=int, default=6000); ap.add_argument("--cols", action="store_true"); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--draws", type=int, default=10)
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
    res = {"dataset": did, "revision": REV.get(did)}
    if not tr_n or not te_n: res["skip"] = "no train/test"; return res
    tr, te = sp[tr_n], sp[te_n]
    tc, lab = schema(tr)
    if tcols: tc = tcols
    if lcol == "ONEHOT":
        bc = [c for c in tr.columns if c.startswith("Bintang")]
        for df in (tr, te): df["stars"] = df[bc].values.argmax(1) + 1
        lab = "stars"
    elif lcol: lab = lcol
    tr = tr[tr[lab].astype(str) != "-1"]; te = te[te[lab].astype(str) != "-1"]
    if not tc or not lab or not set(tc + [lab]) <= set(te.columns): res["skip"] = "schema not detected"; return res
    if len(tr) > a.cap_train: tr = tr.sample(a.cap_train, random_state=0)
    if len(te) > a.cap_test: te = te.sample(a.cap_test, random_state=0)
    Xtr, Xte = key(tr, tc), key(te, tc); ytr, yte = tr[lab].astype(str).values, te[lab].astype(str).values
    Ntr, Nte = [norm(s) for s in Xtr], [norm(s) for s in Xte]
    res["n_train_used"], res["n_test_used"] = len(tr), len(te)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=2, sublinear_tf=True, max_features=300000).fit(Ntr + Nte)
    A, B = cv.transform(Ntr), cv.transform(Nte); colmax = np.zeros(len(Ntr))
    for i in range(0, len(Nte), 500):
        S = (B[i:i + 500] @ A.T).toarray(); colmax = np.maximum(colmax, S.max(0))
    twin = colmax >= 0.9; n_rm = int(twin.sum()); res["train_removed_as_test_twins"] = n_rm
    def fitscore(idx):
        t2 = [Ntr[i] for i in idx]; f2 = vec_fit(t2)
        m = LogisticRegression(max_iter=300, C=4.0).fit(f2(t2), ytr[idx]); return m.predict(f2(Nte))
    allidx = np.arange(len(Ntr)); P = fitscore(allidx); f_all = f1_score(yte, P, average="macro"); res["f1_all"] = float(f_all)
    if n_rm == 0: res["note"] = "no train item has a test twin at cosine >= 0.9"; res["seconds"] = round(time.time() - t0); return res
    keep = np.where(~twin)[0]; P2 = fitscore(keep); res["f1_twins_removed"] = float(f1_score(yte, P2, average="macro")); res["delta_twins"] = res["f1_twins_removed"] - res["f1_all"]
    res["classes_after_twin_removal"] = int(len(set(ytr[keep]))); res["classes_all"] = int(len(set(ytr)))
    from joblib import Parallel, delayed
    rm_cls = collections.Counter(ytr[twin]); rs = np.random.RandomState(11)
    def draw_plain(seed):
        r = np.random.RandomState(seed); rem = r.choice(len(Ntr), n_rm, replace=False); k = np.setdiff1d(allidx, rem); return f1_score(yte, fitscore(k), average="macro") - f_all
    def draw_matched(seed):
        r = np.random.RandomState(seed); rem = []
        for c_, n_ in rm_cls.items():
            pool = np.where(ytr == c_)[0]; rem += list(r.choice(pool, min(n_, len(pool)), replace=False))
        k = np.setdiff1d(allidx, np.array(rem)); return f1_score(yte, fitscore(k), average="macro") - f_all
    seeds = list(range(100, 100 + a.draws))
    plain = Parallel(n_jobs=a.threads)(delayed(draw_plain)(s) for s in seeds)
    matched = Parallel(n_jobs=a.threads)(delayed(draw_matched)(s) for s in seeds)
    for nm, v in (("random_removal_delta", plain), ("class_matched_random_removal_delta", matched)):
        v = np.array(v); res[nm] = {"n_draws": len(v), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}
    res["seconds"] = round(time.time() - t0)
    return res

out = []
print("IMPORTS ok", flush=True)
for did, cfg, tcols, lcol, tsplit in SPECS:
    try: r = audit(did, cfg, tcols, lcol, tsplit)
    except Exception as e: r = {"dataset": did, "error": str(e)[:200]}
    print("DS " + json.dumps(r), flush=True); out.append(r)
json.dump({"datasets": out}, open(a.out + "/results.json", "w"))
