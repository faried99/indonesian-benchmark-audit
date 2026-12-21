"""IndoBERT comparison for the dataset audit (CPU). For each dataset and seed: (a) fine-tune on a sample of the training set, evaluate on all test items,
on items without a near-duplicate of a training item, and (b) fine-tune on an equally sized sample of the training items that have no near twin in the test set, evaluate on the SAME full test set.
Public data only. Prints 'BERT <json>' per dataset/seed."""
import argparse, io, json, re, sys, time, unicodedata, urllib.request
import numpy as np, pandas as pd, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/o"); ap.add_argument("--only", required=True); ap.add_argument("--seeds", default="1,2,3")
ap.add_argument("--train_n", type=int, default=4000); ap.add_argument("--test_n", type=int, default=2000); ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--maxlen", type=int, default=64)
ap.add_argument("--threads", type=int, default=6); ap.add_argument("--model", default="indobenchmark/indobert-base-p1"); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args(); torch.set_num_threads(a.threads)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
SPEC = {"intanm/indonesian-financial-topic-classification-dataset": ("text", "label", "test"), "KidzRizal/twitter-sentiment-analysis": ("original_text", "sentiment", "test"),
        "jakartaresearch/google-play-review": ("text", "label", "validation"), "jakartaresearch/indonews": ("text", "label", "validation")}
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "benchmark-audit"}), timeout=120).read()
def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).lower(); s = re.sub(r"https?://\S+", " url ", s); s = re.sub(r"@\w+", " @u ", s); s = re.sub(r"[^\w\s]", " ", s); return re.sub(r"\s+", " ", s).strip()
def load(did):
    info = json.loads(get("https://huggingface.co/api/datasets/%s" % did)); pq = json.loads(get("https://huggingface.co/api/datasets/%s/parquet" % did)); c = list(pq)[0]
    return {k: pd.concat([pd.read_parquet(io.BytesIO(get(u))) for u in v], ignore_index=True) for k, v in pq[c].items()}, info.get("sha")
def boot(yte, P, P2=None, mask=None, nb=400):
    r = np.random.RandomState(7); out = []
    for _ in range(nb):
        bi = r.randint(0, len(yte), len(yte))
        if P2 is not None: out.append(f1_score(yte[bi], P2[bi], average="macro") - f1_score(yte[bi], P[bi], average="macro"))
        else:
            kb = bi[mask[bi]]; out.append(f1_score(yte[kb], P[kb], average="macro") - f1_score(yte[bi], P[bi], average="macro"))
    return [float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
tok = AutoTokenizer.from_pretrained(a.model)
def fit_predict(Xtr, ytr, Xte, ncls, seed):
    torch.manual_seed(seed); rng = np.random.RandomState(seed); m = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=ncls)
    opt = torch.optim.AdamW(m.parameters(), 3e-5, weight_decay=0.01); n = len(Xtr); bs = 16; steps = a.epochs * ((n + bs - 1) // bs); sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, steps)
    m.train(); t0 = time.time(); it = 0
    for ep in range(a.epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; enc = tok([Xtr[j] for j in idx], truncation=True, max_length=a.maxlen, padding=True, return_tensors="pt")
            loss = m(**enc, labels=torch.tensor(ytr[idx])).loss; opt.zero_grad(); loss.backward(); opt.step(); sch.step(); it += 1
            if it % 50 == 0: print("  step %d/%d loss %.3f %.0fs" % (it, steps, loss.item(), time.time() - t0), flush=True)
    m.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(Xte), 64):
            enc = tok(Xte[i:i + 64], truncation=True, max_length=a.maxlen, padding=True, return_tensors="pt"); P.append(m(**enc).logits.argmax(-1).numpy())
    return np.concatenate(P)
res = []
for did in a.only.split(","):
    tc, lc, tsplit = SPEC[did]; sp, sha = load(did); tr, te = sp["train"], sp[tsplit]
    classes = sorted(set(tr[lc].astype(str))); cid = {c: i for i, c in enumerate(classes)}
    if len(te) > 6000: te = te.sample(6000, random_state=0)           # same subset as the baseline audit
    Ntr, Nte = [norm(x) for x in tr[tc]], [norm(x) for x in te[tc]]; ytr_all = np.array([cid[str(x)] for x in tr[lc]]); yte_all = np.array([cid.get(str(x), -1) for x in te[lc]])
    ok = yte_all >= 0; te_idx = np.random.RandomState(0).permutation(np.where(ok)[0])[:a.test_n]
    Xte = [str(te[tc].iloc[i]) for i in te_idx]; Nte_s = [Nte[i] for i in te_idx]; yte = yte_all[te_idx]
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=2, sublinear_tf=True, max_features=300000).fit(Ntr + Nte_s)
    A, B = cv.transform(Ntr), cv.transform(Nte_s); maxsim = np.zeros(len(Nte_s)); colmax = np.zeros(len(Ntr))
    for i in range(0, len(Nte_s), 500):
        S = (B[i:i + 500] @ A.T).toarray(); maxsim[i:i + 500] = S.max(1); colmax = np.maximum(colmax, S.max(0))
    near = maxsim >= 0.9; twin_free = np.where(colmax < 0.9)[0]
    print("DATASET", did, "test", len(yte), "near>=0.9 share %.3f" % near.mean(), "train twin-free", len(twin_free), "of", len(Ntr), flush=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        r = np.random.RandomState(seed); n = 80 if a.smoke else a.train_n
        s_full = r.permutation(len(Ntr))[:n]; s_free = r.permutation(twin_free)[:n]
        P = fit_predict([str(tr[tc].iloc[i]) for i in s_full], ytr_all[s_full], Xte, len(classes), seed)
        P2 = fit_predict([str(tr[tc].iloc[i]) for i in s_free], ytr_all[s_free], Xte, len(classes), seed)
        row = {"dataset": did, "revision": sha, "seed": seed, "model": a.model, "train_n": int(n), "test_n": int(len(yte)), "epochs": a.epochs, "maxlen": a.maxlen, "near_share": float(near.mean()), "n_near": int(near.sum()),
               "f1_all": float(f1_score(yte, P, average="macro")), "acc_all": float(accuracy_score(yte, P)), "f1_fixed_test_train_without_twins": float(f1_score(yte, P2, average="macro"))}
        if near.any() and (~near).sum() >= 50:
            row["f1_without_near"] = float(f1_score(yte[~near], P[~near], average="macro")); row["removal_delta_ci"] = boot(yte, P, mask=~near)
            row["acc_near_only"] = float(accuracy_score(yte[near], P[near]))
        row["fixed_test_delta_ci"] = boot(yte, P, P2=P2); print("BERT " + json.dumps(row), flush=True); res.append(row)
        json.dump(res, open(a.out + "/results.json", "w"))
