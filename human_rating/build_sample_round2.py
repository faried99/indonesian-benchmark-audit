"""Sampling of candidate near-duplicate pairs for the human rating, round 2 (see the addendum in PROTOCOL.md, fixed before this run).
Population = the paper's full-budget TF-IDF populations (validate.prep, bert=False), detector = char_wb 4-5-gram TF-IDF cosine.
Each test item is paired with its nearest training item. No result of any model or label is used for sampling.
The printed payload contains source texts; keep it private. Run from a folder that also holds code/validate.py and code/specs.json."""
import sys, json, zlib, base64, hashlib
import numpy as np
sys.path.insert(0, '.')
import validate as v
from sklearn.feature_extraction.text import TfidfVectorizer
SEED = 20261224
EXCL = json.load(open("excl_r1.json")); EX_TE = {(d, a) for d, a, b in EXCL}; EX_PAIR = {(d, a, b) for d, a, b in EXCL}
STRATA = [('B70', .70, .80, 2), ('B80', .80, .90, 2), ('B90', .90, .95, 6), ('B95', .95, 9, 6)]
N_EXACT, N_NEG = 2, 2
DS = ['google-play-review', 'indonews', 'indonesian-financial-topic-classification-dataset', 'tydiqaid-nli', 'twitter-sentiment-analysis']
pairs, info = [], {}
for k, name in enumerate(DS):
    s = [x for x in v.SPECS if x['id'].endswith(name)][0]
    data, hashes = v.load(s)
    tr, te = data['train'], data[s['split']]
    lab = s['label']
    tr = tr[tr[lab].astype(str) != '-1']; te = te[te[lab].astype(str) != '-1']
    if len(tr) > 60000: tr = tr.sample(60000, random_state=0)
    if len(te) > 6000: te = te.sample(6000, random_state=0)
    cols = s['cols']
    Rtr = [[str(x) for x in tr[c]] for c in cols]; Rte = [[str(x) for x in te[c]] for c in cols]
    Ntr = [v.norm(x) for x in v.texts(tr, cols)]; Nte = [v.norm(x) for x in v.texts(te, cols)]
    assert len(Ntr) == s['ntr'] and len(Nte) == s['nte'], (name, len(Ntr), len(Nte))
    ltr = tr[lab].astype(str).tolist(); lte = te[lab].astype(str).tolist()
    cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(4, 5), min_df=2, sublinear_tf=True, max_features=300000).fit(Ntr + Nte)
    A, B = cv.transform(Ntr), cv.transform(Nte)
    nn = np.zeros(len(Nte), dtype=int); mx = np.zeros(len(Nte))
    for i in range(0, len(Nte), 200):
        S = (B[i:i + 200] @ A.T).toarray(); nn[i:i + 200] = S.argmax(1); mx[i:i + 200] = S.max(1)
    exact = np.array([Nte[i] == Ntr[nn[i]] for i in range(len(Nte))])
    n_near = int((mx >= .9).sum())
    info[name] = dict(ntr=len(Ntr), nte=len(Nte), n_near=n_near, old_near=s['old_near'], near_matches_paper=(n_near == s['old_near']),
                      n_exact=int(exact.sum()), file_sha256=hashes, pop={})
    rng = np.random.RandomState(SEED + k)
    def add(stratum, i, j, cos):
        pairs.append(dict(dataset=name, task=lab, stratum=stratum, cos=float(cos), te_row=int(i), tr_row=int(j),
                          A_te=[r[i] for r in Rte], B_tr=[r[j] for r in Rtr], label_te=lte[i], label_tr=ltr[j]))
    deficit = 0
    for sid, lo, hi, n in STRATA:
        pool = np.array([i for i in np.where((mx >= lo) & (mx < hi) & ~exact)[0] if (name, int(i)) not in EX_TE])
        info[name]['pop'][sid] = int(len(pool))
        take = n + (deficit if sid == 'B95' else 0)
        sel = rng.permutation(pool)[:take] if len(pool) else []
        if sid != 'B95': deficit += n - len(sel)
        for i in sel: add(sid, i, nn[i], mx[i])
        info[name].setdefault('taken', {})[sid] = int(len(sel))
    pool = np.array([i for i in np.where(exact)[0] if (name, int(i)) not in EX_TE]); info[name]['pop']['EXACT'] = int(len(pool))
    for i in rng.permutation(pool)[:N_EXACT]: add('EXACT', i, nn[i], mx[i])
    got = 0
    while got < N_NEG:
        i = int(rng.randint(len(Nte))); j = int(rng.randint(len(Ntr)))
        c = float((B[i] @ A[j].T).toarray()[0, 0])
        if c < .3 and (name, i) not in EX_TE: add('NEG', i, j, c); got += 1
    print('DONE', name, json.dumps({kk: info[name][kk] for kk in ('n_near', 'old_near', 'near_matches_paper', 'n_exact', 'pop', 'taken')}), flush=True)
rng = np.random.RandomState(SEED)
order = rng.permutation(len(pairs))
out = []
for n, o in enumerate(order, 1):
    p = pairs[o]; p['pair_id'] = 'R%03d' % n; p['swap'] = bool(rng.randint(2)); out.append(p)
payload = json.dumps(dict(seed=SEED, strata=[list(x) for x in STRATA], info=info, pairs=out), ensure_ascii=False)
print('N_PAIRS', len(out), 'SHA256', hashlib.sha256(payload.encode()).hexdigest())
b = base64.b64encode(zlib.compress(payload.encode(), 9)).decode()
print('ANNOT_BEGIN')
for i in range(0, len(b), 3000): print('A', b[i:i + 3000])
print('ANNOT_END')
