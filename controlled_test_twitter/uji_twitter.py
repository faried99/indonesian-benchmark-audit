"""Controlled-composition test on the Twitter sentiment dataset. Design: RANCANGAN.md (frozen before any run).

20 seeds (11-30), two sampling designs, two pipelines (TF-IDF + LR, IndoBERT), all 2,008 evaluation rows.
Outputs: hasil.json (all fits, primary and secondary estimates) and prediksi.npz (row-level predictions, private).
Resumable: finished fits are kept in ck/ and are not refitted.
"""
import argparse, hashlib, importlib, importlib.metadata, json, os, pathlib, random, subprocess, sys, time, urllib.request
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np

PIN = '954b6f6e12f5d14a25494a8c19934eb286b07501'
SHA = {'validate.py': 'a5dda0c4555fcded9eab05e944735b8868ade4eec88defab9d59d06b868d03f9', 'specs.json': '38c7546cca1d52fe347be1abec94515331ad56a6ad7a822aa8500b266459bbbf'}
DATASET = 'KidzRizal/twitter-sentiment-analysis'
MODEL, REV = 'indobenchmark/indobert-base-p1', '7270394e53843b37dbccc5788a0001bb2ce8f469'
SEEDS = list(range(11, 31))
N_TRAIN, N_SWAP, NB, BOOT_SEED, MARGIN, MAX_LEN = 4000, 305, 2000, 20261226, 0.01, 128
ARMS = ('ctrl_twin', 'ctrl_free', 'orig_full', 'orig_free')


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def controlled(Ntr, ytr, twin, seed):
    """Two 4,000-row sets of distinct texts sharing one base; they differ only in the swapped rows,
    which have identical class counts."""
    r = np.random.RandomState(seed)
    _, first = np.unique(np.asarray(Ntr, dtype=object).astype(str), return_index=True)
    uniq = np.zeros(len(Ntr), bool); uniq[first] = True
    tw = r.permutation(np.flatnonzero(uniq & twin)); fr = r.permutation(np.flatnonzero(uniq & ~twin))
    left = {c: list(fr[ytr[fr] == c]) for c in np.unique(ytr)}
    swap_t, swap_f = [], []
    for i in tw:
        if len(swap_t) == N_SWAP: break
        c = ytr[i]
        if len(left[c]) > 1:
            swap_t.append(i); swap_f.append(left[c].pop())
    rest = np.setdiff1d(fr, swap_f)
    base = r.permutation(rest)[:N_TRAIN - len(swap_t)]
    order = r.permutation(N_TRAIN)
    a = np.concatenate([swap_t, base]).astype(int); b = np.concatenate([swap_f, base]).astype(int)
    assert len(set(a)) == len(set(b)) == N_TRAIN and not twin[b].any() and twin[a].sum() == len(swap_t)
    assert (np.bincount(ytr[a], minlength=ytr.max() + 1) == np.bincount(ytr[b], minlength=ytr.max() + 1)).all()
    assert len({Ntr[i] for i in a}) == len({Ntr[i] for i in b}) == N_TRAIN
    return a[order], b[order], len(swap_t)


def original(n, twin, seed):
    r = np.random.RandomState(seed)
    return r.permutation(n)[:N_TRAIN], r.permutation(np.flatnonzero(~twin))[:N_TRAIN]


def fit_bert(X, y, Xte, nc, seed, model_src):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    kw = {} if os.path.isdir(model_src) else {'revision': REV}
    tok = AutoTokenizer.from_pretrained(model_src, **kw)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); rng = np.random.RandomState(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_src, num_labels=nc, dtype=torch.float32, **kw).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=.01)
    sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, 2 * ((len(X) + 15) // 16))
    enc = lambda t: tok(t, truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(dev)
    model.train()
    for _ in range(2):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 16):
            ii = perm[i:i + 16]
            opt.zero_grad()
            model(**enc([X[j] for j in ii]), labels=torch.tensor(y[ii], dtype=torch.long, device=dev)).loss.backward()
            opt.step(); sch.step()
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Xte), 64):
            out.append(model(**enc(Xte[i:i + 64])).logits.argmax(-1).cpu().numpy())
    del model, opt, sch
    if dev.type == 'cuda': torch.cuda.empty_cache()
    return np.concatenate(out)


def f1_conf(c):
    """Macro-F1 over the fixed class list; a class with no true and no predicted item scores 0."""
    tp = np.diagonal(c, axis1=-2, axis2=-1); d = c.sum(-1) + c.sum(-2)
    return np.divide(2 * tp, d, out=np.zeros(tp.shape), where=d != 0).mean(-1)


def analyse(y, P, group, nc, seeds, keep=None):
    """P[model][arm] is a (seed, item) array. Joint bootstrap over seeds and candidate clusters."""
    keep = np.ones(len(y), bool) if keep is None else keep
    y = y[keep]; _, g = np.unique(group[keep], return_inverse=True); G = g.max() + 1; S = len(seeds)
    cell, point = {}, {}
    f1 = lambda k, w: f1_conf(np.bincount(k, weights=w, minlength=S * nc * nc).reshape(S, nc, nc))
    for m in P:
        for a in ARMS:
            cell[m, a] = (np.arange(S)[:, None] * nc * nc + y * nc + P[m][a][:, keep]).ravel()
            point[m, a] = f1(cell[m, a], None)
    rng = np.random.RandomState(BOOT_SEED); draws = {k: np.empty(NB) for k in cell}
    for b in range(NB):
        w = np.tile(np.bincount(rng.randint(0, G, G), minlength=G)[g].astype(float), S); si = rng.randint(0, S, S)
        for k in cell: draws[k][b] = f1(cell[k], w)[si].mean()
    res = {}
    for d, (t, f) in {'controlled': ('ctrl_twin', 'ctrl_free'), 'original': ('orig_full', 'orig_free')}.items():
        ds = {m: point[m, f] - point[m, t] for m in P}; db = {m: draws[m, f] - draws[m, t] for m in P}
        ds['difference'] = ds['indobert'] - ds['tfidf']; db['difference'] = db['indobert'] - db['tfidf']
        res[d] = {k: {'mean': float(ds[k].mean()), 'sd_seeds': float(ds[k].std(ddof=1)), 'positive_seeds': int((ds[k] > 0).sum()),
                      'ci95': [float(x) for x in np.percentile(db[k], [2.5, 97.5])],
                      'ci97_5': [float(x) for x in np.percentile(db[k], [1.25, 98.75])], 'per_seed': ds[k].tolist()} for k in ds}
    res['f1'] = {f'{m}/{a}': {'mean': float(v.mean()), 'sd': float(v.std(ddof=1)), 'per_seed': v.tolist()} for (m, a), v in point.items()}
    res['n_items'], res['n_groups'] = int(keep.sum()), int(G)
    return res


def verdict(ci):
    lo, hi = ci
    if lo > 0: return 'A_supported'
    if hi < 0: return 'D_reversed'
    if -MARGIN < lo and hi < MARGIN: return 'B_no_meaningful_difference'
    return 'C_inconclusive'


def run(v, Ntr, Xtr, ytr, Nte, Xte, y, out, model_src, seeds):
    nc = int(ytr.max() + 1); near, twin, B = v.detector(Ntr, Nte); _, ne = v.groups(Nte, B)
    print('DATA ntr', len(Ntr), 'nte', len(Nte), 'near', int(near.sum()), 'twins', int(twin.sum()), 'classes', nc, flush=True)
    ck = out / 'ck'; ck.mkdir(parents=True, exist_ok=True)
    P = {m: {a: [] for a in ARMS} for m in ('tfidf', 'indobert')}; log = []
    for seed in seeds:
        a, b, k = controlled(Ntr, ytr, twin, seed); f, q = original(len(Ntr), twin, seed)
        for arm, idx in zip(ARMS, (a, b, f, q)):
            for m in P:
                cp = ck / f'{m}_{arm}_{seed}.npz'; key = sha(idx.astype('<i8')); t = time.time()
                if cp.exists():
                    with np.load(cp) as z: assert str(z['idx_sha']) == key; p = z['p']
                else:
                    p = v.fit(Ntr, ytr, Nte, idx) if m == 'tfidf' else fit_bert([Xtr[i] for i in idx], ytr[idx], Xte, nc, seed, model_src)
                    np.savez_compressed(cp, p=p, idx_sha=key)
                P[m][arm].append(p.astype(int))
                f1 = float(f1_conf(np.bincount(y * nc + p, minlength=nc * nc).reshape(1, nc, nc).astype(float))[0])
                log.append(dict(model=m, arm=arm, seed=seed, f1=f1, swapped=k, distinct=len({Ntr[i] for i in idx}),
                                twins_in_train=int(twin[idx].sum()), classes_in_train=int(len(set(ytr[idx]))),
                                collapsed=bool(len(set(p.tolist())) < 2), idx_sha=key, seconds=round(time.time() - t, 1)))
                print('FIT', seed, arm, m, round(f1, 4), log[-1]['seconds'], 's', flush=True)
    P = {m: {a: np.array(x) for a, x in d.items()} for m, d in P.items()}
    res = {'dataset': DATASET, 'model': MODEL, 'model_revision': REV, 'seeds': list(seeds), 'n_near': int(near.sum()), 'n_twins': int(twin.sum()),
           'fits': log, 'max_length': MAX_LEN, 'all_rows': analyse(y, P, ne, nc, seeds)}
    bad = sorted({l['seed'] for l in log if l['collapsed']}); res['seeds_with_collapsed_fit'] = bad
    ok = [i for i, s in enumerate(seeds) if s not in bad]
    if bad and len(ok) > 2:
        res['without_collapsed_seeds'] = analyse(y, {m: {a: x[ok] for a, x in d.items()} for m, d in P.items()}, ne, nc, [seeds[i] for i in ok])
    res['primary'] = res['all_rows']['controlled']['difference']; res['verdict'] = verdict(res['primary']['ci95'])
    np.savez_compressed(out / 'prediksi.npz', y=y, group=ne, near=near, **{f'{m}_{a}': x for m, d in P.items() for a, x in d.items()})
    res['prediksi_sha256'] = hashlib.sha256((out / 'prediksi.npz').read_bytes()).hexdigest()
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/kaggle/working/uji_twitter'); a, _ = ap.parse_known_args()
    out = pathlib.Path(a.out); code = out / 'code'; code.mkdir(parents=True, exist_ok=True)
    for f, h in SHA.items():
        blob = urllib.request.urlopen(f'https://raw.githubusercontent.com/faried99/indonesian-benchmark-audit/{PIN}/code/{f}', timeout=60).read()
        if hashlib.sha256(blob).hexdigest() != h: raise SystemExit('Hash mismatch: ' + f)
        (code / f).write_bytes(blob)
    if importlib.metadata.version('scikit-learn') != '1.6.1':
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'scikit-learn==1.6.1'], check=True)
    sys.path.insert(0, str(code)); v = importlib.import_module('validate')
    import torch, transformers
    if not torch.cuda.is_available(): raise SystemExit('CUDA GPU required')
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False; torch.backends.cuda.matmul.allow_tf32 = False
    env = dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
               numpy=np.__version__, sklearn=v.sklearn.__version__, pandas=v.pd.__version__)
    print('ENV', env, flush=True)
    s = next(x for x in v.SPECS if x['id'] == DATASET); data, hashes = v.load(s)
    Ntr, Nte, ytr, y, _ = v.prep(s, data); tr, te = data['train'], data[s['split']]
    if (len(Ntr), len(Nte)) != (len(tr), len(te)) or (len(tr), len(te)) != (s['ntr'], s['nte']): raise SystemExit('Row count mismatch')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV); lens = [np.array([len(i) for i in tok(v.texts(d, s['cols']))['input_ids']]) for d in (tr, te)]
    cut = {f'{n}_over_{k}': float((l > k).mean()) for n, l in zip(('train', 'eval'), lens) for k in (64, MAX_LEN)}; print('LENGTH', cut, flush=True)
    res = run(v, Ntr, v.texts(tr, s['cols']), ytr, Nte, v.texts(te, s['cols']), y, out, MODEL, SEEDS)
    if res['n_near'] != s['old_near'] or res['n_twins'] != s['old_twins']: res['WARNING'] = 'overlap counts differ from the archived audit'
    res['environment'], res['file_sha256'], res['share_over_limit'] = env, hashes, cut
    (out / 'hasil.json').write_text(json.dumps(res, indent=1))
    print('PRIMARY', json.dumps({k: res['primary'][k] for k in ('mean', 'sd_seeds', 'ci95')}), res['verdict'], flush=True); print('ALL_DONE', len(res['fits']))


if __name__ == '__main__': main()
