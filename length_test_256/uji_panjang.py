"""Length test: TyDiQA-ID NLI and IndoNews with 256 tokens and, for inference items, the tokenizer's own pair encoding.
Design: RANCANGAN.md (frozen before any run).

Seeds 1-3, the training and evaluation rows of the extension test, IndoBERT and XLM-R, two conditions (24 encoder fits), plus TF-IDF.
Outputs: hasil.json and prediksi.npz (row-level predictions, private). Resumable: finished fits are kept in ck/.
"""
import argparse, hashlib, importlib, importlib.metadata, json, os, pathlib, random, subprocess, sys, time, urllib.request
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np

PIN = '954b6f6e12f5d14a25494a8c19934eb286b07501'
SHA = {'validate.py': 'a5dda0c4555fcded9eab05e944735b8868ade4eec88defab9d59d06b868d03f9', 'specs.json': '38c7546cca1d52fe347be1abec94515331ad56a6ad7a822aa8500b266459bbbf'}
DATASETS = ('muhammadravi251001/tydiqaid-nli', 'jakartaresearch/indonews')
MODELS = {'indobert': ('indobenchmark/indobert-base-p1', '7270394e53843b37dbccc5788a0001bb2ce8f469'), 'xlmr': ('xlm-roberta-base', 'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089')}
SEEDS, MAX_LEN, N_TRAIN, NB, BOOT_SEED = (1, 2, 3), 256, 4000, 2000, 20261226


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def fit_encoder(X, y, Xte, nc, seed, src, rev, max_len=MAX_LEN):
    """X and Xte are lists of tuples with one or two fields."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); kw = {'revision': rev} if rev else {}
    tok = AutoTokenizer.from_pretrained(src, **kw)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); rng = np.random.RandomState(seed)
    model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=nc, dtype=torch.float32, **kw).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=.01)
    sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, 2 * ((len(X) + 15) // 16))
    enc = lambda rows: tok(*(list(c) for c in zip(*rows)), truncation=True, max_length=max_len, padding=True, return_tensors='pt').to(dev)
    model.train()
    for _ in range(2):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 16):
            ii = perm[i:i + 16]; opt.zero_grad()
            model(**enc([X[j] for j in ii]), labels=torch.tensor(y[ii], dtype=torch.long, device=dev)).loss.backward()
            opt.step(); sch.step()
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Xte), 64): out.append(model(**enc(Xte[i:i + 64])).logits.argmax(-1).cpu().numpy())
    del model, opt, sch
    if dev.type == 'cuda': torch.cuda.empty_cache()
    return np.concatenate(out)


def f1_conf(c):
    """Macro-F1 over the fixed class list; a class with no true and no predicted item scores 0."""
    tp = np.diagonal(c, axis1=-2, axis2=-1); d = c.sum(-1) + c.sum(-2)
    return np.divide(2 * tp, d, out=np.zeros(tp.shape), where=d != 0).mean(-1)


def f1(y, p, nc, w=None):
    return float(f1_conf(np.bincount(y * nc + p, weights=w, minlength=nc * nc).reshape(nc, nc).astype(float)))


def analyse(y, P, group, nc):
    """P[model][condition] is a (seed, item) array. Candidate clusters are resampled; seeds are fixed."""
    _, g = np.unique(group, return_inverse=True); G = g.max() + 1; rng = np.random.RandomState(BOOT_SEED)
    contrast = lambda m, w=None: [f1(y, b, nc, w) - f1(y, a, nc, w) for a, b in zip(P[m]['full'], P[m]['free'])]
    point = {m: contrast(m) for m in P}; draws = {m: np.empty(NB) for m in P}
    for k in range(NB):
        w = np.bincount(rng.randint(0, G, G), minlength=G)[g].astype(float)
        for m in P: draws[m][k] = np.mean(contrast(m, w))
    return {m: {'f1_full': [f1(y, p, nc) for p in P[m]['full']], 'f1_free': [f1(y, p, nc) for p in P[m]['free']], 'accuracy_full': [float((p == y).mean()) for p in P[m]['full']],
                'contrast': point[m], 'mean': float(np.mean(point[m])), 'ci95': [float(x) for x in np.percentile(draws[m], [2.5, 97.5])]} for m in P}


def run(v, s, data, out, models=MODELS, seeds=SEEDS, n_train=N_TRAIN):
    Ntr, Nte, ytr, y, ti = v.prep(s, data, True); near, twin, B = v.detector(Ntr, Nte); _, ne = v.groups(Nte, B); nc = int(ytr.max() + 1)
    tr, te = data['train'], data[s['split']]
    if len(te) > 6000: te = te.sample(6000, random_state=0)
    te = te.iloc[ti]; rows = lambda d: list(zip(*(d[c].astype(str) for c in s['cols']))); Xtr, Xte = rows(tr), rows(te)
    assert len(Xtr) == len(Ntr) and [v.norm(' [SEP] '.join(x)) for x in Xte] == Nte
    free = np.flatnonzero(~twin); name = s['id'].split('/')[-1]; ck = out / 'ck'; ck.mkdir(parents=True, exist_ok=True)
    print('DATA', name, len(Ntr), len(Nte), 'near', int(near.sum()), 'twins', int(twin.sum()), 'majority share', round(float(np.bincount(y).max() / len(y)), 4), flush=True)
    P = {m: {'full': [], 'free': []} for m in ('tfidf', *models)}; log = []
    for seed in seeds:
        r = np.random.RandomState(seed); idx = {'full': r.permutation(len(Ntr))[:n_train], 'free': r.permutation(free)[:n_train]}
        for m in P:
            for c, i in idx.items():
                cp = ck / f'{name}_{m}_{c}_{seed}.npz'; key = sha(i.astype('<i8')); t = time.time()
                if cp.exists():
                    with np.load(cp) as z: assert str(z['idx_sha']) == key; p = z['p']
                else:
                    p = v.fit(Ntr, ytr, Nte, i) if m == 'tfidf' else fit_encoder([Xtr[j] for j in i], ytr[i], Xte, nc, seed, *models[m])
                    np.savez_compressed(cp, p=p, idx_sha=key)
                P[m][c].append(p.astype(int)); share = float(np.bincount(p).max() / len(p))
                log.append(dict(model=m, condition=c, seed=seed, f1=f1(y, p.astype(int), nc), largest_predicted_share=share, idx_sha=key, seconds=round(time.time() - t, 1)))
                print('FIT', name, seed, c, m, round(log[-1]['f1'], 4), log[-1]['seconds'], 's', flush=True)
    res = {'dataset': s['id'], 'n_eval': len(y), 'n_near': int(near.sum()), 'n_twins': int(twin.sum()), 'groups': int(ne.max() + 1), 'class_counts_eval': np.bincount(y).tolist(), 'fits': log, 'results': analyse(y, P, ne, nc)}
    return res, {f'{name}_{m}_{c}': np.array(x) for m, d in P.items() for c, x in d.items()} | {f'{name}_y': y, f'{name}_group': ne, f'{name}_near': near}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/kaggle/working/uji_panjang'); a, _ = ap.parse_known_args()
    out = pathlib.Path(a.out); code = out / 'code'; code.mkdir(parents=True, exist_ok=True)
    for f, h in SHA.items():
        blob = urllib.request.urlopen(f'https://raw.githubusercontent.com/faried99/indonesian-benchmark-audit/{PIN}/code/{f}', timeout=60).read()
        if hashlib.sha256(blob).hexdigest() != h: raise SystemExit('Hash mismatch: ' + f)
        (code / f).write_bytes(blob)
    if importlib.metadata.version('scikit-learn') != '1.6.1': subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'scikit-learn==1.6.1'], check=True)
    sys.path.insert(0, str(code)); v = importlib.import_module('validate')
    import torch, transformers
    if not torch.cuda.is_available(): raise SystemExit('CUDA GPU required')
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False; torch.backends.cuda.matmul.allow_tf32 = False
    env = dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0), numpy=np.__version__, sklearn=v.sklearn.__version__, pandas=v.pd.__version__)
    print('ENV', env, flush=True); res = {'environment': env, 'max_length': MAX_LEN, 'models': MODELS, 'seeds': SEEDS, 'datasets': []}; arrays = {}
    for did in DATASETS:
        s = next(x for x in v.SPECS if x['id'] == did); data, hashes = v.load(s); r, z = run(v, s, data, out); r['file_sha256'] = hashes
        res['datasets'].append(r); arrays |= z; (out / 'hasil.json').write_text(json.dumps(res, indent=1))
        for m, x in r['results'].items(): print('RESULT', did, m, json.dumps({k: x[k] for k in ('f1_full', 'contrast', 'mean', 'ci95')}), flush=True)
    np.savez_compressed(out / 'prediksi.npz', **arrays); print('ALL_DONE', sum(len(r['fits']) for r in res['datasets']))


if __name__ == '__main__': main()
