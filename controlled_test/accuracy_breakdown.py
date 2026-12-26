"""Joint bootstrap (seeds and candidate groups) for the accuracy breakdown of the controlled test. Usage: python accuracy_breakdown.py prediksi.npz"""
import sys
import numpy as np
z = np.load(sys.argv[1]); y, near = z['y'], z['near']; _, g = np.unique(z['group'], return_inverse=True); G = g.max() + 1
D = {m: (z[m + '_ctrl_free'] == y).astype(float) - (z[m + '_ctrl_twin'] == y) for m in ('tfidf', 'indobert')}; S = len(D['tfidf'])
rows = {'near': near, 'rest': ~near, 'all': np.ones(len(y), bool)}; draws = {(m, k): [] for m in D for k in rows}; r = np.random.RandomState(20261225)
for _ in range(2000):
    w = np.bincount(r.randint(0, G, G), minlength=G)[g]; s = r.randint(0, S, S)
    for m in D:
        x = D[m][s].mean(0) * w
        for k, q in rows.items(): draws[m, k].append(x[q].sum() / w[q].sum())
for (m, k), v in draws.items(): print(m, k, round(D[m][:, rows[k]].mean(), 4), np.percentile(v, [2.5, 97.5]).round(4))
