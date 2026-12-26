"""Dry run on synthetic text with a tiny random BERT. Checks the machinery only; the numbers mean nothing."""
import json, pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np, validate as v, uji_topik_keuangan as u
from transformers import BertConfig, BertForPreTraining, BertTokenizerFast
r = np.random.RandomState(1); d = pathlib.Path(tempfile.mkdtemp())
W = [''.join(r.choice(list('abcdefghijklmnoprstu'), 6)) for _ in range(400)]
def item(c): return ' '.join(r.choice(W[c * 40:c * 40 + 60], 9))
ytr = r.randint(0, 5, 900); Xtr = [item(c) for c in ytr]; y = r.randint(0, 5, 260); Xte = [item(c) for c in y]
for i in range(60): Xte[i], y[i] = Xtr[i], ytr[i]
for i in range(20): Xtr[800 + i], ytr[800 + i] = Xtr[i], ytr[i]
(d / 'vocab.txt').write_text('\n'.join(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'] + sorted(set(W))))
BertTokenizerFast(str(d / 'vocab.txt')).save_pretrained(d)
BertForPreTraining(BertConfig(vocab_size=420, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)).save_pretrained(d)
u.N_TRAIN, u.N_SWAP, u.NB = 400, 30, 200
early = np.arange(260) < 100; out = d / 'out'
N = [v.norm(x) for x in Xtr]; M = [v.norm(x) for x in Xte]
a = u.run(v, N, Xtr, ytr, M, Xte, y, early, out, str(d), [11, 12, 13]); b = u.run(v, N, Xtr, ytr, M, Xte, y, early, out, str(d), [11, 12, 13])
assert a['primary'] == b['primary'] and len(a['fits']) == 24
from sklearn.metrics import f1_score
z = np.load(out / 'prediksi.npz')
assert abs(a['all_rows']['f1']['tfidf/ctrl_twin']['per_seed'][0] - f1_score(y, z['tfidf_ctrl_twin'][0], labels=range(5), average='macro', zero_division=0)) < 1e-12
for l in a['fits']:
    if l['arm'].startswith('ctrl'): assert l['distinct'] == 400 and l['twins_in_train'] == (30 if l['arm'] == 'ctrl_twin' else 0)
assert [u.verdict(c) for c in ([.001, .02], [-.02, -.001], [-.005, .009], [-.005, .02])] == ['A_supported', 'D_reversed', 'B_no_meaningful_difference', 'C_inconclusive']
print('SELFTEST_OK', a['primary']['mean'], a['verdict'])
