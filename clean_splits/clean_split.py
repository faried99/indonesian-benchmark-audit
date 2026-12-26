"""Duplicate-clean train split as ROW NUMBERS only (no text is written or redistributed).
Row numbers refer to the pinned Hugging Face parquet files named in specs.json / online_resource_1/followup_parquet_hashes.csv,
concatenated in sorted path order (0-based, the order validate.load returns).
For each dataset: train rows kept after the audit's own label filter and 60,000-row cap, train rows flagged as twins of a
test item (char_wb 4-5-gram TF-IDF cosine >= 0.9), the clean train rows (kept minus twins), and test rows flagged near.
Usage: python clean_split.py OUT_DIR [dataset_id ...]"""
import sys, json, pathlib, hashlib
import numpy as np
import validate as v
def h(a): return hashlib.sha256(np.asarray(a).astype('<i8').tobytes()).hexdigest()
def build(s):
    data, hashes = v.load(s)
    tr = data['train']; te = data[s['split']]
    tr = tr[tr[s['label']].astype(str) != '-1']; te = te[te[s['label']].astype(str) != '-1']
    if len(tr) > 60000: tr = tr.sample(60000, random_state=0)
    if len(te) > 6000: te = te.sample(6000, random_state=0)
    Ntr, Nte, ytr, yte, _ = v.prep(s, data)
    assert len(Ntr) == len(tr) and len(Nte) == len(te)
    near, twin, _ = v.detector(Ntr, Nte)
    tr_rows = tr.index.to_numpy(); te_rows = te.index.to_numpy()
    clean = tr_rows[~twin]
    return {'dataset': s['id'], 'parquet_revision': s['rev']['parquet_branch_sha'], 'file_sha256': hashes,
            'detector': 'char_wb(4,5) TF-IDF cosine>=0.9 fitted on train+test', 'n_train_kept': int(len(tr_rows)), 'n_twins': int(twin.sum()),
            'n_clean_train': int(len(clean)), 'n_test': int(len(te_rows)), 'n_test_near': int(near.sum()),
            'train_rows_kept': tr_rows.tolist(), 'train_rows_twins': tr_rows[twin].tolist(), 'train_rows_clean': clean.tolist(),
            'test_rows': te_rows.tolist(), 'test_rows_near': te_rows[near].tolist(),
            'sha256': {'train_rows_clean': h(clean), 'train_rows_twins': h(tr_rows[twin]), 'test_rows_near': h(te_rows[near])}}
if __name__ == '__main__':
    out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    want = set(sys.argv[2:])
    for s in v.SPECS:
        if want and s['id'] not in want: continue
        r = build(s); name = s['id'].split('/')[-1]
        (out / (name + '_clean_rows.json')).write_text(json.dumps(r))
        print('CLEAN', s['id'], r['n_train_kept'], r['n_twins'], r['n_clean_train'], r['n_test_near'], r['sha256'], flush=True)
