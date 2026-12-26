# Controlled test on the financial-topic dataset

Does IndoBERT still respond differently from TF-IDF to the removal of training twins when the number of rows, the number of distinct texts and the class counts of the training sets are the same? Twenty new seeds (11 to 30), two sampling schemes, two conditions and two models give 160 fits, all scored on the 5,097 evaluation rows of `intanm/indonesian-financial-topic-classification-dataset`.

| File | Content |
|---|---|
| `RANCANGAN.md` | The design as frozen before any fit, in Indonesian |
| `DESIGN.md` | English translation of the design |
| `uji_topik_keuangan.py` | The script as run (GPU needed) |
| `uji_coba.py` | Dry run of the script on synthetic text |
| `hasil.json` | All fits, the primary and secondary estimates, package versions and file hashes |
| `prediksi.npz` | Per-item predictions, no text |
| `accuracy_breakdown.py`, `accuracy_breakdown.txt` | Accuracy change for near-duplicate and other evaluation rows, with intervals |

The Indonesian file names are kept because the script, the design and the results refer to one another by name and by hash. SHA-256 of the frozen files:

    7cdfd3d4a4cf12eb83aa2869647f3d2485a288592b26a1680064785a7e208bcf  RANCANGAN.md
    db8775d4b37767f5b792c018dae1e810698611457fbe0a70957d280c77aa0bc9  uji_topik_keuangan.py

## Arrays in `prediksi.npz`

`y` is the class index of each evaluation row, `group` its candidate group, `near` whether a training text has cosine 0.9 or above, and `early` whether the row was among the 2,000 rows scored in the earlier matched-index runs. The other arrays are named `<model>_<arm>` and have one row per seed, in the order 11 to 30, and one column per evaluation row. The arms are `ctrl_twin` and `ctrl_free` (matched composition, with and without twins) and `orig_full` and `orig_free` (random draws from the full pool and from the pool without twins).

    python controlled_test/accuracy_breakdown.py controlled_test/prediksi.npz
