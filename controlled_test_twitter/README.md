# Controlled test on the Twitter sentiment dataset

The test in `controlled_test/` repeated on `KidzRizal/twitter-sentiment-analysis`: 20 seeds (11 to 30), two sampling schemes, two conditions and two models, 160 fits scored on all 2,008 evaluation rows. The token limit is 128 instead of 64.

Primary result: the difference in macro-F1 response, IndoBERT minus TF-IDF, is +0.0031 with a 95% interval of [-0.0075, 0.0131]. Under the frozen rules this is inconclusive. Both models lose macro-F1 when the twins are removed (TF-IDF -0.0208, IndoBERT -0.0177).

| File | Content |
|---|---|
| `RANCANGAN.md` | The design as frozen before any fit, in Indonesian, except for two administrative sentences (see below) |
| `DESIGN.md` | English translation of the design |
| `uji_twitter.py` | The script as run (GPU needed) |
| `uji_coba.py` | Dry run of the script on synthetic text; needs `validate.py` and `specs.json` from `code/` in the same folder |
| `hasil.json` | All fits, the primary and secondary estimates, package versions and file hashes |
| `prediksi.npz` | Per-item predictions, no text |
| `machine_log.json` | Machine, package versions and number of fits for each part of the run |
| `accuracy_breakdown.txt` | Accuracy change for near-duplicate and other evaluation rows, with intervals; not part of the frozen design |

SHA-256 of the frozen files:

    2ba467508cbd08a0524b9622fbb3564b46516cf5fdf5f9b02f3b753f323dc881  RANCANGAN.md (original)
    ece304a90af5151034d1a0759874a3d923817c6df89e692b1b62e1e35601b6df  uji_twitter.py

The published `RANCANGAN.md` leaves out two administrative sentences on internal approval and GPU scheduling, so its hash differs from that of the original. Nothing else was changed.

The run was planned for Kaggle and moved to Google Colab before any result existed. All 160 fits ran on a Tesla T4 with the same package versions, in eight parts; finished fits were kept between parts, so `seconds` in `hasil.json` is near zero for fits loaded from an earlier part. PyTorch was 2.14.1, against 2.11.0 in the financial-topic test.

The arrays in `prediksi.npz` are described in `controlled_test/README.md`; there is no `early` array here.

    python controlled_test/accuracy_breakdown.py controlled_test_twitter/prediksi.npz
