# Input-length test: 256 tokens

TyDiQA-ID NLI and IndoNews from the extension test, rerun with a limit of 256 tokens instead of 64: seeds 1 to 3, IndoBERT and XLM-R (24 encoder fits), with TF-IDF refitted on the same rows (12 fits).

Full F1 is the mean macro-F1 with the full training pool. The contrast is twin-free minus full training pool, averaged over three seeds. The intervals resample groups of evaluation texts with the seeds fixed, so they do not cover variation between seeds.

| Dataset | Model | Full F1 | Contrast | 95% interval |
|---|---|---:|---:|---:|
| tydiqaid-nli | tfidf | 0.571 | -0.0097 | [-0.0173, -0.0023] |
| tydiqaid-nli | indobert | 0.767 | -0.0077 | [-0.0149, -0.0004] |
| tydiqaid-nli | xlmr | 0.947 | -0.0251 | [-0.0314, -0.0192] |
| indonews | tfidf | 0.910 | -0.0095 | [-0.0380, +0.0097] |
| indonews | indobert | 0.935 | -0.0178 | [-0.0456, +0.0006] |
| indonews | xlmr | 0.933 | -0.0184 | [-0.0459, +0.0001] |

At 64 tokens the encoders were near chance on TyDiQA-ID NLI (0.429 and 0.333). Under the frozen rules that is attributed to truncated input. The XLM-R contrast on this dataset comes almost entirely from seed 3.

| File | Content |
|---|---|
| `RANCANGAN.md` | The design as frozen before any fit, in Indonesian, except for one administrative sentence (see below) |
| `DESIGN.md` | English translation of the design |
| `uji_panjang.py` | The script as run (GPU needed) |
| `hasil.json` | All 36 fits, the estimates, package versions and file hashes |
| `machine_log.json` | Machine, package versions and fits for each part of the run |

SHA-256 of the frozen files:

    b82c87160518fed90f131196928d8e64a6e9af0889b96b60a309a0762c933427  RANCANGAN.md (original)
    9f74753f77fd3d2c9a7abbf646485832611cf9e4c7a73440636c4a75deae8558  uji_panjang.py

The published `RANCANGAN.md` leaves out one administrative sentence on GPU scheduling, so its hash differs from that of the original.

The run was planned for Kaggle and moved to Google Colab before any result existed. It ran in six parts over two sessions on a Tesla T4 with the same package versions. The first session ended before the last part (IndoNews, seed 3) had been saved, so that part was run again in full; the five fits already logged gave the same scores to four decimals. Finished fits were kept between parts, so `seconds` in `hasil.json` is near zero for fits loaded from an earlier part.

Per-item predictions are not included; they are available from the corresponding author on request.
