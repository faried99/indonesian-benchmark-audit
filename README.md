# Benchmark integrity in Indonesian NLP: code and Online Resource 1

Code and numerical evidence for the article *Benchmark integrity in Indonesian NLP: An empirical audit of 17 classification and inference datasets* (manuscript in preparation; corresponding author Faried Effendy, Universitas Airlangga).

## What is here

- `online_resource_1/` numerical outputs behind the tables and figures: matched-index IndoBERT/TF-IDF aggregates and per-seed values, cluster-bootstrap results, matched-budget table, threshold sensitivity, fixed-label sensitivity, dataset revision manifest (full Hugging Face commit identifiers), Parquet file hashes, and the licence recheck of SNLI and its Indonesian translation. `summarise_results.py` regenerates the observed score contrasts from the CSV files.
- `code/` scripts used in the study. `validate.py` with `specs.json` refits the five pinned-revision TF-IDF analyses and the cluster bootstrap; `run_matched_bert.py` with `frozen_matched_manifest.json` reruns the nine matched-index IndoBERT/TF-IDF pairs (needs a CUDA GPU); `fixed_label_sensitivity.py` recomputes the fixed-label check; `historical/` keeps the original audit and control scripts as run, not as a fully reproducible historical environment.
- `online_resource_1/audit_numbers_per_dataset.csv` per-dataset overlap, duplication and conflict counts for the 17 datasets: Table 3 except the shares at cosine 0.95 and 0.99, and the row shares and group counts of Table 5. `online_resource_1/matched_size_control.csv` the matched-size removal control behind Table 8, for the 15 datasets with training twins.
- `online_resource_1/extension_gpu_*` the extension test: five datasets, seeds 1 to 3, IndoBERT and XLM-R with TF-IDF refitted on the same rows. Reported as run, including failed fits (XLM-R on Twitter, seed 2) and near-chance fits (TyDiQA-ID NLI, see `length_test_256/`).
- `controlled_test/` the controlled-composition test on financial topic: frozen design, script, all 160 fits and per-item predictions.
- `controlled_test_twitter/` the same test on Twitter, with a limit of 128 tokens.
- `length_test_256/` IndoNews and TyDiQA-ID NLI from the extension test rerun with 256 tokens: frozen design, script and all 36 fits.
- `clean_splits/` duplicate-clean training splits for the five follow-up datasets, as row numbers.
- `data_checks/` counts of truncated and empty texts, candidate-group sizes and related checks.
- `human_rating/` protocol, rater guide, sampled pairs as row numbers, round 1 aggregates, and the round 2 ratings with their analysis script.

## What is not here

No source dataset text is redistributed. The datasets are public on the Hugging Face hub and are fetched at the pinned revisions listed in `online_resource_1/dataset_revisions.csv`. Row indices are frozen and hashed in `frozen_matched_manifest.json`; model weights, the per-item predictions of the matched-index runs and the historical IndoBERT predictions are not included. Per-item predictions are included for the two controlled tests only. `fixed_label_sensitivity.py` needs the archived prediction arrays, which are available from the corresponding author on request; its aggregate output is in `online_resource_1/fixed_label_sensitivity.csv`. The individual human ratings are included for round 2 only.

## Running

    pip install -r code/requirements-followup.txt
    python code/validate.py            # five-dataset pinned refit and cluster bootstrap
    python code/run_matched_bert.py --help

The three GPU test scripts (`controlled_test/uji_topik_keuangan.py`, `controlled_test_twitter/uji_twitter.py` and `length_test_256/uji_panjang.py`) download `validate.py` and `specs.json` from commit `954b6f6e` of this repository, which is no longer part of a branch. If that download fails, set `PIN` in the script to `c5a4a6b8a1ff4322c5028afe9e3ce4c177a23bcb`. The two files there, and those in `code/`, are identical, and the scripts check their SHA-256 before use. The scripts themselves are kept as run.

Check each dataset's licence before reusing its text. SNLI-ID (`genta-tech/snli_indo`) is tagged CC BY 4.0 on the hub, but its card states that it is a translation of SNLI, which is CC BY-SA 4.0; treat CC BY-SA 4.0 as the applicable licence (see `online_resource_1/source_licence_recheck.csv`). This is a note on metadata, not legal advice.

## Licence

Code: MIT (see `LICENSE`). Numerical files in `online_resource_1/`, `controlled_test/`, `controlled_test_twitter/`, `length_test_256/`, `clean_splits/`, `data_checks/` and `human_rating/`, and the documentation there: CC BY 4.0. The class indices in the two `prediksi.npz` files come from the source datasets, whose own licences apply to them (the Twitter dataset is tagged CC BY-NC-SA 4.0).

## Citation

Effendy, F. Benchmark integrity in Indonesian NLP: An empirical audit of 17 classification and inference datasets. Manuscript in preparation.
