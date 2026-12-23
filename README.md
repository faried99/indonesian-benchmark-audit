# Benchmark integrity in Indonesian NLP: code and Online Resource 1

Code and numerical evidence for the article *Benchmark integrity in Indonesian NLP: An empirical audit of 17 classification and inference datasets* (Faried Effendy, Universitas Airlangga; manuscript in preparation for Language Resources and Evaluation).

## What is here

- `online_resource_1/` numerical outputs behind the tables and figures: matched-index IndoBERT/TF-IDF aggregates and per-seed values, cluster-bootstrap results, matched-budget table, threshold sensitivity, fixed-label sensitivity, dataset revision manifest (full Hugging Face commit identifiers), Parquet file hashes, and the licence recheck of SNLI and its Indonesian translation. `summarise_results.py` regenerates the observed score contrasts from the CSV files.
- `code/` scripts used in the study. `validate.py` with `specs.json` refits the five pinned-revision TF-IDF analyses and the cluster bootstrap; `run_matched_bert.py` with `frozen_matched_manifest.json` reruns the nine matched-index IndoBERT/TF-IDF pairs (needs a CUDA GPU); `fixed_label_sensitivity.py` recomputes the fixed-label check; `historical/` keeps the original audit and control scripts as run, not as a fully reproducible historical environment.

## What is not here

No source dataset text is redistributed. The datasets are public on the Hugging Face hub and are fetched at the pinned revisions listed in `online_resource_1/dataset_revisions.csv`. Row indices are frozen and hashed in `frozen_matched_manifest.json`; per-item prediction arrays, model weights and the historical IndoBERT predictions are not included. `fixed_label_sensitivity.py` needs the archived prediction arrays, which are available from the corresponding author on request; its aggregate output is in `online_resource_1/fixed_label_sensitivity.csv`. There are no human ratings in this repository; the article reports no human validation.

## Running

    pip install -r code/requirements-followup.txt
    python code/validate.py            # five-dataset pinned refit and cluster bootstrap
    python code/run_matched_bert.py --help

Check each dataset's licence before reusing its text. SNLI-ID (`genta-tech/snli_indo`) is tagged CC BY 4.0 on the hub, but its card states that it is a translation of SNLI, which is CC BY-SA 4.0; treat CC BY-SA 4.0 as the applicable licence (see `online_resource_1/source_licence_recheck.csv`). This is a note on metadata, not legal advice.

## Licence

Code: MIT (see `LICENSE`). Numerical files in `online_resource_1/`: CC BY 4.0.

## Citation

Effendy, F. Benchmark integrity in Indonesian NLP: An empirical audit of 17 classification and inference datasets. Language Resources and Evaluation (manuscript in preparation).


## Additions (23 Dec 2026)

- `clean_splits/`: duplicate-clean training splits as **row numbers only** (no text). Rows index the pinned Hugging Face parquet files in `code/specs.json`, concatenated in sorted path order. Produced by `code/clean_split.py` with the audit's own detector (char_wb 4-5-gram TF-IDF, cosine >= 0.9). Twin and near counts equal the manuscript's.
- `online_resource_1/extension_gpu_*`: extension test on a free Kaggle T4 (5 datasets x seeds 1-3 x IndoBERT-p1 and XLM-R base, TF-IDF refit on the same indices; 2,000 test rows, 1,710 for TyDiQA-ID NLI). Reported as run, including failed fits (XLM-R Twitter seed 2; TyDiQA-ID NLI models near chance). Library versions differ from the CPU runs, so these numbers are not mixed with the main tables.
