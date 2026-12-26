# Duplicate-clean training splits, as row numbers

One JSON file for each of the five follow-up datasets. No text is included. Row numbers start at 0 and refer to the Parquet files named in `file_sha256`, at the revision in `parquet_revision`, concatenated in sorted path order.

| Dataset | Training rows kept | Twins | Clean training rows | Evaluation rows | Near-duplicate evaluation rows |
|---|---|---|---|---|---|
| Google Play | 7,028 | 2,305 | 4,723 | 3,012 | 1,085 |
| IndoNews | 6,127 | 257 | 5,870 | 2,627 | 130 |
| Financial topic | 11,893 | 1,048 | 10,845 | 5,097 | 839 |
| TyDiQA-ID NLI | 9,694 | 1,192 | 8,502 | 1,710 | 610 |
| Twitter | 8,030 | 613 | 7,417 | 2,008 | 262 |

`train_rows_clean` holds the training rows without any row whose character 4-5-gram TF-IDF cosine with an evaluation text is 0.9 or above. `train_rows_twins` and `test_rows_near` list the flagged rows on each side. The threshold is lexical: a flagged row is a candidate, and paraphrases with little shared wording are not flagged.

To rebuild the files:

    PYTHONPATH=code python clean_splits/clean_split.py OUT_DIR
