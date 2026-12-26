# Human rating of candidate pairs

| File | Content |
|---|---|
| `PROTOCOL.md` | Protocol and round 2 addendum, both fixed before the corresponding sample was drawn (English translation) |
| `RATER_GUIDE.md` | Instructions given to the raters (English translation) |
| `sample_round1.csv`, `sample_round2.csv` | The 282 and 100 rated pairs as row numbers, with stratum and cosine, no text |
| `build_sample_round1.py`, `build_sample_round2.py`, `excl_r1.json` | Sampling scripts and the round 1 pairs excluded from round 2 |
| `round1_aggregate.json` | Round 1 agreement, shares by stratum with Wilson intervals, and controls |

Row numbers follow the convention in `clean_splits/README.md`. `dataset_labels_equal` is 1 when the two rows carry the same label in the dataset; raters did not see it. In `round1_aggregate.json` the answers keep their Indonesian codes: SAMA (same), MIRIP (similar), BEDA (different), RAGU (unsure), YA (yes), TIDAK (no).

The two sheets of round 1 gave the same answer to the first question for all 282 pairs, so their independence could not be established. Round 1 agreement is not evidence of rater reliability. The two rounds are not pooled.
