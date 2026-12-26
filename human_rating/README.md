# Human rating of candidate pairs

| File | Content |
|---|---|
| `PROTOCOL.md` | Protocol and round 2 addendum, both fixed before the corresponding sample was drawn (English translation) |
| `RATER_GUIDE.md` | Instructions given to the raters (English translation) |
| `sample_round1.csv`, `sample_round2.csv` | The 282 and 100 rated pairs as row numbers, with stratum and cosine, no text |
| `build_sample_round1.py`, `build_sample_round2.py`, `excl_r1.json` | Sampling scripts and the round 1 pairs excluded from round 2 |
| `round1_aggregate.json` | Round 1 agreement, shares by stratum with Wilson intervals, and controls |
| `ratings_round2.csv` | Round 2 answers of each rater to both questions, one row per pair |
| `analyse_round2.py`, `round2_results.json` | Script (needs numpy) that computes the round 2 numbers of the paper from the two CSV files, and its output |

Row numbers follow the convention in `clean_splits/README.md`. `dataset_labels_equal` is 1 when the two rows carry the same label in the dataset; raters did not see it. In the rating files the answers keep their Indonesian codes: SAMA (same), MIRIP (similar), BEDA (different), RAGU (unsure), YA (yes), TIDAK (no).

The two sheets of round 1 gave the same answer to the first question for all 282 pairs, so their independence could not be established. Round 1 agreement is not evidence of rater reliability. The two rounds are not pooled.

Raters are identified only as rater 1 and rater 2. Their free-text notes are not included because many quote or paraphrase the source texts. In round 2 the order of the pairs differed between the two sheets, but the A/B position of each pair was the same in both, which departs from item 3 of the protocol addendum.
