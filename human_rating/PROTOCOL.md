# Protocol of the human rating

English translation. Fixed on 23 December 2026, before the sample was drawn and before any rating existed.

Aim: to test whether candidate near-duplicate pairs (cosine of character 4-5-gram TF-IDF) are twins in meaning for their task, and whether the 0.9 threshold is reasonable. Ratings come only from people (two raters from the research team); no AI fills in or takes part in the rating.

## Population and detector
The population is the five full evaluation sets of the TF-IDF analysis: Google Play, IndoNews, financial topic, TyDiQA-ID NLI and Twitter (filter, subsample with `random_state=0`, pinned revisions, as in `code/validate.py`). Each evaluation item is paired with its nearest training item (highest cosine). The detector is the one in the article. The sample is accepted only if the number of items with cosine 0.9 or above equals the number in the article for each dataset.

## Sample (300 pairs, 60 per dataset, seed 20261223)

| Stratum | Content | Per dataset |
|---|---|---|
| B95 | cosine >= 0.95, normalised texts not identical | 16 |
| B90 | 0.90 <= cosine < 0.95 | 16 |
| B80 | 0.80 <= cosine < 0.90 | 8 |
| B70 | 0.70 <= cosine < 0.80 | 8 |
| EXACT | identical normalised texts (positive control) | 6 |
| NEG | random evaluation and training item, cosine < 0.3 (negative control) | 6 |

Random draws without replacement within a stratum. If a stratum has fewer pairs than its quota, all are taken and the shortfall is reported. The order of pairs and the A/B position are random, and the order differs between raters. Similarity scores, strata and dataset labels are NOT shown to the raters.

*Note added after sampling:* TyDiQA-ID NLI had 0 of 8 pairs in B70, 2 of 8 in B80 and 12 of 16 in B90, so 282 pairs were rated.

## Questions
Q1 (required): the relation between A and B for the dataset's task: **SAME**, **SIMILAR**, **DIFFERENT** or **UNSURE**. Q2 (required): "If the task label of B is known, is the label of A certainly the same?" **YES / NO / UNSURE**. Notes are optional. See `RATER_GUIDE.md`. Raters work alone and do not discuss before handing in their files.

## Analysis
1. Agreement: percentage agreement and Cohen's kappa for Q1 (four categories, and SAME versus not SAME), and Gwet's AC1, with 95% intervals from a bootstrap over pairs. Kappa >= 0.6 is considered adequate; below that we report the value and state that the rating is not reliable.
2. Consensus label: the shared answer when both raters agree; otherwise the raters discuss, and the first author decides if they still differ. Ratings before discussion are kept and used for agreement.
3. Candidate precision: the share of pairs with consensus SAME, by stratum and dataset, with Wilson 95% intervals. Pooled precision (B90 and B95) is weighted by the population size of each stratum. "SAME or SIMILAR" is also reported.
4. Controls: EXACT should be close to SAME and NEG close to DIFFERENT. Below 90% the rating is declared problematic and reported.
5. Threshold behaviour: share of SAME per cosine band. No claim is made about recall.
6. Relation to scores: precision per dataset is compared descriptively with the score contrasts, without a hypothesis test (five data points).
7. Q2: share of SAME and not-SAME pairs whose dataset labels are in fact equal, computed after the rating is complete.

## Rules on claims
- Results are reported as they are, including low precision. If candidate precision for a dataset is below 50%, "twin" or "near-duplicate" is replaced by "lexical neighbour" for that dataset, and its score contrast is described as a response to lexical neighbours.
- The sample and the ratings are not used to choose datasets, thresholds or contrasts again.
- Source texts and rater identities do not enter the public repository. Only pair identifiers (row numbers), strata, cosines and aggregate or anonymous ratings ("Rater 1/2") are released.

# Addendum: round 2

Fixed on 23 December 2026 (UTC), before the round 2 sample was drawn.

**Reason.** The two sheets of round 1 came back with identical Q1 answers for 282 of 282 pairs and the same Q2 answer for 281 of 282, with notes of the same content. The independence of the two ratings cannot be established from the files.

**Unchanged.** Population, detector, strata, questions, analysis and rules on claims.

**Changed.**
1. New sample, seed 20261224. No pair from round 1 may appear again.
2. 100 pairs, 20 per dataset: B70 2, B80 2, B90 6, B95 6, EXACT 2, NEG 2. A shortfall in a stratum moves to B95 of the same dataset and is recorded.
3. Order and A/B position differ for each sheet (seeds 301 and 302).
4. Short instructions: rate alone, no discussion, no AI, notes only when unsure.
5. Round 2 is reported whatever the agreement, together with round 1. The two rounds are not pooled into one estimate of agreement. Candidate precision is taken from round 2 alone if its two sheets are not identical. If round 2 agreement is also very high, no claim about reliability is made from either round.
