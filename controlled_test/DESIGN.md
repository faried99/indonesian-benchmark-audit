# Design of the additional test: financial topic

English translation of `RANCANGAN.md`. The Indonesian file is the one that was frozen.

Frozen on 25 December 2026, before the script was run on the real data. Known when this design was written: the results of the earlier test (seeds 1 to 3, 2,000 evaluation rows) and the row counts of the audit. No result from seeds 11 to 30 was known.

## Question
On the financial-topic dataset, do IndoBERT and TF-IDF still respond differently to the removal of twins when the number of distinct texts and the class composition of the training data are the same?

**Hypothesis:** the difference in response (IndoBERT minus TF-IDF) is greater than zero, in the direction of the earlier test (+0.0333 [0.0089; 0.0576]). The test is read two-sided.

## Data and models
- The dataset, its revision, the twin detector (cosine 0.9) and the recipes of both models are those of the main test. IndoBERT uses the pinned revision (7270394e).
- 4,000 training rows per fit. Evaluation on **all 5,097 rows**, not on 2,000 as in the earlier test.
- 20 new seeds, 11 to 30. Seeds 1 to 3 are not used again.

## Two ways of drawing the training data
1. **Controlled (primary).** Both conditions use only distinct texts and share the same base rows. They differ only in the swapped rows: up to 352 twins are replaced by non-twins of the same class. The number 352 is the expected number of twin rows in 4,000 random rows (4,000 x 1,048 / 11,893). The number of rows, the number of distinct texts and the count of each class are therefore exactly equal. If a class runs out of replacements, that twin row is skipped, and the number actually swapped is reported.
2. **As in the earlier test (comparison).** Random draws from all rows and from the non-twin rows, without matching.

In total 160 fits: 20 seeds x 2 ways x 2 conditions x 2 models.

## Measures
- **Primary:** the mean over 20 seeds of the difference in macro-F1 response under the controlled scheme, on all 5,097 rows. Response = F1 without twins minus F1 with twins.
- **95% interval:** 2,000 bootstrap draws that resample seeds and candidate groups of evaluation texts together, the same draws for all models and conditions.
- **Secondary:** the response of each model under the controlled scheme, with 97.5% intervals because there are two tests.
- **Descriptive only:** the earlier scheme, the 3,097 evaluation rows never used for IndoBERT before, and the SD between seeds.

## Meaning of each outcome and what will be written

| 95% interval of the primary measure | Meaning | What the article will say |
|---|---|---|
| Entirely above zero | The difference holds | The difference on this dataset remains after the composition is matched, with its size. If the mean is below 0.01 it is called small |
| Entirely within -0.01 to +0.01 and containing zero | No meaningful difference | The earlier finding probably came from the sample or the seeds. The claim that the models respond differently is removed from the abstract and the conclusion |
| Contains zero but is wider than that | Inconclusive | The earlier finding is not confirmed. The claim is reduced to an initial observation and is not a main message |
| Entirely below zero | The direction is reversed | Reported as contradicting the earlier test, and the earlier claim is withdrawn |

The words "opposite directions" are used only if the 97.5% interval of IndoBERT lies entirely above zero and that of TF-IDF entirely below zero. If the finding weakens, the main message of the article rests on the audit of 17 datasets, the conflicting labels, the human rating and the clean splits.

## Rules
- All fits are reported. No seed is added, replaced or repeated because of its result. A fit is repeated only if the machine stops, and finished fits are not repeated.
- Failed fits (predictions with fewer than 3 classes) stay in the primary measure. The result without those seeds is reported separately.
- The results are not pooled with the earlier test, which remains reported.
- If the number of twins differs from the audit (839 evaluation rows, 1,048 training rows), this is checked and reported before the results are used.
- Changes to the design after this date are recorded below with their reason.

## Limits
The test concerns one dataset and one language model. Twins are defined by character similarity. Topic composition within a class is not matched, nor is text length. The 0.01 margin is our choice, not a standard threshold.

## Changes after freezing
None.
