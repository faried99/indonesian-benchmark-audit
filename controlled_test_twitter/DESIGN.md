# Design of the second controlled test: Twitter

English translation of `RANCANGAN.md`. The Indonesian file is the one that was frozen.

Frozen on 26 December 2026, before the script was run on the real data.

Known when this design was written:
- The result of the controlled test on financial topic: difference +0.0393 [0.0258; 0.0534].
- The result of the earlier test on Twitter with 3 seeds, 64 tokens and unmatched composition: difference +0.0034 [-0.0106; 0.0173].
- 19.5% of the Twitter evaluation texts are longer than 64 tokens.

No result from seeds 11 to 30 on Twitter was known.

## Question
Is the difference in response between IndoBERT and TF-IDF to the removal of twins, seen on financial topic, also present on Twitter when the number of distinct texts and the class composition are matched?

No direction is expected, because the earlier test on Twitter showed no difference. The test is read two-sided.

## Data and models
- `KidzRizal/twitter-sentiment-analysis`, pinned revision, three classes. The twin detector (cosine 0.9) and the recipes of both models are those of the financial-topic test, with IndoBERT revision 7270394e.
- 4,000 training rows per fit. Evaluation on all 2,008 rows. Of these, 2,000 were used in the earlier test, so the seeds and the way of drawing the training data are new, not the evaluation items.
- 20 seeds, 11 to 30.
- **One difference from financial topic:** a limit of 128 tokens, not 64, so that fewer texts are cut. The script reports the share that is still cut.

## Two ways of drawing the training data
1. **Controlled (primary).** As on financial topic: shared base rows, and up to 305 twins swapped for non-twins of the same class. The number 305 is 4,000 x 613 / 8,030. The number actually swapped is reported.
2. **Without matching (comparison).**

In total 160 fits: 20 seeds x 2 ways x 2 conditions x 2 models.

## Measures
- **Primary:** the mean over 20 seeds of the difference in macro-F1 response (IndoBERT minus TF-IDF) under the controlled scheme. 95% interval from 2,000 bootstrap draws over seeds and groups of evaluation texts together.
- **Secondary:** the response of each model under the controlled scheme, 97.5% intervals.
- **Descriptive only:** the scheme without matching and the SD between seeds.

## Meaning of each outcome and what will be written

| 95% interval of the primary measure | What the article will say |
|---|---|
| Entirely above zero | A difference in the same direction is seen on two datasets, with its size. If the mean is below 0.01 it is called small |
| Entirely within -0.01 to +0.01 and containing zero | No difference is seen on Twitter, so the response of the models depends on the dataset |
| Contains zero but is wider than that | Inconclusive for Twitter. The claim stays limited to financial topic |
| Entirely below zero | The direction is reversed on Twitter, and the difference is not generalised |

Whatever the result, the test enters the article and the abstract is adjusted. The results of the two datasets are not pooled into one number, and two datasets are not enough to conclude how the two models behave in general.

## Rules
- All fits are reported. No seed is added, replaced or repeated because of its result. A fit is repeated only if the machine stops, and finished fits are not repeated.
- Failed fits (all predictions in one class) stay in the primary measure. The result without those seeds is reported separately.
- If the number of twins differs from the audit (262 evaluation rows, 613 training rows), this is checked before the results are used.
- The earlier test remains reported and is not pooled.

## Limits
Twins are defined by character similarity. Text length and topics within a class are not matched. Because the token limits differ, the sizes of the difference on the two datasets are not compared directly. The 0.01 margin is our choice.

## Changes after freezing
None.
