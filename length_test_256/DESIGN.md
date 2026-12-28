# Design of the input-length test: 256 tokens

English translation of `RANCANGAN.md`. The Indonesian file is the one that was frozen.

Frozen on 26 December 2026, before the script was run on the real data. Already known: the results of the extension test at 64 tokens (Table 19 of the manuscript version of that date) and the number of texts that were cut.

## Questions
1. On TyDiQA-ID NLI, do the encoders stay near chance when the hypothesis is no longer cut off?
2. On TyDiQA-ID NLI and IndoNews, does the direction of the response to removing twins change compared with the 64-token test?

## Data and models
- TyDiQA-ID NLI and IndoNews, pinned revisions.
- The training rows (4,000) and evaluation rows (at most 2,000) are those of the extension test, seeds 1 to 3.
- IndoBERT and XLM-R at the revisions written in the script. TF-IDF is refitted on the same rows.
- Only the encoder input changes: a limit of 256 tokens, and premise and hypothesis are passed as a pair with the tokenizer's own separator. Learning rate, epochs and batch size are unchanged.
- 24 encoder fits: 2 datasets x 2 models x 3 seeds x 2 conditions. Estimated 2.5 to 3 GPU hours.

## Measures
- Macro-F1 and accuracy with the full training pool, per seed.
- Response: F1 without twins minus F1 with twins, per seed, mean, and a 95% interval from 2,000 bootstrap draws over groups of evaluation texts (seeds fixed).

## Meaning of each outcome

| Result | What the article will say |
|---|---|
| Mean macro-F1 on TyDiQA at 256 tokens exceeds 0.55 for an encoder | The 64-token result of that encoder is attributed to truncated input, and the 256-token response is the one discussed |
| It stays below 0.55 | Truncation is not the only cause, and the cell is still not interpreted |
| The response on IndoNews or TyDiQA changes sign, with an interval that excludes zero | Reported as a result that depends on the length limit |
| The response does not change sign, or the interval includes zero | Reported as it is, as a robustness check |

The 0.55 limit is our choice for a two-class task, not a standard threshold.

## Rules
- All fits are reported, including failed ones. No seed is added or replaced because of its result.
- The 64-token results stay visible and are not pooled with these.
- The length limit and the way texts are paired change together, so their effects are not separated. The IndoBERT revision is the pinned one, whereas the extension test used another.
- Financial topic and Google Play are not repeated because at most 3% of their items exceed 64 tokens. Twitter is also cut (19.5% for IndoBERT, 33.4% for XLM-R) but is left out to keep the GPU cost at about 3 hours. This is a limitation to be stated in the article.
- At 256 tokens, 5.8% to 7.0% of the TyDiQA items and 37% to 50% of the IndoNews items still exceed the limit. On TyDiQA the longest text, the premise, is cut first.
