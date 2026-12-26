# Rater guide

English translation of the one-page guide given to the raters.

You will rate 282 pairs of texts from public Indonesian datasets (reviews, news, tweets, premise-hypothesis pairs). Expected time: 1.5 to 2 hours; you may split the work. Work **alone**, without discussing with the other rater before the files are handed in, and do not use AI to fill in or help with the ratings. The texts come from public data and may contain offensive language or account names; do not circulate them.

Each row has a Text A, a Text B and the dataset's task. You are not told which item is an evaluation item and which a training item, and no similarity score is shown.

**Q1. Relation between A and B for that task**
- **SAME**: the content is the same for the purpose of the task; differences are only in spelling, punctuation, emoji, links, account names or word order that do not change the meaning. One could replace the other.
- **SIMILAR**: related topic or content, but with a difference that matters (a number, an entity, a point of view, an added clause, a different word that decides the sentiment).
- **DIFFERENT**: no meaningful similarity for that task.
- **UNSURE**: cannot decide (explain in the notes).

**Q2. "If I know the task label of B, am I sure that the label of A is the same?"** YES / NO / UNSURE.

Task per dataset:
- *google-play-review*: sentiment of an app review (positive/negative).
- *indonews*: news category.
- *financial-topic*: topic of a financial text (one of 20 topics).
- *tydiqaid-nli*: natural language inference, a premise and a hypothesis. Two items are SAME if the premise **and** the hypothesis are equivalent in meaning.
- *twitter-sentiment*: sentiment of a tweet.

Choose from the list in columns Q1 and Q2, do not change other columns, and write a short note when unsure. Do not guess at hidden tests: some pairs are very similar and some clearly different, and this is intended.

In round 2 the guide was shortened: 100 pairs, rate alone, no discussion, no AI, notes only when unsure.
