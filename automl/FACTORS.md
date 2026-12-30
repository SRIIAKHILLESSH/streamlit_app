# AutoML 6 · Daily 3 factor checks

[Open the number inspector](https://appappgit-9ap3fyi4z4w3v8qju5eykz.streamlit.app/automl-6) or [browse all 100 definitions and results](../artifacts/automl6/factors.csv).

## What counts as a match?

For each scheduled draw, each rule identifies a set of possible three-digit results before seeing the outcome. A rule matches when that result is in the set. The fair probability is the number of distinct eligible candidates divided by 1,000. A rule that covers 986 numbers can match 98.6% of the time by chance. Its success rate alone says little about any one number.

Seven days means the seven calendar dates immediately before the target date. Both sessions on the target date are excluded. The last 14 recorded results are a separate rule. That window includes a known midday result when checking the evening draw. Missing results are skipped and do not extend calendar windows. Ties in frequency include every tied digit. Dates use Michigan's draw calendar. Values start at 000 and end at 999.

| IDs | What the rules check |
|---|---|
| 01–10 | Time since the exact number appeared and how often it returned |
| 11–20 | Prior permutations, reversals, complements, neighbors and missing patterns |
| 21–30 | Least frequent digits, including all ties |
| 31–40 | Most frequent digits, including all ties |
| 41–50 | Ordered pairs in specific positions |
| 51–60 | Groups drawn less often than their size predicts |
| 61–70 | Weekdays, dates and draw times |
| 71–80 | Digits carried over from earlier results or moved between positions |
| 81–90 | Direction, step size, and the 900–999 to 000–100 reset |
| 91–100 | Sums, digit order, parity, spacing and remainders |

## Historical evaluation

The existing Daily 3 file supplies 2010 as context, 2011–2023 for fitting and 2024–2025 for replay. Published observations from 2026 onwards are used only to describe the next draw's context. No such result is used to fit or evaluate the model. This experiment is separate from the 2026 qualification rule in AutoML 5.

Each factor has a fixed definition. For each active draw let p be the fraction of eligible numbers and h be 1 for a match or 0 otherwise. Inactive triggers contribute nothing. The expected match count is the sum of p. For each fixed odds multiplier r in {0.5, 0.8, 0.95} and their reciprocals, the likelihood ratio multiplies r^h / (1 − p + p × r) over the period. Under conditional uniformity each term has conditional mean one, even with overlapping lookback windows. Average the six final likelihood ratios. The reciprocal, capped at one, is a conservative p-value by Markov's inequality. Apply Holm adjustment to the 100 replay comparisons. A rule is supported only if the adjusted replay p-value is below 0.05 and the direction of its deviation from chance agrees with the training period. The windows are historical and have been explored in earlier studies. These checks do not establish causation.

The combined model uses one regularized Newton step per factor from zero log odds. The weight equals the sum of h − p divided by 10 times the quantity 25 + sum of p(1 − p). The 25 is a ridge penalty and the scale factor of 10 dampens overlap across 100 rules. In the replay those weights stay fixed. Sum the weights of matched rules for each possible candidate, use a softmax for log loss, and break ties for the Top 100 with a seeded shuffle. A one-sided binomial test compares the total hits to the 10% baseline.

## Reproduce

Run `python -m automl.factor_lab` and then `python -m unittest automl.tests.test_factor_lab -v` from the app directory with numpy, pandas and scipy installed. [The cloud workflow](../.github/workflows/factor-lab.yml) runs the same checks daily and publishes changes. The historical report should remain stable unless inputs or logic change. The next-draw inspector refreshes from the existing saved results whenever the page reloads.
