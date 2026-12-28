# Finding the Equation

This Daily 3 experiment scores **one exact three-digit number per draw**. The Top 100 experiment has its own evaluation. A fair single pick has probability 0.001 of matching.

## Data and decisions

1. Read the existing `data/daily3.csv` from 1 January 2010 in date order, midday before evening. Skip missing results. Use 14 initial draws to establish lags.
2. Fit PySR with Julia on 2010–2021. The two searches minimize squared error and a circular loss. Store their expressions, seed, package versions and the hash of the fit-only CSV. Reject a seed file that does not match those records.
3. Load the [FunSearch programs database](https://github.com/google-deepmind/funsearch/tree/cc53f274237d7ab05c19df939edbc1f9616a7c19) and seed five populations. Add calendar and cycle hypotheses and the last run's 12 development leaders. Run [Qwen2.5-Coder 0.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF) on the runner to complete a sampled prompt using a constrained arithmetic grammar. Only the formula examples and variable definitions enter the prompt. No inference API is used.
4. Sample parents through the released database. Mutate constants, inputs and subexpressions or splice a second parent’s expression into the first. Reject expressions outside the allowed math language. Evaluate numerical operations on arrays without executing generated Python.
5. Round to the nearest integer, ties to even. The offset can be zero, global, by weekday, by month or by session. Fit each offset as the most common residual modulo 1,000, with ties going to the smallest. Wrap the forecast into 000–999.
6. Score each candidate using only 2022–2023. Points equal exact hits plus half the distance score minus 0.002 per expression node and fitted offset. Reward equals the child's points minus the first parent's points. More accurate children always gain points when the number of exact matches increases. The database samples better performers more often while keeping alternatives. Daily selection can overfit this repeated window.
7. Freeze the winning expression and refit its offsets through 2023. Replay 2024 and 2025 one draw at a time with the previous outcomes known. Replay scores do not affect selection, rewards, mutations or the parents carried into tomorrow. Once the replay has been viewed, it is a retrospective check. Comparisons between weekday, monthly and other subgroup rules are diagnostic only.
8. Refit through 2025. Require 80% exact hits **and** an 80% distance score in development selection and separately in each replay year. Only the first qualifying model can unlock 2026. It is frozen before any 2026 outcomes are read by this experiment. Only a complete 730-draw 2026 test passing both thresholds counts as accepted. The 2026 data are historical and public, so a future prospective trial would still be needed.

Distance score is one minus RMSE divided by 999. The score can be large for a constant near the middle even with almost no hits. The page also reports MAE. Earlier results in a draw sequence are allowed inputs. A draw's own value and later observations are excluded.

## Rise and reset

A climb begins at 000–100, visits at least one value in 101–899 in strictly increasing order, and reaches 900–999. A full cycle also requires 000–100 on the very next draw. Every step is consecutive in the recorded history. Among low starts, the fair probability of a climb is `0.1 × (1.001^799 − 1)`. For k middle draws there are exactly C(799,k) strictly increasing paths. Multiply the climb probability by 0.101 for the full cycle.

The dashboard compares five patterns against 4,999 fair histories of the same length and applies Holm adjustment. The five-draw check counts a window once if any of the following five results is low. A separate count shows windows in which all five are low. Calendar tests use 1,999 shuffles and a separate Holm correction over 18 comparisons.

## Running the experiment

[GitHub Actions](../.github/workflows/equation-lab.yml) schedules the daily job at 00:07 UTC and refreshes PySR seeds on Mondays. Seven consecutive unsuccessful selection days trigger doubled generations and an 80% mutation setting. A same-day manual rerun checks the pipeline in a temporary directory, preserving that day's published result. The logged run time is authoritative if a scheduled job is delayed.

For a local replay, start in the app root with a Python 3.12 virtual environment and a separate PySR environment with Julia 1.11. Use an empty output directory so prior results stay intact. The following commands use a POSIX shell.

```sh
python -m pip install numpy pandas scipy absl-py
python -m pip install -r automl/llm-requirements.txt
git clone https://github.com/google-deepmind/funsearch.git funsearch
git -C funsearch checkout cc53f274237d7ab05c19df939edbc1f9616a7c19
python -m unittest automl.tests.test_equation_lab
python -m automl.equation_lab --llm --output /tmp/daily3-replay
python -c "from pathlib import Path; from automl.calendar_policy import build; build(Path('/tmp/daily3-replay'))"
```

The first run downloads weights. Set `FORMULA_GGUF` to a local Q4_K_M model to use cached weights. The web app only reads published files. Fresh symbolic seeds are optional when using the stored weekly file.

```sh
python -c "from automl.equation_data import export_fit; export_fit('/tmp/fit.csv')"
python -m venv /tmp/pysr
/tmp/pysr/bin/python -m pip install -r automl/symbolic-requirements.txt
/tmp/pysr/bin/python -m automl.symbolic_seed --input /tmp/fit.csv --output /tmp/pysr.json --seed 20261228
```

Pass `--seed-file /tmp/pysr.json` to the daily runner to use those new seeds. The daily run uses the current UTC date for mutation and language-model randomness. For exact historical inspection, use the archived artifact revision. Different model runtimes can sample different formulas.

## Artifacts

The directory `artifacts/automl5` contains the weekly PySR seeds, the latest report, all scored candidates with their offsets and parents, the 2024–2025 draw replay, calendar rule choices and an append-only JSON Lines history. Version control preserves prior runs. A frozen 2026 evaluator appears only if the thresholds are met.
