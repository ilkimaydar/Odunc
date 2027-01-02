# Plan of the sensitivity analyses of test 2 (written 2027-01-01T14:53:39Z, before any of them was run)

This is a cleaned copy of the plan that was written before the runs. Remarks that belong to a manuscript, names of working steps and paths of the machine are taken out. One part, on a borrowed limit matched in age, is left out: that test has not been run. The programs are `../added_later/sensitivity.py` and `../added_later/sensitivity_recount.py`; what they wrote is in `../results/sensitivity/`.

All analyses below are exploratory: they were chosen after the two tests and after two critical readings of their results by sessions of an AI system. No sealed test, pass mark or verdict changes.

## Data (all stored, nothing downloaded)
The stored files of `study/`, read only:

- `results/scores_tests.npz`, SHA-256 d1bab144741b960a68aa738572c4f5297ee702d3a1e6ff9b9834075a94285c7b
- `results/scores_second_operator.npz`, SHA-256 416598e0b5122514cef8271db0551700bfb200dab74af0583c3bbbc4a8ac5b45
- `results/main.json`, SHA-256 90c36d29a1f49ea143ec2294892f7d8088e86caddd3f06ac75c146dba7da4b1f
- `results/rule_rows.csv`, SHA-256 ae1f85423dc7bfa36153effbf151d67c5c24f8f369e3dd9f5f1f5f6d466c00f2

Gate before any analysis: `recount_from_scores.py` gives 1152 of 1152 stored numbers (run at 14:49Z, passed), and the new program reproduces the stored false-alarm share of both limits in every type and quarter of test 2 to 1e-9 (first operator). The program stops otherwise.

## What had been seen before this plan
The results of the two tests and of the counts made after them, among them: miss factors of 4.1 and 1.3 at a target of 1 percent, 5.5 and 1.9 at 0.1 percent, the range of both limits over types, limits from 100 to 2,000 own disks, and per type the false-alarm rates of the first-error rule and of the borrowed limit (their correlation had not been computed).

## Common to A1 to A6
Unit: disk type. Types, quarters, borrowed model, borrowed limit (all other types, quarter before, weighted by disks in service) and local limit (own healthy windows of the quarter before) are those of test 2; lots at ties as in test 2. Miss factor as in test 2 (exponential of the mean absolute logarithm of share / target), a rate below target/20 read as target/20. Intervals: 95 percent, 4,000 draws of whole families, percentiles, seed 20261225. Second operator: its 16 types and quarters, borrowed limit from the first operator's quarter before.

**A1 Target sweep.** Targets 0.1, 0.2, 0.5, 1, 2, 5 percent (10 percent too if the stored highest fifth of the lenders' scores suffices in every case). Quantity: typical miss factor of each limit and their ratio, all test-2 types (and the 18 types of the 0.1 percent row beside it). Reading: "test 2 does not depend on the target" if the lower end of the ratio's interval is above 1 at every target; otherwise the targets where it is not are named.

**A2 Other measures of the error of a limit** (target 1 percent, per type over its quarters): (a) miss factor with floors of target/10 and target/100; (b) mean absolute distance from the target in percentage points; (c) share of quarters within a factor of 1.5 and of 2 of the target; (d) share of quarters above twice the target; (e) share of quarters above the target itself. For each: value of both limits and the difference borrowed minus local with its interval. Reading: a measure "favors the local limit", "favors the borrowed limit" or "does not separate them" by whether the interval lies on one side of zero. (e) is included because a borrowed limit that is mostly too strict may well win it; it is reported whatever it shows.

**A3 Does the background explain which way a borrowed limit errs?** For each type: b = share of healthy windows with at least one of the five error counters above zero (rule "error-count rule" of `rule_rows.csv`, over the quarters of test 2); f = geometric mean over these quarters of the false-alarm rate of the borrowed limit (floor target/20). Spearman rank correlation of b and f, interval by drawing families. Both operators. Reading: "a type with a dirtier background is struck more often by a borrowed limit" is supported if the lower end is above 0; otherwise the statement that links background and borrowed limit is narrowed.

**A4 Partial pooling** (a rival of the local limit). The limit is the weighted quantile of n own healthy windows of the quarter before (weight 1 each) together with the lenders' windows of that quarter, scaled to a total weight of m. Primary: m = 500 (the size in disks at which a type counts as begun); also 100 and 2,000. n = 100, 200, 500, 1,000 drawn without replacement (20 draws, seed [20270101, quarter, n, draw]) and all own windows. Types: those with at least the n in every quarter. Reading at the primary m: blending "helps" at n if the upper end of the interval of miss(blend)/miss(local, same draws) is below 1, "hurts" if the lower end is above 1, otherwise "no clear difference".

**A5 Exact rank in place of ours.** Our limit calls exactly the target share of its own setting windows; for a new exchangeable window this is a probability slightly above the target. Split conformal calibration with randomized ties (alarm if (A + U (E + 1)) / (n + 1) <= r, A setting windows above the score, E at it, U uniform) is exact under exchangeability. Quantity: miss factor, mean false-alarm rate and failures found of the local limit under this rule, against ours. Reading: the part of the local limit's miss that is due to our rank is the difference of the two factors; whatever it is, the sealed test keeps our rank.

**A6 Stability over time:** ratio of the miss factors by quarter 1, 2, 3, 4 after the 50th failure, and for quarters that start before 2020 and from 2020 on. Descriptive, no reading rule.

## What was changed afterwards
1. 2027-01-01T14:54:37Z, before the first run, from reading the format of the stored scores: the first operator's limit at the second operator is stored only at a target of 1 percent. A1 and A4 therefore cover the first operator only. A2, A3, A5 and A6 are as planned (A6 was planned for the first operator).
2. 2027-01-01T15:32:21Z: the first run that reached the gate stopped there, before any analysis. Both stored shares had come out in all 79 quarters, but the program compared the typical miss factors with two figures that had been typed wrongly into it. The gate now reads the stored file (`results/tables/verdicts.json`). No criterion changed. (An earlier start had failed at once because a timing tool does not exist on that machine.)
3. 2027-01-01T15:54:11Z: the second run stopped at the same gate, again before any analysis: its tolerance for the typical miss factors was 1e-9, and the stored values (computed from rounded shares) differ from the recomputed ones by 1.4e-8. The tolerance is 1e-6 now; the shares of every quarter are still compared to 1e-9. No criterion changed, and no result of A1 to A6 had been seen.
4. 2027-01-01: the second count, run after the analyses, first differed from the first program in 3 of 269 numbers, all in one cell of A4 (1,000 own disks, weight 2,000), by 3e-8 to 5e-8 relative, above its tolerance of 1e-8; no printed digit differed. The limits were the same and the parts of the ties differed in 35 of 1,500 draws. Cause: the lenders' weights are stored in single precision, and the second count multiplied them in single precision, while the first program reads them in double precision. The second count now converts the stored counts and weights to double precision when it reads them. Run again: 269 numbers compared, 0 differ. Nothing in the first program, no criterion, and no printed number changed.
