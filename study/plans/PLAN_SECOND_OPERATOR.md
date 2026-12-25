# Plan: the two answers at a second operator
25 December 2026, before any score. The data had been looked at twice before, to count the disks, their scans and those on the operator's list; no counter was set beside a disk of the list. Checksums: CHECKSUMS_SECOND_OPERATOR.txt. The files of the first study are untouched.

**Question.** Do the two answers of the first study (Backblaze) hold where nobody looked before: at another operator, with other work, other disks, and another idea of a failure?

## Data
SMART-Z (Wei, Yang, Chen, Wang, Scientific Data 12, 1125, 2025, doi 10.1038/s41597-025-05457-z; files at osf.io/24y6g, CC-BY 4.0, all SHA-256 as published). Operator: ZTE, storage for video services, 44 sites by the article. 147,496 disks, 14,525,830 scans, 8 March 2017 to 28 February 2018. The five error counters and counter 199 exist only for the **71,624 SATA hard disks** (187 and 188 in Seagate types only); the 68,216 SAS disks report none of them, the 7,655 solid-state disks are left out. **A failure is a disk in the operator's list of 711 offline disks, on the day that stands there.** He lists disks for noise, heat, abnormal SMART values, read and write errors, dropping out, and most often for slow reading or writing. 465 of them were scanned again after that day (median 21 days later): it is the day of his verdict.

## What had to be adapted (program/second.py, equal to plain loops on a made record)
Disks are scanned once a day at best, many about once a week. So a disk is in service for a fortnight if it has a scan in the seven days before it and one in it; a rise is the difference to the last value from 7 to 13 days before; a quarter begins on 1 March, June, September, December 2017. Everything else as in the first study: six fortnights a quarter, one for each disk by its number, up to 5,000 per type; the 14 days before the day in the list; the twelve columns; the score of the worst day; healthy = no such day up to 30 days after the fortnight. A disk type is the model number with its version sign; families as before (maker, series, capacity).

## What the first operator hands over (program/first_operator.npz, computed from his packed fortnights before this plan was sealed)
**N**: the borrowed model of the first study, ridge regression with the same setting, learned on everything known at Backblaze on 28 February 2017 (4,600 failures, 13 types, none of them in the second fleet). The same on his whole record to 2026 is printed beside. His limits: one of 100 of his healthy fortnights of the quarter before, types weighted by their disks.

## H1b (the model)
**Own failures do not help here either.** *O* is the first study's best user of own failures with the same setting (trees on the data of both operators, own failures counted ten times). Each half-year is judged by models that learned from the second operator's failures and healthy disks of the other half-year. That lets O look into the future, which favours O; the part in the order of time (learned on March to August, judged on September to February) is printed beside. All SATA types with at least 300 healthy fortnights in the half-year: 391 failures in 16 types expected. Measure: share called at least one day before the day in the list, at one false call per 100 healthy fortnights of the type in that half-year; all failures count the same. **Held** if the upper 95 percent limit of O minus N lies below +3 points, **refuted** if the lower limit lies above +3, **open** otherwise. Beside it: borrowed trees, the whole record, equal weights, number of counters, own data alone, TrAdaBoost, the first-error rule with its false calls.

## H2b (the limit)
**The first operator's limit misses the promised false calls by a larger factor than the type's own limit of the quarter before.** Model N for both. Quarters June, September, December; types with at least 300 healthy fortnights to set the own limit and 300 to test it, in at least two quarters: 15 types in 11 families expected. Miss as in the first study (geometric mean of the larger of false calls/promise and promise/false calls, floor one twentieth). **Held** if the lower 95 percent limit of the typical ratio, first operator's limit divided by own, lies above 1, **refuted** if the upper limit lies below 1, **open** otherwise.
**The lot.** Where fewer than one of 100 healthy disks show any count, an own limit reaches the promise only by calling the rest by lot. So everything is computed a second time without lot: only what lies above the limit is called, on both sides. If H2b holds with lots and not without them, it has to be said that the own limit keeps the promise there mainly by lot.
**The use.** One table over these types and quarters: first error; equal weights with own limit; borrowed model with the first operator's limit; borrowed model with own limit: failures found, false calls, part by lot, number of types above 1.5 and below 0.67 of 100. If the own limit finds no more than the first operator's or than the first error, this has to be said.

## Statistics
Families drawn together, 4,000 times; for H1b the share is the sum over the drawn types. H1b and H2b are the only tests, with the correction of Holm. **Power** from the counts and the first study's results only (program/power.py): H1b ends as held with chance 0.86 if the truth is as there and as refuted with 0.94 if own failures bring six points (with the second half-year alone 0.79 and 0.89, below our rule of 0.80; therefore the crossing). H2b ends as held with 1.00 if the effect is as there, with 0.78 if it is half as large.

## Forecast
N finds 20 to 45 of 100, fewer than at Backblaze, because a slow disk need not show a count; O minus N between -2 and +3 points; the first operator's limit misses by 2 to 6, the own one by 1.2 to 1.6; much of the own false calls by lot in the WD types.

## Words for each outcome
For every outcome of both tests a sentence was written down beforehand. The sentences are left out here, their meaning follows from the bars above.
**To be said in any case:** video work instead of backup; other disk types (enterprise disks of 1 to 6 TB and small ones), one year instead of thirteen; a failure is a verdict that rests mostly on slow reading or writing; scans with gaps; almost half of the fleet (SAS) reports none of the counters, so nothing can be said for it.

## Run
One job on Google Colab (about 3 minutes, 4 threads, 6 GB): fortnights, evaluation, all fortnights packed for the second count (second_operator/recount2.py, own reader, solver and limits, from both packed records). Nothing is changed afterwards without a note. (There was no change.)
