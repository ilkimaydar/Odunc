# Our tables
Written by `export_odunc_tables.py` from the files in this folder.

**How far a limit misses the false alarms that were asked for, by the disks on which it was set (off by: typical factor, too many or too few)** (`limits.csv`)

| Limit set on | Healthy disks | Disk types | Off by | Fewest false alarms per 100 | Most |
|---|---|---|---|---|---|
| all other disk types | all | 20 | 4.09 | 0.04 | 11.49 |
| other types of the same maker | all | 19 | 3.81 | – | – |
| other types of the same series and capacity | all | 10 | 2.83 | – | – |
| its own healthy disks, the quarter before | all | 20 | 1.32 | 0.93 | 1.67 |
| its own healthy disks of the same quarter (nobody has it in advance) | all | 20 | 1.30 | – | – |
| its own healthy disks, the quarter before | 100 | 17 | 1.95 | – | – |
| its own healthy disks, the quarter before | 200 | 17 | 1.70 | – | – |
| its own healthy disks, the quarter before | 500 | 17 | 1.51 | – | – |
| its own healthy disks, the quarter before | 1000 | 17 | 1.40 | – | – |
| its own healthy disks, the quarter before | 2000 | 17 | 1.33 | – | – |

**Failures found by 26 ways to score disks, at one false alarm per 100 healthy disks (mean over 20 disk types, difference to the lent score with 95 percent interval)** (`scores.csv`)

| Score | Learned from failures of | Own failures | Found, of 100 | Difference to the lent score |
|---|---|---|---|---|
| boosted trees | other types | 0 | 53.3 | +0.6 [+0.0, +1.5] |
| boosted trees | other types and its own | 20 | 53.0 | +0.4 [-0.4, +1.4] |
| boosted trees | other types and its own | 50 | 53.0 | +0.3 [-0.4, +1.0] |
| boosted trees | other types and its own | 5 | 52.8 | +0.2 [-0.6, +1.1] |
| ridge regression (lent by the package) | other types | 0 | 52.7 | – |
| boosted trees | other types and its own | 10 | 52.6 | -0.1 [-0.6, +0.5] |
| ridge regression | other types and its own | 50 | 52.5 | -0.2 [-0.9, +0.4] |
| ridge regression drawn to the borrowed weights | its own | 50 | 52.4 | -0.2 [-1.1, +0.4] |
| ridge regression | its own | 50 | 52.4 | -0.3 [-1.0, +0.4] |
| TrAdaBoost | other types and its own | 50 | 51.7 | -1.0 [-1.9, -0.0] |
| ridge regression drawn to the borrowed weights | its own | 20 | 51.6 | -1.0 [-2.6, +0.0] |
| ridge regression | its own | 20 | 51.3 | -1.4 [-2.4, -0.2] |
| ridge regression drawn to equal weights | its own | 50 | 50.8 | -1.8 [-6.1, +0.4] |
| equal weights | nobody | 0 | 50.6 | -2.0 [-6.3, +0.1] |
| ridge regression drawn to the borrowed weights | its own | 10 | 49.9 | -2.8 [-5.0, -0.5] |
| boosted trees | its own | 50 | 49.9 | -2.8 [-4.9, -1.0] |
| ridge regression | its own | 10 | 49.8 | -2.8 [-5.2, -0.6] |
| ridge regression drawn to equal weights | its own | 20 | 49.8 | -2.9 [-7.4, -0.4] |
| ridge regression drawn to equal weights | its own | 10 | 49.7 | -2.9 [-7.3, -0.3] |
| number of counters above zero | nobody | 0 | 45.8 | -6.9 [-11.4, -3.6] |
| ridge regression drawn to the borrowed weights | its own | 5 | 41.0 | -11.7 [-22.3, -1.5] |
| ridge regression | its own | 5 | 40.4 | -12.3 [-22.6, -3.1] |
| boosted trees | its own | 20 | 40.3 | -12.4 [-21.4, -4.0] |
| ridge regression drawn to equal weights | its own | 5 | 39.7 | -12.9 [-23.4, -2.8] |
| boosted trees | its own | 10 | 30.0 | -22.6 [-32.1, -13.5] |
| boosted trees | its own | 5 | 24.1 | -28.5 [-40.4, -17.0] |

**The 24 disk types, one by one (the four rows marked 'beside' were tested in months that had served to choose the settings; they do not count for the verdicts)** (`types.csv`)

| Disk type | Maker | TB | 500 disks since | Days to its 50th failure | Failures in the year after | Found, score of others | Found, own failures too | False alarms, limit of others | False alarms, own limit | Counted |
|---|---|---|---|---|---|---|---|---|---|---|
| ST4000DM000 | Seagate | 4 | 2013-06-28 | 188 | 237 | 47 | 47 | 0.18 | 1.16 | yes |
| HMS5C4040BLE640 | HGST | 4 | 2014-04-04 | 940 | 85 | 29 | 30 | 0.16 | 0.93 | yes |
| HMS5C4040ALE640 | HGST | 4 | 2014-06-14 | 297 | 37 | 32 | 33 | 0.31 | 0.98 | yes |
| ST8000DM002 | Seagate | 8 | 2016-06-01 | 235 | 99 | 52 | 50 | 0.86 | 1.67 | yes |
| ST8000NM0055 | Seagate | 8 | 2017-03-13 | 220 | 130 | 56 | 58 | 0.66 | 1.40 | yes |
| ST10000NM0086 | Seagate | 10 | 2017-09-21 | 1,435 | 33 | 58 | 61 | 11.49 | 1.14 | yes |
| ST12000NM0007 | Seagate | 12 | 2017-10-21 | 164 | 449 | 60 | 59 | 0.72 | 1.51 | yes |
| MG07ACA14TA | Toshiba | 14 | 2018-10-05 | 602 | 136 | 22 | 22 | 0.04 | 1.32 | yes |
| HUH721212ALN604 | HGST | 12 | 2018-11-14 | 525 | 42 | 60 | 60 | 0.15 | 1.31 | yes |
| HUH721212ALE600 | HGST | 12 | 2019-03-05 | 1,836 | 31 | 87 | 87 | 0.92 | 0.97 | beside |
| ST12000NM0008 | Seagate | 12 | 2019-10-11 | 211 | 161 | 61 | 61 | 0.26 | 1.58 | yes |
| ST12000NM001G | Seagate | 12 | 2020-05-20 | 360 | 69 | 57 | 58 | 0.26 | 1.34 | yes |
| HUH721212ALE604 | HGST | 12 | 2020-09-01 | 555 | 69 | 26 | 26 | 0.20 | 1.25 | yes |
| ST14000NM001G | Seagate | 14 | 2020-09-19 | 261 | 93 | 67 | 68 | 0.58 | 1.24 | yes |
| WUH721414ALE6L4 | WDC | 14 | 2020-10-29 | 820 | 34 | 38 | 39 | 0.14 | 1.03 | beside |
| ST14000NM0138 | Seagate | 14 | 2021-01-08 | 221 | 87 | 84 | 89 | 3.25 | 1.35 | yes |
| ST16000NM001G | Seagate | 16 | 2021-01-30 | 345 | 140 | 76 | 76 | 0.39 | 1.04 | yes |
| WUH721816ALE6L0 | WDC | 16 | 2021-03-23 | 1,389 | 56 | 48 | 48 | 2.62 | 1.32 | yes |
| MG08ACA16TE | Toshiba | 16 | 2021-09-03 | 255 | 66 | 65 | 62 | 0.40 | 1.24 | yes |
| WUH721816ALE6L4 | WDC | 16 | 2022-02-20 | 601 | 86 | 45 | 45 | 0.15 | 1.34 | beside |
| MG08ACA16TA | Toshiba | 16 | 2022-06-16 | 443 | 432 | 62 | 63 | 0.11 | 0.95 | beside |
| WUH722222ALE6L4 | WDC | 22 | 2023-09-30 | 294 | 110 | 71 | 71 | 0.08 | 1.00 | yes |
| MG10ACA20TE | Toshiba | 20 | 2024-07-18 | 374 | 170 | 66 | 65 | 0.15 | 1.12 | yes |
| ST24000NM002H | Seagate | 24 | 2024-12-18 | 240 | 322 | 17 | 17 | 0.35 | 1.43 | yes |

**The first two years of a type, day 1 being the day of its 500th disk: what an alarm finds that uses only what was known** (`first_two_years.csv`)

| Days | Alarm | Disk types | Failures | Found, of 100 | False alarms per 100 | Off by |
|---|---|---|---|---|---|---|
| 1 to 30 | any error count, no limit | 29 | 47 | 28 | 0.69 | 6.1 |
|  | borrowed scores, limit of all other types | 29 | 47 | 21 | 0.24 | 8.5 |
|  | borrowed scores, limit of other types in their first year | 29 | 47 | 28 | 0.70 | 6.2 |
| 30 to 90 | any error count, no limit | 30 | 153 | 35 | 1.01 | 3.8 |
|  | borrowed scores, limit of all other types | 30 | 153 | 31 | 0.33 | 8.8 |
|  | borrowed scores, limit of other types in their first year | 29 | 148 | 38 | 0.90 | 3.5 |
| 90 to 180 | any error count, no limit | 30 | 333 | 40 | 1.61 | 3.2 |
|  | borrowed scores, limit of all other types | 30 | 333 | 35 | 0.42 | 6.9 |
|  | borrowed scores, limit of other types in their first year | 29 | 307 | 42 | 1.32 | 2.8 |
|  | borrowed scores, limit of its own healthy disks | 30 | 333 | 42 | 1.26 | 1.5 |
| 180 to 365 | any error count, no limit | 28 | 1,033 | 54 | 2.50 | 3.0 |
|  | borrowed scores, limit of all other types | 28 | 1,033 | 46 | 0.67 | 5.5 |
|  | borrowed scores, limit of other types in their first year | 27 | 923 | 54 | 1.91 | 2.6 |
|  | borrowed scores, limit of its own healthy disks | 28 | 1,033 | 52 | 1.40 | 1.5 |
| 365 to 730 | any error count, no limit | 26 | 3,294 | 66 | 3.71 | 3.2 |
|  | borrowed scores, limit of all other types | 26 | 3,294 | 55 | 0.96 | 4.3 |
|  | borrowed scores, limit of other types in their first year | 25 | 2,907 | 66 | 2.84 | 2.7 |
|  | borrowed scores, limit of its own healthy disks | 26 | 3,294 | 65 | 1.51 | 1.5 |

**How a limit ages: false alarms per 100 healthy disks in two weeks, by the quarter after it was set (mean over the types that were followed so long)** (`age.csv`)

| Quarter | Disk types | Set once | Set every year | Set every quarter |
|---|---|---|---|---|
| 1 | 24 | 1.26 | 1.26 | 1.26 |
| 2 | 24 | 1.55 | 1.55 | 1.28 |
| 3 | 24 | 1.76 | 1.76 | 1.24 |
| 4 | 24 | 2.02 | 2.02 | 1.16 |
| 5 | 22 | 2.24 | 1.15 | 1.15 |
| 6 | 22 | 2.68 | 1.41 | 1.35 |
| 7 | 21 | 2.67 | 1.53 | 1.18 |
| 8 | 21 | 3.07 | 1.85 | 1.35 |
| 9 | 20 | 3.76 | 1.20 | 1.20 |
| 10 | 20 | 4.25 | 1.45 | 1.25 |
| 11 | 19 | 4.80 | 1.55 | 1.23 |
| 12 | 18 | 4.79 | 1.63 | 1.15 |

**Why: disks of 100 with a counter above zero, over 30 disk types** (`signs.csv`)

| Counter | When | Lowest type | Median | Highest type |
|---|---|---|---|---|
| reallocated sectors (5) | in the two weeks before a failure | 3.23 | 50.19 | 93.96 |
|  | in two healthy weeks | 0.05 | 1.39 | 46.40 |
| uncorrectable errors (187) | in the two weeks before a failure | 0.00 | 0.00 | 90.78 |
|  | in two healthy weeks | 0.00 | 0.00 | 7.48 |
| command timeouts (188) | in the two weeks before a failure | 0.00 | 0.00 | 62.47 |
|  | in two healthy weeks | 0.00 | 0.01 | 6.23 |
| pending sectors (197) | in the two weeks before a failure | 18.20 | 53.86 | 85.08 |
|  | in two healthy weeks | 0.17 | 0.89 | 5.62 |
| sectors that cannot be read (198) | in the two weeks before a failure | 0.00 | 27.27 | 82.81 |
|  | in two healthy weeks | 0.00 | 0.54 | 4.33 |
| transfer errors (199) | in the two weeks before a failure | 0.00 | 1.59 | 8.16 |
|  | in two healthy weeks | 0.00 | 0.93 | 5.45 |

**The rule of this package on the same scores: only disks above the limit are called, none of those that stand exactly at it (four quarters after the 50th failure)** (`package_rule.csv`)

| Disk type | Quarters | Failures | Called in time | Found, of 100 | False alarms per 100 | Counted |
|---|---|---|---|---|---|---|
| ST4000DM000 | 4 | 281 | 150 | 53.4 | 0.76 | yes |
| HMS5C4040BLE640 | 4 | 89 | 24 | 27.0 | 0.90 | yes |
| HMS5C4040ALE640 | 4 | 22 | 9 | 40.9 | 0.96 | yes |
| ST8000DM002 | 4 | 91 | 53 | 58.2 | 1.55 | yes |
| ST8000NM0055 | 4 | 125 | 71 | 56.8 | 1.26 | yes |
| ST10000NM0086 | 4 | 35 | 20 | 57.1 | 1.14 | yes |
| ST12000NM0007 | 4 | 621 | 407 | 65.5 | 1.46 | yes |
| MG07ACA14TA | 4 | 151 | 36 | 23.8 | 1.16 | yes |
| HUH721212ALN604 | 4 | 40 | 23 | 57.5 | 1.30 | yes |
| HUH721212ALE600 | 4 | 31 | 27 | 87.1 | 0.95 | beside |
| ST12000NM0008 | 4 | 177 | 112 | 63.3 | 1.56 | yes |
| ST12000NM001G | 4 | 87 | 46 | 52.9 | 1.19 | yes |
| HUH721212ALE604 | 4 | 75 | 25 | 33.3 | 1.21 | yes |
| ST14000NM001G | 4 | 99 | 69 | 69.7 | 1.23 | yes |
| WUH721414ALE6L4 | 4 | 38 | 17 | 44.7 | 0.94 | beside |
| ST14000NM0138 | 4 | 94 | 74 | 78.7 | 1.33 | yes |
| ST16000NM001G | 4 | 148 | 116 | 78.4 | 1.00 | yes |
| WUH721816ALE6L0 | 4 | 68 | 32 | 47.1 | 1.32 | yes |
| MG08ACA16TE | 4 | 65 | 44 | 67.7 | 1.16 | yes |
| WUH721816ALE6L4 | 4 | 94 | 44 | 46.8 | 1.04 | beside |
| MG08ACA16TA | 4 | 474 | 295 | 62.2 | 0.85 | beside |
| WUH722222ALE6L4 | 3 | 152 | 110 | 72.4 | 0.28 | yes |
| MG10ACA20TE | 4 | 201 | 137 | 68.2 | 0.99 | yes |
| ST24000NM002H | 4 | 334 | 54 | 16.2 | 1.32 | yes |
| mean of the twenty types | – | 2,955 | 1,612 | 54.4 | 1.15 | – |

**What each rule gives an operator, over up to four quarters after the 50th failure of 20 disk types (counted after the tests). Asked for was one false alarm per 100 healthy disks in two weeks** (`rules.csv`)

| Rule | Disk types | Failures found, of 100 (mean over types) | False alarms per 100: middle type | lowest | highest | Types below half of what was asked | near | above twice | False alarms for each right one (middle type) | All disks as one fleet: found, of 100 | All disks as one fleet: false alarms per 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| any error count is an alarm | 20 | 60.2 | 2.21 | 0.20 | 53.90 | 3 | 5 | 12 | 134 | 58.4 | 2.87 |
| own limit: the rule of this package | 20 | 54.4 | 1.20 | 0.28 | 1.56 | 1 | 19 | 0 | 51 | 54.6 | 1.11 |
| own limit, ties by lot | 20 | 54.5 | 1.28 | 0.93 | 1.67 | 0 | 20 | 0 | 60 | 54.7 | 1.26 |
| own limit, equal weights in place of the score | 20 | 52.4 | 1.28 | 0.93 | 1.87 | 0 | 20 | 0 | 63 | 51.0 | 1.29 |
| limit of all other disk types | 20 | 51.2 | 0.33 | 0.04 | 11.49 | 13 | 4 | 3 | 21 | 49.5 | 0.43 |
| limit of other types of the same series and capacity | 10 | 54.7 | 0.58 | 0.25 | 5.26 | 5 | 3 | 2 | 50 | 55.6 | 0.77 |
| own limit, a third of a false alarm accepted | 20 | 47.3 | 0.46 | 0.30 | 0.69 | 16 | 4 | 0 | 20 | 47.1 | 0.44 |

**What each rule gives a second operator: 16 disk types of ZTE, 304 failures, June 2017 to February 2018. Asked for was one false alarm per 100 healthy disks in two weeks** (`second_rules.csv`)

| Rule | Score | Failures found, of 100 (all together) | False alarms per 100: middle type | lowest | highest | Types below half of what was asked | near | above twice | Off by | False alarms for each right one (all together) |
|---|---|---|---|---|---|---|---|---|---|---|
| any error count is an alarm | none | 35.9 | 2.38 | 0.39 | 16.88 | 2 | 6 | 8 | 2.88 | 304 |
| limit of the first operator | the points of this package | 36.8 | 2.25 | 0.32 | 5.40 | 3 | 3 | 10 | 2.37 | 166 |
| own limit: the rule of this package | the points of this package | 33.6 | 1.19 | 0.58 | 5.32 | 0 | 15 | 1 | 1.51 | 115 |
| own limit, ties by lot | the points of this package | 33.6 | 1.26 | 0.86 | 5.33 | 0 | 15 | 1 | 1.47 | 120 |
| own limit, ties by lot | equal weights | 32.6 | 1.25 | 0.86 | 5.37 | 0 | 15 | 1 | 1.57 | 125 |
| limit of the first operator | learned from the first operator up to February 2017 | 37.5 | 2.21 | 0.39 | 5.75 | 2 | 5 | 9 | 2.34 | 168 |
| limit of its other disk types | learned from the first operator up to February 2017 | 32.1 | 0.90 | 0.06 | 3.24 | 6 | 8 | 2 | 2.38 | 86 |
| own limit, ties by lot | learned from the first operator up to February 2017 | 33.4 | 1.23 | 0.86 | 5.33 | 0 | 15 | 1 | 1.44 | 123 |

**Failures found at the second operator by ten ways to score disks, at one false alarm per 100 healthy disks of the same half-year (391 failures, all together; difference to the score learned from the first operator up to February 2017 with 95 percent interval)** (`second_scores.csv`)

| Score | Learned from failures of | Found, of 100 | Difference | In the order of time, second half-year alone | Difference |
|---|---|---|---|---|---|
| boosted trees | both operators | 28.9 | +3.7 [-0.3, +8.5] | 29.3 | +4.8 [+0.0, +12.9] |
| ridge regression: the points of this package | the first operator, up to September 2026 | 27.3 | +2.0 [-1.7, +5.0] | 27.8 | +3.4 [-1.7, +7.1] |
| boosted trees | the second operator alone | 25.7 | +0.4 [-5.1, +7.1] | 24.9 | +0.5 [-7.4, +9.9] |
| ridge regression | the first operator, up to February 2017 | 25.3 | – | 24.5 | – |
| equal weights | nobody | 24.6 | -0.7 [-4.3, +1.3] | 24.5 | +0.0 [-3.1, +1.4] |
| ridge regression | both operators | 24.3 | -1.0 [-2.2, +0.4] | 23.5 | -1.0 [-1.9, +0.0] |
| boosted trees | the first operator, up to February 2017 | 24.0 | -1.3 [-6.6, +0.4] | 24.7 | +0.2 [-4.3, +1.9] |
| ridge regression | the second operator alone | 23.9 | -1.4 [-2.3, +0.0] | 22.6 | -1.8 [-3.5, +0.0] |
| TrAdaBoost | both operators | 23.1 | -2.2 [-4.3, +2.0] | 22.6 | -1.9 [-4.6, +4.2] |
| number of counters above zero | nobody | 17.6 | -7.7 [-11.6, -3.2] | 17.9 | -6.6 [-11.1, -1.4] |

**The 16 disk types of the second operator, one by one, with the points of this package** (`second_types.csv`)

| Disk type | Quarters | Failures | False alarms per 100: any error count | limit of the first operator | own limit | Found: any error count | limit of the first operator | own limit |
|---|---|---|---|---|---|---|---|---|
| HTE545032A7E380 | 2 | 7 | 0.89 | 0.89 | 1.15 | 1.0 | 1.0 | 1.0 |
| HUS726020ALE610 | 2 | 6 | 1.65 | 1.19 | 1.01 | 1.0 | 0.0 | 0.0 |
| HUS726040ALE610 | 2 | 12 | 0.43 | 0.42 | 5.32 | 1.0 | 1.0 | 8.0 |
| ST2000NM0033-9ZM175 | 3 | 0 | 10.37 | 2.07 | 0.90 | 0.0 | 0.0 | 0.0 |
| ST4000NM0033-9ZM170 | 3 | 0 | 16.88 | 2.62 | 0.96 | 0.0 | 0.0 | 0.0 |
| WD1003FBYZ-010FB0 | 2 | 9 | 2.94 | 2.42 | 1.22 | 3.0 | 3.0 | 3.0 |
| WD2000FYYZ-01UL1B0 | 2 | 1 | 2.87 | 2.76 | 1.55 | 1.0 | 1.0 | 1.0 |
| WD2000FYYZ-01UL1B1 | 3 | 10 | 4.59 | 4.05 | 1.66 | 5.0 | 5.0 | 3.0 |
| WD2000FYYZ-01UL1B2 | 3 | 31 | 1.93 | 2.07 | 1.26 | 14.0 | 14.0 | 13.0 |
| WD2003FYYS-02W0B1 | 2 | 6 | 3.47 | 2.75 | 1.03 | 4.0 | 4.0 | 2.0 |
| WD2004FBYZ-01YCBB0 | 2 | 9 | 0.60 | 0.46 | 0.60 | 0.0 | 0.0 | 0.0 |
| WD2004FBYZ-01YCBB1 | 3 | 55 | 0.39 | 0.32 | 0.58 | 3.0 | 2.0 | 3.0 |
| WD4000FYYZ-01UL1B1 | 3 | 14 | 5.76 | 5.40 | 1.28 | 6.0 | 6.0 | 2.0 |
| WD4000FYYZ-01UL1B2 | 3 | 114 | 2.83 | 2.60 | 1.26 | 67.0 | 66.0 | 57.0 |
| WD4000FYYZ-01UL1B3 | 3 | 3 | 1.08 | 1.04 | 1.04 | 1.0 | 1.0 | 1.0 |
| WD4002FYYZ-01B7CB0 | 3 | 27 | 1.15 | 2.58 | 1.29 | 2.0 | 8.0 | 8.0 |
