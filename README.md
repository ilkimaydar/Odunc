# Odunc

**A new type of hard disk arrives, and none of its disks has failed yet. Odunc tells you all the same which of them to look at: with a score learned from the failures of other disks, and an alarm limit set on your own healthy ones.**

Maintained by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation.

<!-- project: badges -->
[![Website](https://img.shields.io/badge/Website-open-1f4b7a)](https://ilkimaydar.github.io/Odunc/)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![verification](https://github.com/ilkimaydar/Odunc/actions/workflows/ci.yml/badge.svg)](https://github.com/ilkimaydar/Odunc/actions/workflows/ci.yml)
[![Quickstart in Colab](https://img.shields.io/badge/Colab-Quickstart-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Odunc/blob/main/Odunc_Quickstart.ipynb)
[![Benchmarks in Colab](https://img.shields.io/badge/Colab-Benchmarks-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Odunc/blob/main/Odunc_Benchmarks.ipynb)
[![Demo](https://img.shields.io/badge/Hugging_Face-Demo-FFD21E)](https://huggingface.co/spaces/ilkimaydar/Odunc-demo)
<!-- end -->

**Odunc** (from Turkish *ödünç*, borrowed) is for people who run many hard disks. A failure alarm has two parts: a score that says which disk looks worst, and a limit above which somebody is called. Learning a score takes failures, and a new disk type has none: in the public record of Backblaze, in the median type, the fiftieth came about a year after the 500th disk. We tried on 24 disk types which part can be taken from others. At Backblaze, the score can. Limits from other types that we tried missed the asked rate by a typical factor of 2.8 to 4.1, because healthy disks of one type often count errors that healthy disks of another type hardly ever show. At a second operator a limit from the type itself again came much closer to the asked rate than a limit from the first operator; whether a borrowed score is enough there stayed open.

<p align="center"><img src="results_odunc/figures/origins.png" width="760" alt="Left: failures found of 100 in 24 disk types, with and without failures of their own; all dots lie close to the diagonal. Right: false alarms per 100 healthy disks in two weeks. With a limit taken from other types they spread from 0.04 to 11.5, with a limit set on the type's own healthy disks they stay between 0.9 and 1.7. Asked for was 1."></p>

1. **A score that you can use on the first day.** Every disk counts its own errors (SMART attributes 5, 187, 188, 197, 198, 199). Twelve points, learned from 31,468 failures of 38 disk types, turn these counts and their rise within a week into one number. No failure of your own is needed.
2. **A limit for each of your disk types.** You choose how many false alarms you accept, for example one in a hundred healthy disks within two weeks. Odunc reads the limit off your own healthy disks of the past three months. Until a type has 100 of them it uses the plainest rule: any error count is an alarm.

**Older work.** That a model can serve disk types on which it was not trained is known: M. M. Botezatu and others showed it in 2016 for types of one maker ([doi 10.1145/2939672.2939699](https://doi.org/10.1145/2939672.2939699)), and J. Zhang and others in 2020 with one network for many types ([HDDse, USENIX ATC](https://www.usenix.org/system/files/atc20-zhang-ji.pdf)). S. Han and others give every type its own limit in their comparison of 2024, read off the very period that is judged ([doi 10.1109/ICDM59182.2024.00020](https://doi.org/10.1109/ICDM59182.2024.00020)). We counted what a type's own failures add to a borrowed score, and how far limits miss that were set beforehand. That equal weights are hard to beat goes back to R. M. Dawes, 1979 ([doi 10.1037/0003-066X.34.7.571](https://doi.org/10.1037/0003-066X.34.7.571)).

## Installation and quick start

```bash
# Python 3.10 or newer; needs numpy alone
pip install git+https://github.com/ilkimaydar/Odunc
python -m odunc.selftest  # a few seconds
```

```python
from odunc import Alarm, fleet, replay

# invented readings of a new disk type: 3,000 disks, one row for each disk and day
new = fleet(3000, days=300, worn=0.12, fails=0.05, start="2026-01-01", seed=1)

# after four months: a limit from the disks that are healthy so far
alarm = Alarm(new, target=0.01, on="2026-05-01")
print(alarm)

# two weeks later: whom to look at
calls = alarm.check(on="2026-05-15")
print(len(calls), "alarms, the first three:")
for call in calls[:3]:
    print(call)

# the whole history again, with a new limit every three months
for p in replay(new)["invented type"]["periods"][:3]:
    print(p["from"], f"{p['found']} of {p['failures']} failures called in time,",
          p["false alarms"], "false alarms in", p["healthy windows"], "healthy windows")
```

prints

```text
invented type: alarm above 23.3, aims at 1 false alarms per 100 healthy disks in two weeks, set on 2,944 healthy disks; any error count would call 12.2 of 100 of them
40 alarms, the first three:
B00819: score 143.1, limit 23.3; 122 pending sectors (+32 in a week), 73 sectors that cannot be read (+14 in a week)
B02387: score 132.6, limit 23.3; 55 pending sectors (+35 in a week), 22 sectors that cannot be read (+13 in a week), 2 transfer errors
B01448: score 125.5, limit 23.3; 7 uncorrectable errors (+7 in a week), 9 pending sectors (+9 in a week)
2026-01-01 34 of 42 failures called in time, 360 false alarms in 2969 healthy windows
2026-04-02 24 of 38 failures called in time, 46 false alarms in 2930 healthy windows
2026-07-02 41 of 57 failures called in time, 45 false alarms in 2883 healthy windows
```

Of these invented disks 12 in 100 carry old error counts that mean nothing. In the first three months there is no limit yet, every error count is an alarm, and healthy disks are called 360 times. From then on it is about 45 times in three months, though a smaller share of the failures is called (63 and 72 of 100, against 81).

### With your own disks

Save one row for each disk and day. `smartctl -A` prints the raw values; a counter that a disk does not report stays empty.

```text
date,serial_number,model,failure,smart_5_raw,smart_187_raw,smart_188_raw,smart_197_raw,smart_198_raw,smart_199_raw
2026-05-01,ZA1234,ST12000NM0008,0,0,0,0,0,0,0
```

```bash
python -m odunc readings.csv --target 0.01            # limits for each type, and the disks with an alarm
python -m odunc readings.csv --replay                 # what the alarm would have done with this history
python -m odunc try_me.csv --example                  # no table yet? this writes an invented one first
```

Every type in the column `model` gets its own limit. In Python the same is `Alarm(Readings.from_csv("readings.csv"))`; `rank(readings)` gives the order without any limit, and `model="equal"` takes equal weights in place of the borrowed points. Set the limits again every three months: disks grow older, and most of these counters hardly ever go back.

**The score is a small table**, so you can also write it as a rule of your monitoring system. Points for each doubling of a counter:

| | 5 reallocated | 187 uncorrectable | 188 timeouts | 197 pending | 198 unreadable | 199 transfer |
|---|---|---|---|---|---|---|
| the count itself | 1.0 | 3.0 | 0.1 | 3.8 | 3.7 | 0.1 |
| its rise within a week | 6.6 | 22.2 | 0.6 | 11.6 | 8.8 | 1.1 |

In full: the sum of points / 4 × round(4 × log2(1 + value)); the exact points stand in [`odunc/borrowed.json`](odunc/borrowed.json).

## What we measured

The public record of Backblaze: 13 years, 763 million rows, one for each disk and day. We went through it type by type in the order of time. Both tests and their bars were fixed before the years that decide them were read.

**Would failures of its own have helped the score?** Hardly. We took the year after the 50th failure of a type and one false alarm per 100 healthy disks. Failures found, mean over 20 types:

| score learned from | of 100 |
|---|---|
| other types only | 52.7 |
| other types and the 50 failures of the type itself | 53.0 |
| its own 50 failures only | 52.4 |
| its own 5 failures only | 40.4 |
| nobody: equal weights | 50.6 |
| nobody: number of counters above zero | 45.8 |

The gain of 0.3 points has a 95 percent interval from -0.4 to +1.0, and no single type gained five.

**Where may the limit come from?** Asked for was one false alarm per 100 healthy disks in two weeks. "Off by" is the typical factor between that and what came, too many or too few:

| limit set on | off by | fewest and most, over the types |
|---|---|---|
| all other disk types | 4.1 | 0.04 and 11.49 |
| other types of the same maker | 3.8 | |
| **its own healthy disks, the quarter before** | 1.3 | 0.93 and 1.67 |
| only 100 of its own healthy disks | 1.95 | |
| 1,000 of its own healthy disks | 1.4 | |

**Part of the miss is age.** In the second year of a new type a limit from all other types was off by a factor of 4.3, one from other types in their first year by 2.7, and one from its own disks by 1.5. So age explains a part, and a borrowed limit still misses by more than two. If only one healthy disk in a thousand may be called in place of ten, the factors are 5.5 with other types and 1.9 with its own disks (18 types, counted after the tests).

A limit that is set once grows old: 1.3 false alarms per 100 in the next quarter, 4.8 after three years. All tables: [`results_odunc/tables/tables.md`](results_odunc/tables/tables.md).

**And the plainest rule?** Any error count is an alarm, without score and limit: this finds the most failures. What it cannot do is keep a promise: in one type it calls 2 of 1,000 healthy disks, in another every second one. Nearly all of the failures that it finds beyond an own limit come from four types, and on those it calls between 8 and 54 of every 100 healthy disks. We counted this after the tests. Over the same 20 types, counted after the tests:

| rule | failures found, of 100 | false alarms per 100: middle type | lowest and highest type |
|---|---|---|---|
| any error count is an alarm | 60.2 | 2.2 | 0.2 and 53.9 |
| **own limit, as this package sets it** | 54.4 | 1.2 | 0.3 and 1.6 |
| own limit, equal weights in place of the score | 52.4 | 1.3 | 0.9 and 1.9 |
| limit of all other disk types | 51.2 | 0.3 | 0.04 and 11.5 |

Odunc begins with the plainest rule and changes to an own limit as soon as 100 healthy disks are known. Replayed over the first two years of 30 types, counted after the tests, this found 59 of 100 of their 4,860 failures, and in no type more than 2.4 false alarms per 100 came. The plainest rule alone found 60, with up to 20.

Do not expect a score to find more. If it may call as many healthy disks as the plainest rule does, type by type, the borrowed score finds 60.6 of 100 failures, the rule 60.2 and equal weights 60.0. What you get from a score with a limit is a number of false alarms that you choose, and that you can plan for.

## At another operator

We asked both questions once more on the public record of ZTE, whose disks serve its video business: 71,624 of them with a SATA connection, March 2017 to February 2018. The borrowed score had learned from the first operator's failures up to February 2017, and none of its types occurs here. Plan, bars and programs were fixed before a score was computed there. A failure is a disk on the operator's list of disks that went offline.

* **The limit: the same answer.** The first operator's limit was off by a factor of 2.3, the type's own by 1.4. The ratio of both, 1.6, has a 95 percent interval from 1.2 to 2.0 (16 types).
* **Which way it errs.** Inside a fleet a limit from other types mostly called too few disks, less than half of what was asked for in 13 of 20 types of the first operator and in 6 of 16 of the second. A limit carried from one operator to the other mostly called too many, more than twice as many in 9 of 16. Counted after the tests: over the types, the false alarms of a borrowed limit rise with the share of healthy disks that show an error, with a rank correlation of 0.68 over 20 types of the first operator and 0.74 over 16 of the second. Both intervals are wide, and age was not held equal.
* **The score: open.** The borrowed one found 25.3 of 100 failures, half as many as at home. One that had also learned from this operator's failures found 28.9. The gain of 3.7 points has an interval from -0.3 to +8.5, so it may be nothing or worth the trouble.

What the rules gave, with the points of this package (they come from the first operator's whole record; none of its 38 types occurs here either; counted after the tests):

| rule | failures found, of 100 | false alarms per 100: middle type | lowest and highest type | off by |
|---|---|---|---|---|
| any error count is an alarm | 35.9 | 2.4 | 0.4 and 16.9 | 2.9 |
| limit of the first operator | 36.8 | 2.2 | 0.3 and 5.4 | 2.4 |
| **own limit, as this package sets it** | 33.6 | 1.2 | 0.6 and 5.3 | 1.5 |
| own limit, equal weights in place of the score | 32.6 | 1.2 | 0.9 and 5.4 | 1.6 |

An own limit found no more there than the plainest rule. What it gave was fewer false alarms over all types together, and a number near the one that was asked for in 15 of 16 types. In the last one it let 5.3 of 100 healthy disks through.

## Where it does not help

* **Many failures are missed.** About half of the failures are missed at one false alarm per 100 healthy disks. In five of the 20 types fewer than a third could be found, with or without failures of their own.
* **An alarm is a reason to look, not to replace.** Few disks fail, so many false alarms come with each right one: on the scale of the first table 45 in the median type. If you accept one false alarm in 1,000 healthy disks, it is 6.5, and 37 of 100 failures are still found.
* **You may not need a learned score.** Equal weights with an own limit found 52.4 of 100 failures where the borrowed points found 54.5. On the scale of the first table they lost 35 points in one type, tested in 2014, when four of the six counters had just come into the record, and 0.3 points on average in the others.
* **The first three months.** Before a type has healthy disks to set a limit on, any error count finds as many failures as the score does. In six of the 20 types this plain rule also calls fewer healthy disks than an own limit does, and in five of the six it also finds as many failures, to within three points; `print(alarm)` tells how many it would call.
* **A maker that we have not seen.** Without lenders of the same maker the question stays open: own failures then added 1.2 points, with an interval from -1.2 to +3.4. The record holds HGST, Seagate, Toshiba and WDC, disks of 2 TB and more.
* **All types as one fleet.** An own limit makes the false alarms of each type predictable. If you only care for the sum over many types, one limit for all is as good or slightly better: 49.5 of 100 failures at 0.43 false alarms per 100, against 47.1 at 0.44 with own limits of the same total.
* **What speaks for a borrowed limit** (counted after the tests). The limit of the first operator is mostly too strict, so it went above the asked rate in fewer quarters than an own limit, 18 against 74 in 100 (means over the types); as one limit for a whole fleet it found no fewer failures at equal false alarms, as said above. Nearness speaks the other way: within a factor of two of the asked rate lay 96 in 100 quarters of the own limit and 18 of the borrowed one. One borrowed limit matched closely in disk age was not tried.
* **More failures found?** Over all types neither limit clearly finds more: own minus borrowed is +3.3 points (-2.4 to +8.1) at the first operator and -4.1 (-10.1 to +11.2) at the second. In the 13 types of the first where the borrowed limit called less than half of what was asked, the own limit found 8.3 points more (4.8 to 12.2). Counted after the tests.
* **Earlier years and mixed limits** (counted after the tests). For quarters that start before 2020, with six types, the own limit was still nearer: the ratio of the two miss factors is 2.1, with an interval from 0.9 to 3.8 that reaches below one. Adding healthy disks of other types to a type's own did not bring the limit clearly nearer, at any number of own disks or weight that was tried.
* **At the second operator most failures came without a sign:** of those with a scan in their last two weeks 48 of 100 showed one of the six counters above zero, and any error count found 36 of 100. For each right alarm of an own limit there were 115 false ones.
* **Two operators, no more.** A failure is what they say it is. The first takes a disk out when it stops, or when its counters look bad. The second lists disks most often because they read or wrote slowly, but also for bad counters. Nothing was tried on solid-state disks and on disks with a SAS connection, which count other things.

## Analyses added after the tests

They were made when the results of both tests were known. They are exploratory and change no test, bar or verdict. All run inside `study/`.

| program in `study/added_later/` | what it computes | needs | result in `study/results/` |
|---|---|---|---|
| `sensitivity.py` | the second test again at targets from 0.1 to 10 percent; other measures of how far a limit misses; own disks mixed with other types' disks; an exact conformal rank in place of ours; how the direction of a borrowed limit goes with the errors of healthy disks; split by quarter and year. Its plan: [`PLAN_SENSITIVITY.md`](study/plans/PLAN_SENSITIVITY.md) | numpy; the stored scores and rows | `sensitivity/` |
| `sensitivity_recount.py` | the same 269 numbers again with own code | numpy, scipy | compares, writes nothing |
| `limit_pairs.py` | failures found by one rule minus by another, with intervals | numpy; the stored rows | `limit_pairs.csv` |
| `count_falls.py` | in how many healthy windows with a counter above zero that counter falls | the packed windows of the main run, which are not here | `falls.csv` |

```bash
cd study
python added_later/sensitivity.py . out/sensitivity
python added_later/sensitivity_recount.py . results/sensitivity/analyses.json
python added_later/limit_pairs.py out/limit_pairs.csv
```

The first three take seconds and are part of `verify_odunc_harness.py`. `count_falls.py` cannot be run from the files of this repository: it needs the daily rows, that is the 46 archives (37 GB) and then `python -m newtype.windows fort && python -m newtype.pack fort pack && python added_later/count_falls.py pack`. What it found on the record: counters 5, 187, 188 and 199 fell in fewer than 0.2 of 100 such windows (at most 0.43 if every possible fall to zero is counted), 197 in 10.5 and 198 in 5.8.

## Notebooks for Google Colab

[`Odunc_Quickstart.ipynb`](Odunc_Quickstart.ipynb) lets two invented disk types exchange their limits and shows what happens, in under a minute. [`Odunc_Benchmarks.ipynb`](Odunc_Benchmarks.ipynb) counts all 1152 stored numbers of our experiments at both operators again, one line each, PASS or FAIL; with `MODE = "FULL"` it fetches the 46 archives from Backblaze and repeats the main run (about half an hour on eight processors). No sign-in to any service is needed.

## Repeating the experiments

| part | machine | time |
|---|---|---|
| package, verification, tables, figure | any computer with Python | two minutes |
| all runs | Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13 | an hour and a half together |

```bash
git clone https://github.com/ilkimaydar/Odunc && cd Odunc
pip install ".[dev]"
python verify_odunc_theory.py         # the statements behind the limit, checked by numbers
python verify_odunc_harness.py        # tests, all numbers again from the stored rows, tables, figure
python run_odunc_benchmarks.py --list # the runs with their commands and minutes
```

## What is where

* [`odunc/`](odunc): the package. `core.py` (readings, score, limit, alarm, replay), `borrowed.json` (the points), `made_up.py` (invented disks), `__main__.py` (command line), `selftest.py`.
* [`study/`](study): programs, plans and results of the experiments, with [`study/second_operator/`](study/second_operator) for the other fleet; start with [`study/README.md`](study/README.md). [`study/DATA_SOURCES.md`](study/DATA_SOURCES.md) names the data and their terms.
* [`results_odunc/`](results_odunc): tables, figure, list of the runs.
* [`tests/`](tests): every part of the package against plain loops.
* [`project.json`](project.json) with name, author, version and addresses; [`sync_metadata.py`](sync_metadata.py) writes them into all other files.

## Questions and faults

Open an issue at https://github.com/ilkimaydar/Odunc/issues with the command, its output and the versions of Python and numpy, or write to ilkim.aydar@udc.edu. Leave serial numbers out.

## Citation

<!-- project: citation -->
```bibtex
@software{aydar2026odunc,
  author = {Aydar, Ilkim},
  title = {Odunc: failure alarms for hard disk types that have not failed yet: a borrowed score and a limit from your own healthy disks},
  year = {2026},
  version = {0.1.0},
  url = {https://github.com/ilkimaydar/Odunc},
  note = {a manuscript that describes the method is in preparation}
}
```
<!-- end -->

## Licence

Programs: [MIT](LICENSE). Texts, plans, figure and results: [CC BY 4.0](LICENSE-TEXTS.md). The counts and scores come from Drive Stats by Backblaze, free to use if you name Backblaze as the source and do not sell the data, and those of the second operator from [SMART-Z](https://doi.org/10.17605/OSF.IO/24Y6G) by S. Wei, H. Yang, Z. Chen and P. Wang, CC BY 4.0. No daily row is contained; the programs fetch the records themselves. See [`THIRD_PARTY.md`](THIRD_PARTY.md).

## How it was made

Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
