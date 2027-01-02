# The experiments behind Odunc: programs, plans, data source, results

Maintained by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation. Contact: ilkim.aydar@udc.edu

Two questions were asked of a large public disk record, disk type by disk type and in the order of time. Must the score of a failure alarm learn from failures of the new type itself? And must the limit above which it calls be set on this type? Both tests, their bars and the list of types were fixed before the years that decide them were read ([`plans/`](plans)).

## Start here
`python recount_from_scores.py` counts all 1152 numbers of [`results/numbers.json`](results/numbers.json) again from the stored scores and rows, one line each, PASS or FAIL. It takes a few seconds and needs numpy alone. Names that begin with `second.` belong to the second operator.

## Folders
| folder | content |
|---|---|
| [`newtype/`](newtype) | the programs as they ran: `record.py` (downloads, daily tables, disk types), `count.py` (which types have a visible beginning), `windows.py` (draws two weeks of up to 5,000 disks for each type and quarter, and the two weeks before every failure), `models.py`, `settings.py` (scores: equal weights, ridge regression, boosted trees; limits), `choose.py`, `design.py` (choice of the settings), `main.py` (both tests, the rivals, the first two years of a type), `evaluate.py` (verdicts, intervals, tables), `pack.py` |
| [`tests/`](tests) | invented records in the form of the public one, with known answers; every step is counted a second time with plain loops |
| [`data/`](data) | what the programs start from: the count of the types, the settings of the main run, the types that served to choose the settings |
| [`plans/`](plans) | the plans, what was changed afterwards, and the checksums |
| [`results/`](results) | `main.json` (one share for each type, model and draw, and one call for each failure), `note.json` (the 46 archives with size and SHA-256, disks in service by week), `tables/` (as the main run wrote them), `scores_tests.npz` and `scores_first_years.npz` (the scores behind the limits), the CSV files that were added after the run (among them `rule_rows.csv`: one row for each disk type, rule and quarter, and `two_years.csv`: the first two years of thirty types), `numbers.json`, and what the analyses added after the tests wrote (`sensitivity/`, `limit_pairs.csv`, `falls.csv`) |
| [`added_later/`](added_later) | programs written after the main run: they keep its scores, learn the points that the package lends, make the four descriptions that are marked as added later, count the limits at a target of 0.1 percent (`strict_limit.py`, and `strict_recount.py` once more with other code), and count what each rule gives an operator (`rules_table.py`, `two_years.py`; `rules_recount.py` counts both again without shared code; `equal_rate.py` sets the plainest rule and the scores to the same number of false alarms); how sensitive the second test is (`sensitivity.py`, and `sensitivity_recount.py` once more with other code; plan in `plans/PLAN_SENSITIVITY.md`), the differences of failures found with their intervals (`limit_pairs.py`, written for this repository), and how often a counter falls (`count_falls.py`) |
| [`second_program/`](second_program) | both tests and a third of the first two years once more with own reader, solver and limits; what it printed is stored beside it |
| [`second_operator/`](second_operator) | the same two questions at a second operator (ZTE, record SMART-Z): `program/` as it ran (`count2.py` fetches the files and counts disks, `second.py` draws the two weeks, `judge.py` makes both tests, `prepare_first.py` makes what the first operator hands over, `power.py` was run before the plan was fixed), `tests/` on made records with known answers, `recount2.py` with its output (other reader, solver, limits and trees), `after_test.py` (looked at afterwards; `second_signs.py` counts it again with own code, its output in `second_signs.txt`), `keep_second.py` (keeps the scores) |
| `recount_from_scores.py`, `recount_second_operator.py`, `tables_from_results.py` | the numbers again from the stored rows; the tables of the front page |

## What is stored, and what is not
The daily rows of the operator are not in this repository, and neither are the drawn two weeks of single disks. Stored are counts, shares and scores. In `scores_tests.npz` a name such as `ST8000DM002/quarter2/healthy` holds the different scores of the healthy windows of this type in this quarter, from high to low, and `healthy_number` says how often each occurs; `sets` are the windows on which the own limit is set, `others` those of all other types with the disks in service as weights (the highest fifth score by score, the rest as one sum). `year/borrowed` and `year/own50` hold the scores of the year after the 50th failure by the two models.

Of the second operator `results/second_operator/` holds the shares and calls of the run (`result2.json`), its tables and verdicts, the numbers of disks by type (`count.json`) and what was looked at afterwards (`after_test.json`); `scores_second_operator.npz` holds the scores behind the limits in the same form, and for each of ten models the highest healthy scores of a half-year and the score of every failure. `second_operator/program/first_operator_models.npz` holds the models and limits that the first operator hands over. The file `first_operator.npz` of the run also holds windows of his disks and is not contained.

## Repeating the runs
Eight processors, 16 GB of memory and 60 GB of disk are enough. The programs download 46 archives (37 GB) from the operator and print size and SHA-256 of each; compare them with `results/note.json`.
```bash
pip install numpy polars scikit-learn                                        # we used Python 3.13, numpy 2.4.6, scikit-learn 1.6.1
python -m newtype.count                                                      # 17 minutes: which types begin within the record, and when did their first failures come?
python -m newtype.windows fort                                               # 15 minutes: two weeks of disks from the daily tables
python -m newtype.main fort data/design.json main.json                       # 8 minutes: both tests, the rivals, the first two years
python -m newtype.evaluate main.json tables                                  # verdicts, intervals, tables
```
What each rule gives an operator comes from the packed windows of the main run: `python -m newtype.pack fort pack`, then `python added_later/rules_table.py pack`, `python added_later/two_years.py pack`, and the second count `python added_later/rules_recount.py .` (needs pandas and scipy).

The analyses added after the tests run from the stored files, without the archives: `python added_later/sensitivity.py . out/sensitivity`, `python added_later/sensitivity_recount.py . results/sensitivity/analyses.json` (needs scipy) and `python added_later/limit_pairs.py out/limit_pairs.csv`. `python added_later/count_falls.py pack` needs the packed windows of the main run (`newtype.pack`, as below) and writes `results/falls.csv`.

The second operator: `python run_odunc_benchmarks.py --list` in the folder above names the four commands of that run. Its programs are tested on made records with `PYTHONPATH=$PWD python second_operator/tests/test_second.py SCRATCH_FOLDER` and, with the file `first_operator.npz`, `PYTHONPATH=$PWD python second_operator/tests/test_judge.py SCRATCH_FOLDER first_operator.npz` (a minute each; they need polars, pyarrow and scikit-learn).

A smaller run: name a few archives in `NT_FILES`, and the number of processors in `NT_WORKERS`.

Two things in the record to know: the table of 25 February 2018 ends its lines with carriage returns, and three tables (2 November 2014, 1 November 2015, 30 January 2017) hold only the line of names. The reader takes care of both.
