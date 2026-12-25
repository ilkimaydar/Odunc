# The runs
Google Colab, high-memory runtime without a graphics processor, 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13, if nothing else is said. The commands run inside [`study/`](../study); `python run_odunc_benchmarks.py --run NAME` starts one. The folder `out` has to exist.

| name | minutes | what | command |
|---|---|---|---|
| settings | 17 | 20 settings for each side, tried on July 2023 to December 2024 alone | `NT_FILES="data_Q3_2023.zip data_Q4_2023.zip data_Q1_2024.zip data_Q2_2024.zip data_Q3_2024.zip data_Q4_2024.zip" python -m newtype.windows open_months && python -m newtype.choose open_months` |
| count | 17 | which disk types begin within the record, and when their first failures came; no value of a counter is read | `python -m newtype.count` |
| main | 22 | all 46 archives: both tests, the rivals, limits from fewer disks and older limits, the first two years of thirty types, verdicts and tables | `python -m newtype.windows fort && python -m newtype.pack fort pack && cp fort/note.json out/note.json && python -m newtype.main fort data/design.json out/main.json && python -m newtype.evaluate out/main.json out/tables` |
| second | 15 | both tests once more by the second program, from the packed windows of the run 'main' (on two processors) | `python second_program/recount.py pack data/design.json results/main.json` |
| scores | 4 | keeps the scores behind the tests and the first two years, and learns the points that the package lends (on one processor) | `PYTHONPATH=. python added_later/keep_scores.py pack data/design.json results/main.json out/scores_tests.npz && PYTHONPATH=. python added_later/keep_first.py pack data/design.json results/main.json out/scores_first_years.npz && PYTHONPATH=. python added_later/make_borrowed.py pack data/design.json out/borrowed.json` |
