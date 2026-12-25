# Both sides at their strongest: the choice of the settings
Written before the program and before the run. It follows a review inside the project; the words in quotation marks are from there. Development data only: the six open archives, July 2023 to December 2024.

## What it decides
1. "The trial on the settings months chooses one N and one O on the development data; the closed data choose nothing. If equal weights come within one point of the best borrowed model, N is equal weights."
2. "If H1 would end with a verdict with a chance below 0.80 in one of two worlds (the truth as in the trial on the settings months; own failures worth six points), with the number of types from the count, then H2 is the main test, and H1 is printed as an estimate with its interval and without a verdict."

## Fortnights (package/newtype/windows.py, tested against plain loops)
- Every quarter is cut into six fortnights. A disk gets one of them by a number computed from its serial number. Up to 5,000 disks for each type and quarter, of types with at least 500 disks in service.
- **Healthy, for learning and for a limit on day D:** ended at least 30 days before D, no flag up to D. **Healthy, for counting false calls:** no flag from its first day to 30 days after its end. Nobody needs to know more of the future than 30 days.
- **Failing:** the 14 days up to the day before the flag. A fortnight has the score of its worst day.
- **Twelve columns:** the raw counters 5, 187, 188, 197, 198, 199 and their rises within seven days, each as round(4 log2(1 + value)). Age is left out, because it helped no side in an earlier trial. Temperature is left out too; whether that costs anything shows the comparison with an earlier trial (0.678 and 0.688 for the borrowed models, 0.678 for own ridge with 40 failures).

## Time and types
D is 1 January 2024. Learning: failures and healthy fortnights before D. Test: the failures and the healthy fortnights of 2024. Types with at least 30 failures in 2024 are tested with N, those with at least k failures before D with O. k = 5, 10, 20, 30, 50, six random draws of the k failures for every setting.

## N, the best without a failure of the type: 20 settings
Equal weights (each column divided by its spread among healthy fortnights of the other types; one setting). Ridge regression on all other types with seven penalties (0.0001 to 100 for each failing fortnight), and with every lending type counted the same with three (0.001, 0.1, 10). Boosted trees on all other types with 4, 8, 15 and 31 leaves (100, 100, 150, 200 rounds), each with penalty 1 and 100, and one with every type counted the same.

## O, the best that may use the k failures: 20 settings
- Own data only: ridge drawn to zero (penalty of 0.1, 1, 10, 100 failing fortnights), to equal weights (1, 10, 100), to the borrowed weights (1, 10, 100; borrowed ridge with penalty 0.01), trees (4 leaves with 50 rounds; 15 with 150).
- Own and borrowed data together: ridge drawn to zero with the own failures counted once, ten times, and as much as all lenders; ridge drawn to equal weights and to the borrowed weights (penalty 100, own counted ten times); trees with the own failures counted once, ten times, and as much as all lenders.
When weights are drawn to a target, the size of the target is free.

## Limits
- **Of the test year:** exactly one of 100 healthy fortnights of the type in 2024 is called, and as a second level one of 1,000 (types with at least 10,000 healthy fortnights in 2024). Ties at the limit are broken at random; we compute the expected share, so both sides spend the same.
- **From the past:** set at the end of a quarter from the healthy fortnights of that quarter, used in the next, for the four quarters of 2024: *own* from the type, *common* from all other types, weighted by their disks in service. Miss of a type: geometric mean over the four quarters of the larger of false calls/promise and promise/false calls; a share below one twentieth of the promise is read as one twentieth.

## Choice and rules, fixed now
- **N:** the setting with the highest mean share of failures found over all tested types, limit of the test year, one of 100; equal weights if they come within one point of the best borrowed model.
- **O:** the setting with the highest mean over the types with k failures before D, at the k that the count gives (50 or 30).
- **Chance of a verdict for H1:** 4,000 simulated studies. Each draws as many types as the count gives (with replacement, whole families together), for each type one of its six draws and as many of its test failures as the count gives for the types (at least 30), takes the difference O minus N, shifts the mean of all types to the truth of the world (as measured; or +6 points) and asks for the 95 percent interval over types: held if below +3 points, refuted if above. Both worlds at least 0.80: H1 is the main test. Otherwise H2 is, and H1 is an estimate without a verdict.
- **Chance for H2** in the same way: lower limit of the typical ratio (miss of the common limit divided by miss of the own limit) above 1.
- If N turns out to need own failures after all, that is O ahead by more than six points on average at k = 50, the question has turned round: stop and report.

## Printed beside, without a verdict
All settings; the curve over k for O and for the best setting at each k; type by type; the second level; own limits from the past for O.

**Kept:** all fortnights of the run in one packed file, so that a second hand can check. Budget: about 20 machine minutes on 8 threads, up to 16 GB.
