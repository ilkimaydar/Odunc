# Data source, checksums and terms

| data | source | what is fetched | terms |
|---|---|---|---|
| Drive Stats: one row for each hard disk and day, with the disk type, a failure flag and the counters that the disk reports about itself | Backblaze, https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data | 46 archives, April 2013 to September 2026, 37 GB; name, size in bytes and SHA-256 of each as our run read them stand in [`results/note.json`](results/note.json) | free to use under three conditions of the operator: name Backblaze as the source, you alone are responsible for how you use the data, do not sell the data to anyone |

**What of it is in this repository.** Counts, shares and scores that we made from it. No daily row, no serial number, no reading of a single disk. Serial numbers are turned into numbers in memory and are written nowhere. The conditions above go with these counts: name Backblaze, and do not sell them as data.

A failure in the record is a disk that the operator has taken out, because it stopped working or because it was likely to. He split them once, for the third quarter of 2024: 640 had stopped, 721 were taken out beforehand (https://www.backblaze.com/blog/backblaze-drive-stats-for-q3-2024/). He also names the five counters that make him look at a disk (https://www.backblaze.com/blog/what-smart-stats-indicate-hard-drive-failures/): 5, 187, 188, 197 and 198.
