# Data source, checksums and terms

| data | source | what is fetched | terms |
|---|---|---|---|
| Drive Stats: one row for each hard disk and day, with the disk type, a failure flag and the counters that the disk reports about itself | Backblaze, https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data | 46 archives, April 2013 to September 2026, 37 GB; name, size in bytes and SHA-256 of each as our run read them stand in [`results/note.json`](results/note.json) | free to use under three conditions of the operator: name Backblaze as the source, you alone are responsible for how you use the data, do not sell the data to anyone |
| SMART-Z: scans of 147,496 disks of ZTE with their counters, and the operator's list of 711 disks that went offline | S. Wei, H. Yang, Z. Chen and P. Wang, A self-monitoring analysis and reporting technology dataset of 147,496 hard disks, Scientific Data 12, 1125, 2025, https://doi.org/10.1038/s41597-025-05457-z; files at https://doi.org/10.17605/OSF.IO/24Y6G | the files named in [`results/second_operator/count.json`](results/second_operator/count.json) with size and SHA-256, 2.5 GB; March 2017 to February 2018 | CC BY 4.0 |

**What of it is in this repository.** Counts, shares and scores that we made from both. No daily row, no serial number, no reading of a single disk. Serial numbers are turned into numbers in memory and are written nowhere. The conditions above go with these counts: name Backblaze, and do not sell them as data; name the authors of SMART-Z.

A failure in the record of Backblaze is a disk that the operator has taken out, because it stopped working or because it was likely to. He split them once, for the third quarter of 2024: 640 had stopped, 721 were taken out beforehand (https://www.backblaze.com/blog/backblaze-drive-stats-for-q3-2024/). He also names the five counters that make him look at a disk (https://www.backblaze.com/blog/what-smart-stats-indicate-hard-drive-failures/): 5, 187, 188, 197 and 198.
