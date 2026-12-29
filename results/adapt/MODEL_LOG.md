# The method for tools that were never seen: every version tried

Written by `src/adapt.py scores`. Claude validation users, so this is a rehearsal and not blind.
Noise bar 0.0041. Lambda: {'gru': 3, 'trees': 10}. Mean of seeds 0, 1, 2 (trees: one run).

| Tool names / model | PR-AUC per user | After tool | First 50 (pooled) | Loss |
|---|---|---|---|---|
| hidden/7 local trees | 0.6938 | 0.4318 | 0.4984 | 0.4227 |
| hidden/gru hiding fixed | 0.8037 | 0.5657 | 0.8005 | 0.3083 |
| hidden/gru hiding personal | 0.8102 | 0.5840 | 0.7800 | 0.2889 |
| hidden/gru hiding scale and shift | 0.8006 | 0.5613 | 0.8008 | 0.3042 |
| hidden/gru normal fixed | 0.7695 | 0.4849 | 0.7567 | 0.3583 |
| hidden/gru normal personal | 0.7918 | 0.5391 | 0.7534 | 0.2996 |
| hidden/gru normal scale and shift | 0.7644 | 0.4810 | 0.7717 | 0.3270 |
| hidden/gru unchanged | 0.7105 | 0.3641 | 0.7151 | 0.3994 |
| hidden/own record table | 0.7454 | 0.4582 | 0.7891 | 0.3272 |
| hidden/trees hiding fixed | 0.8110 | 0.5847 | 0.8194 | 0.3027 |
| hidden/trees hiding personal | 0.8152 | 0.5971 | 0.8032 | 0.2900 |
| hidden/trees hiding scale and shift | 0.8105 | 0.5847 | 0.8224 | 0.2955 |
| hidden/trees normal fixed | 0.7981 | 0.5470 | 0.7990 | 0.3239 |
| hidden/trees normal personal | 0.8083 | 0.5747 | 0.8050 | 0.2948 |
| hidden/trees normal scale and shift | 0.7970 | 0.5438 | 0.8131 | 0.3026 |
| hidden/trees unchanged | 0.7251 | 0.3872 | 0.7619 | 0.3862 |
| known/7 local trees | 0.6938 | 0.4318 | 0.4984 | 0.4227 |
| known/gru hiding fixed | 0.8328 | 0.6397 | 0.8526 | 0.2910 |
| known/gru hiding personal | 0.8372 | 0.6470 | 0.8122 | 0.2738 |
| known/gru hiding scale and shift | 0.8320 | 0.6386 | 0.8514 | 0.2864 |
| known/gru normal fixed | 0.8328 | 0.6374 | 0.8480 | 0.2915 |
| known/gru normal personal | 0.8384 | 0.6475 | 0.8034 | 0.2736 |
| known/gru normal scale and shift | 0.8318 | 0.6367 | 0.8414 | 0.2866 |
| known/gru unchanged | 0.8329 | 0.6373 | 0.8486 | 0.2915 |
| known/own record table | 0.7654 | 0.5133 | 0.8219 | 0.3164 |
| known/trees hiding fixed | 0.8274 | 0.6290 | 0.8515 | 0.2996 |
| known/trees hiding personal | 0.8308 | 0.6407 | 0.8293 | 0.2844 |
| known/trees hiding scale and shift | 0.8270 | 0.6282 | 0.8546 | 0.2888 |
| known/trees normal fixed | 0.8333 | 0.6364 | 0.8560 | 0.3002 |
| known/trees normal personal | 0.8364 | 0.6466 | 0.8289 | 0.2834 |
| known/trees normal scale and shift | 0.8325 | 0.6366 | 0.8573 | 0.2877 |
| known/trees unchanged | 0.8313 | 0.6334 | 0.8564 | 0.3008 |

## Comparisons

Keep = gain above the noise bar and better in at least 4 of 5 rounds.

| Comparison | Difference | 95% interval | Users better | Rounds better | Rule |
|---|---|---|---|---|---|
| hidden/gru hiding personal minus gru normal fixed | +0.0406 | [+0.0291, +0.0536] | 26/29 | 5/5 | KEEP |
| hidden/gru hiding personal minus gru unchanged | +0.0997 | [+0.0819, +0.1189] | 29/29 | 5/5 | KEEP |
| hidden/gru hiding personal minus gru hiding fixed | +0.0065 | [+0.0007, +0.0121] | 21/29 | 4/5 | KEEP |
| hidden/gru hiding personal minus gru normal personal | +0.0183 | [+0.0118, +0.0254] | 26/29 | 5/5 | KEEP |
| hidden/gru hiding personal minus gru hiding scale and shift | +0.0095 | [+0.0043, +0.0148] | 23/29 | 5/5 | KEEP |
| hidden/gru hiding fixed minus gru normal fixed | +0.0341 | [+0.0249, +0.0457] | 29/29 | 5/5 | KEEP |
| hidden/gru normal fixed minus gru unchanged | +0.0591 | [+0.0475, +0.0719] | 29/29 | 5/5 | KEEP |
| hidden/gru normal personal minus gru unchanged | +0.0813 | [+0.0675, +0.0959] | 29/29 | 5/5 | KEEP |
| hidden/trees hiding personal minus trees normal fixed | +0.0172 | [+0.0091, +0.0257] | 26/29 | 5/5 | KEEP |
| hidden/trees hiding personal minus trees unchanged | +0.0902 | [+0.0678, +0.1145] | 29/29 | 5/5 | KEEP |
| hidden/trees hiding personal minus trees hiding fixed | +0.0042 | [-0.0006, +0.0087] | 18/29 | 4/5 | KEEP |
| hidden/trees hiding personal minus trees normal personal | +0.0070 | [+0.0043, +0.0097] | 25/29 | 5/5 | KEEP |
| hidden/trees hiding personal minus trees hiding scale and shift | +0.0048 | [+0.0002, +0.0092] | 20/29 | 5/5 | KEEP |
| hidden/trees hiding fixed minus trees normal fixed | +0.0130 | [+0.0067, +0.0202] | 25/29 | 5/5 | KEEP |
| hidden/trees normal fixed minus trees unchanged | +0.0730 | [+0.0513, +0.0964] | 28/29 | 5/5 | KEEP |
| hidden/trees normal personal minus trees unchanged | +0.0832 | [+0.0620, +0.1064] | 29/29 | 5/5 | KEEP |
| hidden/gru hiding personal minus trees hiding personal | -0.0051 | [-0.0136, +0.0015] | 13/29 | 2/5 | KILL |
| hidden/gru hiding personal minus 7 local trees | +0.1163 | [+0.0915, +0.1419] | 29/29 | 5/5 | KEEP |
| hidden/gru hiding personal minus own record table | +0.0647 | [+0.0465, +0.0839] | 27/29 | 5/5 | KEEP |
| known/gru hiding personal minus gru normal fixed | +0.0045 | [-0.0015, +0.0103] | 19/29 | 4/5 | KEEP |
| known/gru hiding personal minus gru unchanged | +0.0043 | [-0.0016, +0.0102] | 19/29 | 4/5 | KEEP |
| known/gru hiding personal minus gru hiding fixed | +0.0044 | [-0.0005, +0.0093] | 18/29 | 4/5 | KEEP |
| known/gru hiding personal minus gru normal personal | -0.0011 | [-0.0029, +0.0005] | 12/29 | 1/5 | KILL |
| known/gru hiding personal minus gru hiding scale and shift | +0.0052 | [+0.0002, +0.0103] | 18/29 | 4/5 | KEEP |
| known/gru hiding fixed minus gru normal fixed | +0.0000 | [-0.0030, +0.0029] | 14/29 | 2/5 | KILL |
| known/gru normal fixed minus gru unchanged | -0.0001 | [-0.0003, +0.0000] | 12/29 | 2/5 | KILL |
| known/gru normal personal minus gru unchanged | +0.0055 | [+0.0002, +0.0107] | 18/29 | 4/5 | KEEP |
| known/trees hiding personal minus trees normal fixed | -0.0025 | [-0.0068, +0.0014] | 14/29 | 1/5 | KILL |
| known/trees hiding personal minus trees unchanged | -0.0005 | [-0.0054, +0.0041] | 15/29 | 3/5 | KILL |
| known/trees hiding personal minus trees hiding fixed | +0.0034 | [-0.0020, +0.0085] | 19/29 | 4/5 | KILL |
| known/trees hiding personal minus trees normal personal | -0.0056 | [-0.0094, -0.0024] | 6/29 | 1/5 | KILL |
| known/trees hiding personal minus trees hiding scale and shift | +0.0038 | [-0.0010, +0.0083] | 21/29 | 4/5 | KILL |
| known/trees hiding fixed minus trees normal fixed | -0.0059 | [-0.0095, -0.0025] | 4/29 | 0/5 | KILL |
| known/trees normal fixed minus trees unchanged | +0.0020 | [+0.0002, +0.0039] | 14/29 | 4/5 | KILL |
| known/trees normal personal minus trees unchanged | +0.0051 | [+0.0006, +0.0100] | 18/29 | 4/5 | KEEP |
| known/gru hiding personal minus trees hiding personal | +0.0065 | [+0.0014, +0.0112] | 22/29 | 4/5 | KEEP |
| known/gru hiding personal minus 7 local trees | +0.1434 | [+0.1138, +0.1729] | 29/29 | 5/5 | KEEP |
| known/gru hiding personal minus own record table | +0.0719 | [+0.0571, +0.0886] | 29/29 | 5/5 | KEEP |

Lambda values tried (names hidden, seed 0): gru: 3 -> 0.8084, 10 -> 0.8079, 30 -> 0.8069, 100 -> 0.8062; trees: 3 -> 0.8136, 10 -> 0.8152, 30 -> 0.8151, 100 -> 0.8146
