# T-6807 probe 2 (tree t6807, DEV, NYC, one edit_bench run under bench_hold -Cores 4, 118 s)

The brief's command ran with `--runs` at its in-tree default of 1, so each edit has ONE sample (sample 1). There are no
samples 2 and 3. The end drop is the first edit after load. The middle drop and endLineAt are later edits in the same run.
Counters were scratch `w.p_*` fields; removed, tree diff back to its start (typecheck passes).

| count | end drop (first edit) | middle drop | endLineAt |
|---|---|---|---|
| ribbonSlots dirty.size | 42 | 1 | 10 |
| near.size | 105 | 6 | 14 |
| lines redone | 14 | 2 | 2 |
| slots different, prof differs (visibly moved) | 7 | 0 | 1 |
| slots different, only traffic/ribbon ids | 7 | 2 | 0 |
| ribbonSlots whole | no | no | no |
| line 1 changed edges outside record's set | 30 | 1 | 1 (not line 1's drop) |
| ... by field: window / tracks / key / direction / count | 0 / 0 / 29 / 0 / 1 | 0/0/1/0/0 | 0/0/0/0/1 |
| speeds loop failed samePhasesOf | 108 | 0 | 0 |
| w.speeds / speedsMade | 108 / 106 | 0 / 212 cum. | 1 / 215 cum. |

End drop: 14 lines redone, 7 had a prof change (a slot position moved), 7 only had new ribbon ids (traffic). Of line 1's
30 changed edges outside record's 12, 29 differ only in `key` (same window, tracks, direction) and 1 in stroke count.
Rule: "b" (key churn). Caveat: this is sample 1, whole-save-adjacent work (nNodes 1661, nLines 109, w.keptAll 276), so
"stop" (widening is a first-edit effect) cannot be ruled out; no sample 2-3 of the end drop exists in this run.
T-6837: 108 of 109 retimed on sample 1; samples 2-3 not measured.

Benchmark runs: 1 edit_bench run, about 2 minutes (plus about 3 for build and startup).

## Second run, `--runs 3` (same counters, removed again)

| sample | end drop dirty / near / redone | prof differs / only ids | line 1 outside record: key / window / tracks / dir / count | speeds failed samePhasesOf | middle drop dirty / near / redone |
|---|---|---|---|---|---|
| 1 | 42 / 105 / 14 | 7 / 7 | 29 (of 30) / 0 / 0 / 0 / 1 | 108 | 1 / 6 / 2 |
| 2 | 40 / 103 / 14 | 7 / 7 | 28 (of 29) / 0 / 0 / 0 / 1 | 108 | 1 / 5 / 2 |
| 3 | 38 / 101 / 14 | 7 / 7 | 28 (of 29) / 0 / 0 / 0 / 1 | 108 | 1 / 6 / 2 |

Middle drop: 0 prof differs, 2 only ids, line 1 key 1, speeds 0. endLineAt's counters were printed for sample 1 only
(dirty 10, near 14, redone 2, prof 1, speeds 0); samples 2-3 of it did not log ribbonSlots counters.
The widening is not a first-edit effect: samples 2-3 match sample 1. Rule: "b" (stroke keys churn: about 28 of 29 outside
edges differ only in `key`). T-6837: 108 retimed lines hold on samples 2-3.
