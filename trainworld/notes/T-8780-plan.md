# T-8780: the cleanup preview says what deleting an undo copy really frees

`disk.py --prune --dry-run` lists each undo copy at the sum of its files' sizes. Most of those files are hard links that a freeze also holds, so deleting the copy frees far less (four copies listed at 24 GB would free 3.2, world data 01-01).

**Invariant: the size on an undo copy's line counts a file only if every one of its links lies inside that copy.**

In `list_undo_copies`, while walking a copy, count the links seen per file (device and file number) and compare with the file's own link count: equal means its size is freed, more elsewhere means 0. The line becomes "undo copy X: frees 0.8 GB of 6.1, 5 days old". Two copies that share a file only with each other: each alone frees nothing, so a last line gives what deleting all of them together frees, by the same rule over all copies at once.

It only reads. Nothing it may delete changes, and it still deletes no undo copy.

## Production files
- trainworld/tools/ops/disk.py#list_undo_copies
- trainworld/tools/ops/test_disk.py#*

## Done when
- A test with real hard links in the temp folder: a file held only by the copy, one shared with a folder outside, one linked twice inside the copy, and one shared by two copies. Seen to fail first.
- `disk.py --prune --dry-run` on this PC: its undo lines in the report, old and new, and the seconds it takes (within a few seconds of today's).
