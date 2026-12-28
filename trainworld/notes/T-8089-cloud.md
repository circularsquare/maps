# T-8089: the full Rust tests of `tw/stack12`, run in the cloud (2026-12-28)

Commit tested: d906bd729eb570008bcf1f0c8d4b6615ddc09068 (T-8103, T-8112, T-7779, T-8089), in a clone of its own, nothing changed in it.
rustc 1.99.0, Linux, 4 threads. `cargo test --profile agent --lib`, then with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

No failures, so nothing was run at e3d86afa3 (the orchestrator runs that one in full).

**Skipped: 22 tests, all in what `T-8064.md` "Tests the cloud and GitHub skip" names.** They count as passed but test nothing, or only in part, here.
Read from the output of each test in a second run with demand, which also passed.
- 10 for the saves: four `t7112_her_...`, `t7112_ways_after_an_edit_match_a_reload` (in part), `t7118_her_warsaw_joints_heal_on_load`,
  `t7209_her_legionowo_split_joins_on_load`, `t7237b_owed_work_reads_only_changed_lines`, `t7313_capacity_reads_follow_the_edit`,
  `t7314_settle_leaves_other_lines_alone` (in part).
- 1 for the Helsinki save: `t7617_her_helsinki_strokes`.
- 11 for the market packs, with demand only: `far_explorer_and_bubble_trips_are_the_corridors` and ten that need Tokyo's pack.

Still to run on the computer with the files: the saves command, on this commit. From e3d86afa3 to here nothing under `sim/src/demand` changes,
so the market packs command counts for both if it is run on e3d86afa3.
