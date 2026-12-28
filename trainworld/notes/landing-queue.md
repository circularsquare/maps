# Trees waiting to land (landing agent, 12-28 11:05)

How: docs/orchestrator/landing.md. Master 93a0b5253 holds T-8106 A, T-8115 with T-7751 and T-7302, full tests green. The conflicts below were tried against that same code.
Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile and the nearest tests, then push once: `git push origin tw/stackN` (10 GitHub runs a day; at least 5 used on 12-28 by 11:05).
`agent_cargo.py --tree stackN test --full` waits for it. Here: the save tests (notes/T-8064.md), WASM, edit-work big and typical, held saves. The round is at most four sim trees.

## Next round (all four want GitHub's full run)

- **t3654, drawing tool (T-3654)**: uncommitted on bf979b7f1, 27 changed files and 6 new. The save header gets drawings: `sim/save-levels/T-3654.level` beside maglev's T-7999.level
  (body 19), so look at the level number after the rebase and run the save tests. Conflicts: `i18n/context.json`, `messages/en.json` (both sides add keys: keep both).
  After the rebase compare the "All purposes" menu's letters with master's; still larger: tell the orchestrator first. Changelog t3654-1 "you can draw on the map" stands in
  area `schematic`: the orchestrator wants `other`, feature. Close: "T-3654: players can draw on the map." --change feature.
- **t8057 (T-8057, T-8000)** at 83a6a24a2, clean, with the cloud's **T-8108** (d92ea18db, d2845985d on origin/claude/busy-meitner-43a701; only those two): put them into t8057.
  No conflict but next.json. Its row R78 names one more code place, words unchanged. Changelog: one item each, there. Close all three, --change fix:
  "T-8000: no blueprint edit moves or shortens a built station.", "T-8057: a blueprint's elevation or type change survives a planned move.",
  "T-8108: a dragged branch ends at the level of the track it joins." Goal Track 9's new refusal is on master (3f030547e).
- **t6187 (T-6187)**: its branch tip ff6311441 is the old stack20, which is on master in another form. Its own work is only the three uncommitted files (notes/T-6187.md,
  wasm/spread_tests.rs, wasm/stroke.rs), no conflict. Don't rebase it: copy that diff into a new tree. Close; the rest is T-8144. Its sentence: from its note.
- **t8132 (T-8132 landing 1)** at 798025629, clean. Checked (r-9b62cebc): held saves 0 failures, edit-work the same in all steps. One conflict with T-8115 in `wasm/turns.rs`: read both sides, it isn't an import.
  Landing 2 is T-8135, so T-8132 closes: "T-8132: a crossover goes in the nearest place where its own track may lie." --change fix.

## After that

- **t7805 (T-7805)**: 7 uncommitted files on t8115's tip 2ae3ae08f, in review. No conflict but next.json; t8115's own commits are on master, so take only the uncommitted diff.
- **t8127 (T-8127)** at 5133339e4, clean, no sim/ and no conflict: fits any gap, once the orchestrator has its last comparison. Changelog t8127-1. Its branch also carries item c079 (Berlin): master has it.
- **t8002 (T-8002, the Modes window's figures)**: builder done, 41 uncommitted files on 6ef0f805b, so maglev is in. It touches sim/ (`app_tables.rs`, `params.rs`), so it needs GitHub's run.
  `game/trackSpecs.ts` is generated: on a conflict run `write_track_specs` again, don't merge by hand.
- **t7758 (T-7758)**: done, uncommitted on 2e1c89d54. All of it is sim/ (save repairs, pasting), so it wants GitHub's run, the save tests and held saves. It changes `save/migrate_runs.rs`, as T-8106 did.
- **App only, any gap**: **t8149 (T-8149)**, uncommitted on e8b61f0f9, 4 new files, one changelog item; **t8164 (T-8164)**, uncommitted on 7ab71fa68, one changelog item. Both change `game/ui.ts`.
- **t8111**: uncommitted (3 files), no sim/. Only after world data says its night run of 12-28 is synced or undone.
- **t7559**: uncommitted (9 files). Never before world data says so.

## Later

- At the next full 8800 build: no `__LOGO__` left and the data address filled in, in the built index.html. Smoke over the landings after 4197dca0b.
- Never remove: t8000, t8016, t7559, t5900, t7336, round-bench.
