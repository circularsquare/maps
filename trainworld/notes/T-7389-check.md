Checked by reading only, nothing run. Paths are under `trainworld/sim/src/track/` in tree t7227. The fault is real and one switch is the right fix, but two parts of the plan are wrong as written.

**1. Simplest model**

VERDICT: simplest

- `sketch(_, false)` and `apply_and_derive_trial` do cut hosts today: `world/reroute.rs:9-11` leads to `apply_host_edit`, `world/ops.rs:602-653`.
- Turning that off in one place and deleting `sketch_partial` beats fixing each tool. No old path is kept.
- The assert is not part of the simplest model (fix 1).

**2. Edit time:** edit time ok. Unchecked sketches do less work. The extra sketch in `passing_cuts` runs only for double-to-single rebuilds at passing stations.

**3. Derived state:** derived state: none.

**4. Visible:** visible: as asked, once fix 2 is in.

**5. Limits:** limits: ok. There are no speed or memory stop rules, and no rule row is reworded. R97 goes from 2 to 3 tests (max 5).

**6. Gaps**

gaps: two must be fixed, three are small.

**Fix 1: the `apply_raw` assert fires on every redo of a cut host.**
- Undo and redo replay stored inverses, which hold plain `Op::Edge` records and no `Op::Split` (`UndoLog`, `world/ops.rs:201-225`; the split's own batch, `:999-1014`).
- Redo therefore writes the first half, ending at the blueprint node, onto the whole host that still lists that node. That is exactly what the assert forbids, and the `Op::Split` exemption doesn't cover it.
- `t7227_a_cut_host_edits_as_its_split_twin` does this at `wasm/addtrack_tests.rs:894`, so the full suite would panic. The new test's own redo would too.
- Drop the assert. The new test guards the rule. Also drop "apply_raw forbids..." from the invariant.

**Fix 2: passing loops for a new station rely on the cut the plan removes.**
- `with_loops` sketches the new station, then works out the loop on the sketched track (`wasm/stations.rs:970-972`). Today that sketch cuts the host at a blueprint branch, so the loop stops there.
- `station_windows` and `anchor_stretch` don't look at blueprint nodes (`loops.rs:250-277`, `net/stations.rs:1641-1649`). After the switch the loop runs past the branch.
- If the loop's end falls within 5 m of the branch (a branch about 20 to 30 m past a rail platform's end), the later cut at the branch fails with `SplitPoint` (`net/paths.rs:603-606`). `apply_host_edit` passes that on (`world/ops.rs:648-651`) and the station is refused.
- Today that placement writes back a shortened piece, so it isn't correct now either. But the refusal is new and isn't in goal Track 9's list. In the split twin the loop simply ends at the branch.
- Make the loop windows stop at the host's blueprint nodes, snapping within `CUT_ROOM_M`. `loop_splits` must then reuse the blueprint node, as `pick_split_node` does (`wasm/rebuild.rs:46`): it always allocates a new one (`loops.rs:489`), which `Op::Split` rejects at a blueprint node (`world/ops.rs:957`).
- Add `loops.rs` to the production files, and a test case with a branch about 25 m past the platform.

**Small**
- **Wrong names:** `crossover_pair_ops` and `crossover_single_ops` don't exist. The calls are in `plan_crossover_ex` and `plan_crossover_across` (`wasm/crossovers.rs:445`, `:509`). `rebuild_pick` is private, so the test should call `rebuild_parts` (`wasm/rebuild.rs:1929`).
- **Stop rule:** it covers only the first failing case. Say that each of the other cases must also fail before the fix, or be reported as not reproducing.
- **Missing from the audit:** Add track's kept trials (`wasm/crossings.rs:396-400`). They are safe: every try is built before anything is kept (`:292-296`).

**The three things you asked to check hardest**
- **Tools called real:** the read-then-write pattern is there in all five:
  - platform and passing tracks: `addtrack.rs:660-676`
  - rebuild: `wasm/rebuild.rs:1531` and `:1616-1631`
  - links: `wasm/links.rs:1290`, `:1343`, `:1381`
  - routes: `wasm/route.rs:888`, `:923`, `:1032` (I did not open `:1819` or `:2230`)
  - stations: `wasm/stations.rs:983-1005` and `:1813-1826`
- **Tools called safe:** rebuild's kept trials are safe for the reason given. Solo and group ops are built on untouched track (`wasm/rebuild.rs:1273-1275`).
- **Does one place cover every writer:** yes for the unchecked sketches. Of the checked trials, only `passing_cuts` reads records and writes them back, and the plan handles it. The checked `sketch(_, true)` calls I opened in `route.rs` and `flyover.rs` only test and undo.
- **New refusals:** one, fix 2.

**Commands:** I read the allowlist but did not run it on each command. The plan's "`held-saves.mjs` passes on master" gives no result to point to, so add one.

**Goals**
- goal T6: true after this plan, with fix 2. The plan's test must show it, since the fault has never been run.
- goal T9 further away: a station near a blueprint branch can be refused for a reason not on its list. Fix 2 removes this, so Anita needs no ask if it goes in the plan.
- No other goal is further away.

CHECK: PASS WITH FIXES

VERDICT: PASS (with fixes 1 and 2 written into the plan before launch)
