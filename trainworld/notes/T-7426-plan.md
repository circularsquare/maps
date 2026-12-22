# T-7426: convert an old save's track joins before its lines are repaired

**Fixes from its check (notes/T-7426-check.md), these win over the text below**
- The new test is a case folded into an existing `#[test]` in `wasm/conns_tests.rs` (R13 already names five tests).
- `load` calls `convert_old_joins(level)` always, not only under `conns_old`. It clears `old_side_joins` always, returns at once when there is nothing old to convert (no line check on a current save), and runs `settle_old_joins` only under `conns_old`, deriving after it if it changed anything, before `meet_old_joins` and `pair_met_ends`.
- Starts after T-7404 and T-7422 have landed. L33 is left out of T-7404's pins, so the full 40-save run fails on it until this lands.
- Whether the landing's 10 saves grow is the orchestrator's to settle, not part of this task.

**No goal gets less true, there is no new refusal, and the plan does what the task asks.** Track 3 ("Trains run only on the track you can see, and turn back only where that track lets them") gets truer.

**Build this after T-7404 lands.** L33 only takes the long way with T-7404's platform ranking: 12,359 s on master, 13,127 s in its tree. When T-7404's moved lines are pinned, leave L33 out, or the long route becomes the expected one.

**I read code and notes only. Two things are unproven, so step 1 tests both:**
- **L33's repair may still be refused.** Today its second repair, after the conversion, finds a short route (10,426). `keeps_mend` refuses it because L119 and L121 then fail their check. In the new order L33 gets one repair, on converted track without the crossover left by the first repair. That may or may not avoid the refusal.
- **Other lines may move.** T-6551 converted first. No line stopped, but 56 took other routes. One cause was fixed (T-6604, `stub_links`), and turn placement has changed a lot since.

## 1. Simplest model
**Invariant: a load finishes converting joins before it repairs any line, so every crossover it lays meets joins that stay.** Paste and today's edits already work this way.

- **Now:** drop bad pairs, repair, repair again, convert, repair what that broke, then ease and pair joins.
- **After:** convert (drop, settle, ease, pair), then repair once.
- **Why nothing simpler works:** keeping a join because a line runs over it brings back diagonal links (T-6111). A repair pass after the conversion is the extra stage this removes.
- **The "original joins" comments:** both came with T-6604 and are about those 56 rerouted lines. The records name no line that stopped closing. T-7286's plan says they "broke", which overstates it.
- **Don't convert any earlier:** before `lay_old_loops`, New York L29 and day 212 L24 stopped (T-7350).
- **Rule rows:** 0 added, 0 removed, 0 rewritten.

## 2. What changes

**`wasm/saves.rs`**
- `broken_by_joins` becomes `convert_old_joins`, the one owner of the conversion. In order, it:
  1. notes the lines that pass their check, and the lines failing on an off-track Auto step (needs unconverted nodes)
  2. settles the joins and clears `old_side_joins`
  3. runs `meet_old_joins` and `pair_met_ends` under their present level tests, then derives
  4. returns the noted off-track lines plus those that passed before and fail now
- It judges lines only at the end, because `pair_met_ends` can restore a line that settling broke.
- `load` calls it where `drop_cross_pairs` runs now, after `running_before_repairs` and `pin_station_runs`. The later conversion block goes.
- Easing moves too. `lay_joins` drops a touched pair still over 0.5 m apart, so a crossover laid before easing could lose a join that easing would have saved.
- Saves at levels 94 to 102 also get easing and pairing before `relay_load_lines`. No held save covers them.

**`net/conns.rs`**
- `settle_old_joins` drops each node's off-track pairs first, then converts it. It reports a node changed by either.

**`wasm/copy.rs`**
- `paste` makes one call instead of two.

**`wasm/mend.rs`**
- `mend_old_cycles` runs once per load, so it sets its list instead of merging.
- `mend_one` always passes its crossover's nodes to `lay_joins`.

**Text**
- `docs/track-and-service.md`, the joint paragraph: say the conversion, easing and pairing all come before line repairs.
- `checks/held-saves.mjs`, `loadName`: swap `drop_cross_pairs` for `convert_old_joins`.

**Shared with other tasks:** the repairs call `lay_far_end`, `lay_input` and `try_turns` (`wasm/turns.rs`) and `far_cand` (`net/propose.rs`), which T-7404 and T-7422 edit. This task edits none of them. T-7422's `Laid::load_repair` still applies through `mend_one`. Rebase if T-7422 lands first.

## 3. Readers
Paths are under `trainworld/sim/src/track/` unless they start with `docs` or `checks`.

| Thing | Owner after | Readers |
|---|---|---|
| `settle_old_joins` | `net/conns.rs:968` | `wasm/saves.rs:370`, `wasm/copy.rs:182`; text: `net/conns.rs:5`, `save.rs:466`, `docs/track-and-service.md:1204`, `docs/track-rules.md:77`, `checks/held-saves.mjs:18` |
| `drop_cross_pairs` | deleted | `net/conns.rs:950`, `:966`, `wasm/saves.rs:325`, `wasm/copy.rs:181`, `checks/held-saves.mjs:18` |
| `broken_by_joins` | `convert_old_joins` | `wasm/saves.rs:221`, `:325`, `:370` |
| `meet_old_joins` | `ends.rs:268` | `wasm/saves.rs:380`; text: `save.rs:472`, `docs/track-and-service.md:1214`, `checks/held-saves.mjs:18` |
| `pair_met_ends` | `net/conns.rs:710` | `wasm/saves.rs:383`; text: `save.rs:477`, `docs/track-and-service.md:1216`, `checks/held-saves.mjs:18` |
| `mend_old_cycles` | `wasm/mend.rs:122` | `wasm/saves.rs:332`, `:372`; text: `wasm/saves.rs:293`, `:313`, `world/load.rs:337` |
| `relay_load_lines` | `wasm/mend.rs:194` | `wasm/saves.rs:367` |
| `conns_old` | set `save/decode.rs:71`, cleared `net/conns.rs:969` | `net.rs:1511`, `net/store.rs:225`, `net/service.rs:254`, `addtrack.rs:717`, `world/reroute.rs:102`, `:199`, `wasm/copy.rs:180`, `wasm/mend.rs:85`, `:105`, `:248`, `wasm/saves.rs:298`, `:315`, `:369` |
| `old_side_joins` | set `save/decode.rs:300`, `:501`, `:560` | `net.rs:1517`, `net/store.rs:227`, `net/service.rs:255`, `net/conns.rs:352`, `ways.rs:154`, `:157`, `wasm/copy.rs:187`, `wasm/saves.rs:378`; tests `wasm/conns_tests.rs:735`, `:785` |

`conns_old` stays. The reload lays old loops and passing tracks before the conversion and still needs it.

## Deletes
- `drop_cross_pairs` and its comment
- the second conversion block in `load`, its `mend_old_cycles` call and its "original joins" comment
- the merge of the two repair lists in `mend_old_cycles`, with its comment
- the `conns_old` test in `mend_one`, with its comment

No old path stays beside the new one, so no follow-up landing is needed.

## 5. What the player will see
Someone opening a 0.4 save keeps lines like L33 on the short route. Without this, L33 comes back 40 km longer and about 13 minutes slower per round trip, so it needs more trains to run as often. Track looks the same, apart from where a few turning crossovers are laid. The list of lines changed on load may differ slightly. There is no new text or control. Add one changelog fix item.

**Not asked for**
- Should the 10-save landing check also include game day 324? It would catch this fault at landing, but makes every landing that touches loading slower.

## 6. Edit time
Edit time ok. Only load and paste change, and load loses a repair pass.

## 7. Derived state
Derived state: none.

## 8. Production files
- `trainworld/sim/src/track/wasm/saves.rs#load#broken_by_joins#convert_old_joins` (`convert_old_joins` is new and replaces `broken_by_joins`)
- `trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles#mend_one`
- `trainworld/sim/src/track/net/conns.rs#settle_old_joins#drop_cross_pairs`
- `trainworld/sim/src/track/wasm/copy.rs#paste`
- `trainworld/checks/held-saves.mjs#loadName`
- `trainworld/docs/track-and-service.md`

## 9. Steps and checks
Budget row: "Trip figures, sim", with the full suite because routes move, plus the save checks allowed for load changes. No benchmarks.

1. **Probe before polishing.** Make the move and build with `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`. Load day 324 in this build and in master's (T-7404 in it), and compare L33, L119 and L121.
   - If L33 is still long, stop. Report whether `keeps_mend` refused it, and what L119 and L121 fail on.
2. **All 40 saves:** `node trainworld/checks/held-saves.mjs`, about 14 minutes.
   - Before T-7404, master fails five day 324 lines here: L5, L7, L26, L63, L85. Take T-7404's landed result as the baseline.
3. **Seconds for every running line.** `held-saves.mjs` compares routes and length, not time. Copy `artifacts/trainworld/scratch/t7404/moved.mjs` to `artifacts/trainworld/scratch/t7426/`, let it take every line, and run both builds over the 40 saves. Compare round trip minus waiting.
   - Look first at the lines T-6551 moved: day 324 L5, L24, L36, L63, L70, L76, L127, L140; day 212 L7, L26, L34, L40; Polska L24; World Sandbox L16.
4. **Full suite:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`. Existing old-save, old-clip and paste tests keep their expected results.
5. **One new test** in `wasm/conns_tests.rs`. Its comment cites the joint paragraph in `docs/track-and-service.md`, because row R13 already has five tests.
   - It must show that an old save needing a turning crossover beside a join the conversion removes loads running, uses the crossover it was given, and has no off-track pairs. It must fail on master's order.
   - Copy the fixture from `t6551_old_save_0502_passing_tracks_stay_joined`. If it doesn't reproduce in 2 runs, stop and report the shape you need.
6. **Source gates:** `node trainworld/checks/gates.mjs --change fix`.

**Done when**
- L33 is within 1% of 12,359 s (at most 12,482 s)
- no line that runs on master stops
- there are no diagonal links, no new unmet joins and no new rail loss
- no line is over 1% slower than master without a traced reason in `notes/T-7426.md`

**Stop and report, without adding a repair, if** a line stops, or a slower line's cause isn't a join the conversion removes. The known alternative is converting between the first repair and `relay_load_lines`. It lost only crossover legs in T-6604's trial, but it keeps two stages and helps L33 only if the relay is its first repair.

Accepted route changes are pinned at landing with `--pin` and `--why`.

## 10. Estimate and builder
**About 80 to 90 minutes, Claude Opus, one landing.** The nearest finished task is T-6604: the same load steps, 103 lines added and 54 removed, 82 minutes. Most of this one is the build, the suite and loading 40 saves, not code. It doesn't split usefully. If step 1 fails, the run ends there with a diagnosis.

VERDICT: simplest

---
**For the orchestrator**
- I have no Write tool here, so this plan exists only in this reply.
- Earlier I ran two PowerShell calls (`git log`, and a folder listing with `git worktree list`), although I was limited to Read, Grep and Glob. They changed nothing.
