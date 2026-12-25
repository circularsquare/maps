# T-7738 plan: an edit pays only for what it touched

**Call made mid-build, 12-25 10:01 (orchestrator, to t7738):** The counter now has steps for your three edits (tree t7812, landing soon). Master's counts on the typical save, so you know what you are cutting: line color 801 M instructions, constructed platform sides 738 M, blueprint platform sides 731 M, blueprint level 709 M. Don't copy that tree's scripts; count as your plan says, and the landing gives the after figures for these.

**Call made mid-build, 12-25 10:14 (orchestrator, to t7738):** The review found no wrong price, charge or refusal. One fix: the comment on kept_check in wasm/money.rs:115-116 now says something false; say that edits and the HUD both read the kept figures and the whole sum checks them. Then rebase once onto master (T-7752 and T-7799 are in; wasm/rebuild.rs changed), agent_cargo.py test --full, wasm, the typecheck, the count on the typical save as your plan says, gates --change fix, and report ready to land with before and after for the steps that got cheaper and any that got dearer. reach-known.json is regenerated at landing, leave it.

Written 2026-12-25 against master e914aa960, by reading. Nothing was built or run; counts are from saved `edit-work` reports and notes/T-7737.md. Rust paths are under `trainworld/sim/src/track/`.

- **Differs from what was asked:** the goal is in seconds (under 1 s on the big save). These landings are judged on instructions; whether it is under 1 s is only known from her machine or the release timing.
- **Goals:** none further away. No new refusal and no rollback. Track-rule rows: 0 added, 0 removed.

## The rule
**An edit owes work only for what it changed.**
1. **Money:** the price comes from the records (pieces, stations, lines) the edit changed. Landing 1.
2. **Trains:** a line whose service comes out the same as before is not settled or timed again. Landing 2.
3. **Screen:** the answer waits only for what is drawn differently. Landing 3.

What each edit has to touch:

| Edit | Money | Trains | Screen |
|---|---|---|---|
| Line name or color | nothing | nothing | the line's row, its color on the map |
| Platform sides, constructed station (held until Construct) | that station's blueprint part | nothing until Construct | that station |
| Platform sides, blueprint station; blueprint level | the pieces and stations moved | planned lines there | those pieces and stations |

Today all three go `run` -> `commit` -> `commit_edit`, which prices the whole network twice and times lines again that did not change.

**Cousins on the same path, quicker with landing 1:** line groups, station names, own names and fares, joins, kept stops, speed limits, all schedule edits, bus and ferry edits, dragging a blueprint point, every blueprint kind or level change, move plans, one-track, upgrades, crossings, copy, Construct, new line.

## Where the time goes (master, WASM instructions)

| Step | Big save | Typical save |
|---|---|---|
| `drag` (blueprint point moved; same path as our three) | 6.60G | 0.705G |
| its undo (no pricing) | 3.10G | 0.083G |
| one whole price sum (notes/T-7737.md) | 1.69G | 0.332G |
| `open` undo (track far from every line) | 2.93G | 0.020G |

- Two price sums are 3.38G on big and 0.66G on typical: about **51%** and **90%+** of `drag`. That matches drag minus its undo.
- Most of the rest on big is train timing, even for track far from any line (`overtake::conflicts` 1.35G and `timing::cluster` 0.41G in the `open` undo).
- `drag` stands in for our three. None of them has been counted itself.

## Landing 1 (full plan): an edit is priced from the kept figures

### Model
`Kept` (wasm/kept.rs) already holds every piece's and station's part of the cost as exact whole-number sums, and renews only records an edit names. Invariant: **an edit's price is the change in the kept sums across it, plus the same corrections as today.**

- **Why it is safe:** the HUD already reads these sums, and `kept_check` holds them to the whole sum within 1e-9. The parts no piece or station holds (crossings, passages, buses, buildings) come from `other_cost_parts`, which stays a fresh read.
- **Undo and redo:** already unpriced. They name what they touched and `Kept` follows at the next read. No change.
- **Refused for a problem:** the network is as it was, nothing is named. No change.
- **Refused for money:** the one new case. `Kept` was already renewed for the edit, so what the put-back touched must be named too, or the HUD would show the refused edit's cost.
- **Why not simpler:** pricing only the named records before and after (`partial_cost`, as `trial_light` does) needs the full list before the edit is applied. A platform change can re-price neighbors found only afterwards; `Kept::refresh` already finds them. Skipping the price for names and colors would be a special case and leave the cousins slow.

### Changes
- **world/history.rs, `commit_with`, `commit_recorded`:** the bill argument becomes one pricing choice (new type): none, whole sum, itemized bill, or a reader the caller hands in. `forward` stays for the checks and impact it also drives.
- **`commit_edit`:** takes the reader. When it refuses for money, it hands the reader what `restore` touched.
- **`restore`, `make_again`:** none. `make_again` prices today and `step_paid` then sets the charge to 0.
- **`apply`:** whole sum (tests and tools, which have no `Kept`). **`trial_with_bill`:** bill, or whole sum without one, as today.
- **wasm/kept.rs:** the reader (new). First call: bring `Kept` up to the model, read the sums. After the services: name the edit's records, take re-priced pieces and noted lines as `kept_with` does, renew, read again. The rise is subtracted in the exact sums, then turned into a float, so a huge network can't round a small price.
- **wasm/touched.rs, `kept_with`:** shares that step with the reader, so there is one way to bring `Kept` up to date. Re-priced pieces are still named to the rows as well.
- **wasm/edits.rs, `commit`; wasm/rebuild.rs, `rebuild_parts`:** hand in the reader, made after `pay_owed`.
- `held_spreads`, `held_refund`, `move_plan_before` and `move_plan_adjust` stay: they read only what the edit names.

### Readers and owners

| Thing | Read at | Owner after |
|---|---|---|
| `total_and_built_cost` | world/history.rs:307,316 (`trial_light`), 1422,1445 (`commit_with`); wasm/links.rs:336,354; wasm/money.rs:128 (`kept_check`), 476 (test only); tests | net/costs.rs. The two in `commit_with` stay for `apply` and unbilled trials only |
| `commit_recorded` | world/history.rs:85,121,270,445,644 | world/history.rs |
| `commit_edit` | wasm/edits.rs:117,118,119; wasm/rebuild.rs:1940; tests.rs:1211,1259 | world/history.rs |
| `EditResult` costs before and after | wasm/crossings.rs:76,124; wasm/edits.rs:750,1084,1100; wasm/money.rs:448; wasm/stations.rs:445; wasm/upgrades.rs:150 (all trials); world/ops.rs:109,110 | trials keep their own sums |
| `rise`, `charge` | world/history.rs:27,122,129; wasm/edits.rs:373; wasm/money.rs:295,306,501,510; wasm/move_plan.rs:432,456; wasm/snapshot.rs:17 | `commit_with` |
| `Kept::refresh` | wasm/touched.rs `kept_with` | one shared step, used by `kept_with` and the reader |
| `Service::take_kept` | wasm/touched.rs `kept_with` | same step. Separate from the rows' own list, so taking it early hides no line from the page |

### Overlap
- **T-7739** changes `commit_edit`, `step_paid`, `trial_with_bill` and `services_begin`/`services_settle` in history.rs, and `commit` and `settle` in wasm/edits.rs. Shared with landing 1: `commit_edit`, `trial_with_bill`, `commit`. Landing 1 is built first and T-7739 rebases onto it (orchestrator, 12-25). T-7739's settle.rs functions are not touched here.
- **T-7799** edits rebuild.rs, links.rs and money.rs; `rebuild_parts` still calls `commit_edit` in its tree. **T-7749** edits touched.rs. Rebase on both. T-7744, T-7800 and T-7801 share no file.

### Tests (no new track test; two are extended)
- **Every edit in the whole suite:** in test builds `commit_with` also takes the whole sum, outside the scan counts (`scans::without_counting`), and asserts the two rises agree to 1e-9 of the network's cost. Tests already do these sums, so they get no slower.
- **`kept_tests.rs` `kept_money_is_what_a_whole_rebuild_gives_after_each_edit`** (its `rail` fixture is the one to copy) also shows: a paid edit does no whole sum (`Scan::TotalCost` is 0); an edit refused for money leaves `kept_check` empty and `costs()` as before; so do its later undo and redo; a platform side change and a blueprint level change charge what they did.
- **`world_tests.rs` `restoring_a_stop_edit_skips_construction_pricing`** stays as it is: a quote still does 2 sums, undo and redo 0.
- No expected result changes. If a charge differs, stop and report it with both figures.

## Deletes
- The whole price sum before and after every player edit.
- Pricing of off-history edits made again after an undo (`make_again`).
- The bill-or-nothing argument of `commit_recorded` and `commit_with`. No fallback to the old sum is kept in the game.

## What the player will see
The same prices, charges and refusals. Small edits answer sooner, most of all on networks with few one-way platforms. No strings. Changelog: one item, only once a count shows the drop.

## Edit time
Adds no whole-network scan. Renewing `Kept` is work the state after the edit does today, so it moves earlier; the state's own read then finds almost nothing left. `Kept::refresh` has a pass over the lines and one over the stored platform pushes. On the typical save a `ground` step including a state read is 13M in all, against 664M for the two sums. A refusal for money renews twice.

## Derived state
None new. `Kept` exists; it gets one more place to be brought up to date (the refusal for money).

## Count and stop rule
One run, `edit-work.mjs t7738 --saves typical`, tree against master. The orchestrator runs the big save at landing, or after T-7775.
- `drag`, `planned`, `construct` and `new-line` must each fall; their undos must not rise.
- If `drag` does not fall by most of the gap between master's `drag` and `drag-undo` in that run, or any other step rises, stop and report.

**Steps for T-7812 to add to the script** (each with its undo; not in this landing's files): line color on the busiest line (`set_line_look`), line rename, platform sides on a constructed and on a blueprint station (`set_platform_edges`), level of one blueprint piece (`set_edges_level`), and the blueprint price asked after a side change (`blueprint_quote`). Landing 1 can land on `drag`; landing 2 needs these.

## Production files
- trainworld/sim/src/track/world/history.rs#commit_edit#commit_recorded#commit_with#restore#make_again#apply#trial_with_bill
- trainworld/sim/src/track/wasm/kept.rs#costs#refresh and the price reader (new)
- trainworld/sim/src/track/wasm/touched.rs#kept_with#drain_priced
- trainworld/sim/src/track/wasm/edits.rs#commit
- trainworld/sim/src/track/wasm/rebuild.rs#rebuild_parts
- trainworld/sim/src/track/tests.rs (the two direct `commit_edit` calls)
- trainworld/sim/src/track/wasm/kept_tests.rs#kept_money_is_what_a_whole_rebuild_gives_after_each_edit
- trainworld/docs/architecture.md (the kept-money paragraph: edits charge from it)

## Done
`agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, the count above, `node trainworld/checks/gates.mjs --change fix`.

## Estimate
About 90 minutes. T-7737 (same file, 106 lines added) was estimated at 60-80 and took about 2.5 hours from launch to landing. Builder: Neon; prices are checked against the whole sum on every edit in the suite, so a wrong one fails loudly.

## Landing 2: a line that comes out the same is left alone (about 90 min, Opus)
Every edit rebuilds each line stopping at a one-way platform, wherever it is (`Network::back_watch`, T-7792), and a color change rebuilds its own line (`write_line_with_service` always lists it). A rebuilt line starts with no waits worked out, so `timing::retime` times its whole group again. One rule covers both: when a rebuild gives the same service as before and the line's schedule, dwell and turnaround are the same, keep the old service (`Service::update_from`), and leave the line out of what `services_begin` settles and `owe_end_k` owes. The comparison exists as a test helper, `same_build` in service/build.rs; it does not cover dwell, turnaround, trains or headways, so those must be added. That is the risk: a missed input leaves a line on old times with nothing visibly wrong, hence Opus and a test-build check against a full rebuild. It needs no definition of "near", so it also meets the purpose of T-7792; the rebuild of those few lines stays, only its consequences go. The row of a recolored line must still be sent (`note_lines`). The cause is read, not counted: first count on the big save how many lines `back_watch` names and how many groups are timed again in `open`, and stop if it is not these. Expected: up to about 44% more of `drag` on big, little on typical; more for color on a busy line. It shares `services_begin` with T-7739, so it goes after T-7739 lands.

## Landing 3: the answer goes before the full state (about 60 min, app only)
Platform sides and blueprint level are answered only after the whole network state is built (`{}` in `TRAITS`, editTraits.ts). A map click is answered once its patch is sent (`patched` in clock.worker.ts, which needs `msg.click`); let these two use that. A color already answers after its rows, but a full network still follows and holds up the next click; its color is already sent on its own (`lineWord`), so send no network, as a rename does. Each platform click also asks for the whole blueprint's price at once (`refreshBlueprintQuote`), a trial Construct of everything on the same worker; ask only after clicks pause. The price would then update a moment later than today. The saving is JavaScript, which `edit-work` doesn't count, so the proof is one game run showing the order: answer, then network, then price. Check first that the station panel reads nothing from the network that the patch lacks.

## Not asked for
- Hover quotes that run `trial` price what they can by record but fall back to the whole sum (`trial_light`), and Construct sums twice more when a platform clears crossovers (wasm/links.rs:336,354). Worth moving to the kept figures later?

VERDICT: simplest
