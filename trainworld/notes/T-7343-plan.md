# T-7343 plan: a per-line list can't be forgotten when an edit keeps the old trains

**After the plan check, 12-21 (notes/T-7343-check.md, passed):** `Network::slots_pinned` exists only in test builds, so the pattern needs `#[cfg(test)] slots_pinned: _,` or the ordinary build fails.

Written 12-21 by a read-only planner, against master 873aec0e1 and T-7316's tree (`.tw-trees/t7316`) as it stood that day, with
uncommitted fixes in it. Nothing was built, run or timed; every cost marked "est." is read off the code. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`.

**Differs from the task as filed.** The task asks to move the lists into one table inside `Network`. This plan leaves them where they are and
makes the compiler refuse a build in which a list was forgotten. The move doesn't give that guarantee by itself (see "Why not the move").
Suggested title: "A forgotten per-line list stops the build". No goal gets less true, no refusal or rollback is added. Performance 1 is unchanged.

## Simplest model and invariant
**Invariant: every field of `Network` and `Service` is named once as kept for the old trains or not kept, and every kept list is copied, exchanged and
compared. Leaving one out of any of these does not compile.**
- The old trains are read by `Service::before_edit(&self, net, now, lines)`. It is given a `Service` and a `Network` and nothing else, so those two structs are all that can be forgotten.
- **Kept:** a new struct `LineTables` (net/service.rs) holds the 26 `Network` fields `RunSnap` copies today. T-7316's `SlotTables` becomes part of it.
- **Copied:** `Network::line_tables` takes `Network` apart with every field named and no `..`: the 26 are bound, the other 152 are `_`. A new field of any kind fails here until someone sorts it.
- **Exchanged:** `Network::swap_line_tables` takes `LineTables` apart the same way.
- **Compared:** `LineTables::line_moved` takes it apart too, and says for one line whether its rates moved and whether its setup moved. `same_rates` is the first answer, `changed_lines` either.
- The last two carry `#[deny(unused_variables)]`, so a list that is named but not used is an error in an ordinary build. Without it that is only a warning: landing gates don't run clippy.
- `Service` gets the same for its 19 fields: one function returns the line pointers and the moves, and names the rest as not kept.
- **Why nothing simpler works:** a test finds a forgotten list only if some test edits that list; T-7316's comparison with the whole reading missed the five because it ran in about five runs of the suite and none of them changed the slots (its review, finding 3).
  A comment or a written rule fails silently.
- **Second half: one owner for the rules.** `RunSnap` carries its own copies of ten of `Network`'s rules (`trains_of`, `auto_of`, `rows`, `mix`, `place`, `mix_key`, `fleet_key`, `weekend_auto`, `rest_auto`, `line_tph_on`), kept in step
  by hand. They move to a small borrowed view, `LineSchedule`, that `Network` and `LineTables` both hand out. `Network`'s methods stay as one-line forwards, so their callers (about 170 calls) don't change.
- Track rules: 0 rows added, removed or rewritten.

## Why not the move
Counted on master with a search: the 26 fields are read or written 973 times, on 819 lines in 71 files, 343 of those lines in test files.
- **It doesn't refuse a forgotten list.** Someone can still add `line_foo` to `Network` beside the struct, and nothing complains. It would need the same full naming of `Network` on top.
- **What it would add:** the copy becomes one `clone`, the exchange one `mem::swap`, and a new list written next to its neighbours is kept without a thought. It removes about 60 more lines than this plan.
- **What it costs:** most of it is one search and replace, then compile errors, est. 90 min. The real cost is 71 files that every open Rust branch then rebases over, and a review of 800 changed lines, for no change a player or a test can see.
- **Making old names keep working** (`Deref` from `Network` to the struct) avoids most of the 819 edits, but then borrowing one list for writing locks the whole network, which breaks code that writes one list while reading another.
- **One row per line** (the literal "one table") is worse: the settle walks one figure over all lines, and the weekend settle and placing swap whole lists (`line_tph` with `line_tph_rest`, `line_pace`, `line_phase`, `line_split`), which would become a copy per line.
- So I would not file the move as a follow-up.

**What this plan costs later:** each new `Network` field needs one more word in the list, beside the one `Network::new` already asks for. Since 12-01, 27 fields were added that are still there; two of them (`line_daily`, `line_end_k`) are lists the old trains need.

**It doesn't have to come before T-7313.** The review asked for that because the move touches settle code. This plan touches none: `settle.rs` and `capacity.rs` are not edited. It only has to follow T-7316, and not run beside a landing that edits `RunSnap`.

## Places that change
- **net/service.rs:** `LineTables` with `line_tables`, `swap_line_tables`, `line_moved` and `worked`; `LineSchedule` with the ten rules, plus `mixed` and `same_places`, which they call; `Network`'s versions become forwards marked `#[inline]`.
  `SlotTables`, `slot_tables` and `swap_slot_tables` go. The functions must live here or in net.rs: some of the fields are private to `net`.
- **service.rs:** the function that names `Service`'s fields. It must live here: four of the fields are private.
- **world.rs:** `RunSnap` becomes `lines`, `moves`, `pace_in`, `pace_in_rest`, `line_ok`, `rest_none` and `tables`. `capture`, `swap_into`, `same_rates` and `changed_lines` call the new functions. The ten copies go; the free functions `fleet_key` and `rest_auto` take a `LineSchedule`.
- **world/history.rs:** the readers below follow the new field path. No other line changes.
- **trainworld/docs/architecture.md:** in the paragraph on blueprint track and stations, one sentence: a new field of `Network` is named as kept or not kept in `line_tables`.

**Kept (26):** line_tph, line_tph_rest, line_pace, line_pace_rest, line_trains, line_auto, line_weekend, line_x, line_phase, line_split, line_phase_rest, line_split_rest, line_offset_rest, line_hold_rest, settle_kept, settle_kept_rest,
line_end_k, line_dwell, line_turn, line_daily, line_rows, rows_default, period_slot, slot_list, line_mix, rest_solved.
- `line_ok` stays a list of `RunSnap`'s own: it is compared and never exchanged, so the reading sees which lines exist now. `line_alive` is therefore `_`, with that reason in a comment.
- `pace_in` and `pace_in_rest` are `TrackWorld`'s. `before_edit` can't see them; only the rates put back use them. They stay in `RunSnap`.
- **`line_daily` is copied and exchanged in T-7316 but not compared in `changed_lines`.** No player can reach it today: setting a daily schedule marks the line's schedule as touched, and such an edit goes the whole way. The compiler will ask for it; compare it, and say so in the report.

**Not covered:** `LineRates`, what an undo or a restarted run puts back per line. A new list the settle writes has to be added there by judgement. `line_moved` splits rates from setup, so whoever adds a list has to decide which it is: put a one-line
comment there naming `LineRates`. `put_rates` and `put_phases` also take `LineRates` apart with no `..`, each naming the other's fields as `_`, under the same `deny`.

## Readers
Only `RunSnap`'s fields and `SlotTables` move. From a search of T-7316's tree on 12-21; **the worker is still editing it, so search again at the start.**

| Reads | world/history.rs (tree t7316) | Change |
|---|---|---|
| `RunSnap::capture` | 694, 773, 1526 | none |
| `snap.rest_solved` | 894, 933, 1018, 1102 | now `snap.tables` |
| `snap.rest_none`, `snap.line_ok`, `snap.lines` | 894, 934; 916, 1013, 1048, 1080, 1622, 1626, 1918; 1048, 1927 | none |
| `snap.same_rates`, `changed_lines`, `with_old`, `line_rates_of` | 920, 1082; 1043; 1009, 1061; 923, 1013, 1083 | none |
| `snap.none_at`, `snap.reshare_at` | 1757, 1758, 1807; 1759 | none |
| `snap.fleet_key`, `snap.rest_auto` | 1622; 1626 | through `LineSchedule`, both sides |
| `snap.trains_of`, `snap.line_tph` | 1921; 1922 | through `LineSchedule`; `snap.tables` |

- `SlotTables`: net.rs:1710; net/service.rs:7, 13, 23, 31; world.rs:265, 302, 500, and `self.slots` in `mix`, `none_at`, `reshare_at` and `changed_lines`. One owner after: `LineTables`.
- The rules on master, one owner after (`LineSchedule`): net/service.rs:83 `mix`, 88 `mixed`, 127 `rows`, 132 `place`, 160 `trains_of`, 165 `auto_of`, 208 `mix_key`, 365 `line_tph_on`, 498 `weekend_auto`, and `same_places`.
- `before_edit`, outside tests: wasm/edits.rs:107, 1223; wasm/rebuild.rs:1943; world/history.rs:1009, 1061. None changes.
- **Relied on from T-7316 and could still move:** the names `RunSnap`, `with_old`, `swap_into`, `same_rates`, `changed_lines` and `SlotTables`; `before_edit` taking the lines to read; the comparison with the whole reading in test builds. If T-7316 lands without one of these, re-read this section first.

## Deletes
- `SlotTables`, `Network::slot_tables`, `Network::swap_slot_tables`.
- `RunSnap`'s 24 flat fields, its lists of copies and swaps, and its ten copied rules (est. 75 lines for the rules).
- Nothing is kept beside the new one. No save format is touched. Lines overall: about even.

## What the player will see
Nothing. No figure, wait or text changes, and no changelog item.

## Memory layout, edit time and derived state
- **Layout:** unchanged. The lists stay separate vectors in `Network`, so the solve and the settle read the same memory in the same order.
- **Copies per edit:** the same as after T-7316. The first click of a run copies the kept lists once (est. 0.4 KB a line, about 100 KB at 250 lines, in about 23 short copies) and one pointer per line. The exchange swaps vector headers and copies no line.
- **Hot code:** the ten rules are called inside the settle and the timing. A forward builds a view of borrowed lists, which the compiler should remove once inlined. That is the one place this could cost time, so it is measured (below).
- No whole-save scan is added, no cache is skipped. Derived state: none new; `LineTables` is thrown away with its run, as `RunSnap` is.

## Production files
- trainworld/sim/src/track/net/service.rs#LineTables#LineSchedule#line_tables#swap_line_tables#line_moved#SlotTables#mix#mixed#rows#place#trains_of#auto_of#mix_key#same_places#weekend_auto#line_tph_on
- trainworld/sim/src/track/net.rs (the `pub(crate) use service::SlotTables` line)
- trainworld/sim/src/track/service.rs#Service
- trainworld/sim/src/track/world.rs#RunSnap#fleet_key#rest_auto
- trainworld/sim/src/track/world/history.rs#put_rates#put_phases#settle_owed_step_at#owed_worked#owed_rejoins#put_back_run#services_begin#demand_moved
- trainworld/docs/architecture.md

## Done when
1. **The refusal is shown once by hand and then removed.** Add a throwaway per-line list to `Network` and `Network::new` only: `agent_cargo.py check` must fail in `line_tables`. Add it to the copy only: it must fail in the exchange and in the comparison. Put the error lines in notes/T-7343.md, take the list out.
2. `agent_cargo.py test --full` passes with no expected result changed. No new test: the compiler is the check, and T-7316's tests (`t7237b_owed_work_reads_only_changed_lines`, `t7316_delete_five_row_line_exchanges_slot_tables`, both on fixtures from the test helpers) cover the exchange.
3. `agent_cargo.py wasm` builds and `gates.mjs --change refactor` passes.
4. For a builder at landing: one `edit_bench` run on NYC, with master's in the same session.

**Stop and ask if** any test's figure moves, or if a field that `before_edit` reads turns out to be neither kept nor meant to be read as it stands now: that would be another bug like the review's finding 1, and it needs its own test.
**If the bench is slower than master's in the same session,** put the ten rules back as `Network`'s own, keep the first half, and report it.

## Split
One landing. If the run goes long, stop after the first half (`LineTables`, the full naming, the comparison): it meets the task's goal alone and leaves master working. The second half (`LineSchedule`) would then be its own task, est. 30 min.

## Estimate
70-75 min with the review, Gemini Neon, Opus review: about 40 for the first half, 30 for the second. Nearest finished, launch to landing: T-7237, 71 min (+153/-79, same files); T-7335, 39 min (+138/-200); T-7202, 107 min (+264/-288).

VERDICT: simplest
