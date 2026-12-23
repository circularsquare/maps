# T-7517: full track is first come, first served, and the headway box shows what runs

**From T-7499 (12-23):** `reshare_full`'s last step takes every line in the network and sets any that is a hair over its fleet to 0.001 trains under, also lines on track with room. T-7499 stops calling it on load; ordinary edits still do, so it must go here. notes/T-7499.md. Put `whole_line_counts_include_congestion_and_odd_fleets` back to within 0.001 trains (T-7499 let it be 0.05 under).

**Settled (orchestrator, 12-22):** Anita answered the plan's question: "yes new line on full track can get no trains. if u click up it says the track is full already, right?" So no exception for a second line. T-7499 is on master (a50c4058f). The check's three gaps are fixed here:
- **What an edit can move:** the snap writes headways, counts and manual weekend rows, so `LineTables::line_moved` (`net/service.rs:77`) reads those fields under `rates`, not `setup`, and `world::LineRates` carries them. Otherwise undo and redo miss an edit that only snapped a box.
- **Other readers of deleted state:** `der.own_lines` in `net.rs:1164`, `world/history.rs` and `world/reroute.rs` goes with `cap_lines`. In landing 2, the dead `need === null` branch (`game/world.ts:196`) and `fullTip` (`ui/inspector/schedule.tsx:170`) go with `TrackFull`.
- **Held saves on master:** 0 failures at a50c4058f; New York's landing hash is e21ba9813480f0b1. Don't run master again.

**`world/load.rs` belongs to T-7503 until it lands.** Leave that file for last: when the landing agent says T-7503 is in, rebase and make the load part.

**Settled while building (orchestrator, 12-23):**
- **A train that would run less than about 0.01% of its time isn't kept.** `whole_trains` uses the headway box's tolerance, `ceil(fit * FULL_RHO / each - 1e-6)`, in place of `trim_auto`'s exact formula. So plus then minus returns to the same count.
- **`a_fleet_beyond_capacity_waits_at_the_ends` changes:** 30 trains set where 6 fit gives 6 (was: the count stays as set). Rename the test to what it now shows.
- **Other changed results, approved:** the two "new line on full track" tests get 0 at the peak; `t6430` (2) and `t7203` (4) are replaced by two tests where the edit is accepted and other lines don't change; load-lowering gives what runs together; two fleet tests hold no trains and the box shows 4:00.
- **A row that ran keeps at least one train (12-23, morning).** The 4 hour cutoff in `whole_trains` only decides whether a row that ran nothing gets its first train. A row that ran keeps the whole trains that fit, however slow: otherwise 18 slow lines in two held saves lost every train. This is the rule itself, "a line keeps the trains it runs". Edits and loading alike.
- **`edit-work.mjs` up to 3% more in some steps is accepted**, with one line in the notes on what the extra work is.
- **World sandbox (day 73), Lines 6 and 9** (12.2 to 7.3 trains an hour, 0.5 to 4.0): explained before landing. No line on full track may lose more than its own share because of the order lines are read in on load.
- **Both landings land together,** since the panel reads a full row's cap of 0 as "no cap" until landing 2. Landing 1 gets its own review first.

## Production files

- `trainworld/sim/src/track/capacity.rs`
- `trainworld/sim/src/track/capacity/fill.rs`
- `trainworld/sim/src/track/capacity/limits.rs`
- `trainworld/sim/src/track/net.rs`
- `trainworld/sim/src/track/net/service.rs`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/track/wasm/copy.rs`
- `trainworld/sim/src/track/wasm/service.rs`
- `trainworld/sim/src/track/world.rs`
- `trainworld/sim/src/track/world/history.rs`
- `trainworld/sim/src/track/world/reroute.rs`
- `trainworld/sim/src/track/world/settle.rs`

This replaces the first-round plan. It comes from reading the code; nothing was run.

## Context

A headway box can say 4 min while the line runs every 8, because full track is shared out again after every edit. T-7470 explained that with a "Runs every 8 min" line. Anita wants neither: "can we make it first come first serve? i feel like thats less confusing" (12-22).

If nobody loses trains to someone else's edit, the game can store what fits. The set value and the running value become one number, and the sharing code can go.

## The rule

**A line keeps the trains it runs. A new line, or one asked to run more, gets only the room that is left, and its box shows what it got.**

Exceptions:
1. **Room shrinks** (track or a platform is deleted): the lines there run less often by the same percentage, and their boxes change in that edit.
2. **Several lines start in one edit:** they share the room left by the same percentage.
3. **Exact daily timetables** are never cut, as today. They take their room first.
4. **The last train of a row may wait at the ends**, because trains are whole. The headway shown is always the real one.

"Nobody else loses trains" covers room on the track. A busier junction can still slow other lines a little, as today.

## What the player sees

1. A line runs every 8 min and the track allows 7 min 50 s. Minus gives 7.83. Plus gives 8, and minus gives 7.83 again.
2. Minus again shakes and changes nothing. The hover says "Turning at West takes one train every 7.8 min at most".
3. Typing 4 gives 7.83.
4. They build a second line on that track. It gets what is left. If nothing is left, every row says "none" in red, and the hover says "Turning at West is full". The first line doesn't change.
5. They set the first line to 12 min. The second line doesn't change by itself. Pressing minus on it now takes the room.
6. If the second line took the room, the first can't go back to 8.
7. Train counts work the same. Plus stops at the last count that adds service, and 20 typed where 6 fit gives 6.
8. Weekend rows follow the same rule, against other lines' weekend trains.
9. Trams follow it too. Buses and boats share no track, so nothing changes for them.

A blueprint keeps the headway it was given until it is constructed. Then it snaps.

## How it works

### What "first" is
It is the rate each line ran just before the edit: `line_tph`, and `line_tph_rest` for weekends. Both are already saved, so no order or date is stored.

- The base must come from the snapshot taken before the edit (`RunSnap`). A structural edit overwrites the live rate (`sim/src/track/net/edit.rs:589`).
- **Base 0:** a line that was not running, and a line whose own stops or route changed in this edit (`touch.route_lines`, `edit.rs:640`). Without this, a line rerouted onto full track would push out the lines already there. A line edited in place gets its own room back, because nobody else can take it first.
- **On load:** the saved rate.

### The fill
`Capacity::fill` (`sim/src/track/capacity/fill.rs:9`) gets one more input, the base per line. It runs its existing pass twice:
1. Everyone at the smaller of base and wanted rate. If that fits, nothing changes. If not, it cuts by the same percentage, which is exception 1.
2. The rest of what each line wants, into the room left. Ties share by percentage, which is exception 2.

The proportional code stays only for those two cases.

### The snap
After the settle, one function stores what runs. It covers lines that were edited, constructed or cut in this edit, and no others.
- **Headways:** rounded up to 5 s, or 1 s under a minute, as `headwayFromMinutes` does (`app/src/game/world.ts:444`). Only when more than `AUTO_SLACK` (0.5%) off.
- **Counts:** `trim_auto`'s formula (`world/settle.rs:694`), now used for both kinds.
- **Slivers:** rounding 467 s up to 470 leaves room for about one train every 20 hours. A headway over 240 min, the most the box takes, is stored as none. A count row at such a rate becomes 0. The panel treats a limit over 240 min as full.
- **Switching between counts and headways** still never buys or sells a train (T-752).

### The panel
`Capacity::line_limits` already gives a line's own rate plus the room left (`capacity.rs:237`), which is this rule's limit. The panel uses it to stop minus and typing before sending. The sim still has the last word on construct, copy, defaults and period changes.

### Defaults and weekends
- **"Set as default"** sends the box's value, which is what runs. **"Use default"** and defaults on new lines ask for the default and snap.
- **"Apply to all lines"** still sends the weekend percent.
- **On the edge:** a weekend percent that doesn't fit, mostly one over 100%. I'd store that line's weekend rows as set manually, which already exists (`Weekend{counts, headways}`), with the percent greyed as it is today. Leaving the percent would show a number that isn't running.

### Undo and redo
Undo puts back every line's trains exactly. `LineRates` (`world.rs:173`) must also carry headways and manual weekend rows, or a neighbour cut by a track edit would get its trains back but not its headway.

### Where the same edit gives different results
- The order lines are added in matters. That is the rule itself.
- Deleting track and laying it again leaves the lines at the longer headway. Undo restores it.
- Quick clicks on two lines that are calculated together count as one edit, so those two share.

## The hard case: a second line at a full terminal

A first line at 4 min fills a default terminal. A second line built there later gets no trains until the player runs the first less often or adds platforms. Constructed together, they get 8 min each.

I recommend no exception. The panel names the place, and any exception takes trains from the first line, which is what Anita is removing.

## Existing saves

- **0.5 saves:** lines keep the rates they have. A box that said 4 while running 8 now says 8. Counts lose trains that never left the ends; those cars become spares and no money moves.
- **0.4 saves:** saved rates are the base. If converting changed the track so they no longer fit, all lines there shrink by the same percentage. None loses everything to another, which keeps GOALS.md Saves 1.
- **Saves with no usable rates:** all lines tie and share, as today.
- **After loading:** when track frees up, lines no longer speed up by themselves.
- No new save level. Snapping twice gives the same result. A load that changed something sets the existing `counts_lowered` flag (`workers/clockMain.ts:817`).

**New York:** rates should not move on load, apart from lines T-7499 already corrects. Some boxes and spare trains will. Later edits near full merges can differ. No figures yet.

## What is deleted

**Sim**
- `reshare_full` (about 160 lines, `settle.rs:1305`), all `RESHARE_*`, `settle_reshare(_rest)`, `reshare_at`, and the filter at `history.rs:1728-1740`
- the even split of a full merge in `pace_merges` (`settle.rs:474-501`), with `PACE_FULL_RHO` and `PaceIn.full`
- T-7203's refusal: `shared_caps_of`, `cap_fell_below`, `ScheduleBefore`, `Op::schedule_lines`, `Issue::TrackFull`
- `cap_lines`, `over_cap_counts` and `cap_counts`, replaced by the snap
- the one extra train past what fits (`train_cap`)
- `settle_edited(_rest)`, `none_at` and `EDITED_SETTLED_TPH`, if edited lines settle without them. **On the edge:** they give an edited line its starting rate, so remove them last and keep them if a test needs them.

**App**
- `HeadwayCell`'s second line, `.sched-runs`, `headwayPrinted`, and `scheduleEditPending` if nothing else uses it
- `schedule.runsEvery` and `schedule.limitWait`, in every language
- the `TrackFull` branches in `game/issues.ts:171` and `game/world.ts:311-327`

**Stays:** the swing bounds and the downward probe. They handle round trips that jump as waits come and go (T-1283, T-3972, T-4239), which isn't about sharing.

**From T-7499:** its rule, its test, its two call sites and its load check stay. The body of `cut_to_capacity` becomes the new fill, and its `settle_reshare` seeding goes.

**Inactive cities (T-7505):** an inactive line frees its room. When it is activated, the load uses its saved rate as its base, so lines there shrink together if others took the room. Nothing extra to build.

## Landings

Both come after T-7499.

### Landing 1: the rule (Opus, about 80-110 min)
Safe alone: once set equals running, today's panel has nothing to put in "Runs every".

Files: the list at the top, then `world/load.rs`.

**New Rust tests**, using `long_line` and `second_line` in `wasm/t1071_tests.rs`:
1. A second line on full track gets none, and the first keeps its rate and headway.
2. A second line on partly full track gets the rest, and its stored headway is what runs.
3. First line to 12: the second is unchanged. Second asks for more: it gets the room. First can't return to 8.
4. Two blueprints constructed together get equal shares, in either order.
5. A platform deleted under two lines cuts both by the same percentage. Undo restores rates, headways and counts exactly, also while the edit is still being calculated.
6. A line rerouted onto full track takes nothing from the lines there.
7. A count line, a headway line and a weekend row each stop at the limit. Plus then minus returns to the same value.
8. Saving and loading twice changes nothing.

**Expected results this plan approves changing:**

| Test | Old | New |
|---|---|---|
| `a_new_line_on_full_track_gets_its_share_at_the_edit` (`tests.rs:1207`) | the busy line makes room | the busy line is unchanged, the new one gets the rest |
| `undo_and_redo_put_back_the_rates_each_edit_moved` (`tests.rs:1252`) | new line over 0.5 trains/h at peak | only the room left; undo and redo still exact |
| `a_new_count_or_headway_on_full_track_takes_its_share` (`fleet_tests.rs:413`) | takes a share | takes only the room left |
| `t6430_*`, `t7203_*` (`t1071_tests.rs`) | edit refused with `TrackFull`, or lines share | edit accepted, snapped, others unchanged |
| `t6412_*`, `load_lowers_two_lines_together_for_free_off_history` | lowered to the cap, one train over | lowered to what runs |
| `fleet_tests.rs:102-200`, the cases expecting held trains | trains held out past the limit | the headway or count snaps, none held past the last part train |

`shared_track_splits_its_capacity` should pass as it is, because its lines start together. Any other changed result: stop and ask.

**Checks:** full Rust suite (`test --full`); WASM build; `held-saves.mjs` (master: 0 failures); one `edit-work.mjs`, which should show no extra work per edit. The orchestrator runs the real New York save at landing: total trips and the lines that move most.

**Docs:**
- `docs/track-and-service.md`: the sharing rules (1576-1628), the full merge (2157-2160), counts and refusals (2180-2217)
- `wiki/line-capacity.md`, "When it fills up"
- DECISIONS.md: one new entry replacing the T-7203 and T-6430 ones (241, 242) and correcting T-6412's (243)

### Landing 2: the panel (Sonnet, about 35-45 min)

Files, under `app/src/`: `ui/inspector/schedule.tsx`, `game/world.ts`, `game/issues.ts`, `game/format.ts`, `ui/style-inspector.css`, `i18n/`.

- Minus and typing stop at the limit, for weekday and weekend rows. When nothing changes they return false, which gives the existing shake. The weekend typing callback at `schedule.tsx:256` throws its result away today, so it needs this too.
- Typing the value already shown does nothing.
- At the limit, the hover on minus, and on plus for counts, is `limitText` with no ending.
- Red is only for a row with no trains and no room.

**Checks:** typecheck, and one game run: a line to its limit, plus, minus, type 4, a second line on full track, undo. If the run doesn't show the case in 2 tries, stop and report.

**Docs:** `docs/ui-inspectors.md` (360-395), and "Schedule panel" in `docs/ui-panels.md`.

## Strings

| Old | New |
|---|---|
| "Runs every {headway}" | deleted |
| "{limit}, so the trains past that wait at the ends" | deleted |
| "Turning at West takes one train every 4 min at most" / "Turning at West is full" | reused, unchanged |

No new strings.

**Changelog**, area `scheduling`, noted as superseding c970 and c1011: "Full track is first come, first served: a new line gets the room that's left, and other lines keep their trains. Headways and train counts always show what runs."

## Stop and report if

- a line that isn't on full track changes on the New York save, or its total trips move by more than about 1%
- any line that ran in a held save has no trains after loading
- undo during a calculation doesn't restore a neighbour's headway
- snapping makes the settle go back and forth between two values
- the limit for a lone train on single track differs from what the settle gives it, so minus never reaches the shown limit
- `edit-work.mjs` shows more work per edit

## Not checked

- Which 0.4 saves carry usable rates. `held-saves.mjs` answers it.
- Whether the game has an alert for a line with no trains. If not, the red "none" is the only sign.

**For Anita**

Ask Anita: ack: full track is first come, first served. A second line at a full terminal gets no trains until you run the first line less often or add platforms, and the panel names the full place. Lines also don't speed up by themselves when track frees up. OK with no exception for the second line? I'd keep it that way.

VERDICT: PASS - simplest: the rate a line already runs is its place in the queue, the box stores what fits, and the re-sharing and refusal code is deleted
