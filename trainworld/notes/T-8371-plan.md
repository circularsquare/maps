# T-8371: turn back signs and arrows show together

Plan, 2026-12-31. Replaces the text of 12-30. [R] = read in the code, [C] = counted, [I] = inferred, check it first.
Rust paths are under `trainworld/sim/src/track/`.

**Differs from what Anita approved, in one point (landing 2 waits for her answer, landing 1 doesn't).** She said yes 12-28 to `<` and `>` beside the turn back sign.
This plan shows only the arrow of trains coming back from past the station, on a normal line. With that arrow trains pass the station on the way out without stopping, turn farther out, and stop on the way back.
With Exact stops a player can have both, as two stops.

**Asked and already there.** Hers, 12-28: "we might even want to offer both a terminate sign and a < or > ? [...] for people who want the line to continue past and loop around". 12-29, at Sunnyside Gardens 2: "i often see one when i want to click the
other. shouldnt both show?" That case was trains running past by themselves; T-8370 cured it, and she wrote 12-30: "yay terminals work really well! :D". 12-30: signs only "if we're in exact mode or if there's a terminal constructed there" (T-8497, on master).
With Exact stops and no Terminal, sign and arrows already show together. **Left: at a Terminal the arrows are hidden while signs show, the sign is gone once trains run past, and a sign left as the only one doesn't hold trains there.**

**Must be on master first:** T-8498 landings 1 and 2 (landing 2 was not in tree t8498 yet on 12-31), T-8487, T-8399.

## 1. The model

**At a Terminal a line's last stop either has a list, and trains turn back on the platforms in it, or has none, and stands at the side and platform it was given.** A list of one platform counts as a list.
"Go on past the station" needs nothing new: it is a last stop stored at the station's other side, which trains can only reach from beyond. The sim already takes that click on normal and exact lines, and lays the crossover past the station if it is missing
[R: `click_visit`, `move_visit`; tests `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks`, `t6902_any_end_turns_from_the_quicker_side`].

Why nothing simpler: showing the arrow alone lets a player send trains past and not get them back. The way over the track beyond still exists, so a stop moved back to the first side can keep running past, and no crossover is laid because a way was found.

**Counts [C]** (`artifacts/trainworld/scratch/t8371/ends.mjs`, 36 held saves without the two biggest, WASM of 12-31 00:12): 664 last stops where signs can show. At a Terminal on a normal line trains turn at 633, 228 of them with platforms for the other way too: those gain an arrow.
Trains run past at 12: 3 at Terminals, 9 with Exact stops (all in Helsinki saves, probably one line). They keep arrows without a sign, as on master.

Track rules: no row added or removed. R93 gets its approved words (section 5). What T-8498 does is not done again here: where a new last stop goes, trains turning at an exact platform clicked past the end (`turned_round`), and dropping a list in mid-line (`settle_edit`, `end_lists`).
Waypoints: no change, a waypoint is never a last stop.

## 2. Landing 1: the sign holds trains there

1. `runs.rs` `RunStop`:
   - `put`, `light` and `pick` no longer drop a list of one. `hold` (Exact switched on) still does, only on a stop that wasn't pinned yet. So `drop_list_of_one` goes into `hold`.
   - New `turns_here()`: pinned and with a list. An Auto stop's list doesn't bind, as today.
   - `picked()`: pinned with at most one platform in its list, so every reader in section 4 treats a list of one as the picked platform it is today.
     `stand()` asks for the list first, and a list may be entered from either side: a pinned list of one with a side must stand at that side and platform.
   - A list of one whose side is open (`keep_listed` after its own platform went) stands on its list, and `settle_auto` fills in side and platform from the way, on a normal line too.
   - `save/migrate_runs.rs` calls `light` on pinned ends of saves from before the lists. One platform there must stay no list, or old lines get bound on opening.
2. The search: from a last stop with `turns_here()`, of the ways that leave the stop only those that reverse there stay (`Leaves::Back`). Ways still on the way to the stop, and crossovers met before it, are untouched. Two places, both ask the same small function:
   - `net/cycle.rs` `search`, where `steps` is collected, for steps, `cands`, `join_cands` and `into_cands`.
   - `net/cut_off.rs` `hop_onward`, which `hop_steps`, `broken_hop`, `fastest_hop` and `net/opposed.rs` use. Without it a line is called possible that the search can't close, or its bound is wrong.
   - Only an open end, or a balloon's turning end, where `settle_auto` keeps a list. A circle has none.
3. `wasm/platforms.rs` `TurnEnd`: `takes_one_off` asks for a list of more than one. `clicked` stays: taking one of two off goes through `pick`, which now leaves a list of one.
4. `wasm/upgrades.rs`: unchanged. A Terminal taken off clears its lists, so no line is bound by a sign the player can't see.
5. Lists are stored at Terminals only, as today. An exact last stop without a Terminal gets none.

**Tests**, as steps in tests R93 names, no new `#[test]`:
- `t6543_exact_end_uses_all_turning_room`: `scenes::double_line()` with `lay_tail_crossover` past East. One of two lit signs clicked off, by each platform in turn: trains reverse at East on the one left. Still so after a stop is added and taken off elsewhere, save and open, and Exact switched on.
- `t6901_any_marks_the_platforms_it_uses`: with the Terminal sold the list is gone (its helper `a_sold_terminal_takes_the_lists_off` already asks).
- An exact line with a list of one at East, then a stop past it: the list is gone and trains stop at East in the platform's own direction (T-8498's rule; the step goes in `t7864_a_click_changes_one_stop`).
- Opening the 36 held saves changes no line's way against master. A pinned list of one can only be in a save where the stop waited for a route: `light` dropped every other on loading [R].

**Done:** `agent_cargo.py test --full`, `gates.mjs`, `edit-work.mjs` typical, then big, with no more work than master. No expected result changes; one that does is a stop and a question.

**Production files**
- `trainworld/sim/src/track/runs.rs#put#light#pick#hold#picked#stand#settle_auto#drop_list_of_one#turns_here` (`turns_here` new)
- `trainworld/sim/src/track/net/cycle.rs#search`
- `trainworld/sim/src/track/net/cut_off.rs#hop_onward`
- `trainworld/sim/src/track/save/migrate_runs.rs`
- `trainworld/sim/src/track/wasm/platforms.rs#takes_one_off`
- `trainworld/sim/src/track/wasm/plats_tests.rs`, `trainworld/sim/src/track/wasm/exact_tests.rs`
- `trainworld/docs/track-rules.md` (R93), `trainworld/docs/track-and-service.md` ("Platform stops"), `trainworld/changelog/next.json`

## 3. Landing 2: arrow and sign side by side at a Terminal

1. `wasm/platforms.rs` `station_platforms`: at a last stop at a Terminal a normal line lists the other side's platforms too. Today it skips them. Exact lines list both sides already.
2. `TurnEnd::at` also gives an end at a Terminal on a normal line whose stop is stored at the other side: trains pass the station by `side` and do not turn at the stop. Both conditions are needed, else an ordinary end gets signs for its other side too.
   There `clicked` moves the stop to the sign's side and platform with a list of that one platform (`move_visit`, then `light`). It is an `EditKind::Add`, since the way changes and a crossover may have to be laid. `lights` and `takes_one_off` compare the side there, so the sign is unlit and the arrow lit.
   `EndClick` stays `Adds`, so the hover says "Allow {line} to turn back at this platform".
3. A click on the arrow needs no code: `click_visit` finds the end by its other side and `move_visit` moves it. `pin_to` clears the list [R].
   With Exact stops the same click adds a stop past the end, and T-8498 decides the rest.
4. `app/src/map/stopMarkers.ts`:
   - `buttonsFor`: where signs show, all signs and arrows of the station, without the dim ones that can't be clicked (`against`). While a waypoint or stop is being added: as today.
   - `guessPlat`, `settlePlatform`: a click that changes the kind puts the other side's buttons out too, so both work on the whole station.
   - `wholeStop`, `usersOf`, `circleWords`, `stopCircleLayout.ts`: nothing to change. Sign and arrow have different sides, so their keys differ, and two buttons on one track already stand side by side [R].

**Files of landing 2:** `wasm/platforms.rs` (`station_platforms`, `TurnEnd::at`, `clicked`, `lights`, `takes_one_off`, `line_turn_signs`), `wasm/plats_tests.rs`, `app/src/map/stopMarkers.ts` (`buttonsFor`, `guessPlat`, `settlePlatform`),
`docs/ui-building.md` ("Platforms at a line's end"), `wiki/line-capacity.md` ("Turning on more platforms"), `changelog/next.json`.

**Tests**, in `t6902_any_end_turns_from_the_quicker_side` and R67's `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`:
- `double_line()`, normal line, Terminal at East: signs lit, the other side's arrow unlit. Arrow clicked: trains turn past East, the arrow is lit, both signs show unlit. Sign clicked: trains reverse at East, also with the crossover before East taken away first, where the click lays one or is refused with its reason.
  The same after save and open, and with undo.
- Lit arrow clicked: the stop comes off, as at any station.
- Exact stops: the arrow adds a stop past the end. Taken off, the sign is back.
- **Approved change of expected results:** lists of all buttons at a Terminal's last stop gain the other side's rows. Nothing else.

**Done:** as landing 1, plus typecheck and one game picture at a Terminal with track beyond it: signs and arrow together.

## 4. Readers of a stop's list and of `picked()` (master, by grep; each read with a list of one in mind)

Owner of both: `runs.rs` `RunStop`.
- `picked()`, still true for a list of one: `runs.rs` (`stand`, `prefer_pinned`, `settle_auto`), `net/cycle.rs:482`, `net/validate.rs:729`, `wasm/gap.rs:362`, `wasm/mend.rs:32`, `wasm/onetrack.rs:266`, `wasm/order_table.rs:549`, T-8498's `turned_round` (`platgoal.rs`).
- `stand().fixed()`, one platform as today: `net/turn_end.rs:230`, `:616`, `wasm/mend.rs:225`.
- Auto stops only, not touched: `net/cycle.rs:141`, `net/propose.rs:553-576` (`unlisted`, also asked in `net/cut_off.rs:11`), `passing.rs:144`, `wasm/onetrack.rs:275`.
- Clears, copies or adds up lists, right as it is: `circuit.rs:154`, `net/edit.rs:534`, `passing.rs:122`, `:390`, `:438`, `:448`, `platgoal.rs:261`, `runs.rs:1127`, `wasm/upgrades.rs:82-85`, `world/remap.rs:358-364`, `save/blocks/late.rs:251`, `:288-317`.
- **To check first, a list of one now says "has a list":** `wasm/lines.rs:147` (`hold` on every stop when Exact is switched on must keep a pinned list), `wasm/onetrack.rs:216-229`, `wasm/turns.rs:1638`, `save/migrate_runs.rs:38-68`, `wasm/platforms.rs` (`TurnEnd`, `light_end`, `move_end`).
- `TurnEnd::at`: `wasm/platforms.rs` `line_turn_signs`, `reach_row`, `plan_click`, `station_platforms` (twice).
- Buttons in the app: only `stopMarkers.ts` and `stopCircleLayout.ts` read side and sign. `clockEdits.ts`, `clockQueries.ts`, `protocolEdits.ts`, `stopSign.ts`, `lineTool.ts`, `lineToolAhead.ts` pass them on.

## Deletes

- Landing 1: `drop_list_of_one` as a function, and its calls in `put`, `light` and `pick`.
- Landing 2: the skip of a last stop's other side at Terminals in `station_platforms`, and the case of `buttonsFor` that hides arrows while signs show.
- From the old plan, never built: the `SIGN` bit in `side`, `RunStop.past`, a new save level, about 160 changed test clicks.

## 5. What the player will see

Landing 1: at a Terminal, when a player takes signs off until one is left, trains keep turning there after later edits. On its own this is rarely noticed; landing 2 needs it. If the crossover it needs is deleted, the line stops and says why, where today it could start running past the station by itself.
Landing 2: at a Terminal with platforms for both ways, an arrow stands beside the signs. Click it and trains go on past, turn farther out and stop on the way back. The signs stay, unlit; click one and trains turn at the station again. If trains can't, the click is refused with the reason.
Opening a save changes no line. No new strings.

R93 on master: "At a Terminal where a line turns back, clicking a platform adds it, clicking a lit one takes it off, and taking off the last one removes the stop."
Approved 12-30 (a-2026-12-30-24, "turn back signs: yes"), 27 words, still right: "At a Terminal, clicking a platform's turn back sign adds it, clicking a lit one takes it off, and taking off the last one removes the stop."

## 6. Not asked for

Is it all right to leave out the `>` arrow (stop on the way out, then go on past) on normal lines? It would need a new stored mark on the stop, a save level and about 60 minutes more.

## 7. Edit time, derived state, goals

The search tries fewer ways at a last stop with a list. Hovering such a station asks about one or two buttons more, one after the other, as at any exact station. Nothing derived is stored, and the save format stays.
Goals: Track 6 (what you pick stays) gets truer. Track 8 (at most 120 rules) unchanged. Saves 1 holds: no line changes on opening. None gets less true.

## 8. Estimate

Landing 1 about 60 minutes, **Opus**: a wrong reading of a list of one moves lines without anyone noticing. Landing 2 about 50 minutes, Sonnet or Astra with an Opus review. Both in one release.
Stop and ask the track lead if a held save's line changes its way on opening, or if a sign click in `double_line()` is refused where a crossover fits.

VERDICT: simplest
