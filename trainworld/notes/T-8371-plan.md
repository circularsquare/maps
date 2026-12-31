# T-8371: turn back signs and arrows show together

Plan, 2026-12-31, second check's fixes worked in (`T-8371-check2.md`). [R] = read in the code, [C] = counted, [I] = inferred, check it first. Rust paths are under `trainworld/sim/src/track/`.

**Differs from what Anita approved, in one point (landing 2 waits for her answer, landing 1 doesn't).** She said yes 12-28 to `<` and `>` beside the turn back sign.
This plan shows only the arrow of trains coming back from past the station, on a normal line. With that arrow trains pass the station on the way out without stopping, turn farther out, and stop on the way back. With Exact stops a player can have both, as two stops.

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
2. The search: from a last stop with `turns_here()`, of the ways that leave the stop only those that reverse there stay (`Leaves::Back`). Ways still on the way to the stop, and crossovers met before it, are untouched.
   - **The mark sits on the stop's layer:** `Layer::Stop` gets it in `append_layers`, from the arriving stop (`RunStop::arrival`). The trip's last layer is run 1's last stop, so the turn that closes the trip has it too.
   - `net/cycle.rs` `search`: the stop being left is layer `ku` itself, when the train stands there. Filter where `steps` is collected, on steps that go to the next layer.
   - `net/cut_off.rs` `hop_onward`: its `k` is the layer the train is going to, so the filter must not ask `k`. The stop being left is the layer just before `hop_start[k]`, or the last layer where `hop_start[k]` is 0.
     That skips waypoints in between, and is the same stop `broken_hop` and `fastest_hop` call `j`. One new helper on `Pass` (`left_stop`) answers it from `k`, so no caller passes anything more. It is asked only while `at.stands`.
   - `net/opposed.rs`: `set_out` and the hops after the broken one go through `hop_steps`. The broken hop calls `next` directly: filter there with the same helper, and don't look for opposed joints ahead of such a stop. Else the player is told a track runs the wrong way where the sign is the reason.
   - Only an open end, or a balloon's turning end, where `settle_auto` keeps a list. A circle has none.
3. `wasm/onetrack.rs` `adjust_lines_for_platform_change`: its `stop_valid` owns the question whether a stop's side still reaches its platform. Its branch for lists is for stops that `picked()` says no to, or whose side is open; a pinned list of one with a side goes on to the side check below it, as a pick does today.
   The clearing of a stale side further down stays for stops that aren't picked, unchanged: a picked stop that fails `stop_valid` has already left the run.
4. `wasm/platforms.rs` `TurnEnd`: `takes_one_off` asks for a list of more than one. `clicked` stays: taking one of two off goes through `pick`, which now leaves a list of one.
5. `wasm/upgrades.rs`: unchanged. A Terminal taken off clears its lists, so no line is bound by a sign the player can't see. Lists are stored at Terminals only, as today.

**Tests**, as steps in tests R93 names, no new `#[test]`:
- `t6543_exact_end_uses_all_turning_room`: `scenes::double_line()` with `lay_tail_crossover` past East. One of two lit signs clicked off, by each platform in turn: trains reverse at East on the one left. Still so after a stop is added and taken off elsewhere, save and open, and Exact switched on.
- An exact line with a list of one at East, then a stop past it: the list is gone and trains stop at East in the platform's own direction (T-8498's rule; the step goes in `t7864_a_click_changes_one_stop`).
- `a_removed_platform_leaves_the_list` (a helper of `t6901_any_marks_the_platforms_it_uses`): with one platform left, an edit takes away the side trains came in by while the other side still reaches the platform. The stop comes out as the same stop picked without a list does.
- A waypoint between East and the next stop on the way back: trains still reverse at East (`hop_start`).

**Two tests change, approved by the orchestrator 12-31. Any other changed expectation is a stop and a question.**
- `older_saves_keep_the_platforms_ends_used`. Old: after `set_end`, "has a list" is [no, yes] for the two ends, and a load as a save from before the lists gives the same line. New: both expectations stay; the setup clears the picked end's list of one right after `set_end`.
  Same thing tested: a save that old can't hold a list of one, so the cleared stop is what it held, and a picked end still stays alone.
- `t7908_a_switch_leaves_ends_open`, last assert. Old: both ends pinned, "has a list" [no, yes]. New: both pinned, "has a list of more than one" [no, yes].
  Same thing tested: switching Exact on keeps the end the player narrowed to one platform at that one, and leaves the other end's two.

**Done**, from the repo root:
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, and the gates the brief lists.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then once `--saves big`: no more work than master.
- The held saves (`held-saves.mjs`) are the landing's to run, not the builder's: no line may change its way on opening. A pinned list of one can only be in a save where the stop waited for a route: `light` dropped every other on loading [R].

**Files of landing 1 (landed)**
- `trainworld/sim/src/track/runs.rs#put#light#pick#hold#picked#stand#settle_auto#drop_list_of_one#turns_here` (`turns_here` new)
- `trainworld/sim/src/track/net/cycle.rs#Layer#append_layers#search`
- `trainworld/sim/src/track/net/cut_off.rs#hop_onward#left_stop` (`left_stop` new)
- `trainworld/sim/src/track/net/opposed.rs`
- `trainworld/sim/src/track/wasm/onetrack.rs#adjust_lines_for_platform_change`
- `trainworld/sim/src/track/save/migrate_runs.rs`
- `trainworld/sim/src/track/wasm/platforms.rs#takes_one_off`
- `trainworld/sim/src/track/wasm/plats_tests.rs`, `trainworld/sim/src/track/wasm/exact_tests.rs`
- `trainworld/docs/track-rules.md` (R93), `trainworld/docs/track-and-service.md` ("Platform stops"), `trainworld/changelog/next.json`

## 3. Landing 2: arrow and sign side by side at a Terminal

1. `wasm/platforms.rs` `station_platforms`: at a last stop at a Terminal a normal line lists the other side's platforms too. Today it skips them. Exact lines list both sides already.
2. `TurnEnd::at` also gives an end at a Terminal on a normal line whose stop is stored at the other side: trains pass the station by `side` and do not turn at the stop. Both conditions are needed, else an ordinary end gets signs for its other side too.
   There `clicked` moves the stop to the sign's side and platform with a list of that one platform (`move_visit`, then `light`). It is an `EditKind::Add`, since the way changes and a crossover may have to be laid. `lights` and `takes_one_off` compare the side there, so the sign is unlit and the arrow lit.
   `EndClick` stays `Adds`, so the hover says "Allow {line} to turn back at this platform".
3. A click on the arrow needs no code: `click_visit` finds the end by its other side and `move_visit` moves it. `pin_to` clears the list [R]. With Exact stops the same click adds a stop past the end, and T-8498 decides the rest.
4. `app/src/map/stopMarkers.ts`:
   - `buttonsFor`: where signs show, all signs and arrows of the station, without the dim ones that can't be clicked (`against`). While a waypoint or stop is being added: as today.
   - `guessPlat`, `settlePlatform`: a click that changes the kind puts the other side's buttons out too, so both work on the whole station.
   - `wholeStop`, `usersOf`, `circleWords`, `stopCircleLayout.ts`: nothing to change. Sign and arrow have different sides, so their keys differ, and two buttons on one track already stand side by side [R].

## Production files
Landing 2:
- `trainworld/sim/src/track/wasm/platforms.rs#station_platforms#clicked#lights#takes_one_off#line_turn_signs#TurnEnd`
- `trainworld/sim/src/track/wasm/plats_tests.rs`
- `trainworld/app/src/map/stopMarkers.ts#buttonsFor#guessPlat#settlePlatform`
- `trainworld/docs/ui-building.md` ("Platforms at a line's end")
- `trainworld/wiki/line-capacity.md` ("Turning on more platforms")
- `trainworld/changelog/next.json`

## Tests of landing 2
**Tests**, in `t6902_any_end_turns_from_the_quicker_side` and R67's `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`:
- `double_line()`, normal line, Terminal at East: signs lit, the other side's arrow unlit. Arrow clicked: trains turn past East, the arrow is lit, both signs show unlit. Sign clicked: trains reverse at East, also with the crossover before East taken away first, where the click lays one or is refused with its reason.
  The same after save and open, and with undo. Lit arrow clicked: the stop comes off, as at any station. Exact stops: the arrow adds a stop past the end; taken off, the sign is back.
- **Approved change of expected results:** lists of all buttons at a Terminal's last stop gain the other side's rows. Nothing else.

**Done:** as landing 1, plus typecheck and one game picture at a Terminal with track beyond it: signs and arrow together.

## 4. Readers of a stop's list and of `picked()` (master, by grep; each read with a list of one in mind)

Owner of both: `runs.rs` `RunStop`.
- `picked()`, still true for a list of one: `runs.rs` (`stand`, `prefer_pinned`, `settle_auto`), `net/cycle.rs:482`, `net/validate.rs:729`, `wasm/gap.rs:362`, `wasm/mend.rs:32`, `wasm/onetrack.rs:266`, `wasm/order_table.rs:549`, T-8498's `turned_round` (`platgoal.rs`).
- `stand().fixed()`, one platform as today: `net/turn_end.rs:230`, `:616`, `wasm/mend.rs:225`.
- `wasm/onetrack.rs:216-229` (`keep_listed`, `stop_valid`): section 2, point 3.
- Auto stops only, not touched: `net/cycle.rs:141`, `net/propose.rs:553-576` (`unlisted`, also asked in `net/cut_off.rs:11`), `passing.rs:144`, `wasm/onetrack.rs:275`.
- Clears, copies or adds up lists, right as it is: `circuit.rs:154`, `net/edit.rs:534`, `passing.rs:122`, `:390`, `:438`, `:448`, `platgoal.rs:261`, `runs.rs:1127`, `wasm/upgrades.rs:82-85`, `world/remap.rs:358-364`, `save/blocks/late.rs:251`, `:288-317`.
- **To check first, a list of one now says "has a list":** `wasm/lines.rs:147` (`hold` on every stop when Exact is switched on must keep a pinned list), `wasm/turns.rs:1638`, `save/migrate_runs.rs:38-68`, `wasm/platforms.rs` (`TurnEnd`, `light_end`, `move_end`).
- Callers of `pick`: `wasm/platforms.rs` `clicked`, and `wasm/crossovers.rs` `on_platform_alone` with one platform (used by `added_alone` there and `alone_crossovers` in `wasm/turns.rs`). Its trial route now has to turn at that platform, where it could run past before. That is the question it asks, so it stays.
- `TurnEnd::at`: `wasm/platforms.rs` `line_turn_signs`, `reach_row`, `plan_click`, `station_platforms` (twice).
- Buttons in the app: only `stopMarkers.ts` and `stopCircleLayout.ts` read side and sign. `clockEdits.ts`, `clockQueries.ts`, `protocolEdits.ts`, `stopSign.ts`, `lineTool.ts`, `lineToolAhead.ts` pass them on.

## Deletes

- Landing 1: `drop_list_of_one` as a function, and its calls in `put`, `light` and `pick`.
- Landing 2: the skip of a last stop's other side at Terminals in `station_platforms`, and the case of `buttonsFor` that hides arrows while signs show.

## 5. What the player will see

Landing 1: at a Terminal, when a player takes signs off until one is left, trains keep turning there after later edits. On its own this is rarely noticed; landing 2 needs it. If the crossover it needs is deleted, the line stops and says why, where today it could start running past the station by itself.
Landing 2: at a Terminal with platforms for both ways, an arrow stands beside the signs. Click it and trains go on past, turn farther out and stop on the way back. The signs stay, unlit; click one and trains turn at the station again. If trains can't, the click is refused with the reason.
Opening a save changes no line. No new strings.

R93 on master: "At a Terminal where a line turns back, clicking a platform adds it, clicking a lit one takes it off, and taking off the last one removes the stop."
Approved 12-30 (a-2026-12-30-24, "turn back signs: yes"), 27 words, still right: "At a Terminal, clicking a platform's turn back sign adds it, clicking a lit one takes it off, and taking off the last one removes the stop."

## 6. Settled by Anita (12-31)

"one arrow is enough. if they want the other one they can use exact mode and do a waypoint right?" So landing 2 shows only the arrow of trains coming back; the other needs no new stored mark. Landing 2 also checks her second half in one game run: Exact stops, the last stop on the way out, a waypoint past it; if that doesn't work, report it, don't build it.

## 7. Edit time, derived state, goals

The search tries fewer ways at a last stop with a list. Hovering such a station asks about one or two buttons more, one after the other, as at any exact station. Nothing derived is stored, and the save format stays.
Goals: Track 6 (what you pick stays) gets truer. Track 8 (at most 120 rules) unchanged. Saves 1 holds: no line changes on opening. None gets less true.

## 8. Estimate

Landing 1 about 70 minutes, **Opus**: a wrong reading of a list of one moves lines without anyone noticing. Landing 2 about 50 minutes, Sonnet or Astra with an Opus review. Both in one release.
Stop and ask the track lead if a sign click in `double_line()` is refused where a crossover fits.

VERDICT: simplest

## Landing 1 after the code review (orchestrator, 12-31)

Review: `artifacts/trainworld/review/t8371-T-8371-code-written-20261231121601377630-neon.md`. Settled:
- **Invariant:** a last stop with a list never belongs to a line whose way goes on past the station. New edits keep it (the search). **On opening, before anything
  is routed again, a list whose line's stored way does not reverse at that stop is dropped** (the stop keeps its side and platform; the sign is unlit, the arrow lit).
  It applies at every save level that has lists and needs no new level: after this landing no such stop can be stored, so it finds nothing there. So a line in a
  game saved before keeps its way, on opening and on the first edit.
- The bind is off while old ends are not settled (`ends_old`), and on a circle: only an open end's or a balloon's turning end's last layer has it.
- A deleted crossover: the reason named is that trains can't turn there, and putting it back starts the line. Both as asserts in `the_last_sign_holds_trains`.
