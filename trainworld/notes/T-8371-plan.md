# T-8371: turn back signs and arrows show together

**Changed 12-30 night by T-8497 (`T-8497-plan.md`), which lands first. Signs show with Exact stops or at a Terminal, and only there.** Hers: "we only really need to see the new last stop icons if we're in exact mode or if there's a terminal
constructed there and it's the last stop of the line." Her 12-29 ask, sign and arrow both showing, holds where signs show. Where the text below says otherwise, this counts:
- **"Every last station" is every last station with signs.** At the others the last stop is a normal stop, and the quickest round trip decides, as today. `TurnEnd` is asked T-8497's question first; then L1's change applies: signs also where trains run on.
- **A list means "turn back here" only where signs show.** So L1 point 1's "Terminal taken off: a pinned end keeps a list of its own platform" is for lines with Exact stops. On a normal line the list goes, as today, and the stop stays at its platform: else
  trains would be bound by a button the player can't see. L2's `past` goes with it. Switching Exact off makes the stop Auto, and an Auto stop's list doesn't bind already.
- **L1 point 3:** the click on a sign "on a normal line" is only at a Terminal, so there it adds or takes off. `Moves` is left for an Auto end with Exact stops, and for the plain circles of a normal last stop, which send no `SIGN` bit and bind nothing.
- **L1 test 1 and L2's** use a Terminal or Exact stops at East. One more: the same scene with neither has no sign, and a click on a circle there doesn't bind.
- **`TurnEnd` still exists at an end without signs** (a click there moves the stop). So L1 point 3's refusal of a sign click "where there is no `TurnEnd` any more" asks T-8497's question, does this end have signs, and not only whether there is a `TurnEnd`.
- **L2 point 3:** an arrow sets `past` only where signs show. A plain circle at a normal last stop moves the stop and sets nothing.
- **L2 points 4, 5 and 7, and section 7** (arrows at a turning end, the lit `<` of a normal line, "signs and all arrows, always", the skip of an end's other side that goes): only where signs show. Other last stops stay in the normal stop's branch.
- **L2's files** also have `wasm/upgrades.rs`: taking a Terminal off clears `past` on normal lines there, with the list.
- **T-8498 lands before L1.** With Exact stops, a platform clicked past the last stop becomes the new last stop whichever way its arrow points; where trains can only turn on it, L1 stores that as the sign (a list of one). Once a stop is added past it, the list goes and the stop
  is served in its platform's own direction (`T-8498-plan.md`, points 1 and 3 at its top). L1 keeps that for ends with a sign too.
- **R93's new words need nothing more from her.** They say "At a Terminal, clicking a platform's turn back sign", which is still so, and she said yes to them 12-30 (a-2026-12-30-24).
- **Size:** the search and the stop's meaning are the same work. The cases at normal last stops without a Terminal go, about 1,700 of the 2,600 last stops with signs in the held saves, so a wrong step reaches fewer lines. L1 about 80 minutes, L2 about 50.

Track lead, 2026-12-30. Second piece of `platforms-per-line-design.md` ("The signs", her yes 12-28) and step 1 of the order in
`T-7911-terminal-diagnosis.md`. Hers, 12-29: "i often see one when i want to click the other. shouldnt both show?"
Read on master with T-8370 in. [R] = read in the code, [I] = inferred, check it first. Rust paths are under `trainworld/sim/src/track/`.

**Two landings, in this order.** Each leaves the game working and can be published alone.
- **L1:** the turn back sign is at every last station and always turns trains there. Arrows stay beside it where trains run on past the station.
- **L2:** the arrows show beside the signs where trains turn back, and a click on one makes them stop and go on.

**T-8443 or this first: either, also at the same time.** T-8443's arrows are the Direction view's (`oneWayMarks.ts`, `runrows.rs`). These are the round buttons
(`stopMarkers.ts`, `wasm/platforms.rs`). No file is in both.

**Plan check 12-30 (`T-8371-check.md`): pass with fixes, all worked in below.** It read an earlier text on one point: with Exact stops a picked platform never moves (hers, 12-19), which this text has right.

## 1. The model

**What trains do at a line's last station is what the player clicked there: turn back on these platforms, or stop and go on. Where the player clicked neither,
the quickest round trip decides, as today.** Each way it can be done has its own button, and the button is sent with the click.

Today neither half holds:
- `TurnEnd::at` gives signs only where the stored way turns back there (or the end has a list), so which buttons show depends on what the line does now [R].
- A click sends (station, side, platform). At a last station the same three numbers mean "turn back" or "stop here", by what the line does now [R].
- A picked platform binds where trains stop, not whether they reverse there. `drop_list_of_one` throws away "turn back here" when one platform is left [R], and the
  search may run on past it [R: `net/cycle.rs` `search` offers every way on from an end stop].

Nothing simpler: showing both buttons alone leaves two buttons that do the same thing. Binding alone leaves the sign missing where she wants to click it.

**Counts** (36 saves, 2,757 line ends with a platform to choose, `e378.mjs`; the two biggest saves are left out, they take too long to open): at 2,499 trains turn back, all with signs and
no arrows. At 258 they run on; 256 of those have arrows and no sign. The other 2 are Auto ends with a list (`trainsworld-world-sandbox-day-73.save`, Lines 6 and 10), which don't bind: they stay as they are. No end
a player picked with a list runs on, so L1 binds nothing that runs another way today. 1,217 of the 2,499 are at a station with platforms for both ways: those get arrows in L2.

**Track rules: no row added or removed, one reworded** (R93; her yes 12-30, "turn back signs: yes", a-2026-12-30-24; text in section 6). That the clicked button is obeyed is the precedence already written there: `player act >
... > cheapest automatic choice`.

## 2. L1: what changes

1. `runs.rs` `RunStop`: **a pinned stop with a list, also of one platform, means "turn back here".**
   - `drop_list_of_one` runs only in `hold` (switching Exact on), and there only on a stop that wasn't pinned yet. `put`, `light` and `pick` no longer call it, so a list of one stays.
   - `picked()`: pinned with at most one platform in its list. `listed()`: a list of several, or an Auto stop's list of one. So a stop with a list of one still
     stands at its side and platform, is still moved, ranked and checked as a picked one.
   - A pinned list of one whose side is open (`EXACT_ONLY`: `keep_listed` left one platform, its own gone) still binds: `stand()` gives `(EXACT_ONLY, lit)`, and `settle_auto` fills in its side and platform from the
     route, on a normal line too. Without this it would stand anywhere.
   - `wasm/upgrades.rs:79-89`, Terminal taken off: a pinned end keeps a list of its own platform. Today it clears the list, which would now forget "turn back here".
   - New `turns_here()`: pinned and `lit != 0`. An Auto end's list doesn't bind, as now.
2. `net/cycle.rs` `search`: at the end of a run whose stop has `turns_here()`, of the ways that leave the stop (`k2 > ku`) only those that reverse there stay (`Leaves::Back`), where `steps` is collected. Crossovers met before
   the stop (`cands` with `Leaves::Short`, `join_cands`; `k2 == ku`) stay. `Leaves::Beyond` (a
   crossover past the stop, `far_cand`) and `Leaves::Through` go. `c.exact[r].last()` is the arrival and says who chose [R: `unlisted`'s comment]. Removing ways can't break the estimate: it stays a lower bound.
   **`net/cut_off.rs` `broken_hop` gets the same filter** (`hop_steps`), from one shared function. Else a hover on a sign trains can't turn at, with track going on, isn't seen as hopeless at 20,000 steps and runs to the search's limit.
3. `wasm/platforms.rs`: **a sign has its own key**: `side | SIGN` with `SIGN = 4`, `side` being the one trains come in by. `platform_stop`, `platform_reach_at`, `line_platforms`,
   `line_platform_visits` and the page pass it on unchanged. (`platform_stop_in` cuts `side` down to 2 today: keep the bit.) `plan_click` takes the bit off before `lights`, `move_visit` and
   `RunStop::pinned`, and refuses a sign click where there is no `TurnEnd` any more.
   - `TurnEnd::at` no longer asks whether trains turn there: every open line's end at a by-track station has one, balloons as now, circles none. Its side is the one trains first come in by
     after their last stop at another station, read from the way; without a way, the stop's own. (An end can be stored by its other side where trains come back to it from beyond, so nothing matches on
     `stop.side`, in `line_turn_signs` neither.)
   - **With Exact stops and no Terminal a platform the player picked never moves** (hers, 12-19: "to move something you should have to click once to add the new stop and click once to remove the old stop"; R67). So a sign on
     another platform adds a stop, as today: right after the old end, as the line's new end, with a list of that one platform, so trains turn back there. `EndClick` keeps its three kinds.
   - `clicked` on an end whose trains run on, at a Terminal, on a normal line, or on the platform the stop has already: the end takes the sign's side and platform with a list of that one platform. A second stop at the same
     station right beside the end (a `<` picked with Exact stops) comes off in the same edit: one kind turns the other off. `cut_at_turns` may have put the end at either of the two, so look at the stop before it in its run and the one after it in the other. That edit is `EditKind::Add`, as the way changes; `Light` stays for an end that turns back already.
   - `takes_one_off` asks for a list of more than one.
   - A sign is lit where trains turn back on that platform: its list, or without one the stop's platform if the way reverses there. An arrow at a last station is lit where the line stops there and runs on.
   - `line_turn_signs` gives whole rows like `line_platforms`' plus `several`, for every platform of the end: kind 0 (only the lit one has a sign) goes. `station_platforms` gives arrows by `stop_places` alone, and its use of `TurnEnd` goes.
4. `app/src/map/stopMarkers.ts`: `platsFrom` makes a `Plat` of each sign row. `buttonsFor`: while a sign is lit, the signs and the lit arrows (as today), and with Exact stops and no Terminal
   the arrows of the other side too (they show there today, and Dale X's trick needs them until L2); else the signs and all arrows; while a stop or waypoint is being added, arrows only. `wholeStop` and `usersOf` ask whether this button is a sign, or any sign is lit, in place of `turn` on any row. `usersOf` looks lines up by the side without the bit. `guessPlat`: a sign that turns on
   puts the station's arrows out, so `settlePlatform` settles every guess of that station, not of one side.
   Places that read `side` as 0 or 1 take the bit off: the axis of a station's buttons (`:900-903`, else they are mirrored where only signs show) and `trackNumber` (`stopCircleLayout.ts:174-176`, else the track
   numbers in hovers run the wrong way).
5. `app/src/map/stopCircleLayout.ts`: on one track the sign sits between `<` and `>`. `platsFit` counts signs only, so an end with one or two signs still shows them at any zoom; it returns the
   buttons to show in place of yes or no: below the usual zoom only the signs.

## 3. L2: what changes

1. `runs.rs` `RunStop.past: bool`, "stop here and go on"; never together with a list. `pick`, `light` and a move to another station clear it. It counts only on a pinned stop, and goes when Exact is switched off. It is cleared wherever `lit` is where a stop is no line's end:
   `circuit.rs` `end_lists`, `runs.rs` `settle_auto`, `net/edit.rs:530`. Where `cut_at_turns` moves an end between two stops at one station (`>` and `<`), the mark goes along to the new end.
2. `net/cycle.rs` `search`, and `broken_hop` with it: at such an end, `Leaves::Back` goes, also from `into_cands` (it enters the stop reversed).
3. `wasm/platforms.rs` `plan_click`, an arrow at a last station. On the platform the end stop has (or one of its list): the stop stays there, its list goes and `past` is set. On another platform the click is today's (R67): on a normal
   line the stop moves there, with Exact stops another stop is added and the picked one stays; the end's list goes and `past` is set in the same edit. So with Exact stops, trains that turn back on platform 1 and a click on
   platform 2's `<` give Dale X's two platforms: stop at 1, go on, turn, stop at 2.
4. Arrows show at a turning end where the station has platforms for trains coming the other way. That is where track goes on past it: a track always has an end, and trains can turn at one (R27). The one exception, track that
   leads off one way and never back, is refused by the hover's own check with today's words.
   `station_platforms`' skip of an end's other side on a normal line goes.
5. On a normal line whose trains run on, trains stand at the station again on their way back (`Run::end_back`): that `<` is lit too, as she approved ("a line that already turns past the station shows lit > and <"). The two
   are one stop, so a click on either takes it off and hovering lights both, as at any other stop of a normal line (`wholeStop`). `lights` knows that `<` too, so a click that reaches the sim as a platform does the same.
6. `save/blocks/late.rs`: flag 128 in `LRS1` (T-8314, which lands first, takes 64 for a stop's own time). `read_lrs1` refuses flags it doesn't know, so a new `sim/save-levels/T-8371.level`. A save from before has no such flag: its ends stay free, and nothing is converted.
7. `buttonsFor`: signs and all arrows, always.

## 4. Readers

- `lit`, `picked()`, `listed()`, `lights()`, `keys()`: `net/cycle.rs:136`, `:474`; `net/propose.rs:553-561`; `net/turn_end.rs:200`; `net/validate.rs:729`; `net/edit.rs:530`; `platgoal.rs:252`; `circuit.rs:154`; `runs.rs:26`, `:307`, `:325`, `:334`, `:1101`,
  `:1111`; `ring.rs` through `RunStop` copies; `save/blocks/late.rs:250`, `:305`; `save/migrate_runs.rs:51`; `wasm/platforms.rs`; `wasm/upgrades.rs:79-89`; `wasm/onetrack.rs:223`; `wasm/gap.rs:354`;
  `wasm/mend.rs:32`; `wasm/order_table.rs:549`; `wasm/turns.rs:1511`; `world/remap.rs:356-361`. Read each with a list of one in mind; the checker found the upgrade's the only one that goes wrong, and `:252` right as it is.
- `TurnEnd::at`: `wasm/platforms.rs:370`, `:1128`, `:1553`, `:1782`, `:1793`. The last two go in L1.
- `platform_stop`, `platform_reach_at`, `line_turn_signs` in the app: `workers/clockEdits.ts:488`, `workers/clockQueries.ts:53`, `workers/clockClient.ts`, `workers/protocolEdits.ts:238`, `workers/stopSign.ts:66`, `map/lineTool.ts:299`, `map/lineToolAhead.ts:24`,
  `map/stopMarkers.ts`. They pass `side` on as a number; only `stopMarkers.ts` and `stopCircleLayout.ts` read it.
- Tests click `platform_stop(line, station, side, place)` in about 160 places. Where the line turns back at a Terminal and the test adds or takes off a platform, it now clicks the sign: a helper `sign(side)` in `wasm/tests/util.rs`. **Approved: that change of the click.**
  An expected result that changes is a stop and a question.

## 5. What the player will see

At a line's last station every platform has the turn back sign, also when trains run on past the station today. Click it and trains turn back there. If they can't, the click is refused with the reason, and the line stays as it is.
After L2, `<` and `>` are beside the signs where track goes on past the station. Click one and trains stop there, go on, turn farther out and come back. Clicking one kind turns the other kind off. The lit ones say what the line does.
Opening a save changes no line. An end nobody clicked is still chosen by the quickest round trip.

**More buttons:** a double track last station with track beyond it has two signs and two arrows, where it had two signs. Four tracks: four and four. They show from the zoom they show at today; farther out only the signs.

**Hovers:** no new strings. Sign: "Allow {line} to turn back at this platform" / "Disallow ...". Arrow: "Add a stop at this platform" / "Remove ...", or "Move the stop to this platform" where the click moves it.

## 6. Not asked for

Nothing new. One rule row changes words, with her yes before L1 lands (asked by the track lead, 12-30):
- R93 old: "At a Terminal where a line turns back, clicking a platform adds it, clicking a lit one takes it off, and taking off the last one removes the stop."
  New: "At a Terminal, clicking a platform's turn back sign adds it, clicking a lit one takes it off, and taking off the last one removes the stop."
R67 stays as it is.

## 7. Deletes

- L1: kind 0 of `line_turn_signs`, the `turns` test in `TurnEnd::at`, the use of `TurnEnd` in `station_platforms`, `Plat.turn` 0 and its branches.
- L2: the skip of an end's other side in `station_platforms`, and the "while a sign is lit" case of `buttonsFor`.

## 8. Edit time and derived state

No new search. The search tries fewer ways at a picked end. `TurnEnd::at` reads the last hop of one way per end. Up to twice as many buttons at a last station are asked about while it is hovered, one after the other and hovered one first,
as at any exact station. Nothing derived is stored; L2 stores one bit a stop.

## 9. Production files

L1:
- `trainworld/sim/src/track/runs.rs#RunStop`
- `trainworld/sim/src/track/net/cycle.rs#search`
- `trainworld/sim/src/track/net/cut_off.rs#broken_hop#hop_steps`
- `trainworld/sim/src/track/wasm/upgrades.rs`
- `trainworld/sim/src/track/wasm/tests/util.rs`
- `trainworld/sim/src/track/wasm/platforms.rs#TurnEnd#EndClick#lights#line_turn_signs#line_platform_visits#station_platforms#reach_buttons#reach_row#plan_click#platform_stop_in`
- `trainworld/sim/src/track/wasm/plats_tests.rs` and the test files whose clicks become sign clicks
- `trainworld/app/src/map/stopMarkers.ts#platsFrom#buttonsFor#wholeStop#usersOf#guessPlat#settlePlatform#place#circleWords`
- `trainworld/app/src/map/stopCircleLayout.ts#CirclePlat#platsFit#stationCircles#trackNumber`
- `trainworld/docs/track-rules.md`, `trainworld/docs/ui-building.md` ("Platforms at a line's end"), `trainworld/wiki/line-capacity.md` ("Turning on more platforms"), `trainworld/changelog/next.json`

L2:
- `trainworld/sim/src/track/runs.rs#RunStop#settle_auto`
- `trainworld/sim/src/track/circuit.rs#end_lists`
- `trainworld/sim/src/track/ring.rs#cut_at_turns`
- `trainworld/sim/src/track/net/cycle.rs#search`
- `trainworld/sim/src/track/net/cut_off.rs#broken_hop#hop_steps`
- `trainworld/sim/src/track/net/edit.rs`
- `trainworld/sim/src/track/wasm/lines.rs#set_line_exact`
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click#station_platforms#line_platforms`
- `trainworld/sim/src/track/save/blocks/late.rs#write_lrs1#read_lrs1`
- `trainworld/sim/save-levels/T-8371.level` (new)
- `trainworld/sim/src/track/wasm/plats_tests.rs`
- `trainworld/app/src/map/stopMarkers.ts#buttonsFor#wholeStop`
- `trainworld/docs/ui-building.md`, `trainworld/wiki/line-capacity.md`, `trainworld/changelog/next.json`

## 10. Tests and done

No new `#[test]`: a new one needs a rule row. The steps go into tests R93 and R67 already name.

L1, in `t6543_exact_end_uses_all_turning_room` (R93) and `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it` (R67):
- `scenes::double_line()` with its track carried on past East to a track end. Trains run on past East: East has both signs, unlit, and its arrows. A click on each sign alone: trains reverse at East on that platform, also where running on would be quicker.
- After it, another stop is added and taken off, the game saved and opened, Exact switched on, the Terminal taken off: trains still reverse there.
- With Exact stops and no Terminal: another platform's sign adds a stop, trains turn back at it, and the first one stays where it was. That one clicked off, they still turn there.
- On a copy of her save `trainsworld-new-york...` (`artifacts/trainworld/scratch/track-lead/term1229/ny.save`): Line 2 at Sunnyside Gardens 2, each platform's sign clicked alone on the station with its extra crossovers taken out. Each turns back at the station.
- `agent_cargo.py test --full`: the change moves routes. Opening the held saves changes no line's way.
- One game picture at a last station whose trains run on: signs and arrows together.

L2, in the same tests:
- The same scene at a turning end: `>` clicked, trains go on past East and turn at the track end; the sign clicked again, they turn at East. Both ways also after save and open.
- With Exact stops `>` then `<`: two stops at East, one each way.
- A save from the level before opens with every end free.
- One game picture at a turning end with signs and arrows, zoomed in, and one from the zoom where only the signs show.

Both: typecheck, gates, `edit-work.mjs` typical and big, no more work than master on line edits.

## 11. Goals

"Anything you pick stays" (Track 6) gets truer: the pick now also says what trains do. Track 8 (at most 120 rules): unchanged. Saves 1: no line changes on opening.

## 12. Estimate

L1 about 90 minutes, L2 about 60. **L1 needs Opus:** a wrong reading of `picked()` or of the end's side moves lines quietly. L2 can be Astra or Neon with an Opus review.
Stop and ask the track lead if: a held save's line changes its way on opening; or a turn back click at her station is refused where a crossover fits.

VERDICT: simplest
