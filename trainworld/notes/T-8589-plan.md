# T-8589: the arrow after a sign on the platform whose track runs back

Checked: pass with fixes (`T-8589-check.md`), all worked in. Section 3b came after the check and adds no game code.

Plan, 2026-12-31, by the track lead. [R] = read in the code of tree `t8580` (T-8580 as built so far), [T] = tried on master's WASM of 12-31 19:06 (T-8584 in). Rust paths are under `trainworld/sim/src/track/`. Scripts: `artifacts/trainworld/scratch/track-lead/t8589/` (`c89b.mjs`, `c89q.mjs`, `c89r.mjs`, each with its `.txt`).

**T-8580 doesn't settle it.** Its step acts only where a waypoint lies past the end [R], and here there is none. T-8498's step compares stations, and East is still where the line ends [R]. What T-8580 has and this needs is its choice of what a passed end becomes, so this lands after it and uses that code.

## 1. What happens today [T]

West, Mid, East on double track, 2 km of track past East, a Terminal at East, Exact stops, automatic crossovers. At East, platform 1 is on the track trains arrive on, platform 0 on the track they leave by. The arrow stands at platform 0, for trains coming back.

| Signs lit before | Then the arrow | Round trip |
|---|---|---|
| platform 1, chosen | stops at 1 on the way out and at 0 on the way back | 1,041 s, right |
| both, as the game lit them | the same | 1,041 s, right |
| **platform 0, chosen** | the sign stays, the arrow is a second stop at the same platform, and trains run West to East twice | **1,704 s** |
| **both, platform 0 first** | the same | **1,704 s** |

So it isn't "one sign or two": it is a stop whose own platform is on the track that runs back. The same at the line's first station (1,698 s), by "Add a stop after" East (1,704 s), and on quad track, arrow at the same or the other return platform (1,693 to 1,721 s).
With Exact stops turned off afterwards, the wrong sign lights (the task's second half); in the two right rows nothing changes when it goes off or on.

## 2. The rule

**Only a line's ends turn its trains (T-8498, T-8580): a stop that trains now go on past stays at its platform and is served the way that platform's track runs.** An arrow clicked at the same station sends trains past it, so the rule holds there too.

- **The sign was on platform 0 only:** that platform's track lets trains stop only on the way back. That is the stop the arrow stands for, so the sign becomes the arrow: one stop, as on a normal line, where the same click gives 964 s.
- **Both, platform 0 first:** the stop keeps platform 1, on the way out, and the arrow is added. The same line as in the two right rows.
- **Quad track, the arrow at the other return platform:** the sign's stop goes over to the way back at its own platform, and the arrow is added as a second stop. Trains stop at both, about 1,280 s, which is what two arrows clicked one after the other give today. R67 asks for it: a platform the player picked stays. One more click takes it off.

**Differs from the task's goal in one case:** it says the arrow always adds a stop. With only platform 0 lit it changes the stop that is there, as a second one at the same platform is what makes the line run twice. Goal to file instead: "The arrow never makes a line run twice, whichever signs were lit."

No rule row added, removed or reworded (R67, R93).

## 3. The build

1. **One function for what a passed end becomes**, `passed_as(net, s: &RunStop, came: u8) -> RunStop`, in `wasm/passed_end.rs`, taken out of `turn_at_waypoints`: of its own platform and then its list, the first whose track doesn't run against trains coming in by `came`, on that side; else the first of them all on the other side (an end that waits for a route has a list and no platform of its own). Exactly today's branches. `turn_at_waypoints` calls it and reads from the answer's side whether its waypoints go after or before the stop.
2. **Its second caller**, `send_past(net, d, station, new: &RunStop) -> bool`, same file, for an exact line: where `TurnEnd` finds the line's end at `station` with trains coming in by the other side than `new.side`, not `past`, and its stop is picked, every copy of that stop (`TurnEnd::visits`, `move_visit`) becomes `passed_as`. True where that is `new` itself (`same_plat`).
   An end on a platform trains can leave going on, without a list, comes out as it is.
3. **`plan_click`**: after the branch for a stop that moves, and only where `click_visit` found the end (so only on a running line). True: answer `(d, kind, Found::Only)` with the kind that branch gives, so crossovers, the refusal and the price are those of the arrow on a normal line. False: go on with the changed line, and the arrow goes in beside it as today. **`ring` is read from the line before this step: read it again after**, or its insertions put the old stop back.
4. **`put_stop_by_in`**: on a running exact line, where the row `by` is the line's end at this same `station` and the picked side is the other one, it is the same click: answer with `platform_stop_in`. No second way through. That also cures "before" East with platform 1 lit, 1,705 s today for 1,041 [T].
5. **The hover** asks the click itself (`dry_platform_stop`), so its line and price follow. `moves` in `reach_row` is the text's "move" or "add": it must say move in the first case, so `reach_row` asks the same function, where `click_visit` finds the end, not a second condition.

No change to the route search, to normal lines, or to a line that isn't running (there `click_visit` finds no end). A line already stored with the double run keeps it until the arrow or the sign is clicked off; no repair on opening.

Edit time: one more look at the line's own end per click on a platform, no walk, no scan. Hover the same.

**Stops and waypoints:** for a waypoint past the end T-8580 does this. Nothing else to change there.

## 3b. Two findings from T-8580's review (`artifacts/trainworld/review/t8580-opus.md`), decided 12-31 evening

**Finding 1: a waypoint past East turned the sign at platform 0 into a stop on the way back, and it stays one when the waypoint goes later. Right as it is, no code.**
- It is shown. That stop is the arrow, and the arrow is lit from the moment the waypoint goes in. Taking the waypoint off changes nothing at East: trains still pass, turn and stop on the way back, which is what a lit arrow says. No sign shows, as at any stop trains go past with Exact stops.
- It can't be told from an arrow the player lit. Both are stored the same [R], so turning it round would also turn round a player's own arrow when a waypoint past it is taken off. With Exact stops a stop changes only by a click on it.
- **Getting the signs back takes two clicks, not one** [T, `c89t.mjs`]: platform 1 (it is added, 913 s), then the arrow off: the signs are there, platform 1's lit, 823 s. Arrow off first, then platform 1, ends the same. One click less would need platform 1's click to turn trains there, where R67 says it adds a stop. With Exact stops off one click on a sign does it.
- Taken off straight after it went in, the waypoint still puts the line back as it was, sign included: that is taking back the last act.
- The same for the waypoint dragged back to between Mid and East.

To do: one test step (section 5) and the sentence in `track-and-service.md` that says trains turn there again once the waypoint is off. That holds for a stop on the way out; one on the way back stays so, as the arrow.

**Finding 2: an end loop run both ways, one lap with one platform, the other with two. Left, no task.**
- It takes an end loop run both ways, a Terminal at the end of its stem, a waypoint past that, another edit, then the waypoint off. No line has that yet, as the Terminal refuses the waypoint today. The line runs and nothing is lost: one of its two laps uses one platform. At worst one click on a sign seems to do nothing, and that click puts both laps right [R, `TurnEnd::clicked` changes both].
- **Not the reviewer's fix (turned ends per run):** an edit of an exact line can count its runs from another stop (`stop_at_turns`) [R], and then an end that always turned trains would pass for a new one and could move to another platform.
- If a player meets it: where one lap turns again and has no list, it takes the other lap's, as the two are one circle to the player.

## 4. What the player will see

At a Terminal with Exact stops and only the sign on the far platform lit, clicking the arrow beside it turns the sign into the arrow: trains run past, turn and stop there on the way back. No line runs twice. One undo brings the sign back.

Strings: none. Changelog, one item, area track, fix: "with exact stops, the arrow at a terminal no longer makes a line run its route twice".

## 5. Tests

Steps in existing tests, no new `#[test]`.

- `an_arrow_at_a_terminal_is_a_stop_like_any` (`wasm/plats_tests.rs`). **Approved changed results**, in its loop's first pass (one sign lit: `signs[0]`, the platform on the track that runs back):
  - `on.len() == 2` becomes: only the arrow lit, one stop at East in the ring.
  - Exact stops off: `lit_at == on` now holds there too, so the `if lit.len() == 2` goes.
  - The arrow clicked off: East comes off the line, as the lit arrow does at the top of the same test. It was: the signs are back. The steps after it ("Exact stops off lights both signs again") start in this pass from two undos, where the sign is lit.
  - Added: the round trip equals the normal line's with the arrow lit, in the same scene.
- The same test, a third pass: both lit with `signs[0]` first (the other one off and on again). Two stops, the sign's on the way out, the round trip that of the pass with both lit.
- The same test, by `put_stop_by` after and before East, each sign alone: the same line as by the click.
- The line's first station, one step, one sign lit: no stretch of track driven twice the same way in a round trip.
- Quad track (`c89q.mjs`, stations on all four tracks): the sign at one return platform, the arrow at the other. Both stay picked, the line runs, no sign lights.
- In T-8580's `a_waypoint_past_the_end_takes_its_sign_off` (`wasm/exact_tests.rs`), one sign lit on the platform whose track runs back: the waypoint in, Mid taken off, the waypoint off. The arrow is lit before and after the last step and East's stop is the same one; then platform 1 and the arrow off: the signs are back, platform 1's lit.
- Undo after each: the stored line is as before.

`only_clicked_changed` runs on all of these and accepts a stop turned round at its platform [R]. If it refuses the third pass (a list that becomes one of its other platforms), report it: don't loosen it.
Any other changed assert: stop and report.

Done: the filtered tests, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` once; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree> --saves typical` once (the same work expected in every step); one game run with a picture: Terminal, Exact stops, one sign, the arrow, and its hover.

## Deletes

The `if lit.len() == 2` in the test. In the code nothing: one function gets a second caller.

## Production files

- `trainworld/sim/src/track/wasm/passed_end.rs#turn_at_waypoints#passed_as#send_past` (the last two new)
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click#put_stop_by_in#reach_row#TurnEnd`
- `trainworld/sim/src/track/wasm/plats_tests.rs`, `trainworld/sim/src/track/wasm/exact_tests.rs`
- `trainworld/docs/track-and-service.md` ("Only a line's ends turn its trains": one sentence; and the one on a waypoint taken off later, section 3b)
- `trainworld/changelog/next.json`

Builder: Astra, with an Opus review. One landing, about 45 minutes, on T-8580.

VERDICT: simplest

## To settle on the way (from T-8580, 2026-12-31)

With exact stops on, two waypoints on the same spot and the second taken off, a development page logs "T-4214 check: the patched rows differ from the state's: line 0's paths" (twice out of twice on T-8580's tree; not known whether master before it does). Likely `movedPaths` (clockPatchLines.ts) takes the way back from `line_back_path` and the full state from `line_run_rows`, as in T-7339's notes, so the line's way back could be drawn wrong until the full state arrives. Play scratch/t8371b/setup.js and scratch/t8580/game6.js once before your change, with the two values printed and a picture right after the step. If a player can see it, mend it by having both read one source; if not, leave it and say so.

## After the Opus review (orchestrator, 12-31 22:30)
Review: artifacts/trainworld/review/t8589-T-8589-final-20261231222056994748-opus.md, finding 1, accepted. What matters is the gap a stop goes in, never the row that was clicked:
- In the row's branch, ask `sent_past` about both stops beside the gap (`[gap, next]`, as the `lights` check does). If either is an end it accepts, the click is the click on that platform. `by_stop` and the choice by `before` go away.
- A waypoint's row follows the same rule, so "Add a stop after this waypoint" with the waypoint between Mid and East is covered. This replaces the plan's line that leaves waypoint rows out.
- New test steps, both with one sign and with two lit: "Add a stop after Mid" then East's arrow; the same from a waypoint's row between Mid and East. East stays one stop, Mid is served once each way, one undo takes it back.
- `only_clicked_changed` also asks that the stop's old own platform is in `against_places`.
