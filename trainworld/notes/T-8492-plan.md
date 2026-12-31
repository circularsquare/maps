# T-8492: with automatic crossovers off, a line that gets a way takes both platforms at a Terminal

Checked 12-30 (`T-8492-check.md`: pass, its three fixes are in). The check read an earlier version, with fixes for points 1 and 4 that I took out after trying them: see the two sections at the end.

After T-8486, on its code (line numbers from `.tw-trees/trains28c`, 12-30 18:50, which has T-7193). One landing. Not needed before the rebuild of the 63 networks:
networks laid fresh don't meet it.

## What happens today

Run with `artifacts/trainworld/scratch/track-lead/t8492/scenes.mjs`, on the T-8486 tree's WASM of 18:19.

| | Today | Should be |
|---|---|---|
| 3a. Automatic crossovers off: a line laid over a gap between Terminals, crossovers drawn by hand, gap closed | 15.0 an hour, one platform per end | 26.7, two per end, as with automatic crossovers on |
| 3b. The same, crossovers drawn after the gap is closed | 15.0 | 26.7 |

With automatic crossovers off the game refuses a new line without a way to turn, so 3 needs a gap or a line that broke.

## The rule

**A line without a way has no platforms at its ends that anyone counts on. When it gets a way from track the player draws, its ends are new and take free platforms.**

It is T-8486's rule (`EditFrom::new_line`), and fits T-7193, where a broken line doesn't count either. What is missing is that it holds only when crossovers may get laid. No rule row changes its
words.

## The change

1. `wasm/draw.rs` 837-862: `cut_off_lines` and `connected_lines` become one, `waiting_lines(ends)`: the broken rail and tram lines whose stops and waypoints are all in the part of the track the
   drawing ends on (`line_within`), each with whether they were in separate parts before (`joined`, today's `cut_off_lines` test). With no broken line it returns before it asks
   for `track_part`, as today.
2. `draw.rs` 793: `relays` is `self.dry.is_none()` alone; `touched` stays empty with automatic crossovers off. In `relay_station_ops` (`turns.rs` 1437) a waiting line that is `joined`, with
   automatic crossovers on, goes to `relay_broken` as today. Every other one lays nothing: `write_cycle_runs(l, true, View::Planned, ..)`, and where that gives it a way,
   `pick_free_platforms(l, None, ..)`, which takes only platforms with a way in and out. A line that still has none is unlaid, as today.

Nothing simpler: a second pass after each edit would look for these lines again, where the drawing knows them already.

## Left alone

- A broken line that gets its way from something other than drawing track (turning a track's direction, removing a station): one platform per end, as today, until the player clicks. No player has reported it.
- Opening a save picks no free platforms.

## Tests

No new `#[test]`; all inside functions called from ones named on a rule row.
- A case of its own in `turns_tests.rs`, called from the test there that a rule row names for turning at Terminals (not in `plats_tests.rs`, which T-8498 holds; its `a_line_laid_before_its_track_joins_has_new_ends` is the pattern to copy): with automatic crossovers off (`auto_off`), both legs drawn by hand (`draw_xo`) at each Terminal, before the gap closes and
  after: `[2, 2]` places. On master `[1, 1]`.
- Finding 2: in `t7339_lengthened_terminal_builds_its_leg_again_beside_a_drawn_one`, `far` gets its second leg (`draw_xo` 1320 to 1400, the other way) and it is
  constructed, so its other platform can be reached. Draw it after `beside` is laid (drawn before, `beside` takes that platform itself and the check guards nothing), and read `had` after that.
  Show once that the check fails with `laid.from = edit_from(l)` put into `relay_broken`, then take that out again.

No other expected result changes. If one does, stop and report it.

## What the player will see

With automatic crossovers off and their own crossovers drawn, a line that gets its track uses both platforms at a Terminal.
No text changes. Changelog: one item, unless T-8486's isn't published yet and already covers it.

## Edit time and state

No stored state. Step 2 adds one route search per broken line in the drawn part, and three per new end where it gets a way, on a real drawing only, never on hover. The edit already searches once for each of
those lines (`affected_lines`, `can_mend`). 15 of 36 held saves have a broken line, none more than 2.
`edit-work.mjs --saves typical`: stop at over 1% more.

## Done command

In the tree: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree> --saves typical`, and `--saves big` before
the report. The orchestrator, at landing: `node artifacts/trainworld/scratch/track-lead/t8492/scenes.mjs <tree's track WASM folder>` (26.7 in every Terminals row whose crossovers were drawn), and `node trainworld/checks/held-saves.mjs --new <tree's track WASM folder>` once by name. Only failures master doesn't have count.

## Production files

- `trainworld/sim/src/track/wasm/turns.rs#relay_station_ops`
- `trainworld/sim/src/track/wasm/draw.rs#cut_off_lines#connected_lines` and the drawing's commit at 793
- `trainworld/sim/src/track/wasm/stations.rs#commit_station_relay` (its `cut_off` argument's type)
- `trainworld/sim/src/track/wasm/turns_tests.rs`, `trainworld/sim/src/track/wasm/tram_tests.rs`
- `trainworld/docs/track-and-service.md`, "Free platforms for a new end": a line without a way that gets one, with automatic crossovers off too

## Deletes

`cut_off_lines` and `connected_lines`, replaced by one function.

About 50 minutes, one landing. Opus or Astra with an Opus review.

## Point 1: not built

A line that ran, lost a piece and got it back keeps its platform where its crossovers are already there. Neon's `|| moved` in `lay_line` (`turns.rs` 1160) would pick again. I found no scene where that gives more trains.
- **One crossover at the end, no Terminal:** it reaches one platform, so a line laid fresh shares it as well (`scene1c.mjs`).
- **An X there, both platforms reachable:** the second line takes the free one by itself (`scene1e.mjs`). Clicked onto the first line's platform, they share, and so does a first line removed and laid again as new
  (`scene1f.mjs`). `|| moved` runs the same choice, so I expect no change there; I haven't built it.
- **Sharing costs nothing there:** 1.4 and 13.6 trains an hour, with the two sharing and with the first line clicked to the empty platform (`scene1g.mjs`).
- Why the choice leaves that platform empty for the first line, which a click reaches with no new crossover, I didn't find out. No trains are lost by it, so it gets no task.

## Point 4: a line that ends at a station with passing tracks (its own task, not built here)

Without a Terminal there, the ending line stands on the inner platform, so an express that calls there shares the passing track with the local. Shown on master's WASM of 18:42, whichever of the
three lines is drawn first (`passend.mjs`).
- **The list isn't the cause.** The crossover the game lays for the ending line reaches only the inner platform, so the sort has no way to move it out. Letting the sort move a list of one
  changes nothing here: with automatic crossovers off a click on the outer platform is refused for want of a crossover (`passend2.mjs`). In T-7193's lists the sort moved 1 line's end on 36 saves.
- **What works:** the ending line on the outer platform. One click there lays one more crossover, and the express goes in by itself, in all three orders (`passend3.mjs`). A player can do that today.
- **The fix to plan:** the game picks the outer platform when it makes such an end, at a station with passing tracks that the track runs on past, and lays the crossover for that one. The laying for an end's
  other platforms works only at Terminals today (`lay_lacking`), so this is a change of its own.
- **How often:** 30 places on 5 of 36 held saves have a line ending beside one that goes on, at passing tracks without a Terminal. In 12 of the 30 the ending line is on the first or last platform
  already (keys 0 and 3, the outer ones at a station of four tracks).
- **The 63 networks:** none of their 28,354 stations has passing tracks (`count.mjs`).

VERDICT: simplest

## Settled after "Code written" (12-31 05:00), wins over the sections above
1. **Crossovers drawn after the gap is closed (3b): accepted as it is.** The line runs from the first crossover on, and a running line keeps its platforms ("existing rails and routes staying put" comes before "cheapest automatic choice"); a
   click on the other platform adds it. The test's case for "after" goes, with a line in the docs section if that says otherwise.
2. **Finding 2's check goes out** of `t7339_lengthened_terminal_builds_its_leg_again_beside_a_drawn_one`, second leg included: it can't fail, because `place_users` counts nobody at a two-track station. That is a task of its own (T-8545)
   and brings its own test. `tram_tests.rs` then has no change.
