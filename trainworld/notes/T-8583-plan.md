# T-8583 and T-8580: trains sent past a line's last stop turn close behind it

**Approved while it was built (orchestrator, 2026-12-31):** `wasm/vias.rs` is part of this landing: a waypoint click past an end that finds no trip asks for crossovers first, by the call `try_via` makes, also with automatic crossovers off (then it is offered, like the arrow's). `wasm/far_ends.rs` is new, moved out of `turns.rs` for the 2,000-line gate. Changed expected result in `t7447_a_waypoint_counts_only_where_trains_reach_it`, the row with a station farther on and crossovers off: was 0 with the line stopped, is a refusal with the crossover offered and the line running. A waypoint with a station farther on may turn about 20 s later than on open track: kept, a third search costs more.

One plan, two landings, both after 0.6 is cut:
- **Landing 1, T-8583 (this file):** wherever trains go on past a last stop before they turn, they turn at the nearest place they can.
- **Landing 2, T-8580 (`T-8580-plan.md`, checked twice):** at a Terminal, a waypoint past the station takes its turn back signs off. Without landing 1 its trains would run to the end of the track.

By the track lead, 2026-12-31. Checked: pass with fixes, all worked in (`T-8583-check.md`). [R] read in master's code, [T] tried on master's WASM (`artifacts/trainworld/scratch/track-lead/t8583/`: `case.mjs`, `hand.mjs`, `handb.mjs`, `slow.mjs`, `two.mjs`, `draft.mjs`), [I] inferred, check it first. Rust paths are under `trainworld/sim/src/track/`.

## 1. What is wrong

The filed fault: the arrow is refused when a station stands farther along. The fault is wider. Once trains go past the last stop before they turn, the game knows one place for them to turn: the end of the track.
West 1000, Mid 3000, East 5000 on built double track, Exact stops for the waypoints; round trip with East's signs lit 823 s [T]:

| What the player clicks at East | track ends 2 km on, no station | station at the track's end | station farther on, track to 9000 |
|---|---|---|---|
| the arrow (Terminal) | turns at 7000: 964 s, 8.0 km, detour warning | **refused**, "No room for a turnback crossover" | turns at 9000: 1,067 s, 12.0 km, warning |
| a waypoint 300 m past, on the track trains leave by | 857 s, turns close behind | **the running line stops** | 857 s |
| the same, on the other track | turns at 7000: 964 s | **the running line stops** | turns at 9000: 1,067 s |
| a waypoint 500 m past or more, either track | the track's end | (not tried) | turns at 9000: 1,067 s |

**The way round by hand works [T]:** a crossover drawn just past the station and *constructed*, then the arrow: 865 s, 4.9 km, no warning, in all three columns. Left planned it works only in the middle column. With a drawn one just past the waypoint:
871 s (200 m past East), 893 (500), 918 (900), 953 (1,500), on either track, for 1,067. So the state this plan makes already runs, and the search already takes it. Only the laying is missing.
A crossover the edit itself lays doesn't need constructing first: the 857 s case is one, planned, with trains turning past it.

## 2. The rule

**Trains turn at the nearest place past the last thing they have to pass: the last stop, or the last waypoint beyond it.** R80 says it already for the stop ("within 450 m of its platform where the round trip is quickest, else at the nearest fitting spot"). No row added, removed or reworded.

Master has the step for it: `lay_far_end` lays one crossover nearer an end whose trains turn over 450 m past it, and keeps it where it saves more than 20 s (D1). It misses these cases for three reasons [R]:
1. `far_end_turns` finds only turns made after the stop. With the arrow trains turn before it: at the end of the other run.
2. It tries the nearest spot only, since a farther one saves less. With a waypoint farther out the nearest spot doesn't reach it, and the farther one that would is never tried.
3. It needs a trip to shorten. With a station at the track's end there is none, so the edit is refused, or the line stops.

**The route search isn't touched.** The diagnosis in `T-8371.md` proposed to offer crossovers past a passed stop in the search (`cycle.rs`, `propose.rs`, `cut_off.rs`, `aims.rs`). That search prices every edit of every line; a new kind of candidate there can change any line's way and makes each search larger. The step after it does the job for the line being edited alone.

## 3. The build

1. **`far_end_turns` (`net/validate.rs`) also gives the ends whose turn comes before the stop**, found the way `own_turns` finds its `before`: the last time run `r` leaves its own last station, and the run-end turn after it. `past` is from there to the turn less the shunt's span (none where nothing is left), `returning` from the turn plus that span to the stop, so the shunt's own legs are in neither, as today. `approach` is empty: the player asked for the far side. `FarEnd` says which kind it is (`passed`).
2. **`FarEnd` gets `from`**, how far along `past` the last waypoint lies that stands in the hop on that side of the stop, 0 without one: the first hop of the run that starts there for a turn after the stop, the last hop of the run that ends there for one before it. A waypoint counts where its piece and part are in `past`, or in `returning` on the other track of the same piece. The 450 m are counted from `from` or the platform's end, whichever is farther out. With `from` over 0 `approach` is empty too: a turn before the station misses the waypoint.
3. **`lay_far_end` (`wasm/turns.rs`) looks from `from` on.** Pieces before it are left out, and in the piece it lies in the window starts there: `lay_on_part` gets the window's near end as a parameter. After that "the nearest that fits decides" is true again, so `judged` stays as it is.
4. **No trip yet.** In `lay_input`, where no proposal is left and `end_trip` says the line has no trip, before the refusal, and only for an edit (`MidRun::Lay`):
   - Asked first, from the input alone: could the line go past an end? That is a last stop with a waypoint in a hop beside it, or one the player picked a platform and side for (the arrow stores just that). If not, nothing more is done, and nothing is searched. It lets through ends that turn at the platform too; for those `far_end_turns` gives nothing.
   - The base is the trip `name_short` already looks for: the quickest if crossovers needed no room (`any_room`). Split it: `short_trip` gives the proposal, `name_short` reads the stop names from it, and one call serves both. Where a candidate was refused by the placer (`refused`), the base is searched with nothing disabled.
   - On that base each `passed` end, and each end with a waypoint past it, gets the nearest crossover that fits, without the 450 m limit: the track's end may be nearer than that and still have no room. They can't be judged one by one with `route_cycle` as `lay_far_end` does with a trip, since the line's other end may lack its crossover too (nothing was laid there while no trip was found).
     So all are laid, and then `propose_cycle` is asked once, with today's room rules. If it finds a trip, they stay and the loop goes on and lays the rest as for any edit. If not, all come off again and today's refusal or stopped line follows, with today's text. They must be off before the refusal: the planner reads `laid.ops`. Once per edit, never again in the same loop.
   - The finding of the spot is one function for both callers, taken out of `lay_far_end`; only the judging differs.
   - [R, by the check; still try it first] `open_end_turns` reads the turn of a trip whose crossover isn't laid: its two entries lie on one piece in opposite directions, which `turns_back` takes as a turn. Try it on the arrow with a station at the end. If it doesn't hold, stop and report what the trip looks like.
5. **Only on an edit.** `lay_far_end` gets `mid`: `passed` ends and `from` count with `MidRun::Lay` alone. Repairs, Construct's relaying and loads (`UntilClosed`, `LastTry`, `Never`) and `far_end_lines` (`mend.rs`, asked by `saves.rs` for old saves) see what they see today.

**The far crossover goes.** Where the search laid one at 8980 first and the near one then serves the trip, the far one is used by no way and is taken off once all is laid, as today [R, `track-and-service.md`: "once all is laid, one that no way uses goes"]. Assert it: one crossover past East, not two, and its price is all the player pays.

## 4. Other lines keep their ways

- The search is unchanged, so a line that isn't edited can't get another way.
- **A line that turns far out today gets no crossover by itself.** Opening a save, Construct, and an edit of track or of another line change nothing there. When the player edits that line's own stops or waypoints, it gets the near crossover if that saves more than 20 s, planned, with its price shown, as every edit does (D1, hers 12-23 and 12-24).
- **How it is shown to be so:** the held saves load with the same ways, crossovers and trains an hour as master, all 38, no exception allowed. `edit-work.mjs` against master: the same work and result on every edit, except edits of a line that passes its last stop before it turns or has a waypoint past it; each of those is named with its line, its round trip before and after, and its crossovers. An edit with a longer round trip than master: stop and report.
- About 12 of 1,520 lines in 36 saves turn past a stop on the way out by the game's own choice (counted 12-30 for T-8498). Those are the lines to look for in that list.

## 5. The detour warning

No code. Close behind the station the extra is about 0.9 km there and back, under both limits (1.5 times as far and 2 km extra), and the warning is gone in every case tried with the near crossover [T].
It stays where trains still go far, because no nearer place fits or the line was stored before this landing. There it is true and useful: an edit of the line cures the second. Leaving that hop out, as the diagnosis proposed, would hide exactly those lines.

## 6. Left out, and why

- **Track that is only planned.** Trains can't turn past a crossover on track not built yet: `shunt_track` (`shunt.rs`) asks for built track, for every line, since before running lines had a view of their own. So on a line drawn whole in blueprint the arrow with a station at the end stays refused, and a waypoint turns at the track's end, until the track is constructed and the line edited.
  Lifting it is one condition, but it changes where every planned line may turn, so it is a task of its own: "Planned lines turn past a station as built ones do" [P2], with a count over the saves first. Don't fold it in here.
- **A track beyond that never ends** and has no way to turn at all (it joins other lines' track): still refused, there is no base trip.
- **Loop lines and one-way lines:** `far_end_turns` gives none, as today.
- **Too short a track.** A crossover, a train length and 40 m have to fit (R27), about 260 m past a 160 m platform. Under that the refusal is true.
- **The arrow on the track that runs away from the arriving side** stays refused with "One-way track" [T]. Not this fault.

## 7. What the player will see

At a Terminal, click the arrow: trains run just past the station, turn and stop on the way back, also when another station stands farther along the line's track. A waypoint past the last stop does the same, just past the waypoint, on either track. The game plans one crossover there and shows its price. Trains no longer run kilometres to the end of the track to turn.

Changelog, one item, area track, fix: "trains sent past their last stop turn close behind it, not at the end of the track, and a station farther on is no longer in the way". Strings in the game: none new or changed.

**Not asked for:** the waypoint without a Terminal gets this too. Stops and waypoints work the same way, and it is the same step.

## 8. Edit time and derived state

- An edit whose line has a trip: today's `far_end_turns` reads one more shape on paths in hand. For a line that is found to turn far out, one spot and one route search, as for today's far ends.
- An edit that leaves a line without a trip: nothing more unless the line passes an end (section 3, step 4). Then the relaxed search, which a refusal runs today anyway and a stopping line doesn't, at most one spot for each such end, and one search after them. With Exact stops every last stop is picked, so there each edit that leaves the line without a trip pays it. It is the edit that today ends in a refusal or a stopped line.
- No scan of the world, no cache, nothing per edit on other lines, no derived state. Saves: nothing stored in a new way, no save level.

## 9. Readers

- `far_end_turns` (owner `net/validate.rs`): `wasm/turns.rs` `lay_far_end`; `wasm/mend.rs` `far_end_lines`, which leaves `passed` ends out and ignores `from`.
- `lay_far_end`: `wasm/turns.rs` `lay_input`, one call; the new step beside it shares its spot finder.
- `lay_on_part`: `wasm/turns.rs` 619, a crossover in the middle of a run, which passes no near end, and `lay_far_end`.
- `name_short`: `lay_input` only.
- Edits that lay with `MidRun::Lay`: `lay_edit` (`crossovers.rs` 366, 1103), the planner for stop, platform and waypoint edits (`crossovers.rs` 964), the detour offer with automatic crossovers off (`detour.rs` 188). All are the edited line, or an offer the player accepts.

## 10. Tests

Steps in existing tests, no new `#[test]`. Track is constructed first (section 6).

- `t7639_the_nearest_spot_on_each_side_decides` (`wasm/turns_tests.rs`), the test of this step:
  - the end passed on the way out (the last stop on the platform whose track runs against arriving trains): turns within 450 m past the platform, one new crossover, the round trip shorter by what the far way cost;
  - the same with a station on the last 100 m of track: refused on master, runs here with the same crossover;
  - a waypoint 300, 500 and 1,500 m past the stop, on each track: the crossover is the nearest that fits past it, or before it where trains still reach the waypoint; with a station at the end the line runs, on master it stops;
  - both ends without a crossover on a new line, the arrow at one: it runs, with a crossover at each;
  - 200 m of track past the platform and a station at its end: refused, the same reason and station as on master.
- `t6543_exact_end_uses_all_turning_room` (`wasm/plats_tests.rs`), where the arrow is clicked: with a station farther on. One undo takes the crossover and its price back.
- In the first test: the line put in with automatic crossovers off and its far crossover drawn, so it turns far out; exported, crossovers on, loaded at `save::OLD_CYCLES` and at today's level: its way is the one stored, no new crossover. Then one edit of its stops lays the near one. (No test covers `far_end_lines` today; its own went on 12-17.)
- The line's first station once (the scene mirrored), and a tram once, in the first test's loop.

**Expected results that may change: none is approved.** A changed assert: stop and report with the test, what it expected and got, and which is right.

Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` once, the filtered names first. `node trainworld/checks/edit-work.mjs <tree> --saves typical` once, then `--saves big` before the report. The held saves: `node trainworld/checks/held-saves.mjs --landing --new <tree WASM>`, and what master fails with its own WASM, named beside it (section 4).
One game run on `artifacts/trainworld/scratch/t8371b/setup.js` (West, Mid, East on double track, 1.3 km on past East, Terminals) with a station added at the end of the track and everything constructed: the arrow at East, a picture before and after; then a waypoint past East's end of a line without a Terminal, with Exact stops. If the refusal doesn't show on master in 2 runs, stop and report. The Sendai case on 8800 is for Anita's test after landing.

## Deletes

Nothing: no path is replaced.

## Production files

- `trainworld/sim/src/track/net/validate.rs#far_end_turns#FarEnd`
- `trainworld/sim/src/track/wasm/turns.rs#lay_far_end#lay_on_part#lay_input#name_short#short_trip#lay_past_ends#far_spot` (the last three new)
- `trainworld/sim/src/track/wasm/mend.rs#far_end_lines`
- `trainworld/sim/src/track/wasm/turns_tests.rs`, `trainworld/sim/src/track/wasm/plats_tests.rs`
- `trainworld/docs/track-and-service.md` (the paragraph on R80's turnback crossovers: "If the line still turns back more than 450 m past its platform")
- `trainworld/changelog/next.json`

Builder: Astra, with an Opus review. About 90 minutes. Landing 2 starts from this one's tree or from master once it is in; the only file both touch is `plats_tests.rs`.

VERDICT: simplest
