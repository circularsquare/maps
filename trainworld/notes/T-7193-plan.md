# T-7193 plan: where both stop, the slower line takes the passing track

**Track lead, 12-29: a simpler version. Anita's yes 12-29: "okay" (through the orchestrator).**
**It waits for T-7911's landing 3**, which rewrites `passing.rs` and what counts as a picked platform. It doesn't wait for T-8179 or T-8235: neither changes `passing.rs` or `world/reroute.rs`. The track lead writes the fresh plan once landing 3 is on master.

**The simpler version. This wins over the plan below, which is from 12-20.** From reading; nothing was run.

- **One rule, R117 reworded, no new row.** Old: "When passing tracks are built, lines stopping there with no platform picked move onto them, except the fastest of several." New (passes the word check): "At a station with passing tracks, lines stopping there with no platform picked use them, except the fastest of several, even if that moves a line drawn earlier."
- **Why it is less work than it looked:** the step exists (`passing.rs` `outer_plat_ops`, called in `world/reroute.rs` `apply_rerouted_inner` on the list `outer`), but only building the passing tracks puts stations on that list. Two changes: an edit also lists the stations with built passing tracks that its lines stop at or run through, and the step may move the fastest line's unpicked stop to the through track. Today it gives up when that line is on the passing track (`faster_outside`).
- **No way round moving the other line:** a lean alone fails in one of the two drawing orders, as the plan below shows. That is the one thing to ask, since "other lines' routes" come before the quickest choice in the rule precedence.
- **"Fastest" (my call):** fewest stops per km of the line, in place of fewest stops, so a short local branch doesn't count as faster than a long express. Lines running through without stopping stay ahead of all. The planner checks `t4858` and `t7658` with it.
- **Old saves:** no step on load. A station is put right the next time the player changes a line there.
- **Reports:** 1798127386 (Shizuoka) fits: Kodama and Hikari share tracks 1 and 4 and nothing stops at 2 and 3. **1798337522 (Kikuna) doesn't:** its pictures have the local on the passing track and the express on the through track, as they should be; the local comes in close behind the express. The player says no train waits aside at all, and asks for this fix or a dwell time per station. That is the timetable (`overtake.rs`), not this.
- **Next:** a fresh plan against master with its check, then one landing.

**Call made mid-build, 12-21 18:13 (orchestrator, to t7193r):** Good work, thank you. One part needs a closer look before a fix is filed, still diagnosis only, on natteru's save. Your cause (the straight inner track wins because diverging costs more) disagrees with notes/passing-tracks-sweep-2026-12-19.md section 1, which says a stop with no platform picked already aims for the platform fewest other lines use, then the running side, which is the passing track. Answer these and add them to notes/discord-2026-12-21.md as section A.5: (1) For Line 20 (id 280) at each of the 24 passing stations: does the stop store a picked platform or track, and who set it (the player, or a conversion or load step)? Count them. (2) Can Line 20's train physically reach the outer track there: are there real joins or crossovers from the inner track to the outer one at both ends of each station (T-6195 in TASKS.md says some quads have none)? Count the stations where it can and can't. (3) In a scratch test on a loaded copy, clear any stored picks and route Line 20 again with master's own code: which track does it take at each station, and what are IC1's and KSA2's losses then? (4) If it still takes the inner track, name the exact cost terms that decide it. (5) Is there something the player can do in the game today to get IC1 past, in plain steps? Then correct A.3 and its smallest fix to match. Write the premise of this run in notes/T-7193.md first, and take the scratch test out at the end.

Written 12-20 against master (after T-7119 885a191a7, T-7185 1ea60acc9, T-7194 2b2b54743). Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing was run.

**Read first (three things for Anita before anything is built):**
- **On hold.** Her 12-19: "okay we can hodl the assing track thing i guess". The stale sweep (12-20) has it waiting
  on player reports after T-7185 ships. This plan is ready for when she lifts the hold; it is not a reason to.
- **Differs from her words (her 12-19: "slower line can aim at passing and express keeps through").** An aim alone
  can't do it. When the express is drawn first there is no local yet, so its stop aims at the passing track (the
  running side, today's rule), and when the local comes later, R32 keeps the express where it is. Any aim rule fails in
  one of the two drawing orders. So the plan places both lines' unpicked stops at that one station whenever an edit
  routes a line stopping there, **moving the other line's stop too**. That is "Not asked for" 1, and the build waits for her yes.
- **Goal Track 8 one row further away.** Quote: "The track rules list 30% fewer rules than the 118 of 12-15". The plan
  adds one row (E35, an exception to R32). The rule it states already exists (T-3972/T-4858 move slower lines out when
  passing tracks are bought or built) but has no row today. So leaving the row out would break the same goal's
  "The rules still describe the whole track system completely". No version keeps both.

## What happens today (code, not guesses)
- **Router lean** (`Network::aimed_platform`, read by `Pass::stops`): a new Auto stop leans 1.5 s toward the platform
  fewest other lines use, then the running side. At a passing station the running side is the passing track. Once a
  stop has a platform, it keeps it by the 0.05 s keep-lean.
- **Station step** (`TrackWorld::outer_plat_ops`, run by `Op::Outer` inside `apply_rerouted_inner`): only when passing
  tracks are bought (`passing_ops`) or built (`construct_batch`). It moves unpicked stops of lines stopping there
  onto the outer (passing) platform when a line passes without stopping. Where two or more lines stop, it moves the
  strictly slower ones out (rank: fewest stops on the line, then Fast trains). It never moves the fastest in.
- So drawing express then local at a station that already has passing tracks gives the express the passing track
  and the local the through track. The overtake still happens from the side (`capacity::stretches` finds the two
  runs on different tracks either way, T-7185), so only the drawn trains are on the wrong sides. With a second local
  (lean tie, running side) the express and that local share the passing track, and the express really is stuck.

## Simplest model and invariant
- **Invariant: at each way through a station with passing tracks, the fastest line using it is alone on its
  platform, on the through track where picks allow, and every slower line stopping there has the other platform.**
  "Fastest" is one ranking: a line passing without stopping first, then fewest stops on the line, then Fast trains.
  These are T-4858's rank and T-3972's through-line case folded together, so the two branches of `outer_plat_ops`
  become one.
- **Stored once, as now:** each unpicked stop's `RunStop::place`. The keep-lean holds it on every later route. Nothing
  new is stored and nothing is derived.
- **One owner:** `outer_plat_ops`. It now also runs after an edit's own line pass at the built passing stations where
  an edited line has an unpicked stop. The router lean is unchanged: it is a first guess that the step corrects. If
  the lean also used the ranking, it would fail the same way in the other drawing order, and a slower line could end
  up on the express's platform whenever the step can't move the express.
- **Why nothing simpler works:** an aim rule only sees lines that are already drawn (above). An "is this line an
  express" test on the line alone (skips a station) depends on the route being searched. It would need a second
  search and still misses stations built later.
- **Picks:** a set stop never moves (precedence 1). The fastest goes to the through track unless another line's set
  stop holds it, and then to the passing track. A slower line moves only where the fastest line is, or ends up, on
  the other platform. A tie for fastest leaves that way as it is.
- **Rows:** added 1, removed 0. E35, kind "exception to R32", in "Track edits under lines", 27 words:
  "At a station with passing tracks, the fastest of two or more lines through it keeps the through track; slower
  lines stopping there take the passing track." The "unless picked" part is precedence 1, so it is not written out.
  The lone-stopper case (moved out when passing tracks are bought) stays as it is today and is not a new clause.

## Changes
- **passing.rs `outer_plat_ops`**
  - The `outer_for` closure returns both ends of the tracks passing beside each other that way: outer (nearest an
    edge, running side on a tie) and through (nearest the middle). It uses one key, read once.
  - For each station and side, rank every line using it (stoppers from `runs_places`, non-stoppers from their paths, as
    now) by the one ranking. Set the targets: the fastest stopper's unpicked stop goes to through, or to outer where
    another line's set stop holds through. Every slower unpicked stopper goes to the platform the fastest isn't on. A
    non-stopper fastest counts as on through.
  - Keep `require_through` as it is: false (bought) still moves a lone stopper out, and true leaves a lone stopper.
  - Per line, after `CycleInput::on_track`, keep the op only if the routed stop landed on its target. Slower lines'
    moves are kept only if the fastest's platform is right after its own move.
  - The comment on the T-4858 branch goes. The doc comment states the invariant.
- **passing.rs**, new `passing_stops_of(lines)`: the stations with built passing tracks (`station_passing_state` 2)
  where those lines have an unpicked stop.
- **world/reroute.rs `apply_rerouted_inner`:** after `rederive_ops` is applied, the stations from `passing_stops_of`
  (over `affected`) join `outer[1]` (through), deduplicated, before the existing `outer_plat_ops` loop. That loop
  already adds the moved lines to `aff_ids` (the edit's impact list, R34) and folds the inverse into `inv`, so undo
  is exact (R102). Trials take the same path, so previews agree (R36).
- **wasm/passloop_tests.rs**, new `t7193_slower_line_takes_the_passing_track`. Scene:
  `straight_on(api_rich_side(rh), 2, 8000.0, A 500, X 2250, B 4000, Y 5750, C 7500)`, constructed. Passing tracks are
  bought at B (`set_station_upgrade(&[b], upgrades::PASSING, true)`), then `construct_all`. Lines are drawn with the
  line tool: Express (A, B, C) and Local (A, X, B, Y, C), in both orders, with right- and left-hand running. It must show:
  - in both runs, the express arrives at B on an original key and the local on a key the passing edit added (as
    t7119's checks do);
  - the local has a hold at B (`stop_holds` > 0);
  - express first: undoing the local's draw puts the express's paths back as they were before it;
  - a second local (A, X, B, C) drawn after the first shares the passing track with it, not the express's track.
  Run it on the tree before the change and record which cases fail. Expected: the express-first cases.
- **trainworld/docs/track-and-service.md**, Passing tracks bullet: the `outer_plat_ops` sentence states the
  invariant and its ranking, and that it runs on the edit that buys or builds passing tracks and on any edit routing
  a line that stops there.
- **trainworld/docs/track-rules.md:** row E35 as above. Code: `passing.rs` `outer_plat_ops`, `passing_stops_of`;
  `world/reroute.rs` `apply_rerouted_inner`. Check: `wasm/passloop_tests.rs` `t7193_slower_line_takes_the_passing_track`;
  `overtake/tests.rs` `t4858_shared_stop_at_passing_station_separates_local_to_outer`.

## Readers, from a search (owner in bold)
- `outer_plat_ops` (**passing.rs**): world/reroute.rs:247. Its `Op::Outer` producers: passing.rs:87 (bought,
  through false), wasm/links.rs:218 (`construct_batch`, through true). `Op::Outer` readers: world/reroute.rs:638
  (`marked`, called at :174 and world/history.rs:549), world/history.rs:1832, world/ops.rs:805; defined world.rs:117.
- The rank's inputs: `line_fast` passing.rs:201 (**net.rs** :1289); `line_stops`, `runs_places` passing.rs:175-176.
- The router lean, unchanged: `aimed_platform` platgoal.rs:181, read at net/cycle.rs:882 (**platgoal.rs**).
- Tests that read the outer move (they must pass unchanged): overtake/tests.rs:455
  `passing_tracks_not_reoffered_and_local_moves_to_outer`, :481 `construct_preserves_lone_stopping_line_and_existing_picks`,
  :731 `t4858_reverse_drawn_express_uses_inner_through_track`, :760 `t4858_shared_stop_at_passing_station_separates_local_to_outer`;
  wasm/tests/blueprint_tests.rs:164-194 (in `t6362_station_over_built_and_planned_track`); wasm/passloop_tests.rs:443, :547.

## Deletes
- `outer_plat_ops`'s separate T-4858 branch ("strictly slower ... fastest stays") and its comment: folded into the one ranking.
- The docs sentence limiting the step to "the edit that lays or builds the passing tracks".

## What the player will see
At a station with passing tracks where an express and a local both stop, the express stands at the straight through
platform and the local at the passing track, whichever line was drawn first. The local still waits there for the
express, as before. Drawing or editing one of the lines can move the other line's train to the other platform at that
station: the edit lists that line among the lines it changes, and undo puts it back. A platform the player picked
never moves. No new control or text. One changelog item, area trains, `--fix`: "Where an express and a local both
stop at a station with passing tracks, the express uses the through track and the local the passing track, whichever
line was drawn first."

## Not asked for
1. **(The build waits for this.)** Drawing or editing a line that stops at a passing station may move another line's
   unpicked stop there, so the express takes the through track even when it was drawn first. Today an edit never
   changes a line it didn't touch (R32). OK to make this one exception? If not, I'd close T-7193: the overtake
   already happens from the side since T-7185.
2. Do the same once when a save loads, so saves get it without an edit, as T-7194 did? It changes untouched lines,
   and the held-saves check would pin it with its reason.
3. "Fastest" is T-4858's old measure: fewest stops on the whole line. A short local branch can rank faster than a
   long express. Rank by stops over the stretch the two lines share instead? Worth a task?

## Edit time
- For each built passing station where an edited line has an unpicked stop: the lines on its pieces
  (`lines_on_edge`), each one's stops, and the paths of lines not stopping there, as the step reads them today. Plus one
  `on_track` route per line it moves, only when a move happens. This grows with the edit's lines and their stations, not
  the save. No whole-world scan in a loop and no skipped cache. A preview runs the same step, so a stop click at a passing
  station may pay one or two more route searches.

## Derived state
None. The placement is each stop's stored `place`. The keep-lean holds it, and nothing else must stay in step with it.

## Production files
- trainworld/sim/src/track/passing.rs#outer_plat_ops#passing_stops_of
- trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner
- trainworld/sim/src/track/wasm/passloop_tests.rs#t7193_slower_line_takes_the_passing_track
- trainworld/docs/track-and-service.md
- trainworld/docs/track-rules.md

## Done command, tests, stop rules
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7193 -- --nocapture`, before the change and after.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move on edits).
- `node trainworld/checks/gates.mjs --change fix`. Sim only: no WASM build, typecheck or game run.
- Budget row "Trip figures, sim". Loading doesn't run the step, so the orchestrator's NYC figure diff at landing
  should match master's. A shift there is worth a line in the report.
- Fixture: t7119's `straight_on` scene and the `line` helper in wasm/passloop_tests.rs. If the express-first case
  doesn't put the express on the passing track on the tree before the change (2 runs), stop and report the shape
  needed.
- **Stop and ask** before changing any test whose expected track flips (test, expected, got).
- **Stop and report** if `on_track` routes a moved express somewhere other than its target. That means the 0.05 s
  keep-lean lost to a real cost difference: report both costs.

## Estimate
- About 50 lines in passing.rs and reroute.rs, an 80-line test, a row and a docs sentence.
- Similar: T-7194 (+86/-2) took 76 min from launch to landing; T-7119 (+32/-7 and a 100-line test) about 100 min
  (launches.jsonl, landings.jsonl:1260, :1287).
- **75-90 min, Gemini Neon** (track work).
- Overlap: T-7192 (tree t7192 kept, waiting on her) edits timing and service, not these functions. Shared file:
  docs/track-and-service.md, another paragraph.

VERDICT: simplest (given her yes to Not asked for 1; without it nothing simpler or smaller reaches the goal, and the task should close)
