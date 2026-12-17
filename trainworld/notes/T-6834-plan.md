# T-6834 plan: dim stop circle on a track running the other way

**Call made mid-build, 12-17 14:28 (orchestrator, to t6834):** Your diagnosis is right: compare each record with the resolved slot_ways bit, not raw rec.way (automatic running stores 0); keep both membership assertions and the disjointness check. R24's 5-test cap: fold the new test's assertions into an existing R24 test, or list it under the row the dim circle really belongs to (R24 is a hover on that rule), whichever keeps one test per behaviour; don't raise the cap. Then run the named tests, agent_cargo.py test --full once, gates, and the Berlin screenshot (her save: C:/Users/anita/Downloads/trainsworld-berlin-day-48.save) with the hover and a click. General rule: fix your own code and setup; ask before changing an expected result of an existing test, loosening a check or changing a rule. The machine is busy: play.mjs start takes --ready 900 now.

**Call made mid-build, 12-17 14:41 (orchestrator, answering t6834's question 1):** Retry the same command once: the machine is full right now and the ledger lock can lose a race. If it fails on the lock again, stop and report the exact error (don't split or work around it). Berlin: yes, check whether the reload finished (play.mjs do 'wait.final()'); if you restart it, pass --ready 900. Question: "The standalone agent_cargo.py test t6834_dim_circles_mark_one_way_platforms t6827_stop_clicks_never_change_ways t6080_reversed_double_keeps_its_way t6013_circle_on_ring her_s1_stop_clicks_respected plats_tests command passed its compile stage then waited 242s for cores and failed creating cores.json.lock. Can I retry that same command as a transient ledger failure, or should I split into single filters? I prefer the same command as it did claim for compile. The hosted Berlin reload also timed out at 170s, I can check whether it finished."

**Call made mid-build, 12-17 14:48 (orchestrator, answering t6834's question 2):** I restarted your hosted game on :6183 with the Berlin save, --cores 3 --ready 900 (pid 37876). It was still loading at 170 s because the machine is full; your next play.mjs do call waits for the load, so just carry on with play.mjs do 'wait.final()' and then the hover and click. Question: "After two timed-out reloads (60s, 170s) on :6183, wait.final() reports Target page, context or browser has been closed and no opened Berlin in 6183.log over 6 minutes since the second reload began. Worker rules forbid me to start or stop. Could you restart my hosted game directly on C:/Users/anita/Downloads/trainsworld-berlin-day-48.save with --ready 900 or advise? I prefer a direct hosted restart to another reload."

**Call made mid-build, 12-17 14:58 (orchestrator, answering t6834's question 3):** Leave her_s1_stop_clicks_respected untouched: it is ignored for T-5685 and doesn't read the dim list; name it in your report as pre-existing. Run --full once, finish the Berlin screenshot with hover and click, then report with Fate: done if all else passes. Question: "Corrected T-6834 and 11 enabled named tests passed. Four ignored plats_tests passed too. Explicit --ignored her_s1_stop_clicks_respected (already ignored for T-5685) fails at her_cases_tests.rs:42 single_loop exact, last stop off, Loop side 0 place 1 accepts click but stays unlit. It uses only clickable rows, never the dim read. May I leave this ignored failure untouched for T-5685, run --full once, and finish Berlin, or should I investigate that separate stop edit? I prefer leaving T-5685 untouched to preserve the approved display-only change. Please specify fate."

**Call made mid-build, 12-17 15:06 (orchestrator, answering t6834's question 4):** Restarted :6183 on the plan's fixture 'C:/Users/anita/Downloads/trainsworld-berlin-day-48 (1).save' with --ready 900 (pid 19312; it is waiting for cores, the machine is full). Not NYC: the US rebuild has NYC's packs offline right now. Your next play.mjs do waits for the load. If it also comes up with 0 lines, stop and report what lastLoad says (with the full suite passing, the game check is the only thing left); don't dig into the loader. Question: "Berlin :6183 failed after 900s. Its log shows lastLoad from file, converted false, world true but lines 0, and play requires lines > 0. Can you restart :6183 on the original plan fixture C:/Users/anita/Downloads/trainsworld-berlin-day-48 (1).save (40954 bytes, 11:00 vs 40514 at 10:54) or NYC so I can load the file through the UI via play.mjs do and inspect? I prefer NYC for diagnosis if both have zero lines. Full suite passed 1033."

**Call made mid-build, 12-17 15:24 (orchestrator, to t6834):** Both Berlin day-48 saves load with zero lines in your hosted game; don't dig into that (I'll look at it separately). Instead make the game check on a fresh scene laid the player's way: node trainworld/checks/play.mjs reload with ?new=1 in a small city (not a US city: their packs are offline during a rebuild; Berlin or any EU city is fine), draw a double, set one of its tracks one way against the direction of an exact line, add a through station, open the line's exact stops, and take the screenshot of the dim circle with its hover, then click it and screenshot the red tag. Save the screenshots to C:/Users/anita/projects/maps/artifacts/trainworld/review/t6834-*.png and look at them yourself. Then report with Fate.

**Call made mid-build, 12-17 15:32 (orchestrator, to t6834):** Reviews are in. Visual (Opus): PASS. Text (Neon, artifacts/trainworld/gemini/t6834-text.md): the dim circle's hover reuses the existing string stopMarkers.wrongWay ('One-way track runs the wrong way') instead of the new key; remove the new key from en.json and context.json. Leave the changelog item alone (the orchestrator rewords it). Typecheck, i18n check and source gates again, then report with Fate: done. No new screenshots needed.

Written 12-17 against master a7327bb9f, with T-6827 landed (68fe92368). Read-only; nothing was built or run. Paths are
under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Source: her 12-17 "yeah i think the dim
circle thing makes sense. like communicate directly like 'oh you can kinda stop here but it would mess up ur track'".
Hover only, no click action. One landing.

## Simplest model and invariant
- **Nothing new is stored.** A track's direction stays stored once (`TrackRec::way`, compiled to `track(t).way`), and
  the dim circles are read from it on each ask, like the circles themselves.
- **Invariant:** at an exact line's through station on 2+ tracks, each platform shows, for each side, exactly one of:
  a circle (`exact_places_for_side`: its track runs that way, or a stub turn reaches it at the line's end), a dim
  circle (its track reaches the station from that side but runs one way only, the other way), or nothing (no track
  from that side). The circle and dim sets never share a platform.
- **Why a separate list, not a flag on `line_platforms` rows:** every `line_platforms` row is a click today, and
  readers rely on it (`her_cases_tests.rs` clicks every unlit row and expects a stop; `plats_tests.rs` and
  `exact_tests.rs` count circles). Dims in that list would change a dozen expected results and the row stride. A
  second list from the same per-side loop keeps that list as it is.
- **Why not in the app alone:** which platform a track arriving from a side stops at is the sim's (`stop_point`,
  `arrive_place`, R24); a TS copy would be a second owner of it.
- **Why only through stations:** at a buffer end a one-way track can't serve a stop either way (trains leave the way
  they came), so "reverse it" would be wrong. The existing through-and-2+-tracks test in `platform_sides_for` becomes
  one named helper that both it and the dim rows use.
- **Rows:** adds 0, removes 0. A dim circle is a hover on R24 ("a train stops only at a platform serving the track and
  direction it arrives on"), not a new rule. Goal Track 8 unchanged.
- **Goals:** none less true. No edit is refused that wasn't before: a dim circle sends no edit. Its click shows the
  hover's words in the red tag, the same path a grey "no route" circle takes today, so a phone player (no hover) learns
  it too. No goal covers stop clicks.

## What the player will see
On a line in exact stops mode, at a through station on double or wider track, a track that runs one way against the
direction of travel now shows a dim grey circle where it showed nothing since T-6827. It is the grey look a circle with
no route already has, with its chevron pointing the way the stop would face, paired `< >` with the normal circle on the
same track where there is one. On a quad laid for right-hand running, each track shows one normal and one dim circle.
Its hover is the station name, the existing track line, and one new line. A click sends no edit and shows the same
words in the red tag. Lines in Pick platforms mode and buffer-end stations are unchanged.
- **Hover, new key `stopMarkers.reverseToStop`:** "Stopping here needs this one-way track reversed"
  - Alternative for Neon and her: "Reverse this one-way track to stop here" (T-6827's draft). I'd keep the first: it
    says what it costs and doesn't promise that reversing alone is enough (the approach may also run one way).
- **Example tag:** "Friesenstrasse" / "Track 2, Westbound, level 0" / "Stopping here needs this one-way track reversed".
- **Changelog** (area lines): "in exact stops mode, a platform whose one-way track runs the other way shows a dim stop
  circle; its hover says the track needs reversing".

## Not asked for
- Should a dim circle's hover also say "Used in the opposite direction" (existing string) when other lines run on that
  track, so the player sees which stops a reverse would break? Today that note is suppressed on grey circles.
- Should Pick platforms mode (non-exact lines with room to turn at an end) show dim circles too?

## Changes
- **net/stations.rs:** `side_arriving_tracks` keeps its output, built on one new walk `side_tracks(n, side)` that
  yields each track reaching `n` from `side` (the anchor piece's tracks, else the tracks of that side's ports) with the
  way bit a train needs to arrive on it. `side_arriving_tracks` keeps those whose way has the bit.
- **platgoal.rs:** new `Network::against_places(n, side)`: the places (`arrive_place`) of `side_tracks` whose way is
  the other bit only. Empty for by-axis stations, like `side_places`.
- **wasm/platforms.rs:**
  - New `exact_both_sides(net, s)`: the by_track, through, not `leg_stop`, 2+ tracks test now inside
    `platform_sides_for`'s exact branch, which calls it.
  - `station_platforms` gets a third sink, `against: Option<&mut Vec<f64>>`. In the exact by_track branch, when
    `exact_both_sides` holds, it pushes one row per place of `against_places(s, side)` not in `places`, in the same
    seven numbers as a `line_platforms` row (`on` 0, `pin` -1, `across` from `place_slot`). This happens before the
    `places.is_empty()` skip, since a side with no circle can still have dims.
  - New `#[wasm_bindgen]` `TrackApi::line_platforms_against(line)`: empty unless exact rail; otherwise
    `station_platforms` with only the `against` sink over every node, as `line_platforms` walks them.
  - `line_platforms`, `line_platform_visits` and `reach_buttons` pass `None` for the new sink.
- **app/src/workers:** `clockQueries.ts` gets `linePlatformsAgainst`, `protocolEdits.ts` its query type,
  `clockClient.ts` adds it to `STOP_READS`.
- **app/src/map/stopCircleLayout.ts:** `CirclePlat` gets `against?: boolean`. Layout is unchanged: dims are circles,
  sorted and paired by `across` and side like the others. `platsFit` counts them, so a station with one circle and one
  dim waits for the circle zoom (rare: only where every track runs the same way).
- **app/src/map/stopMarkers.ts:**
  - `askPlats` asks `linePlatformsAgainst` beside the other exact reads and merges its rows into `this.plats`, each
    with `against: true` (`platsFrom` takes the flag).
  - `platReachOf` and `platWhy` take the `Plat`: a dim one is unreachable, and its reason is
    `stopMarkers.reverseToStop`. That single change routes `place` (grey `cut` class), `words` (the tag) and
    `activate` (the refusal, no edit) through the paths a no-route circle takes.
  - `askPlatReach` never asks for a dim circle, neither the hovered one nor the rest (no dry click).
  - `buttonsFor` drops dims while a row's Add stop or waypoint button is armed, as it drops the A.
- **i18n:** the key in `en.json` and a note in `context.json` ("Hover and refusal line on a dim platform circle in
  exact stops mode, where the platform's one-way track runs against the stop's direction").
- **docs/ui-building.md**, exact stops paragraph: after "for each way its track runs", add that a track running one
  way against a side shows a dim circle there, whose hover and click say it needs reversing.

## Readers, from a search
- `side_arriving_tracks` (owner net/stations.rs): stations.rs:685 (def), :731 (`platform_ways`); perdir.rs:49;
  platgoal.rs:47 (`side_places`). Output unchanged for all three.
- `platform_sides_for` (owner wasm/platforms.rs): platforms.rs:81 (def), :1364 (`station_platforms`).
- `station_platforms` (owner wasm/platforms.rs): platforms.rs:312 (`line_platforms`), :332 (`line_platform_visits`),
  :926 (`reach_buttons`), :1353 (def).
- `platform_reach_at` / `reach_buttons` find rows by side and place among circles only (platforms.rs:341): a dim pair
  is not there and answers empty, which the app ignores (stopMarkers.ts:538).
- `CirclePlat` (owner app/src/map/stopCircleLayout.ts): stopCircleLayout.ts:15, :53, :61, :68, :82, :175;
  stopCircleLayout.test.ts:1, :5; stopMarkers.ts:47, :153.
- `this.plats` (owner stopMarkers.ts `askPlats`): stopMarkers.ts:312, :335, :344, :450, :461, :525, :605, :1092, :1273.
- `platReachOf`: stopMarkers.ts:503 (def), :856 (`place`), :1107 (`words`), :1274 (`activate`). `platWhy`: :515,
  :1114, :1275. `askPlatReach`: :521, :546, :1236.
- `linePlatforms` query (pattern to copy): clockQueries.ts:23, clockClient.ts:90, protocolEdits.ts:580, stopMarkers.ts:442.

## Deletes
- Nothing. The through-and-2+-tracks test moves out of `platform_sides_for` into `exact_both_sides`.

## Edit time and derived state
- **Edit time ok.** `line_platforms_against` is one more pass over the nodes, the cost of `line_platforms`, asked
  only when a line opens for editing and after a platform click settles, with the exact reads already sent then
  (`linePlatformUsers` walks every line's path and stays the heaviest). Per station it walks that side's tracks once.
  No whole-world scan inside a loop over stops, pairs or lines; no cache skipped.
- **Hover per pointer move:** for a dim circle, `words` finds the platform in its station's list and reads a flag. No
  worker call: `askPlatReach` skips dims, so hovering a dim circle costs less than a normal one (no dry click).
- **Derived state: none.** Dims are read from the tracks' ways on each ask, and re-asked when `askPlats` is.

## Tests (each says what it must show)
- **New `t6834_dim_circles_mark_one_way_platforms`** (wasm/exact_tests.rs, on `scenes::double_line()` with the line
  set exact, as `t6827_stop_clicks_never_change_ways` does):
  - at Mid, for each side, `line_platforms_against` lists exactly the platform of the track whose way runs the other
    way, and `line_platforms` does not list it for that side (the two sets are disjoint and together cover both tracks);
  - after `set_tracks_way` makes slot 0 two-way, Mid lists no dim circle on slot 0 for either side, and
    `line_platforms` offers slot 0 both ways (as `t6080_reversed_double_keeps_its_way` already checks);
  - West and East, the line's ends, list no dim for a platform a stub turn reaches (it is in `line_platforms`).
- **Unchanged and must pass as they are:** `t6827_stop_clicks_never_change_ways`, `t6080_reversed_double_keeps_its_way`,
  `t6013_circle_on_ring`, `her_s1_stop_clicks_respected`, all of `plats_tests.rs`. If any fails, the circle list
  changed; stop and report it.
- **Game check:** her Berlin save, Line 11 open for editing at Friesenstrasse at about z16: one screenshot showing
  normal and dim circles on the quad, and the hover tag text read from the page over a dim circle; a click on it leaves
  the line's stops as on master in the same run.

## Done command and fixtures
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then
  `node trainworld/checks/play.mjs start "C:/Users/anita/Downloads/trainsworld-berlin-day-48 (1).save" --port <tree vite>`
- `node trainworld/checks/gates.mjs --change feature`
- **Fixtures:** `scenes::double_line()` (wasm/tests/scenes.rs, docs/test-scenes.md row 1); her Berlin save for the look.
- **Budget:** "App logic": typecheck plus one game run. No benchmarks; no NYC figure diff (no trip figure moves).

## Production files
- trainworld/sim/src/track/net/stations.rs#side_arriving_tracks#side_tracks
- trainworld/sim/src/track/platgoal.rs#against_places
- trainworld/sim/src/track/wasm/platforms.rs#exact_both_sides#platform_sides_for#station_platforms#line_platforms#line_platforms_against#line_platform_visits#reach_buttons
- trainworld/sim/src/track/wasm/exact_tests.rs#t6834_dim_circles_mark_one_way_platforms
- trainworld/app/src/workers/clockQueries.ts#linePlatformsAgainst
- trainworld/app/src/workers/protocolEdits.ts#(clock query union)
- trainworld/app/src/workers/clockClient.ts#STOP_READS
- trainworld/app/src/map/stopCircleLayout.ts#CirclePlat
- trainworld/app/src/map/stopMarkers.ts#platsFrom#askPlats#buttonsFor#platReachOf#platWhy#askPlatReach#place#words#activate
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json (one key)
- trainworld/docs/ui-building.md (exact stops paragraph)

## Overlap
- **T-6825** (building, tree t6825) edits `open_end` and runs.rs in the same file; this plan reads `open_end`'s
  `places` but doesn't edit it. Launch after T-6825 lands, or rebase onto it (different functions).
- **T-6826** edits `plan_click` and `move_target`: untouched here.

## Estimate and builder
- **Similar work:** T-6207 (lit circle numbers: a new sink in `station_platforms`, a WASM read, the `askPlats`
  merge; +160/-113) took 39 min from launch to landing (launches.jsonl:802, landings.jsonl:596). T-6827 took 47 min.
- **This one:** about 70 lines of Rust, 40 of TS, one test, one string. **45-60 min**, Astra.

VERDICT: simplest
