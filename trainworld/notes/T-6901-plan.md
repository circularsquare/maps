# T-6901 plan: show which platforms 'A' picks

**Call made mid-build, 12-18 07:15 (orchestrator, to t6901):** Before calling it a failure: check whether Line 3 really uses both tracks at Regent St on the Leeds save. Read terminal_alt_ends for line 3 (does it have an entry at Regent St's node, and which place), whether a crossover lets trains reach the second platform there, and what the station inspector lists for Regent St (line 3 on one platform or both). If line 3 turns on one track only there (no alternate), one faded platform is the right answer and the plan's two-platform expectation was wrong: say so with the evidence and end Fate: done. If terminal_alt_ends does have an alternate but station_platforms doesn't mark it, fix that and re-shoot. No other changes. Report in 10-20 lines.

Written against master 0e61c88fa (T-6902 landed, b02a28b3a). Paths are under `trainworld/` unless they start with
`sim/src/track/` written short as `wasm/...`. Nothing here was run. One landing, builder **Astra**, budget row "App
logic" plus the Rust tests (the change starts in the sim).

Her 12-17 words (notes/her-playtest-2026-12-17-evening.md): on A "its pretty confusing cuz it doesnt show which
platforms its actually using ... it should look as if they are selected normally (we should see the stop number too) but
like maybe theyre a little faded cuz theyre selected via A".

## What happens today
- The line tool's platform circles come from one sim read, `TrackApi::line_platforms` (wasm/platforms.rs), rows
  `[node, side, heading, on, place, across, pin]`, built per station by `station_platforms`.
- At a turning end that is open to any platform (`open_end` returns an `OpenEnd` with `lit`), `lights` lets every copy
  of the end stop light **only** the A row (`place == ANY_PLACE`). So the platform rows of that side all come out
  `on 0, pin -1`, and the app draws them as plain unpicked circles. Nothing on the map says where trains turn.
- The answer already exists in two places, both computed already:
  - **The platform the route stands on:** `runs::settle_auto` writes the routed side and place back into the A stop
    (it stays `Pin::Any`). Owner: `settle_auto`.
  - **The second platform at a Terminal:** where the turn spreads (`capacity::turn_spreads`, true for an A end at a
    Terminal) and scissors exist, `TrackApi::terminal_alt_ends` (wasm/crossovers.rs) gives the alternate track. Its doc
    calls it the single source of truth; the map's lines (`line_polylines`) and the station picture's line badges
    (`station_picture`, wasm/platpic.rs) already read it. Owner: `terminal_alt_ends`.
- The station inspector already shows the line on both Terminal platforms; only the line tool's circles don't.

## Simplest model and invariant
- **Invariant:** a platform row of a lit A end has `pin 2` ("an Any stop stands here") exactly when a copy of that end
  stop is stored on it, or it is that end's Terminal alternate track; the app draws exactly those rows with the picked
  look, faded, with the A's stop number. `on` stays 0 for them, so clicks, guesses and reach are unchanged.
- **Model:** the sim marks the rows where it builds them (`station_platforms`), from the two owners above. The app does
  not work A out again; it only reads `pin`.
- **Why `pin 2`:** `pin` already means the stop's pin kind (-1 off, 0 Auto, 1 Pinned), and `line_visits` already uses
  2 for `Pin::Any` (`ui/inspector/ExactStops.tsx` reads `r.pin === 2` for the A tip). Same meaning, no new column, no
  stride change, and no test that reads `on` moves.
- **Why not in the app:** the app has the routed place through `lineStats.visits` on exact lines, but not the Terminal
  alternate track, which is her Regent St case (A now turns on both tracks there since T-6902). A second copy of
  `terminal_alt_ends` in TS would be a hand-synced copy.
- **Why not `on 1`:** `platOn`, `guessPlat` and `reach_row` treat `on` as "the line stops here, a click takes it off".
  A click on one of these platforms pins the end there (t6543 shows it), so `on 1` would make the click guess wrong
  and break `t6543_exact_end_uses_all_turning_room`'s "one lit row" assert and `t6207`'s "every pair names a lit row".
- **Stop numbers:** the A row already carries the end's number (`line_platform_visits` pairs `ANY_PLACE` with the end's
  copies). The app gives a `pin 2` row the A row's number. `line_platform_visits` is unchanged.
- **Track rules:** adds 0 rows, removes 0. This is how A is shown, not how it routes; R93 and E30 are unchanged.
- **Goals:** none made less true. No refusal, rollback or undone edit. Track 6 (picks stay as picked) is untouched: the
  marks are read-only.

## Changes
1. **wasm/platforms.rs**
   - `station_platforms` takes one more argument: the line's Terminal alternates as `(station, run, alt_track)`
     (a slice, empty where not needed).
   - In the `end` branch, when `e.lit`, a place of this side gets `pin 2` (with `on 0`) when either:
     - a copy in `e.copies()` is stored on this side with `place == Some(p)`, or
     - an alternate for station `s` whose run is one of `e`'s arrival runs maps to `p` through
       `net.arrive_place(s, side, alt_track)`.
   - Every other row is computed as today.
   - `line_platforms` calls `self.terminal_alt_ends(line)` once per query (outside the node loop) and passes the
     slim list. `line_platforms_against`, `line_platform_visits` and `reach_buttons` pass an empty slice (none of them
     reads `pin`).
   - The `line_platforms` doc comment names the new pin value.
2. **app/src/map/stopMarkers.ts**
   - `platsFrom`: a row with `pin 2` takes `num` from the A row's key (`node/side/254`) in `nums`; lit rows as today.
   - `place()`, platform circle pass: a row is **shown picked** when `platOn` is true, or when `p.pin === 2` and the A
     row of the same station and side is `platOn` (so a guessed A off hides them at once). A shown-picked row by A
     gets the `on` look plus a `via` class, its number label on exact lines (as lit rows), the lit z-index bump, and no
     `cut`, `reroute`, `reverse` or `discouraged` class. `isOn` and everything that decides clicks stay as they are.
   - `words` (hover) unchanged: it already says what a click does there (move the end to that platform).
3. **app/src/map/stopCircleLayout.ts** `CirclePlat.pin`: doc comment lists 2.
4. **app/src/ui/style-main.css**: `.plat-btn.via` fades the picked look (an opacity near the existing
   `.discouraged` 0.62), and `.plat-btn.via.hot` lifts it the way `.discouraged.hot` does. No new colour token.
5. **docs/ui-building.md**, "Making and editing lines", the A paragraph: one sentence that the platforms a lit A's
   trains use show as picked, faded, with the stop number.

## Readers, from a search
- **`station_platforms`** (owner wasm/platforms.rs): platforms.rs:311 (`line_platforms`), :326
  (`line_platforms_against`), :346 (`line_platform_visits`), :938 (`reach_buttons`, read by `platform_reach_at` :354
  and test-only `platform_reach` :951).
- **`line_platforms` `pin` column** (owner `station_platforms`): app/src/map/stopMarkers.ts:169 (`platsFrom`), :878
  (`auto` class, `p.pin === 0`, lit rows only), :1128 (hover pin note, lit rows only); exact_tests.rs:712 (lit rows
  only). Every other reader reads `on`, `side`, `place` or `across` only: her_cases_tests.rs:25, :41;
  runs_tests.rs:68, :339; exact_tests.rs:643, :709, :798, :839, :881; mend_tests.rs:1047; plats_tests.rs:8, :21, :100,
  :184, :312, :594, :680, :738; checks/t5419-tallinn-invariants.mjs:89-91.
- **`terminal_alt_ends`** (owner wasm/crossovers.rs:1555): platpic.rs:538, polylines.rs:611, crossover_tests.rs:170,
  :180, :231, :240, :250. This plan adds one caller and changes nothing it returns.
- **The A stop's stored side and place** (owner `runs::settle_auto`, runs.rs:836-851): read here through `e.copies()`,
  the same copies `lights` and the visit pairs already use.
- **`linePlatforms` in the app:** stopMarkers.ts:447 only (clockQueries.ts:24 forwards it).

## Deletes
- None.

## What the player will see
While editing a line's stops (or with Pick platforms on), at an end set to A, the platforms the line's trains actually
use look picked, in the line's colour but a little faded. On a line with exact stops they carry the stop number. At a
Terminal with scissors that is both platform tracks; elsewhere it is the one the route stops at. The A circle stays as
it is. Clicking a faded platform still pins the end there, as today. No new text and no new control. Changelog: one
item (lines area): at an end set to A, the platforms trains use show faded with their stop number.

## Not asked for
- A hover line on a faded platform, such as "Trains use this platform (A)"? Today its hover says what a click does
  ("Move stop here"). It would be new text.
- A dashed ring on the faded platforms too, the way other platforms the game picked are drawn? Her words say faded only.
- The same faded marks outside stop editing, on the map's normal line view? Not built.

## Edit time and derived state
- **Edit time ok.** One `terminal_alt_ends` call per `line_platforms` query (it walks the line's run paths once, as
  `line_polylines` already does per line), not per station or stop. The per-station work adds a scan of at most four
  end copies and the line's alternates (at most two) at lit A ends only. The hover read (`reach_buttons`) does no extra
  work. No new whole-world scan, no skipped cache, no per-edit save work.
- **Derived state: none.** Rows are worked out on each read from the stored runs and the service geometry.

## Production files
- `trainworld/sim/src/track/wasm/platforms.rs#station_platforms#line_platforms#line_platforms_against#line_platform_visits#reach_buttons`
- `trainworld/sim/src/track/wasm/plats_tests.rs#t6901_any_marks_the_platforms_it_uses`
- `trainworld/app/src/map/stopMarkers.ts#platsFrom#StopMarkers.place`
- `trainworld/app/src/map/stopCircleLayout.ts#CirclePlat`
- `trainworld/app/src/ui/style-main.css`
- `trainworld/docs/ui-building.md`
- Read only: wasm/crossovers.rs (`terminal_alt_ends`), runs.rs (`settle_auto`), wasm/tests/scenes.rs.
- Overlap: no open agent tree changes any of these files (checked against every `tw/` branch).

## Test, fixture, done command
- **Fixture:** `scenes::double_line()` (wasm/tests/scenes.rs). East is a Terminal with scissors;
  `t6543_exact_end_uses_all_turning_room` already shows A there gives `end_places` 2.
- **`t6901_any_marks_the_platforms_it_uses`** (wasm/plats_tests.rs), must show:
  - Normal line (A lit by default there, as `t6543_normal_end_clears_pick_then_removes` shows): East's rows on the A
    side have `pin 2` on exactly two places, the end stop's stored place and the place of `terminal_alt_ends`' alternate
    at East; both have `on 0`; the lit-row count at East is still 1 (the A row).
  - Exact line after clicking A (as t6543 does): the same, and after save and load the same.
  - After clicking the stored place (pinning the end): no row of the line has `pin 2`.
- **Stop rule:** if `terminal_alt_ends(l)` has no entry for East with A lit in `double_line`, stop and report the
  shape needed; don't change the scene.
- **Screenshot (one):** her Leeds save, `C:\Users\anita\Downloads\trainsworld-leeds-day-2.save`, line 3 (exact stops,
  on A at Regent St, node 15), Edit stops, zoomed on Regent St: both platform tracks faded in the line's colour with the
  stop number. The orchestrator lists this save under "Her saves" in docs/test-scenes.md (it is not there yet).
- **Done command:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (routes don't move, so not `--full`)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `npm run check --prefix trainworld/app`
  - the screenshot through `node trainworld/checks/play.mjs`
  - `node trainworld/checks/gates.mjs --change feature`
- No benchmark runs. No figure diff (the service is untouched).

## Estimate
- **Similar work:** T-6543 (A itself, sim and app, +158/-63) took 22.7 min (Astra). Recent Astra small-fixes landings:
  T-6956 10.3 min, T-6961 10.5 min, T-6960 2.1 min (agent-tokens.jsonl).
- **This change:** about 30 lines of Rust, 20 of TS, 3 of CSS, a 50-line test, plus the WASM build and one screenshot
  on her save.
- **Astra: 25-35 min.**

VERDICT: simplest
edit time ok
derived state: none
visible: at an end set to A, the platforms trains use look picked, faded, with the stop number on exact lines
gaps: none; three unasked extras listed as questions (a hover line, a dashed ring, marks outside stop editing)
