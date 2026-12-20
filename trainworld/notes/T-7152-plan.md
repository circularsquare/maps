# T-7152 plan: a stop click always adds the stop

**Call made mid-build, 12-19 18:12 (orchestrator, to t7162):** review findings: artifacts/trainworld/claude-reviews/t7162-code-written.md (Opus, VERDICT: FAIL, all fixes small, none changes the plan). Fix every finding: restore the two tests the plan said to flip (flip their expected result as the plan says, don't delete them) so one_way_stop, the move branches and the one-way-no-turnback-room commit stay covered, and fix platWhy so a platform refused for no route doesn't say 'One-way track runs the wrong way'. Then run your full tests (agent_cargo.py test --full), fix your own code if anything fails and carry on; stop and ask only before you change a test's expected result beyond what the plan says, loosen or skip a check, or change a rule. Then the gates, and report.

**Call made mid-build, 12-19 18:44 (orchestrator, to t7162):** Stop rerunning t6972_refused_click_after_hover_reuses_its_answer (the watch flagged 3 failed runs in a row). Before another run, write a short '## Before rerun' note in notes/T-7162.md: what it expects, what it gets, and why. My read: that test needs a click that is refused, and your change removes the no-route refusal; its point is that a refused click reuses its hover's answer. If so, change only its setup so the click is refused for a reason the plan keeps (wrong-way one-way track), keeping every assert about reuse. If that doesn't hold, stop and report with the test, expected vs got and your read, rather than changing its expected result.

**Call made mid-build, 12-19 19:26 (orchestrator, to t7162):** The landing's close check (Opus) refused T-7162: artifacts/trainworld/review/close-check-T-7162-2026-12-19.md. After the review you moved the wrong-way refusal into a stop-count special case (up front only on 0/1-stop lines, otherwise only after routing fails). The plan has no such case, and it lets the sim accept wrong-way clicks that the grey arrow and the app still refuse. Put it back as the plan says: a click onto wrong-way one-way track is refused up front, on every line, the same test the grey arrow uses (one wrong_way, no stop-count branch). If a test then fails because its setup relied on the special case, change only that test's setup (as you did for t6972), keeping every assert; if that can't hold, stop and report the test, expected vs got and your read. Then agent_cargo.py test --full, the gates, and report.

**Call made mid-build, 12-20 05:08 (orchestrator, to t7163):** Review findings: C:/Users/anita/projects/maps/trainworld/notes/T-7163-review.md (Opus PASS, text PASS). Fix finding 1 (check the line tool is still open on line id before noteReversal, as stopEdited does). Mid-build call on finding 4, decided by the orchestrator: a new reversal away from a named station uses the hover's existing words (reverseEnd, reverseSome) instead of showing nothing; no new string. Findings 2, 3 and 5: fix those you agree with after checking the code, and say which you left. Then run your full tests (agent_cargo.py test), npm run check, i18n.mjs, gates.mjs --change fix, add the changelog item, and report. As always: ask before changing any test's expected result, loosening a check or changing a rule.

Planner, 12-19, read-only against master 95dddd32e. Her calls: notes/T-7152.md. Diagnosis: notes/exact-stops-add-2026-12-19.md.
Paths under `trainworld/sim/src/track/` unless they start with `app/`. Nothing was run.

**Orchestrator 12 calls, 12-19:** tram track and ferry ports keep refusing (her answer, ask a-2026-12-19-27). The "same stop
twice" refusals stay (DECISIONS 12-02; her 12-19 "we shouldn't even be able to add multiple stops with the same number").
E32 (lengthening) is out of scope: her sentence is about stop clicks. R71/E25 wording waits on ask a-2026-12-19-31; the
normal-lines lighting on a-2026-12-19-32 (not built unless yes). Splits: A stays T-7152; B and C are filed as their own tasks.

**Too big for one landing: three, in this order, after T-7155** (notes/T-7155-plan.md; the list's numbers and unrouted
adds both need joined runs), under {L:track-rework}:
- **A. Numbers and filled circles** (T-7152): 40-50 min.
- **B. A click never refuses for no route** (T-7162): 80-90 min. After t7139 lands (both edit the stop-pick code in platforms.rs).
- **C. The click explains a new reversal** (T-7163, her Seoul call): 25-35 min.

**Differs from her words (9c), each a question below:** her approved sentence says a stop click is refused "only for
one-way track the wrong way". This plan also keeps the tram track and ferry port refusals (her call) and the "same stop
twice" refusals (DECISIONS 12-02), and leaves E32 (lengthening refused when a line then has no route) alone.

## Simplest model and invariants
- **A:** *a circle is filled only to show its stop's number; a stop with no platform yet lights no circle.* "No platform
  yet" is the one test `settle_auto` already uses (side not set, or no track at a by-track station), shared as one
  predicate. Today such a stop lights every platform it could be on (`matches_plat`), so both directions show its number.
  The list's fold of a turn stop stays as is: after T-7155 the two rows it folds are always the same stop.
- **B:** *a stop click is refused only when the clicked station can't be reached the right way (one-way track), by the
  wrong kind of line (tram track) or is a ferry port; otherwise the chosen stops commit, with no route if none closes.* The
  unrouted commit is the one removals already use (`commit_order`'s fallback), moved into one helper both call. Where no
  candidate routes, the stop goes where the shortest straight-line detour puts it (the order `short_room_for_insert` already
  sorts by). One classifier decides one-way for both line kinds: `no_route`'s `first_blocked`, run over the new stop's
  neighbours. Grey arrows come from the same answer: the platform's own track running against (`against_places`), or a
  hovered click refused for one-way.
- **C:** *a stop click's answer names a new reversal the same way `click_path` does* (`insert_tier` on the committed line),
  and the tag says it at the click.
- **Why nothing simpler:** keeping refusals and only fixing the grey arrow leaves her main ask undone. Dropping the
  one-way test from the sim (the app hides wrong-way circles) breaks R36: the preview must be the click.

Track rules: rows added 0, removed 0. Rewritten: the top paragraph (her wording), R71 (A), E25 (B). E25 loses a clause,
so Track 8 is a little truer.

| Row | New wording | Words |
|---|---|---|
| Top paragraph, its sentence (B) | "A set stop stays at any cost: a stop click is refused only for one-way track the wrong way; any other click that leaves the line with no route applies, and the line shows why it isn't running." (hers) | not a row |
| R71 (A) | Each exact stop in `made`, ring laps too, gets a numbered row; only A or a numbered stop fills a circle, never a stop with no platform yet. | 28 (keeps R93's A, orchestrator 12) |
| E25 (B) | Only the stop under the pointer previews its click, reversals included, while other markers and stop order follow the stored route without R77's reorder. | 24 |
| DECISIONS, new line (B) | 2026-12-19 (Anita, T-7152): A stop click is refused only for wrong-way one-way track, tram track or a ferry port; a click leaving no route applies and the line shows broken. Reverses T-5342 (12-03). | 30 after the date |

DECISIONS has no T-5342 line today (only ARCHIVE.md, 12-03: "rejected unroutable exact-stop additions"), so B adds one.
R22 is T-7155's. R26 (tram) and R52 (one-way waypoint) already agree.

## Goals
No refusal, rollback or "edit undone" is added. Track 6 gets truer: the stop you click stays (it was refused). Track 8: one
clause fewer (E25). No goal gets less true. Performance 1: a click with no route gets faster (B drops a relaxed crossover
search that only named stations for the refusal).

## A. Numbers and filled circles
- **sim**
  - runs.rs: one predicate for "no platform yet" (a `RunStop` method taking the network), used by `settle_auto` in place of
    its two inline checks.
  - wasm/platforms.rs `lights`: on an exact line, a stop with no platform yet lights nothing. Effects: no number on any
    circle (`line_platform_visits`); a platform click at its station moves and pins it there (`move_target`) instead of
    removing it. `first_place` in `matches_plat` may become dead: delete it if the tests agree.
- **app**
  - map/stopMarkers.ts `platsFrom`: on an exact line a platform is on only when `platNumbers` gives it a number.
  - `platOn`: on an exact line the optimistic `platGuess` never fills a circle (it can't know the number); normal lines keep it.
- **R93 vs R71's "except A":** the new R71 drops "except A", but R93 (track-rules.md:124) lights the A button with no
  number (it shows "A", stopMarkers.ts:898). The worker confirms A is its own button, untouched by `lights` and
  `platsFrom`; if R71 needs "except A" kept, it stops and reports (wording is hers).
- **docs/ui-building.md** "Exact stops": "(a stop with no side set yet numbers the first platform each way)" becomes "(a
  stop with no platform yet fills none)". **docs/track-rules.md** R71.
- **Tests:** plats_tests.rs: an unrouted exact line with a stop added as a station click (side not set) at a two-sided
  station lights neither side and has no visit pair; a platform click there pins it. `t6205_real_saves_...` itself
  (plats_tests.rs:718-726) calls `matches_plat(..., fp)` with its own `first_place` map: if `first_place` goes from
  `matches_plat`, that test drops the map and the argument. Fixture: `double_line()`
  (wasm/tests/scenes.rs), as probe3.mjs did on her Bukhara St. app/src/game/exactRows.test.ts unchanged. Run the ignored
  `t6205_real_saves_invariant_every_lit_platform_has_visit` and `t6207_her_ring_start_circle_has_its_number`.
- **Files:** `sim/src/track/runs.rs#settle_auto#RunStop`, `sim/src/track/wasm/platforms.rs#lights#plat_pin#station_platforms#plan_click`,
  `sim/src/track/wasm/plats_tests.rs#*`, `app/src/map/stopMarkers.ts#platsFrom#platOn`, docs above.
- **Done:** `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, 1 screenshot (UI row) of
  a zoomed-in exact line with a station-click stop on her 10:55 Tashkent save (scratch/d-stops/), `gates.mjs --change fix`.
  Neon can't run vite-node: the orchestrator runs `npx vite-node src/game/exactRows.test.ts` at landing.
- **Readers:** `matches_plat`: wasm/platforms.rs:154 (`lights`), runs.rs:370 (`has_plat`, no caller). `lights`:
  platforms.rs:173 (`plat_pin`), :1372 (`plan_click` Off). Callers of `matches_plat` with `first_place`: platforms.rs:154,
  :166, :1348; plats_tests.rs:718-726 (direct). `platOn`: stopMarkers.ts:654-658 (guess on click), :894, :896,
  :1142, :1153, :1354. `platNumbers`: stopMarkers.ts:459. Owner: wasm/platforms.rs (lit), stopMarkers.ts (drawn).

## B. A click never refuses for no route
- **wasm/platforms.rs**
  - `commit_order`: the Removal branch's unrouted commit becomes a helper (`commit_unrouted`), called there and by B's clicks.
  - New `wrong_way(net, d, s, side, place)`: the clicked platform's own track runs against (the test `station_platforms`'
    `against` branch makes today, now calling it). `plan_click` and `add_exact_stop_after` refuse it as `OneWayReach`.
  - `plan_click`: where no candidate routes, return the nearest candidate (shortest added straight-line length) as an Add.
  - `platform_stop`, `add_exact_stop_after`: on a failed commit, a one-way block over the new stop's neighbours
    (`first_blocked`) refuses `OneWayReach`, tram refuses as today, anything else commits unrouted.
  - `add_exact_stop_after` on a one-stop exact line pairs the runs as `plan_click` does (`[A, B]`, `[B, A]`); today run 1
    stays empty and that add is refused (probe3.txt).
  - `PlatReach`: `NoRoom` goes, `OneWay` comes (`reach_of` maps `OneWayReach`/`NoWayBack`); `refuse_reach` follows.
- **wasm/lines.rs**
  - `best_runs`: on failure returns the nearest candidate instead of a crossover-room answer (the `stop_memo.pick` error
    type follows). `refuse_no_insert` keeps tram and one-way (`no_route`); a `LinePath` commits that candidate unrouted.
  - `add_stop_with`, `add_stop` (move branch), `one_way_stop` (its Add commits), `stop_passed`: a failed commit goes
    through the same helper. Worker confirms each is a player stop click (also stopchip.rs `set_stop_pick`); a panel action
    that is not one keeps its refusal and is named in the report.
  - `tiers_in` (lines.rs:869-870): a station with no track reaching it no longer gets tier 3.0 (`cut`); it takes the
    on-route or reroute tier (:871-875), so it is clickable. Tier 12 (`room`) is no longer emitted for a stop click.
    One-way (tier 11) and tram (9) stay. The hover words follow (`stopMarkers.ts` hover switch, :1187-1191).
- **app**
  - map/stopMarkers.ts `NO_CLICK_TIERS` (:97) loses `"cut"` and `"room"`, keeping `tram`, `port`, `oneWay`. Its readers
    then stop refusing no-route clicks before the worker sees them: `buttonsFor` (:470, platform circles hidden), the
    marker class (:850, grey), `isRefused` (:1028, read by lineTool.ts:57 to block `+ after`), :1280, :1286, and
    `activate`'s `"room"` (:1328, :1339-1343) and `"cut"` (:1344-1349) branches, which go with `StopTier` `"room"`
    (:69) and `noRoomForCrossovers` if unread. `TIER_NAMES` (:112) keeps its order (the wasm tier numbers index it).
  - map/stopMarkers.ts `platReachOf` (:514-520) returns false for `against`, tram and no-room alike. `place` (:904) and
    `activate` (:1354), which test `=== false`, must test for `against` or a `OneWay` answer, so a tram platform is not
    drawn grey; `platWhy` (:528-533) and the click keep the tram reason. Reach codes follow `PlatReach`.
  - workers/clockEdits.ts :459 and :464 map a `2` answer, and a `LinePath` issue after any stop click, to
    `INSERT_REFUSED`; both go, so the worker does not turn an unrouted commit back into a refusal.
  - map/lineTool.ts `addExactStopAfter` (:264), `platformStop` (:324): the `platNoRoute` fallbacks go;
    `stopMarkers.platNoRoute` (:532) goes if nothing else reads it, and its entries in app/src/i18n/messages/*.json,
    app/src/i18n/sources/*.json and context.json.
- **docs:** track-rules.md top sentence and E25; DECISIONS.md line; ui-building.md "Exact stops" (the dim circle and click
  sentence) and "Pick platforms" tag list ("No route to this platform" and the no-room reason leave the click's reasons),
  and the hover tier list (tier 3 `LinePath` and 12 no longer come from a stop click).
- **Tests:** flipped by her approved rule, listed old -> new in the report: `t6934_unrouted_new_line_no_turnback_room_refuses_no_room`
  (reach_tests.rs), the `NoRoom` assert at stop_edit_tests.rs:177, and any test asserting a stop click refused for
  `LinePath`/`NoRoomForCrossovers` (worker greps); `reach_tests.rs:456` calls `a.short_room(&ctrl_inp)` directly, so
  that control assert goes or is rewritten with `short_room`. New: + after on an unrouted exact line with no track between commits,
  line broken, stop kept; a plain exact platform click with no route commits at the nearest slot; a normal line marker
  click with no route commits, broken; a wrong-way platform click is refused `OneWayReach`; + after the only stop pairs
  both runs. R36's `t5685_click_path_is_the_commit`, `t6972_accepted_click_after_hover_replays_its_op` still pass.
  Fixture: the rebuilt Line 2 order from probe4.mjs on her 10:55 Tashkent save, or reach_tests.rs scenes.
- **Files:** `sim/src/track/wasm/platforms.rs#commit_order#plan_click#platform_stop#add_exact_stop_after#station_platforms#reach_of#refuse_reach#PlatReach`,
  `sim/src/track/wasm/lines.rs#best_runs#refuse_no_insert#short_room_for_insert#tiers_in#add_stop#add_stop_with#one_way_stop#stop_passed#commit_stop_edit`,
  `sim/src/track/wasm/stopchip.rs#set_stop_pick`, `sim/src/track/wasm/turns.rs#short_room`, tests in reach_tests.rs,
  stop_edit_tests.rs, exact_tests.rs, `app/src/map/stopMarkers.ts#NO_CLICK_TIERS#activate#platReachOf#platWhy#place`,
  `app/src/map/lineTool.ts#addExactStopAfter#platformStop`, `app/src/workers/clockEdits.ts`,
  `app/src/i18n/{messages,sources}/*.json`, `app/src/i18n/context.json`, docs.
- **Done:** `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check`, 1 game run (App logic row): + after on an
  exact line with no route between, panel shows broken; `gates.mjs --change feature`.
- **Readers:** `short_room_for_insert`: lines.rs:543, :1168; platforms.rs:1464, :1478, :1567. `short_room`: turns.rs:409,
  callers lines.rs:1225 and reach_tests.rs:456. `refuse_no_insert`: lines.rs:544, :1236. `PlatReach::NoRoom`: platforms.rs:38, :587, :1040,
  :1306; lines.rs:1247; stop_edit_tests.rs:177. Reach row: stopMarkers.ts:514-533, :539. `platNoRoute`: lineTool.ts:264,
  :324; stopMarkers.ts:532. `NO_CLICK_TIERS`: stopMarkers.ts:97, :470, :850, :1028, :1280, :1286. Removal fallback: platforms.rs:1114-1118. Owner: wasm/platforms.rs.

## C. The click explains a new reversal
- **sim:** the stop click's answer carries `insert_tier`'s (tier, node), as `click_path` packs it, from the committed line.
  `toggle_stop` (lines.rs:304) and `platform_stop` (platforms.rs:434) return a bare `u32` today, so the pair travels
  another way (the worker reads it from a getter after the edit, as `issue_kinds()` is read, or the return widens; the
  worker picks the smaller change and names it).
- **worker and app:** workers/clockEdits.ts (:445-465, the `toggleStop` and `platformStop` cases) puts the pair in its
  answer; workers/clockClient.ts `EditAnswer` (:152) gains the optional field; map/stopMarkers.ts gets a plain 4 s tag
  helper beside `refuseAt` (:1038-1045), which styles the tag red (`bad = true`) and so is not reused as is.
  map/lineTool.ts `toggle` and `platformStop`: on an accepted click with tier 4, that tag shows the reversal at the
  click for four seconds. New strings (tram variant as `stopMarkers.reverseAt`):
  - new: "Trains reverse at {name}" / "Trams reverse at {name}"
- **Check first:** on her Seoul day 113 save (scratch/d7139b/, dangjeong.mjs), Line 14's click on Dangjeong must come out
  tier 4 naming a station. If not, stop and report the tier it gives.
- **Files:** `sim/src/track/wasm/lines.rs#toggle_stop`, `sim/src/track/wasm/platforms.rs#platform_stop`,
  `app/src/workers/clockEdits.ts`, `app/src/workers/clockClient.ts#EditAnswer`, `app/src/map/stopMarkers.ts` (tag helper),
  `app/src/map/lineTool.ts#toggle#platformStop`, i18n.
- **Done:** `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, 1 game run on the Seoul
  save, `gates.mjs --change feature`.

## Deletes (all in B)
`short_room_for_insert`'s crossover search and `short_room` (if unread), `PlatReach::NoRoom`, `stopMarkers.platNoRoute`
(if unread), the Removal-only copy of the unrouted commit (now one helper).

## What the player will see
- A: on an exact line, a platform circle is filled only when it shows a stop number. A stop added zoomed out shows its
  number in the list and on the station's merged circle, and fills no platform circle until the line has a route; the two
  "1"s at Bukhara St go. Clicking a platform there sets the stop's platform.
- B: a stop click always adds the stop, on exact and normal lines. If the line then has no route, the click still applies
  and the line's panel says it's broken (T-7153). Grey arrows only where the platform's track runs the wrong way, or a
  hovered click there would be refused for one-way track. "No route to this platform" is gone.
- C: a stop that makes trains reverse somewhere new says so at the click ("Trains reverse at Seoul").

## Not asked for
- Normal lines with Pick platforms on: an unrouted line's stop at a two-sided station lights both platform buttons today.
  The same rule would leave them plain. Built for exact lines only. Same rule for normal lines?
- Idea: a hover hint before a click that leaves the line with no route ("Click to add a stop. The line won't run")?
- Idea (from T-7139): the "stays on route" marker checks one direction only, so Dangjeong and Yongsan look easy.

## Edit time, derived state, overlap
- No whole-world scan in a loop, no cache skipped, no whole-save work per edit or preview. B adds two hop walks and one
  unrouted commit, only to a click that found no route, and drops a relaxed crossover search from it. C adds one
  `turn_nodes` over the committed path. Derived state: none new (A's numbers come from `line_platform_visits`).
- t7139 edits `price_slots` and the stop-pick search in platforms.rs (B after it). t7159 edits LineInspector.tsx (none here).

VERDICT: simplest
