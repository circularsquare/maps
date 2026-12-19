# T-7165 plan: a platform you chose for an exact stop never moves

Planner, 12-19, revised after her answer, read-only against master dfc0b9c83. Her words: "i dont want it to move the
stop you already clicked when you click another platform at the same station. i just never want it to happen. to move
something you should have to click once to add the new stop and click once to remove the old stop. only automatic
stops can be moved, but if u manually clicked a platform, never move. why can't we have a line stop at the same station
twice in a row? i think we should allow that. it's a helpful intermediate stage." Paths are under
`trainworld/sim/src/track/` unless they start with `app/`. Nothing was run.

Order: T-7152 (notes/T-7152-plan2.md), then T-7162, then this, then T-7163. After T-7162 a stop click that finds no
route commits with the line shown broken. Landed before it, a new stop on a second platform that has no route between
the two platforms would be refused for no route, which is not what she asked for.

## Why "twice in a row" was refused, from the code
- No reason holds on exact lines. Her DECISIONS 2026-12-02 line already says "same station on different platforms is
  fine". No note or commit gives a reason: the refusal in `add_exact_stop_after` came in with T-5263 (3115ee75e,
  notes/T-5263.md) without one.
- The refusal comes from station-list checks written for normal lines, where a station is one stop: `net/validate.rs`
  `check_run` (`StopTwice` on a station list), `wasm/lines.rs#distinct_stops` (docs/track-and-service.md "never twice in a
  row", reached only from normal-line stop edits via `edited_stops`). Exact lines don't feed those checks a doubled
  station: `LineData::sync_stops` dedups the station view, and `runs.rs#own_rows` already groups "adjacent platform
  visits" at one station into one row (its comment says so) for the way back, service rows and demand.
- Exact-only places that refuse or collapse it, all by node: `add_exact_stop_after` (`StopTwice` when the station is
  beside itself), `plan_click`'s `no_adj` filter, and `drop_stops_where`'s `dedup_by_key(node)` after a removal.
- Numbering: `exactRows` numbers each stop, and its fold only joins a loop's last and first rows. No crash path found.
- One real limit: a train can only get from one platform to another of the same station by leaving and coming back
  (a reversal or a loop). Where the track gives none, the line has no route, and after T-7162 it commits shown broken.
  That fits her "intermediate stage".

## Simplest model and invariant
- **Invariant 1:** *on an exact line, nothing but the player's act on that stop changes a Pinned stop's node, side or
  place.* That act is taking it out, A, a one-way shift-click, turning exact stops off, or removing its platform or
  station. Pinned is the stored flag: set by a platform click, or by the first route of a stop the player added (R48,
  unchanged).
- **Invariant 2:** *on an exact line, two stops in a row are refused only when they are on the same platform.* One test
  (`RunStop::same_plat`, with a stop that names no platform counting as the same as any platform of its station), used
  by every exact-line adjacency check. Normal lines keep one stop per station: no change there.
- With both, her two clicks work. A click on another platform of a chosen stop's visit adds a new stop right after it;
  a click on the old lit circle takes it out (the Off step, unchanged).
- **Why nothing simpler:** dropping only the move would let the click fall into the add search, whose `no_adj` filter
  keeps it away from its own station. The new stop would land somewhere far, or be refused. Adding it right after the
  chosen stop is the place her two-click flow needs.
- Track rules: rows added 0, removed 0, rewritten 1 (R67). R48's "every stop edit keeps the pick of each stop it keeps"
  already covers the new-end fix. No row says "twice in a row".

| Row | Old | New | Words |
|---|---|---|---|
| R67 | Clicking another platform of the station or its R44 partner moves that run's stop there; it adds a stop on another unstopped pass, or another node on an exact line. | Clicking another platform of the station or its R44 partner moves that run's stop there, or adds one on another unstopped pass; exact lines move only automatic stops, else add. | 30 |

## Changes
- **runs.rs**
  - `RunStop`: one method for invariant 2's test (beside `same_plat`).
  - `drop_stops_where`: on an exact line, merge two stops left in a row only when that test holds. It gains the line's
    exact flag; its callers pass it.
  - `share_new_end`: a Pinned stop becoming the shared end keeps its side, place and pin. Its other-run copy takes
    them with `Pin::Auto`, as `share_ends` writes a departing copy. Only an Auto stop gets `fresh`.
- **wasm/platforms.rs**
  - `move_target`: on an exact line, (a) and (b) return a target only when its stop is not Pinned (`end_pin` for a
    shared end's copies). `reach_row`'s Move bit follows, so the hover says the click adds.
  - `plan_click`: on an exact line, where the visit test that `move_target` uses finds a Pinned stop, the click inserts
    the clicked platform right after it in that run. For (b), the opposite side of a shared end, the insert goes right
    after the end's departing copy in the other run. The visit test is one helper both call.
  - `plan_click` `no_adj` and `add_exact_stop_after`'s `StopTwice`: invariant 2's test instead of the node. A station
    click with no platform beside the same station stays refused.
- **docs:** track-rules.md R67. track-and-service.md, the "never twice in a row" sentence: "... never twice in a row,
  except an exact line's stops on two different platforms". ui-building.md "Exact stops": "a click on another platform
  of a stop you chose adds a stop there right after it; click the old one to take it out".
- `StopTwice` stays as is (`net/validate.rs`, `ferry.rs`) for station lists and ports, and its words stay as they are.

## Readers, from a search
- `move_target`: platforms.rs:210 (owner); callers lines.rs:405 (`add_stop`, normal lines only, `!d.exact`),
  platforms.rs:1022 (`reach_row` Move bit, read by app stopMarkers.ts reach rows), platforms.rs:1402 (`plan_click`).
- `no_adj`: platforms.rs:1483-1485, used at :1490, :1508, :1515, :1538, :1547.
- `StopTwice`: net.rs:945; platforms.rs:475 (exact `add_exact_stop_after`), :486 (normal branch, unchanged);
  net/validate.rs:546; ferry.rs:205; copy.rs:96; world/history.rs:502; app game/issues.ts:52.
- `drop_stops_where`: runs.rs:414 (owner), `drop_station` runs.rs:409; callers lines.rs:213 (`end_line_at`),
  lines.rs:1619, onetrack.rs:250, :288. (`wasm/copy.rs`'s `drop_station` is its own function.)
- `share_new_end`: runs.rs:451, called at runs.rs:443.
- Station-level dedups that stay: `sync_stops` runs.rs:1137, `own_rows` runs.rs:1199-1205, `distinct_stops`
  lines.rs:1488.
- `Pin::Pinned` writers: runs.rs:83, :813, :834; lines.rs:147, :1572; platforms.rs:571, :579; stopchip.rs:52, :66;
  save/blocks/late.rs:445; save/migrate_runs.rs:200.

## Checked and found safe (no change)
- `settle_auto` never rewrites a Pinned stop's set fields. Reorders skip exact lines (`order_table.rs#quickest_runs`,
  `runs.rs#resplit`). Track edits route around pins (`world/impact.rs`) or leave the line broken. `TrackRemap::platform`
  keeps a platform's identity (R99). Load keeps pins (`late.rs` flags; `ones_from_old_pins` leaves exact pins alone).
- `new_dup_refused` (the same platform twice anywhere) keeps her 12-02 rule.
- A platform or station edit drops the stops on that platform (onetrack.rs `adjust_lines_for_platform_change`, R35,
  R88): that is the player removing it.
- The removal of a stop beside the turn stop is T-7155's.

## Deletes
- `no_adj`'s node test and `add_exact_stop_after`'s node test give way to the one platform test.

## What the player will see
On an exact line, a platform you clicked, or that the line's first run fixed, never moves. Clicking another platform
at the same station adds a new stop there, right after the one you chose, with its own number. Click the old one to
take it out. A line may stop at one station twice in a row on two different platforms. If the track gives trains no
way between them, the line shows broken until it does. A dashed (automatic) stop still moves to the platform you click.
Taking out a line's end no longer clears the platform of the stop that becomes the new end. Normal lines don't change:
each station is one stop there.

## Not asked for
- None. She declined dragging a stop's number.

## Edit time and derived state
- Edit time ok: a pin test per candidate in `move_target`, one insert where it fires (no add search there), and a
  per-pair test in place of a node compare. No scans.
- Derived state: none. The pin is stored once and only player acts write it.

## Production files
- `sim/src/track/runs.rs#RunStop#drop_stops_where#drop_station#share_new_end`
- `sim/src/track/wasm/platforms.rs#move_target#plan_click#reach_row#add_exact_stop_after`
- `sim/src/track/wasm/lines.rs#end_line_at` and the lines.rs:1619 caller; `sim/src/track/wasm/onetrack.rs` (two
  `drop_station` calls)
- tests: `sim/src/track/wasm/plats_tests.rs#*`, `sim/src/track/wasm/stop_edit_tests.rs#*`,
  `sim/src/track/wasm/exact_tests.rs#t6017_exact_station_click_pins_and_breaks`
- `docs/track-rules.md` (R67), `docs/track-and-service.md` (the line-stops paragraph), `docs/ui-building.md` ("Exact stops")

## Done command, tests, fixture
- **First, the one open risk:** a two-stop hop between two platforms of one station must route where the track gives a
  way (or commit unrouted after T-7162), with no panic in `serve_walk` or `stand_at`. Fixture: `quad_stations`
  (plats_tests.rs, four platforms serving one way, as `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`).
  If it panics, stop and report the shape.
- Tests:
  - plats_tests.rs: an exact line with a Pinned stop at a quad station. A click on another platform there keeps the
    Pinned stop as it was and adds a stop on the clicked platform right after it. The same click with an Auto stop moves
    it and pins it.
  - On a running exact line, a click on the opposite side of a Pinned shared end keeps the end and adds the new stop
    after its departing copy.
  - stop_edit_tests.rs: taking out an end station whose neighbour stop is Pinned leaves that stop's side and place.
    Taking out a stop between two stops of one station on two platforms keeps both; on one platform they merge.
  - `add_exact_stop_after` next to the same station on another platform commits; on the same platform, or with no
    platform named, it is refused `StopTwice`.
  - `t6017_exact_station_click_pins_and_breaks` moves the exact line's A and C with a platform click (`pick_alt`), the
    move this task stops. Its setup builds the exact line on the other platforms by platform clicks from the start, and
    its claim (an exact stop stays when a cheaper platform appears) stays. Any other test that moves a Pinned exact stop
    by a click, or asserts `StopTwice` for two platforms, is listed old -> new in the report (the worker greps
    `platform_stop` and `StopTwice` in exact_tests.rs, plats_tests.rs, stand_in_tests.rs, turn_tests.rs,
    stop_edit_tests.rs). An expected result that changes waits for her rule yes.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `agent_cargo.py wasm`,
  `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`.
- Budget: App logic row, 1 game run: on her 10:55 Tashkent save (artifacts/trainworld/scratch/d-stops/), click another
  platform of a solid Line 2 stop. The old stop stays and a new numbered stop appears after it.

## Estimate and builder
About 65-80 min, Gemini Neon: two functions in platforms.rs, three in runs.rs with their callers, the routing check
first, and tests. One landing (under the ~90-minute cap). It touches no function T-7152 does.

VERDICT: simplest
