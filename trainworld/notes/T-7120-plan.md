# T-7120 plan: one-way stops, disembarking-only platforms and their arrows

Written 12-19 against master 44ce0832b, read only (no cargo, no game run). Paths under `trainworld/sim/src/track/` unless
they start otherwise. Reports read: kmgt-anita11 1797560421 (12-17), lge4343 1797413055 (12-16, with screenshot
`artifacts/trainworld/feedback/1797413055-27087c1c-1.webp`), Discord weik! and Noyaxae 12-14/12-15 (board group g216).

**Differs from the task as filed:** the three symptoms have three separate causes, and only one is a plain bug. This
plan splits T-7120 into three landings. Landing 1 (arrows) is planned in full. Landing 2 (riders obey disembarking-only
platforms) reverses Anita's decision 22 ("no rule reads what an edge is for yet"), so it waits for her yes. Landing 3
(one-way stops going two-way after unpausing) has no cause found in code yet and needs weik's save.

## The three causes

1. **Riders board at a disembarking-only platform.** kmgt's word, 降車専用ホーム, is the station panel's edge use
   "Disembarking only" (`stationInspector.useAlight`), not the line panel's per-stop setting. By design nothing reads it:
   `net.rs` `face_use` and `wasm/platpic.rs` `set_platform_edges` both say "No rule reads it yet (decision 22)", and
   track-and-service.md "What an edge is for" says "no figure moves". The per-line stop setting (`net.rs` `stop_only`,
   `service.rs` `stop_only_at`) is read by `span.rs`, `gap_pass.rs` and `span/gaps.rs`, so riders already obey that one.
2. **One-way stops come back two-way after unpausing.** weik (12-15, on 0.5.0.2): a ring line's one-way stops were right
   when the save opened (T-6419's fix), then "unpausing made the bug with one-way stops come back", "after a little
   while in-game some city updates and the lines containing this type of formation break". That breaks R49 and goal
   Track 6. No routing penalty exists in code: the "penalty" is the stop being served on both laps again. Leads read
   but not confirmed: mid-game `TrackWorld::reload` (`wasm/world_data.rs` `reload_paid` from `clear_water` /
   `append_water` / `rebuild_water`; `world/load.rs` `reslot`) re-runs `reload_with`'s two-way repair pass; and
   `runs.rs` `ones_of` gives no one-way stops for a closed run (`has_open_return`), so `run_rules` routes a ring
   without them. But `runs_tests.rs` `t6423_a_ring_lap_made_again_keeps_its_one_way_stop` already shows one reload
   keeping the mark, so the event that drops it is not known. We hold no save with a ring and marks.
3. **Arrows stay after the use is turned off.** The screenshot: a constructed station (Construct station showing), the
   panel's edge between tracks 1 and 2 a dashed box, the map still drawing disembarking chevrons on that platform. The
   panel's click cycle at "Disembarking only" takes the edge away (`PlatformPicture.tsx` `stepEdge`: `setEdges(.., 0)`
   when the platform has another edge or the station another platform). On a constructed station that side change is
   held until Construct (`platpic.rs` `edit_platform_edges`, closure `hold`), and `hold` keeps the going-away edge's old
   use ("a laid edge going away keeps its own"). The map draws laid edges with their uses (`wasm/stations.rs`
   `station_faces` -> `networkStations.ts` strips), so the chevrons stay until Construct while the panel shows no edge.

## Landing 1 (this task): an edge going away keeps no use

**Invariant: an edge's use is stored only for an edge the station keeps; a use change is never held for Construct.**
Store once: the plan (`face_plan`) already says the edge goes, and `face_planned` drops its use at Construct anyway, so
the use kept until then is a second, stale copy that only the map reads. Dropping it when the plan is made removes the
copy. Nothing simpler: hiding chevrons in the map for planned-away edges would make the app re-derive the plan from
bits it does not get, a repair; changing the click cycle is a visible UI change (below, "Not asked for") and leaves the
same stale use reachable by drag.

Track rules: no row names edge uses (decision 22 keeps them out of the rules). Rows added 0, removed 0.

### Changes

- `wasm/platpic.rs` `edit_platform_edges`: in `hold`, a side laid now that the new edges drop takes use 0 instead of
  `face_use(face, r)`. The comment block above `let new = if face_blueprint(face)` loses "(a laid edge going away keeps
  its own)". The doc comment on `set_platform_edges` is unchanged.
- `wasm/platpic_tests.rs`: new test `t7120_an_edge_going_away_drops_its_use` (below).
- `docs/track-and-service.md` "Held until Construct": after "the face keeps the sides laid now, which trains run past
  and the map draws", add that an edge going away keeps no use (one clause).

### Deletes

```
wasm/platpic.rs  edit_platform_edges::hold: the `else if laid & bit != 0 { face_use(face, r) }` arm (becomes 0)
wasm/platpic.rs  comment words "(a laid edge going away keeps its own)"
```

### Readers of a laid edge's use, from a search (owner: `PlatformAt::On.face` bits 2-5, written by `edit_platform_edges`)

| Reader | file:line | Effect of the change |
|---|---|---|
| `face_use`, `with_face_use`, `face_valid`, `face_planned` | net.rs:415, :420, :428-442, :458-464 | none: use 0 is valid on any side |
| `edge_state` (panel, via `face_planned`) | wasm/platpic.rs:36 | none: the panel already shows the plan |
| `hold` (the change), `face_from_picture` | wasm/platpic.rs:273-279, :54 | the change |
| `station_faces` (map) | wasm/stations.rs:226-259 | the going-away edge's use bits become 0 |
| spread face transform | net/spread.rs:272 | carries the use; 0 carries as 0 |
| legacy upgrade keeps max use | net/spread/upgrade.rs:65-66 | pre-faces platforms only, never held this way |
| save block (doc) | save.rs:179 | bytes as stored |
| app: `nodeOwnOf` -> `ClockNode.faces` | app/src/workers/stateRowsParts.ts:570 | reads the new bits |
| app: platform strips, chevrons | app/src/map/networkStations.ts:607-623 | draws no chevron there |
| app: one-platform box use | app/src/map/trackStrokes.ts:735; movePlan.ts:313; stationAhead.ts:64 | same |

### What the player will see

On a constructed station, clicking a platform edge past "Disembarking only" (or dragging it away) takes the chevrons
off the map at once; the platform itself stays drawn until Construct, as now. Undo brings the arrows back. Stations
still in the blueprint behave as today. No figure moves (nothing reads uses).

### Not asked for

- At "Disembarking only" a click takes the edge away when the platform has another edge or the station another
  platform, and goes back to "Boarding and disembarking" only on a station's last edge. The lge4343 report reads as
  if the player expected the second. Should the cycle always go back to "Boarding and disembarking", with removal
  through Remove platform or a drag? (Neither is built in this landing.)
- The block's hover names only what the edge is for. Should it also say what a click makes it, as the line panel's
  split stop dot does (`lineInspector.setAlightOnly`)? Draft: "Disembarking only" over a muted "Click to remove the
  platform" (reused, `stationInspector.removePlatform`), or "Set to boarding and disembarking" where that is next.

### Edit time, derived state

- Edit time: none. One fold over two sides inside one edit; no scan, no cache skipped.
- Derived state: none added; one stale copy removed.

### Done command, fixture, budget

- Fixture: copy `platpic_tests.rs` `t5229_add_platform_on_third_track`'s setup (a 2-track route, a station, then
  `construct_all`), as `world/ops.rs` `t6634_a_lost_platform_still_neighbours_another_edit` does for a constructed one.
- The test must show, on a constructed station whose platform has an edge on each side of its track (added while the
  station is still a blueprint, then Construct): setting uses (both, disembarking only) applies at once and
  `station_faces` carries the disembarking use; then taking the disembarking edge away leaves the station planned
  (`station_planned`), the picture row shows that edge held, and `station_faces` shows that side laid with use 0;
  `undo` brings the use back; Construct leaves one edge. On master the use-0 check fails.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7120`, then `agent_cargo.py test platpic_tests`,
  `agent_cargo.py test spread_tests`, then the default suite. Stop rule: every existing platpic and spread test stays
  green; a change in one is a stop and report.
- Budget row: trip figures, sim (a sim-only change): the Rust tests above; no figure diff, since nothing reads uses;
  no benchmarks, no game run. `node trainworld/checks/gates.mjs --change fix`. Changelog: one item, area track, `--fix` ("arrows on a
  platform edge set to disembarking only went away only at Construct").

### Production files

- `trainworld/sim/src/track/wasm/platpic.rs#edit_platform_edges`
- `trainworld/sim/src/track/wasm/platpic_tests.rs#t7120_an_edge_going_away_drops_its_use`
- `trainworld/docs/track-and-service.md`

No overlap with the running t7162 (lines.rs, platforms.rs, stopchip.rs, turns.rs, stopMarkers.ts, lineTool.ts,
clockEdits.ts).

### Estimate and builder

About 25-35 minutes of one worker: T-6419 (one function, 2/3 lines, 10.7 min of Astra) and T-6128 (14/4 lines) plus a
new test on a constructed station and the default suite. Builder: Gemini Neon (track work).

## Landing 2 (new task): riders obey a platform edge's use

- Waits for Anita: it reverses decision 22 and moves figures where players set uses. "Decided, then acknowledged":
  it changes a rule a player reasons about.
- Model: what riders may do where a run stops is the line's stop setting and the platform edges it stops at, both
  folded where `LineStats.only` is built (`service/build.rs`), so `stop_only_at` stays the one reader for `span.rs`,
  `gap_pass.rs` and `span/gaps.rs`. Boarding needs an edge for both or boarding; disembarking an edge for both or
  disembarking (a Spanish platform with one of each allows both). Laid edges only; a held plan counts at Construct.
- Docs: track-and-service.md "What an edge is for" rewritten; decision 22 superseded in DECISIONS.md. Rows 0.
- Figure diff on the real NYC save at landing (no uses set there, so expect none). About 60-90 minutes, Neon.

## Landing 3 (new task): one-way stops stay one-way while the game runs

- Goal Track 6 and R49 are already the rule; nothing new to write. Cause unknown (cause 2 above).
- First step: ask weik for the save (0.4 original and the 0.5 re-save) through Discord; reproduce by running the clock
  on it and diffing `line_runs` marks before and after. Then plan from what drops `RunStop::one`. Opus for the diagnosis.

VERDICT: simplest (landing 1)
