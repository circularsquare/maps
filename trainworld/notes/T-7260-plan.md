# T-7260 plan: deleting track beside a platform keeps what the platform needs

From the diagnosis in notes/T-7260.md (p7260, Opus, confirmed on her Sao Paulo save with a WASM probe).

## Cause
`TrackApi::plan_removal` (sim/src/track/wasm/links.rs) keeps each staying platform plus 4 m (step 1, `anchor_station_span`), then step 3 drops any cut within `CUT_MARGIN_M` (7 m) of a piece end or of the previous cut. With the cut dropped, the sub-piece's midpoint decides and the whole piece goes, platform stub included; the edit's validation (R42, `check_anchor` -> `room_issue`) then refuses with PlatformRoom:End ("The platform would run past the end of the track."). `removal_spans` never runs that check, so the hover promised a delete the edit refused. Reachable since T-5773 (12-08: pieces no longer join under a station, so a platform can straddle a joint); the drop came with T-5164 (12-01).

## Invariant
A removal never takes track that a staying platform keeps (its platform plus 4 m). Where a cut can't go at a keep's edge, the keep grows to the nearest place a cut can go; it never shrinks.

## Change (simplest model)
In `plan_removal`, after step 1's `normalize_against` and before step 3: a keep edge within 7 m of a piece end widens to 7 m from that end (or to the end of a shorter piece); a removed stretch under 7 m, at a piece end or between two keeps, joins the keep. Step 3's drop-and-midpoint path then can't take kept track. `removal_spans` shares the planner, so hover and edit agree. Callers (delete tool, the one-track delete, `delete_station_track`) are unchanged.

## Production files
- trainworld/sim/src/track/wasm/links.rs#plan_removal

## Tests (written after the fix)
R88: a platform running 2.8 m across a joint; deleting the neighbour piece succeeds, leaves 7 m past the joint, and `removal_spans` gives the same spans. The far-end mirror. Then `agent_cargo.py test --full` and `node trainworld/checks/held-saves.mjs` (removal plans don't run on load, so none should move).

## Track rules
No rule row changes: R88 ("the delete tool stops at stations") and docs/track-and-service.md "Track removal" (platform plus a 4 m stub) already say this; the planner broke them. R88 gains the new test's name only.

## What the player will see
Deleting track just past a station's platform end works: the track goes, except a short stub of about 4-7 m past the platform end, and the hover shows the same thing the delete does. Before, a platform end lying within a few metres of a track joint made the whole delete refuse. Changelog (fix): "Deleting track just past a station no longer fails when the platform ends near a joint."

## Size
Neon (sim only), about 45-60 minutes.
