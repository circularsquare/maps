# App rest batch: families, best first

Read from the code on master, 2026-12-24. Nothing was run. All line counts are guesses.
One new family. The other patches and dead code here belong to tasks already filed.

## 1. delete-asks-the-sim: the page works out where a delete stops, and so does the sim (NEW)

- Fixes: T-7260 here. Outside the batch, by the code's own notes: T-4988, T-5123, T-5232, T-5430, and T-2797 for stubs.
  Only one of the 30, so this counts by its size (over 50 lines), not by the number of fixes.
- Now: the sim's `plan_removal` (`sim/src/track/wasm/links.rs`) decides what a delete takes and what a station keeps:
  half its platform plus 4 m, and gaps under 7 m kept too. The red hover already comes from it (`removal_spans`). But
  before asking, the page works out the same stretches itself, to choose between track and station, which part of the
  piece to name, and whether to ask at all:
  - `app/src/game/remove.ts`: `anchorEnds` 26 lines, `nearStation` 8, `stationStub` 12, and its own 4 m.
  - `app/src/map/toolDelete.ts`: `partsOf` 32, `bareTrackBesideAnchor` 21, `anchorAt` 14, `stationHolding` 14, `heldAt` 11,
    `onPlatform` 5, about half of `stationUnder` (38), and its own 7 m.
- Rule: the sim answers once per piece and world version with the piece cut into stretches: from, to, which tracks, and
  "track" or the station that keeps it. The page finds the pointer's stretch in that list and does no measuring.
- Lives in: `sim/src/track/wasm/links.rs`, from the pieces `plan_removal` already uses (`pick_cuts`, `platforms_on`,
  `anchor_station_span`, `node_station_span`).
- Out: ~150 to 170 app, comments included. In: ~60 to 80 Rust, ~30 app. Net ~50 to 70 fewer.
- **Probably a live bug, by reading only.** The page and the sim number the parts of a piece differently.
  - `partsOf` counts the stations inside the piece. The sim's `pick_cuts` counts those and, since 12-16 (c9a898875), every
    planned branch or crossover joined to it. `toolDelete.ts` was not changed with it.
  - So on constructed track with a station inside the piece and a planned branch before the pointer, the page's
    part 1 is not the sim's part 1. The red, and the delete, land on the wrong stretch.
  - Example: a 1,000 m piece, a planned branch at 200 m, a station at 500 m, a click at 700 m. The page asks for part 1.
    The sim's part 1 is 200 m to the station, on the other side of it.
  - The sim already has the right answer for a point (`part_at`, `part_marks` in `wasm/rebuild.rs`), which no app code calls.
  - This can be fixed alone, before the family: ask `part_at`. Small. Write the example as a test first.
- Player notices: the wrong stretch no longer goes in that case. Otherwise nothing.
- Breaks a naive merge:
  - A stop at a busy worker. The page answers "station or track" at once today; a click before the answer comes must wait
    for it, as other clicks wait for the clickable map. On touch there is no hover, so every first tap is this case.
  - Two stations on different tracks at the same place (staggered platforms): one track is free where the other is kept, so
    the list must be per track, not per piece.
  - A platform that reaches over a joint into the next short piece (T-7260's Sao Paulo save): the stretch belongs to a
    station that is not on this piece.
  - Hidden stations are never picked. That is the page's own setting and stays in the page.
- Held today by: `t7260_delete_past_platform_across_joint`, `t7260_staggered_slot_cuts_keep_both_platforms`,
  `pick_removes_mid_station_while_delete_parts_keeps_it` (all `wasm/pick_removal_tests.rs`). All are the sim's side. I found
  no test of `toolDelete.ts` or `remove.ts` that covers these functions, and none that compares page and sim.
- Risk: low to medium. Size: small for the bug, medium for the family.

## Already filed, with what this batch adds

- **old-drawing (T-7302)**: T-5464, T-6181, T-6273, T-6117. They run only with `?places=0`. All sit in files or parts already
  on its delete list (`bandRuns.ts`, `lineBands.ts`, `ribbonSlots.ts`, `steadyBeside`). One thing to carry over:
  `networkLines.ts` imports `ordersByTrack` from `bandRuns.ts`. Half of `drawnJoins.ts` (T-7027 to T-7029) goes with it.
- **alight-shares (T-7753)**: T-7413 uses the page's `runCarry` for riders who stay on at a last stop. T-7753's note already
  names it. The fade at the last stop (`standLoad`) is also written in the train shader. That copy has to stay, and
  `trainFollow.test.ts` tests only the page's side.

## Looked at, not families

- **Numbers kept per line** (T-6531, T-7407): each is listed by hand where the trips are added up, packed, unpacked, carried
  over and sent (six files). One table of fields would save about 20 lines and make the packing harder to read.
- **Tracks under the pointer** (T-5823, T-7390): picking measures the strokes the graphics card draws, snapping measures the
  sim's rails. Lines, buses and blueprint tracks need the first; naming one track of a piece needs the second.
- **Questions to the clock worker** (T-5707, T-6880): three waiting lists, with three reasons to wait: a route preview is
  running, the last answer was slow, the same button asked twice. Merging the lists would keep all three rules.
- **Positions after the origin moves** (T-6773, T-6946): one helper gives the shift. The loops that apply it differ because
  the arrays do (stations, strokes, previews).
- **Forgetting a failed download** (T-5519): the helper is used in 13 places. `game/placeList.ts` still has a copy, 3 lines.
  The ones in `clockGround.ts` also report the failure or drop finished files.
- **Small and whole updates** (T-4451): the reasons to fall back to a whole update are real (loads, big edits, changed bus lines).
- **The way back's own stops** (T-6960): a way back with other stops is real. T-7756 changes how boardings are stored, and the
  matching of its loads to the drawn line stays (about 60 lines in `lineRuns.ts`).
