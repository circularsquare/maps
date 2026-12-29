# T-7791, reviews of 12-29 (Neon and Astra, branch claude/t-7791 at 4a46be694)

Saving one departure and working the meeting out each time is right. Eight fixes; the first is the one that matters.

1. **Where trains meet comes from their real visits.** `mareyMeet.ts:153-171` maps a station by its share of the distance onto the other train's route and takes any stop within 300 m, so two branches can "meet" at a station one train never reaches. Use the station visits and platforms the sim knows (`service.rs:150-181`, the same source as `run_tracks`): a station counts only when both trains visit or pass it on their own runs. If that makes places() shorter, the better.
2. **The partner must be on time.** `mareyMeet.ts:185-208` checks conflicts for the dragged train only. A partner that waits for a third train earlier on arrives late: offer no meeting with it.
3. **Known run times only.** `MareyChart.tsx:296-324`: a move into another period, or one that brings a new hold, changes the run times. Offer a meeting only when the moved train keeps the period's profile it was worked out with. The one-train change of a period's count, a few seconds, may stay as your note says.
4. **At least one of the two stops** (`mareyMeet.ts:56, 161-171`): today two trains that both pass can snap when the crossing falls on the grid.
5. **Taken departures by day** (`MareyChart.tsx:411-414`): a Friday departure blocks a Saturday snap at the same time. Compare only departures of the same kind of day, as `wasm/schedule.rs:678-691`.
6. **No snap from old answers** (`MareyChart.tsx:273-286`, `useClockQuery.ts:50-61`): after an edit the profiles can be new and the trips old. No snap or ring until the answer belongs to the present line, window and world version.
7. **The hover promises only what the drag can do** (`MareyChart.tsx:578`): "Drag to meet another train at a station" by the same check as the snap (grid, taken, weekend).
8. **Work per pointer move** (`MareyChart.tsx:399-414, 561`): build `taken` once at pointer down, and do nothing when the departure under the pointer didn't change.

A test for 1 (two branches), 2, 4 and 5. Check `run_tracks` on a line whose runs have stops only (`service/build.rs:155-161`): no panic.
