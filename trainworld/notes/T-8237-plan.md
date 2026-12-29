# T-8237 plan — Curved routes ramp once, whichever way they’re drawn

**Call made mid-build, 12-29 05:09 (orchestrator, to t8237):** Opus: artifacts/trainworld/review/t8237-opus.md in the main folder, FIX 1, 2, 3. The new result of t3092 is approved: the row (2800.0, -1) becomes vec![1, 0], vec![-1], 0; the drawn branch changes level once and crosses nothing flat, only the flyover's own leg goes over. Rewrite the comment there, and list the row old and new in the note. 1: where the ends differ, an end the player gave keeps its level (over water the rule as today); shorten the ramp first, then cross flat as before; a row, both ways round; limit the doc sentence to routes with level ends. A straight route with ends one level apart gets the same rule, so say what changes for it; if an expected result of T-8221 changes, stop and tell me old and new. 2: the last check reads both levels, so the fallback never adds a flat crossing or a level change that wasn't drawn; a row. 6: aim straight for the other end's level when the ends differ, if it is a line or two. 4 is asked of the track lead; leave it. Then finish: full suite, wasm, gates, hover count once on the big save, the before and after pictures, the player's game run, report.

**Call made mid-build, 12-29 05:10 (orchestrator, to t8237):** The track lead agrees with everything, and point 4 stays as built. Two additions: (1) docs/track-and-service.md, where it says a drawing has a level per PI, the one selected when it was clicked: add that with the ramp switch on, a single change of level moves along the route to clear track and water, also past a bend. (2) one row, both ways round, if there is none: start at -1, bend clicked at 0, end at 0, ground double after the bend: one level change after the double, no flat crossing, and the bend's position exactly as clicked. T-8237.md's line that no old expectation changed goes.

**Call made mid-build, 12-29 05:22 (orchestrator, to t8237):** Neon: PASS on the mends, and the review is recorded, so the full suite is allowed now. Finish: agent_cargo.py test --full, wasm, gates, the hover count once on the big save, the player's game run with the after picture at the same place as before.png. Cores are short: one thing at a time. If an expected result changes that isn't approved, stop and say old and new. Then the report.

**One landing, after T-8221. Builder: Gemini Neon. Estimate: 75–85 minutes.**

Read against master `64081c0f5` and `.tw-trees/t8221` at `8d79dc83a`, including the builder’s subsequent working-tree edits. T-8221 was still being built during this review. Recheck its landed version before starting.

The task is `trainworld/TASKS.md:391–393`. The two reported shapes are in `artifacts/trainworld/review/t8221d-opus.md:16–19`.

## Simplest model and invariant

**A drawn route whose ends are one level apart has one height profile along its entire fitted length. It changes level once wherever that clears the track and water, whichever way it was drawn.**

The levels belong to the route. A bend describes where the track goes. An automatic bend must never decide which crossing matters.

The existing `Line` already stores precisely that model — corners, starting level and laid ramps (`sim/src/track/heights.rs:49–76`). Use it. No new route record, corner flag, saved field or repair pass.

There is one distinction worth keeping. A player can select different levels while drawing (`docs/track-and-service.md:258–267`). Those clicks express an intended height profile. Automatically inserted lead-ins express a heading. Preserve deliberate intermediate level changes.

**Why nothing simpler works**

- Looking at the middle corner loses the other level. Master does this at `wasm/bridges.rs:161`, T-8221 at `wasm/bridges.rs:171`.
- Looking at the first end instead makes drawing direction matter.
- Merely checking both ends in drawing order still lets the first matching level win when both have crossings.
- Rewriting the lead-ins’ levels would change the input to ordinary ramp placement, water bridges and other drawing tools.

The smallest change is to let the existing fitted route identify which crossings need clearing and let the existing span machinery place the ramp.

## The rule and its limits

A curve clears other track the same way a straight drawing does.

Keep the track lead’s existing limits (`trainworld/notes/T-8221-plan.md:11–19`):

- One continuous span wherever it fits without another flat crossing, water at ground level or overlap.
- Separate spans where staying on the other level cannot clear everything.
- Existing shorter-ramp and flat-crossing choices where the preferred drawing cannot be laid.
- Water alone, equal-level ends, the ramp switch off and deliberate changes through several levels retain their existing behaviour.

The separate-span case is necessary. T-8221’s ground crossing followed by a crossing at −1 cannot stay down without crossing the latter flat (`wasm/flyover_tests.rs:274–280`).

**Track rules:** R6, R10, R11, R36 and R114. **Rows added 0, removed 0, rewritten 0.** No new clause or exception. The existing restrictions on crossing clearance and laid ramps suffice.

**Goals:** none further away. No new refusal, rollback, changed station rule or movement of previously laid track. Track 4, 8 and 9 remain intact (`trainworld/GOALS.md:8–34`).

## What the player will see

Draw a curved branch from underground to the ground across another ground-level railway. Where there is room, the branch stays underground until it has passed the railway, then climbs once. Draw the same branch backwards and it clears the same railway. A curve between two existing railways works the same way. The preview shows the track that will be laid.

## Not asked for

None. No new control, text, shortcut, width change or change to existing track.

## Changes

Paths below are relative to `trainworld/sim/src/track/` unless otherwise stated.

1. **`wasm/bridges.rs` — `TrackApi::ramped`**
   - Replace the middle-corner choice with the route’s actual end levels.
   - For a drawing with one level change of one full level, use both ends regardless of corner count. Keep the fitted height profile when deciding which crossings are flat.
   - Inspect the crossings at both levels before choosing the one to clear. Where both have conflicts, make the selection independent of drawing direction, using the same physical level ordering in either direction.
   - A crossing on the lower end’s level requires the higher level there, and conversely. A route already clear needs no additional excursion.
   - Keep the existing single-span placement, station clearance, water and overlap checks, four length choices and separate-span placement from T-8221.
   - Preserve the existing handling of deliberately drawn intermediate levels. Repeated vertices at one level are not additional level changes.

2. **`wasm/bridges.rs` — `flat_spans`**
   - Keep one owner of crossing eligibility, including shared ends, junctions’ own crossings, fractional levels and crossed ramps.
   - Collect the eligible crossings for the requested levels from one intersection walk. Keep the single-level use for checking a proposed line and for flyover legs.
   - Do not manufacture a flat height profile for detection. The existing fitted heights distinguish a crossing already cleared from one needing a ramp.

3. **`wasm/flyover.rs` — `ramp_leg`**
   - Adapt its two calls to the shared crossing reader. Keep its existing single-level search and final clearance check.
   - Leave `early_ramp`, `plan_flyover` and `lay_flyover` alone. They consume the route already laid.

4. **`docs/track-and-service.md` — Ramping over track**
   - Replace T-8221’s straight-route and middle-corner qualification with the whole-route rule.
   - Suggested sentence, 24 words: “When the ends are one level apart, straight and curved routes change level once wherever one ramp clears the track and water, either way.”
   - Keep the paragraph describing selected levels and the existing placement choices.

## Readers, from a search

Under `.tw-trees/t8221/trainworld/sim/src/track/`. References are to the working tree inspected during this review.

| Thing and owner | Readers |
|---|---|
| End levels and fitted drawing — `route_op_as` | `wasm/route.rs:1020–1022,1036–1039,1056,1079–1081,1098,1163` |
| Automatic lead-ins — `end_leads` | `wasm/stroke_fit.rs:37–56,70–72`; `wasm/stroke.rs:661,737–738,811,822,862` |
| Drawing’s height profile — `geom::vertical` | `geom.rs:347–355,759–789`; `net/store.rs:7–8,40–44`; `heights.rs:135–141` |
| Which level needs clearing — `ramped` | `wasm/bridges.rs:138`; `wasm/route.rs:1081` |
| Route shaping — `shaped` | `wasm/route.rs:1056,1098,1163` |
| Crossing eligibility — `flat_spans` | `wasm/bridges.rs:176,217`; `wasm/draw.rs:12` re-export; `wasm/flyover.rs:141,162` |
| Intersection walk — `crossed` | `wasm/bridges.rs:260,431` |
| Crossing padding — `station_room` | `wasm/bridges.rs:198` |
| Span placement — `bridge::over` | `wasm/bridges.rs:19,101,209`; `wasm/flyover.rs:160`; `wasm/bridge_tests.rs:287` |
| Which bridge ends are already raised — `ends_up` | `bridge.rs:77` |
| Ramp attempt and trial — `route_op_ramped` | `wasm/route.rs:261,275,292,294,885–910` |
| Fitted line divided into pieces — `stroke_pieces` | `wasm/route.rs:1121,1177`; `wasm/stroke.rs:88–97,110–115` |
| Preview and purchase — `route_op_placed` | `wasm/beside.rs:263–273`; `wasm/draw.rs:330,353,751,760,763` |

`route_op` also has direct readers at `wasm/stations.rs:669`, `wasm/spread_tests.rs:4130` and `wasm/turns_tests.rs:276`. Its interface stays unchanged.

## Deletes

- Delete the middle-corner level selection and its dependence on vertex count.
- Delete the first-matching-level-in-drawing-order decision.
- Delete the straight-route qualification from the detailed documentation.
- Keep one crossing reader, with no separate curved-route implementation.
- No saved model is replaced. Existing laid ramps load unchanged. No conversion or follow-up deletion.

## Edit time

**Edit time risk to settle in this landing.** `station_room` currently walks every node for each crossing (`wasm/bridges.rs:454–469`). Finding previously missed crossings can make that existing expense more frequent.

- Use the existing spatial grid for nearby platform candidates, including stations anchored on pieces and at their ends. Keep the exact distance and platform-length calculation.
- The existing pattern is `net/spread/lanes.rs:29–48`, with `cross.rs:278–299` owning the box query and its small-grid behaviour. Do not import its station-facing filter.
- Keep the existing early exits and one grid intersection walk for initial crossing detection. No new trial, per-stop, per-pair or per-line world scan.
- Stop if the local station lookup cannot preserve the existing station-padding rows. Do not introduce a station cache or a second station model.

Stops and waypoints are unchanged. No post-edit pricing step is added.

## Derived state

None. The fitted profile, crossings and candidate spans live only during the drawing. The resulting `Line` supplies the preview, construction and stored ramps. No refresh or invalidation work.

## Tests and fixture

Extend `t8221_flyovers_go_to_the_branchs_level`, already called by `t3092_flyover_lays_two_one_way_legs` (`wasm/flyover_tests.rs:121,182,187`). R11 already names that test (`docs/track-rules.md:72`). No additional unnamed track test.

Copy its world, double-track, drawing and ramp-reading helpers (`wasm/flyover_tests.rs:187–235`) and the shared helpers in `wasm/tests/util.rs:166,191,201`.

- A branch from a −1 main to open ground, with a ground double beyond the bend. Both drawing directions give one ramp and no flat crossing.
- A curve between mains at 0 and −1, with both lead-ins. Reverse the drawing and compare the physical ramp and crossing levels after reversing the measurement.
- Repeat above ground and with a player-clicked bend. Verify the preview’s heights and price agree with the laid drawing.
- Crossings at both levels must produce the same result in either direction. Preserve T-8221’s separate-span case when a continuous span cannot clear both.
- Preserve T-8221’s river, nested station padding, straight-route, two-double and flyover-leg rows. Include a platform anchored midway along a piece for the local station lookup.
- Preserve equal-level ends, explicit intermediate level changes and switch-off behaviour.

**Stop:** If either reported shape does not reproduce in two runs, stop and report the shape needed. Any changed existing expectation outside the missing curved-route clearance stops the build for review. No numeric performance threshold.

## Production files

- `sim/src/track/wasm/bridges.rs#ramped#flat_spans#station_room`
- `sim/src/track/wasm/flyover.rs#ramp_leg`
- `sim/src/track/wasm/flyover_tests.rs#t8221_flyovers_go_to_the_branchs_level`
- `docs/track-and-service.md`
- `changelog/next.json` — through the changelog tool

## Done command and budget

**Trip figures, sim** (`trainworld/CLAUDE.md:121`). Full Rust tests because crossing choices can affect routes and capacity. No benchmark, game check, figure diff, WASM build or app change. The ramp switch is already on by default.

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/changelog.py add "Curved track changes level once across other track whichever way you draw it" --area track --fix --task T-8237 --by t8237`
- **Done:** `node trainworld/checks/gates.mjs --change fix`

All three commands returned allowed for Gemini and Claude through `worker_allowlist.verdict` for `t8237`. The standalone checker could not discover a writable temporary directory in this read-only session, so I supplied the existing TEMP path in memory to its verdict function.

No existing game checks are scheduled. No tests were run during planning. Master’s failure is supported by the code and Opus’s review, not an independently executed reproduction.

## Estimate and remaining uncertainty

T-7912 took 51.8 minutes for a small bridge-placement change. T-8186 took 144.7 minutes for a much wider ramp-clearance change (`trainworld/notes/landings.jsonl:1841,2117`, `trainworld/notes/agent-tokens.jsonl:4344,4649`).

**75–85 minutes, Gemini Neon.** One landing. The main uncertainty is preserving every station candidate with the local lookup. The height model itself needs no new system.

VERDICT: simplest

## After the check (orchestrator, 12-29)

PASS WITH FIXES (`T-8237-check.md`): `station_room` reads `net.stops_cut_on(f)` with the edge's two ends, not `platforms_on`, and falls back to all nodes when `in_box` gives None. The changelog item is raw lowercase text. Built by Astra with an Opus review (it changes track laying), after T-8221.
