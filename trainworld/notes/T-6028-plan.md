**Amended at landing (orchestrator 12-10 ~01:05):** the two edge previews share one `draw::preview_reshaped` instead of
the same step written twice; a busway's corner spot uses offset 0, since busways are drawn on their centre line.

# T-6028 plan: reshape squares sit where the sim draws the piece

Split from T-5859 (notes/T-5859.md "centerOffsetM stays"; landing f2c710229). Written against master 079f62eae. Paths are
under `trainworld/sim/src/track/` unless they start with `app/` or `checks/`. Nothing here was run.

**Files under sim/src/track/ change: yes.** drawn.rs, wasm.rs, wasm/edits.rs, wasm/move_plan.rs, wasm/draw.rs (one
clear), and seven test files (lane_preview_tests.rs, t1898_tests.rs, move_plan_tests.rs, tests/blueprint_tests.rs,
tests/drag_tests.rs, tests/quad_tests.rs, tests/stroke_tests.rs). An open track tree touching these must land first
or rebase; by committed branches only, none of t5861, t5900, t5978, t6021, t6031, fd5984 touches them (t5900 touches
app/workers/clockClient.ts). Uncommitted work in the trees was not looked at.

## Simplest model and invariant

- **Store once:** the sim already owns where every track is drawn (`drawn.rs` `track_off_at`, R4, R37). A reshape
  square is the corner of the piece's drawn middle: the PI moved by the middle of its drawn tracks at that corner, along
  the corner's mitre. The sim works this out once per corner and sends it beside the PI; the app only places it.
- **Invariant (I-6028):** every reshape square the app shows sits at a spot the sim sent for that corner (`edge_pis`, or
  the latest reshape preview's answer during a drag), except the square being dragged, which stays where the pointer
  holds it. No app code adds an offset to a centre line.
- **Why nothing simpler works:**
  - Snapping the square to the app's drawn rails fails: a PI is not on any rail (it is where the legs meet), and the
    dragged square would jump off the pointer (T-5859's finding).
  - Keeping the app's mitre with the sim's offsets is the same arithmetic in the wrong owner, and it reads the body
    offset only, so a corner inside a station's spread or an eased end is placed off the drawn track today.
  - The sim already sends the PI and its curve middle per corner, so one more pair per corner is the smallest addition.

## Changes

- **drawn.rs, new `Network::corner_spots(e, verts, fit)`** (pack x, y per interior vertex of the control polygon
  `verts`, whose fit is `fit`):
  - Corner k's chainage is `fit.vert_s[k]` taken as a share of `fit.len` times the piece's own `edge_len` (the same
    number when the network holds this shape; on a planned edge read from the laid network, the same share of the laid
    piece).
  - Where `fit.len` is not above 0 the chainage is 0 (no division by zero, no NaN spot).
  - Its centre offset is the middle of the lowest and highest of `slot_offs_at(e, s)` (0 when the piece has no tracks).
  - The spot is the PI plus that offset times `k_at(y)` along the mitre `(n0 + n1) / (1 + n0·n1)` of the two legs' left
    normals, the left normal as `track_pos_at` uses it (offsets positive to the left looking a to b). The mitre is
    capped at length 4; the spot is the PI itself where a leg is shorter than 1e-9 m or `1 + n0·n1` is at most 1e-3
    (the old `piLocal`'s limits, which go with it).
  - Doc comment names I-6028 and R37.
- **wasm/edits.rs `edge_pis`:** each PI gains two numbers after the curve middle: its spot x, y from `corner_spots`
  with the `verts` and `f` it already builds (planned PIs and nodes included). Stride 8 becomes 10, named once as a pub
  const `EDGE_PI_N` beside it; the doc comment lists the new fields.
- **wasm/edits.rs `preview_edge` and wasm/move_plan.rs `preview_edge_plan`:** the `trial_drawn` draw closure also
  returns `corner_spots(id, &r.verts, &net.fit_edge(id, &r.verts))` on the trial network, after
  `preview_route_pieces` (which builds that network's spread index, so no second build). Stored in a new
  `TrackApi.preview_corners` field (wasm.rs, beside `preview_ramps`, initialised empty), read by a new
  `preview_corners()` getter beside `preview_ramp_labels`. Cleared wherever `preview_ramps` is cleared (draw.rs
  `preview_route`, edits.rs `preview_edge`, move_plan.rs `preview_edge_plan`). Empty after a refusal that returns early.
- **app/src/workers/clock.worker.ts** (the preview answer at :801-855): for an edge preview (`msg.kind !== "preview"`),
  send `a.preview_corners()` as `corners` in **pack metres, unconverted** (no `packLocal`).
- **app/src/workers/protocolState.ts** preview message: `corners?: Float64Array`, x, y pack metres per PI.
  **app/src/workers/clockClient.ts** :1354 passes `corners` through to `PreviewAnswer` as is.
  - Route chosen (Neon check item 5): pack metres, so `corners` is not anchor-relative and needs no `toCurrentAnchor`
    rebasing (clockClient.ts:423-429 handles only stride 4 and 3). edgeEdit.ts converts them with `this.local()`, the
    same path as `edge_pis`' `sx, sy`, so both sources of a square's spot share one unit and one conversion. The
    other route (local units plus a stride-2 case in `toCurrentAnchor`) adds a branch there for one reader.
- **app/src/map/edgeEdit.ts:**
  - `EdgePi` gains `sx, sy` (the drawn spot, pack metres); `parseEdgePis` reads stride 10.
  - `onDown` also keeps the grab offset from the spot (`sx - down.x`, `sy - down.y`); `onMove` sets the dragged PI's
    `sx, sy` to the pointer plus that offset, beside the existing raw `x, y` update. So the dragged square never leaves
    the pointer, and between letting go and the reload it stays put.
  - `place()`: square i sits at `this.local()` of the latest preview answer's `corners[i]` while dragging (when it has
    one per PI and i is not the dragged one), else at `this.local()` of its own `sx, sy`. The refused-drag tag uses the dragged square's spot.
  - `piLocal` goes, and with it the `centerOffsetM`, `kAtY` and `plannedNodeLocal` imports.
- **app/src/map/trackStrokes.ts:** `centerOffsetM` goes (its only reader was `piLocal`).
- **Stride readers** (all from the search below) use `EDGE_PI_N` in Rust, 10 in the two JS readers.
- **docs/track-rules.md R37:** Code adds `drawn.rs` `corner_spots`; Check adds the new test.

## Readers, from a search

- **`centerOffsetM`:** def app/src/map/trackStrokes.ts:418; app/src/map/edgeEdit.ts:23 (import), :135. Owner: goes.
- **`piLocal`:** def edgeEdit.ts:133; :228, :253. Owner: goes; `place()` reads `sx, sy` / `corners`.
- **`plannedNodeLocal`:** edgeEdit.ts:22, :139-140 go; movePlan.ts, nodeDrag.ts, blueprintBox.ts keep it.
- **`edge_pis` layout (owner: wasm/edits.rs `edge_pis`, `EDGE_PI_N`):**
  - per-PI stride: app/src/map/edgeEdit.ts:55; checks/t1898-select.mjs:51 (comment), :55; wasm/t1898_tests.rs:30, :169;
    wasm/move_plan_tests.rs:49; wasm/tests/blueprint_tests.rs:420; wasm/tests/drag_tests.rs:110-111;
    wasm/tests/quad_tests.rs:130; wasm/tests/stroke_tests.rs:19, :25, :258.
  - first PI only, unchanged: t1898-select.mjs:210, :222; t1898_tests.rs:45, :53, :84, :123, :131, :253, :265, :282,
    :294, :297; blueprint_tests.rs:433-463; ramp_speed_tests.rs:181; quad_tests.rs:127, :132; stroke_tests.rs:23, :257;
    drag_tests.rs:292-301; bin/edit_fuzz.rs:494 (calls only).
  - pass-through: app/src/workers/clockQueries.ts:30.
- **Preview answer (owner: clock.worker.ts edge-preview send):** protocolState.ts:777-820, clockClient.ts:180 (type),
  :1354; `toCurrentAnchor` clockClient.ts:423-429 (not given `corners`: pack metres); its only `corners` reader is
  edgeEdit.ts `place()`.
- **`preview_edge` callers** (layout unchanged, the getter is new): clock.worker.ts:529, :803; lane_preview_tests.rs:65,
  :156; move_plan_tests.rs:36; blueprint_tests.rs:426; line_tests.rs:304, :307; quad_tests.rs:205.

## Deletes

symbols: centerOffsetM, piLocal

## What the player will see

Almost nothing. Corner squares on a shifted single or an off-centre multi-track piece sit on its drawn middle as
before. Where a corner lies inside a station's spread or an eased track end, its square now sits on the drawn track
instead of up to a few metres off it. While dragging, the square stays exactly under the pointer, and the squares
either side follow the preview. No new player text, no changelog item (when in doubt, none).

## Edit time

No whole-world scan. `edge_pis` (once per selection refresh) adds, per corner, one `slot_offs_at` (per track: the cached
spread index and the piece's linked ends). Each drag preview adds one `fit_edge` of one piece and the same per corner,
on a trial network whose spread index the drawing just built. Nothing per stop, pair or line, no whole-save work.

## Derived state

None stored. The spots are worked out on each read from the piece as the network holds it. The dragged square's spot is
pointer state for the length of the drag, as the raw PI already is.

## Production files

- sim: drawn.rs, wasm.rs, wasm/edits.rs, wasm/move_plan.rs, wasm/draw.rs
- sim tests: wasm/lane_preview_tests.rs (new test), wasm/t1898_tests.rs, wasm/move_plan_tests.rs,
  wasm/tests/blueprint_tests.rs, wasm/tests/drag_tests.rs, wasm/tests/quad_tests.rs, wasm/tests/stroke_tests.rs
- app: map/edgeEdit.ts, map/trackStrokes.ts, workers/clock.worker.ts, workers/protocolState.ts, workers/clockClient.ts
- checks/t1898-select.mjs (stride only); docs/track-rules.md (R37)

## Done command, test, fixture

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no `--full`: routes and capacity don't move), then
  `agent_cargo.py wasm` before the game run.
- `npm run check --prefix trainworld/app`;
  `node trainworld/checks/gates.mjs --change refactor --deletes trainworld/notes/T-6028-plan.md`.
- **New test, lane_preview_tests.rs `t6028_corner_squares_sit_on_the_drawn_middle`.** That file imports `api_rich as
  api` (no arguments); use it, or import addtrack_tests.rs's `api` under another name. Fixture: a 1-track
  blueprint `add_route` with one corner, then `add_track(&[e], 1)` as wasm/addtrack_tests.rs `t5240...` does (the T-5247
  game run got offsets 4 and 0, centre 2 m). First assert the centre is not 0; if `add_track` recentres, use t5240's
  station layout with the corner well away from the station. It must show:
  1. Each spot lies within 5 cm of both legs of the drawn middle: lines through the midpoint of the outermost tracks'
     `track_pos_at` at two chainages on the straight before the curve, and two after.
  2. `preview_edge(e, pis)`'s `preview_corners()` equals `edge_pis` spots after `set_edge_pis(e, pis)` within 1 cm (R36).
  3. A centred piece: `blueprint_four_track()` (this file) is laid with no PIs, so first `set_edge_pis(main, &[2000.0,
     150.0, 0.0, 0.0])`, assert `edge_pis` has one corner (`len == 1 + EDGE_PI_N`), then every spot equals its PI.
  4. After `construct_all` and `set_edge_pis` on the built offset piece (into the move plan, as move_plan_tests.rs:36-49),
     `edge_pis` spots equal the planned preview's within 1 cm.
- Stop rule: the full `agent_cargo.py test` suite passes as on master in the same run, the new test included.
- **Game run (App logic row):** a new NYC game, draw a 1-track blueprint with a corner, Add a track on one side, select
  it. At z18, screenshot: the square sits on the middle of the two drawn tracks. Drag it 100 m: it stays under the
  pointer and the ghost passes under it; let go: no jump. Look once at a plain double: squares on the PI as before.
- Ask the orchestrator to run checks/t1898-select.mjs at landing (stride edit in a standing check; not run in the tree).

## Estimate and builder

- Similar: T-5859's build run, sim rows plus app drawing, +193/-287 lines, 54 min Opus (agent-tokens.jsonl:1924);
  T-5836 (railHit, +132/-188) about 30 min.
- This one: about 60 sim lines, 40 test lines, 12 one-line stride edits, about 40 app lines changed: **about 60 min,
  Claude Opus** (the brief's call).
- If it runs past 90 min, stop after the sim (`corner_spots`, `edge_pis`, tests green) and hand the app half on as its
  own landing (about 25 min); the stride change and its app reader then land together in that second landing.

## Cousins, not in this task

- `edge_pis`' curve middles (`mx, my`) and the preview's `verts` (curve speed labels) sit on the centre line, not the
  drawn middle. They are labels beside the track, not positions on it; a later task could send them drawn too.
- movePlan.ts `nodeHandleLocal` places a moved node's square at the laid rails' end plus the plan's node move; the
  plan's rails (`MovePlanView.rails`) could give it directly.
- A busway piece: check in the game run that its squares stay on its PIs (networkEdges.ts:613 draws it on the centre
  line); `slot_offs_at` should give a centre of 0 there.

VERDICT: simplest
