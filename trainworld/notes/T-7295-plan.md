# T-7295 plan: her Warsaw save opens with an I5 drawn gap on Line 1

Rewrite 2 follows notes/T-7295-diagnosis2.md (the first plan's bucket-edge premise was disproved by its build run).

Written against master 89b38b872 from diagnosis 2 and a read of `lineSlots` (app/src/map/ribbonSlots.ts). Nothing here
was run. Paths are under `trainworld/app/src/` unless they say otherwise. Build tree: `t7295` (no code changes in it yet).

## What is wrong
- The check that fires: `drawnJoinBreaks` "drawn gap", 3.60 px at z12, Line 1 (id 4), pieces 449 -> 449, a pair.
- Two strokes meet 0.0133 m apart: k=92, a one-track stroke starting 5.05 m into piece 449 (end key `p449:10`), and
  k=177, a `LINE_PAIR` stroke whose host is the 5.05 m crossover piece 791. k=177 carries the folded 449 row's ends as
  `rowEnds` (`planOf`), so one of its points sits exactly on k=92's start. Its end, though, is at node 818, key `n818`.
- `lineSlots` only tests ends with the same key for `near`, so the two are never tested. Each is a lone chain end that keeps
  its own ribbon's slot: 0.001 px against -3.599 px at z12. With packing off the miss shows nothing (one slot per line).
- The key lets an end be at one kind of place. k=177's end is at two at once: a node of its host piece, and an
  interior point of another piece (through `rowEnds`, which are bare points with no piece id).

## Simplest model and invariant
- **Invariant:** two live stroke ends of one line are in one joint exactly when some point of one (its rails, its
  `rowEnds`, its drawn origin) is within `JOINT_M` (0.5 m) of some point of the other. Nothing else decides it.
- **Model: join by position, with no key.** The key was a coarse first sort in front of `near`; it could only ever
  lose joins (this one, and the first plan's bucket edge), never find one `near` would not. Replace it with a position
  index over the ends' points that returns every end that might be near (`ShapeGrid`, map/shapeGrid.ts, already used
  for the same job in facilityPlace.ts), and let `near` decide as now.
- **Why not one rule for which key an end gets:** no single key fits an end that is at a node of its host and inside
  another piece. A multi-key end would need the piece and share of every `rowEnds` point (they carry neither), and an
  interior key still rounds to buckets with edges. A key built from position is a grid cell, which has edges unless
  neighbours are searched: that is the grid. Joining by row order (`consecutiveRows`) would be a second join mechanism
  beside the geometric one, which branches and nodes still need.
- **What changes beyond this bug:** joins become a superset of today's (same test, fewer pairs skipped). The new joins
  are ends of one line within 0.5 m that sat under different keys: this crossover case, interior ends either side of a
  0.5 m bucket edge, and ends at two different nodes within 0.5 m of each other. All three are the same place on screen.
  Ends of one stroke are still tested against each other, as today (a ring piece's two ends join into a loop; a stroke
  under 0.5 m already could join itself inside one bucket).
- **Track rules:** rows added 0, removed 0. R39 ("a line's touching strokes slide into one band") already says this;
  the change makes the code match it. docs/ui-map.md says "a shared node joins strokes" and "at a node, or at one place
  on a piece": both are reworded to "where their rails meet within 0.5 m" (no rule added, the node clause goes).

## Steps
1. **Fix, in `lineSlots`.** Drop the key and `candidates`. While building `points` and `origins`, add each live end to
   a `ShapeGrid` by its points' box. Cell side: a few times `JOINT_M` times the largest `kAtY` among the line's points
   (so any near pair is found whatever the latitude). Then for each end x in ascending order, take the ends y < x the
   grid returns for x's points' box grown by that radius, in ascending order, and run the existing union step on them
   unchanged (`jointAt`, `joints`, the `near` test over both ends' points). Ascending order keeps today's joint ids (each
   joint is named by its highest end), so the pins, `pinFor` and `chain` code reads them as now.
2. **Delete the `ends` input.** The key was its only use: `ribbonSlots`' `ends` parameter, `context`'s `ends`, and the
   argument at every caller (networkLines.ts and the ribbonSlots.test.ts calls).
3. **Comments and doc.** `JOINT_M`'s comment says "along one piece" and the joints comment says "a node, or one place on
   a piece": both become "this close anywhere". docs/ui-map.md, the two sentences above.
4. **Test** (ribbonSlots.test.ts, one new block after the two T-7090 blocks, copying the second one's net, rails and
   `lineBands` call). The real shape: piece 1, nodes 0 -> 1, 400 m; piece 2, a crossover from node 0 to node 2, about
   5 m, node 2 a centimetre off the point 5 m along piece 1. Line 1: a pair stroke on piece 2 (tracks 0 and 1) whose
   `rowEnds` hold the folded row on piece 1 (0 to 5 m), then a one-track stroke on piece 1 from 5 m to its end. A second
   line shares piece 2 so the pair has a two-line ribbon. It must show: the pair's last knot and the single's first knot
   have the same slot value `v` and metres `m` (within `TOL`, `m` offset by the origins as in the T-7090 blocks). Run on
   master first: it must fail there, then pass. The `check` flag (kept against whole passes) must stay clean.
5. **Game run.** On the builder's own Vite, `node trainworld/checks/play.mjs start
   C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-382.save --port <its port>`, `wait.final()`:
   no I5 banner. One screenshot of Line 1 at [20.92429, 52.20924], z12, before and after, in
   artifacts/trainworld/scratch/t7295/. If the banner is still there, stop and report the stroke ends it names.

## Readers, from a search (one owner: `lineSlots`, ribbonSlots.ts)
- `JOINT_M`: ribbonSlots.ts:17 (definition), :616 (the key, goes), :641 (`near`, stays).
- `candidates`: ribbonSlots.ts:611, :617, :642. Nothing outside `lineSlots`. All go.
- `c.ends` / `ends`: ribbonSlots.ts:110 (parameter), :168, :182 (`context` calls), :281 (`context`), :535 (returned),
  :615 (the only read, goes). Callers: networkLines.ts:1244; ribbonSlots.test.ts:82, :347, :924, :984, :1061, :1085,
  :1115, :1165, :1202, :1228.
- `near`: ribbonSlots.ts:641, :647 (union), :665 (pins). Unchanged.
- `jointAt` / `keyAt` / `joints`: ribbonSlots.ts:640, :646, :648, :653, :655, :665, :689, :694-696, :890. They read joint
  ids, not keys; ids keep today's naming (highest end), so none changes.
- `ShapeGrid`: shapeGrid.ts:4; facilityPlace.ts (its only user today). Used as is.
- `rowEnds`: networkLines.ts:1223 (written in `planOf`); ribbonSlots.ts:89-104 (cache compare), :636 (points). Unchanged.
- The checker: drawnJoins.ts with `consecutiveRows` (workers/railPolylines.ts); reads stroke ends and band values only.

## Deletes
- The candidate key (node key `n<node>`, interior bucket key `p<piece>:<round(m / JOINT_M)>`) and the `candidates` map.
- The `ends` parameter of `ribbonSlots` and `context`, and its argument at every caller. No fallback or second path.

## What the player will see
Line 1 near the west of her Warsaw network no longer steps sideways by about one line width where it comes off the
crossover onto piece 449, at low zoom; the red I5 banner is gone on 8800. Anywhere else a line's strokes met within
0.5 m without sharing a node or bucket, the line now eases across instead of jumping. No new text.

## Not asked for
None.

## Edit time and derived state
- **Edit time ok.** Per line: one grid of its ends (two per stroke, a handful of points each) and one box query per end,
  linear in strokes, against today's map plus pairwise tests per key group. Runs only for lines whose strokes moved, as
  now. No whole-world scan, no cache skipped, nothing added per edit or preview.
- **Derived state: none.** Joints are worked out from the plan's strokes on each read, as now.

## Production files
- trainworld/app/src/map/ribbonSlots.ts#lineSlots#ribbonSlots#context#JOINT_M
- trainworld/app/src/map/networkLines.ts (the `ribbonSlots` call only)
- trainworld/app/src/map/ribbonSlots.test.ts (one new top-level block; the `ends` argument dropped at each call)
- trainworld/docs/ui-map.md (the two sentences above)
- trainworld/changelog/next.json (through `tools/changelog.py add`, area schematic, `--fix`): draft "Lines no longer
  jog sideways where they come off a crossover"
- Read only: map/shapeGrid.ts, map/drawnJoins.ts, workers/railPolylines.ts

## Done command and tests
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts` (new block fails on master, passes after;
  every existing block passes unchanged)
- `npm run test:ts --prefix trainworld/app -- src/map/drawnJoins.test.ts`
- `npm run check --prefix trainworld/app`
- the game run in step 5 (budget row "App logic": typecheck + 1 game run; no benchmarks)
- `node trainworld/checks/gates.mjs --change fix`
- Fixture: the second T-7090 block in ribbonSlots.test.ts (a cross-piece pair with `rowEnds`). Shape from her day-382
  save: pieces 449 and 791, nodes 484 and 818.
- Stop rule: if an existing ribbonSlots block changes result, stop and report which and by how much; a new join there
  is either a real missed joint (say which) or a case this plan did not foresee.

## Size
About 35-45 min for Gemini Neon (track work): fix 10, delete `ends` 5, test 10-15, game run and report 10. Nearest
landing: T-7090, also a joint fix in `lineSlots` with one test, 22 min from launch to landing, +33 -9 lines
(launches.jsonl:1674, landings.jsonl:1185). No diagnosis dump this time: diagnosis 2 already printed the two ends.

VERDICT: simplest
