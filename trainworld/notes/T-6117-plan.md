# T-6117 plan: side-by-side lines keep one order along a stretch

Written against master 10e2c391b (T-6077, T-6078 and T-6104 in). Her save `Downloads/trainsworld-helsinki-day-105.save`
was loaded on a private Vite (6177) and the bands worked out in the page from the client's rows; shots in
`artifacts/trainworld/review/t6117/` (`kaupmehe-z13.5.png`, `kaupmehe-z15.png`: master still swaps them).

## The fault (seen, not guessed)
Her "yellow" is Line 20 (id 25, a shuttle Kaupmehe to Maakri), "teal" Line 19 (id 24). Line 24 runs out on single
piece 540 and back on double 538 (both nodes 643 to 644); 25 runs 538 both ways. Every edge's order, a to b (all run
west to east): 535 [24,25], **538 [25,24]**, 539, 544, 536, 545 [24,25].

On 538 line 24 is there only on its return run (`BACK_KEY`), running west. The pair never parts, so `compare` falls to
"the lower id on the left of the lead line's travel", and the lead's travel there is west: 24 goes south. On every other
edge its run 0 is the one read, east: 24 goes north. The order flips for 115 m and the 250 m eases on either side blend
it into the back-and-forth she saw at medium and far zoom (close in, lines draw on their own tracks, so it is gone).

Not this save but the same fault: her pink and blue with identical paths (Toompuiestee, built after the save) run out on
one track and back on the other. On the return track the tie reads the lead's return travel, so the lower id swaps
sides; where both tracks are one ribbon its list is a palindrome ([L,H | H,L]), `placeAt` keeps each line's first slot,
and the ribbon's frame (`cw` in `ribbonAt`: the lead's way on the member with the lowest edge id) flips with how the
pieces happen to be numbered. The save has the same shape: Lines 40/41 (ids 43, 44, identical stops), 11/12 (16, 17)
and 26/27 (30, 32): five edges in all, each a return-run edge where the pair's side flips.

T-6104 changed only the eases (`sweepKnots`), not the order; master does it too (the shots above are master).

## Simplest model and invariant
- **Invariant: wherever `lineBands` reads which way a line goes to decide left and right, it reads the line's outbound
  way: entries of its return leg count as turned.** That is the pair rule's lead (which way is "ahead", and the
  never-parting tie), the network-wide track pairs' sums (`dirOn`), the ribbon's track order (`networkOrder`'s `sg`, via
  `dirOn`) and the ribbon's frame (`cw`). A stretch then has one frame whichever of a line's runs or tracks is read there
  and however its pieces are numbered, so a pair's order changes only where their routes part.
- **Stored once, on the run:** run 1 (`key >= BACK_KEY`) is all return leg, so the common case needs no new state (the
  key already says it, and every kept memo already compares keys). A chained run (T-5464, balloon or loop terminal)
  carries the range of its entries that retrace its outbound part: from the first entry of its return part that leaves
  a node its outbound part passed before the join (the stem back), not the loop's far half, whose trains still go the
  same way round. Run 0's own entries are never turned (a circle line keeps its way).
- **Why nothing simpler:** a ground frame (say, eastward heading) flips mid-curve; choosing the ribbon's `c` better fixes
  only ribbons, not an edge alone like 538; turning every entry of a chained run's return part would put a flip at the
  loop station of two balloon lines sharing a loop. The tie itself has to read some way along the track, and the line's
  outbound way is the only one that runs on unbroken along a stretch.
- **Checked in the page** (her save, `lineBands` with only `toB`, `dirOn` and `cw` turned for `BACK_KEY` runs): 5 of
  107 edge orders change, exactly the five flipped edges; after it each of the four pairs is on one side on every edge
  it shares (e.g. 24/25: 535 L, 539 L, 544 L, 536 L, 545 L, 538 return L; before, 538 R).

## Places that change
- `app/src/map/bandRuns.ts#expandRuns`, `BandRun`: a chained run gets its retrace range (absent elsewhere). One helper
  here, the run's outbound way at entry k (+1 a to b, -1), used by every reader below; nothing else tests
  `key >= BACK_KEY` for a way.
- `app/src/map/lineBands.ts#bands`:
  - `compare`: `toB` from the helper (so "ahead" and the id tie are the lead's outbound way). `part` keeps walking each
    path its own way (its `fx`, `fy` are about walking, not left and right).
  - `dirOn`: the helper (feeds `pairSums` and `networkOrder`).
  - `ribbonAt`: `cw` from the helper.
  - `record`: the per-line direction bits (`dirBits`, `dirs`) become outbound-way bits, so a line whose way flips with
    no path change (run 0 to run 1 on an edge, the same direction) still marks the edge changed.
- From the Neon plan check (notes/T-6117-check.md, PASS WITH FIXES), all three part of this landing:
  - `walkNow`'s two call sites in `bands` (`walk1`/`walk2`, about lineBands.ts:690 and :719) hard-code `fx = true` for
    n1 and `fx = false` for n2. Once `toB` reads the outbound way, a return-leg lead walks backwards first: compute
    `fx` from the lead's outbound way at `ki`, and `fy = ((was.paths[j][kj] & 1) === (was.paths[i][ki] & 1)) === fx`.
  - A chained run with `first === false` (`bp > pb`, bandRuns.ts:42) puts `back` before `l.path`, so its retraced stem is
    a prefix of `back`, not a suffix: the retrace range handles both orders.
  - `record`'s `f.dirs![i]` compare for `v.length > 30` (about lineBands.ts:847) uses the outbound-way bit too.
- `app/src/map/lineBands.ts#sameBandRun`, `#sameOrderLines`, and the kept-order `from` mapping in `bands` (the line
  with "a line whose tracks or run key changed has its pairs walked again"): also compare the retrace range.
- Docs: `docs/ui-map.md` "Order on each edge" ("looking ahead in the lower-numbered line's direction ... on the left of
  that line's travel") and "Its tracks' order" ("in the lower numbered line's travel", "of its own travel"): its
  outbound way, its return leg turned. `lineBands.ts` header comment the same. No track-rules row (drawing only).

## Every reader (grep)
- `lineBands.ts:551` `part` fx/fy: walk direction, unchanged. `:596` `compare` toB: changes. `:603` tie: reads toB.
- `lineBands.ts:788-791` `dirOn`: changes; read at `:809` (`pairSums`) and `:1050` (`networkOrder` sg).
- `lineBands.ts:1021-1022` `ribbonAt` lead and `cw`: changes; `:1024` sig and `:1035` codes read cw.
- `lineBands.ts:843, 864, 869` `record` dir bits: change. `:114` `sameBandRun` (read by `patchOn` `:186-187`), `:466`
  `sameOrderLines`, `:671` `from` mapping: add the range.
- `bandRuns.ts:12` `BandRun` (built only in `expandRuns`, `:35-45`; read only in lineBands.ts).
- Downstream, unchanged: `ribbonSlots.ts:255` `placeAt` (one slot per line, its first in the shape's frame: stable once
  the frame is), `ribbonSlots.ts:270` `valAt` (shape flip), `checks/t1799-bands.mjs:75-77` (`rule`, `order`).
- Owner: `bands` in lineBands.ts owns every left/right; `expandRuns` owns which entries are a return leg.
- Another copy of the pairwise rule lives in `app/src/diagram/layout.ts#order` (the schematic, its own chains): not
  changed here; named for the code health review.

## Deletes
None.

## What the player will see
Lines that share track keep one order along the stretch they share, at every zoom. Out of Kaupmehe, Line 19 stays on
the side of its own track and Line 20 on the other, with no back and forth; two lines with the same stops that run out
on one track and back on the other no longer swap sides piece by piece. Lines still cross where their routes really
part or meet. On her save: Lines 19/20 at Kaupmehe, 40/41 at Harkumetsa tee, 11/12 and 26/27 change, nothing else.

## Edit time
None added: the helper is a key test and, for a chained run, a range test. The range is worked out in `expandRuns` only
when a chained run is (re)made (its WeakMap keeps it), from that run's own path and a node set: no whole-world scan, no
cache skipped. Kept orders and ribbons stay kept unless a line's run or way changed.

## Derived state
The chained run's retrace range, derived from its own path in `expandRuns` and kept with it (`chained` WeakMap); it
must enter `sameBandRun`, `sameOrderLines` and the `from` mapping, or a kept order reads a stale tie. `t4153-net`'s
whole-against-kept compare catches a miss.

## Production files
- `trainworld/app/src/map/bandRuns.ts#expandRuns`
- `trainworld/app/src/map/lineBands.ts#bands#sameBandRun#sameOrderLines`
- `trainworld/docs/ui-map.md`

## Done command and tests
- `app/src/map/ribbonSlots.test.ts` (shapes from her save; the helpers `net`, `run`):
  - Fixture 8, Kaupmehe: double W-J (1), between J and Q a double (2) and a single (3) on the same two nodes, double
    Q-Z (4). Line 1 out on 1, 3, 4 and back on 4, 2, 1; line 2 on 1, 2, 4 both ways. Must show: `order` puts line 1
    on the same side on 1, 2 and 4, and clear of eases line 1's band is on that side of line 2's all along.
  - Fixture 9, same stops out and back (her Toompuiestee shape, Lines 40/41): two single tracks 4 m apart from J to Q,
    one ribbon, each cut once in the middle and numbered so the north track's piece is lower on one half and the south
    track's on the other; lines 1 and 2 out on the north, back on the south. Must show: each line keeps one ground side
    and one slot on all four pieces.
  - Fixture 10, a balloon (chained run) with a separate-track stem and two lines on it: the stem keeps one order, and
    the loop keeps one order past its loop station.
  - Write them first: 8 and 9 must fail on master at the swapped edge before any code change (stop rule: if either
    passes on master, stop and report, the fault is elsewhere).
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`, `npm run check --prefix trainworld/app`.
- `node trainworld/checks/t4153-net.mjs 2 12 nyc --traffic` and the same on her save (copy it into the tree's scratch;
  `<file.save>` is laid as nyc's): PASS, as master passes them.
- Game: 1 run on her save, Kaupmehe at z13.5 and z15 beside `artifacts/trainworld/review/t6117/kaupmehe-z15.png`.
- `node trainworld/checks/gates.mjs --change fix`.
- Orchestrator: add her save to docs/test-scenes.md "Her saves" (Kaupmehe, T-6117). Changelog: one item, schematic
  area, `--fix` ("Lines sharing track no longer swap sides back and forth zoomed out").

## Estimate and builder
About 60 minutes: T-6066 (a lineBands-area fix of 60 added and 42 removed lines) took 24 minutes of Opus; this is a
similar edit plus three fixtures and two t4153-net runs. Builder: **Claude Opus**: it is drawing order, not track
work, and the risk is quiet (a missed compare in the T-4153 kept orders draws a stale side with no error in a game run).

VERDICT: simplest
