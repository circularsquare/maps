# T-6148 plan: a ribbon's order changes only where a track joins or leaves

Written 12-11 against master 388fa82fa, read-only, on top of T-6147 (tree t6147, being reworked: shared middle, T-2141's
pull cap gone, hold only where lines would not fit). Paths are under `trainworld/app/src/map/` unless they start with
`trainworld/`. Her save: `artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save`.
Scripts and outputs: `artifacts/trainworld/scratch/plan6148/` (`flip.mjs`: the save loaded headless with `bands`' working
state left on globalThis by a transform in the script's own bundle; `flip-master.txt`, `scan-master.txt`, `edges.txt`).

## Diagnosis (her save, W 4th St to W Houston St, 488 m)
- **Four tracks all the way, none joins or leaves**: E (e222), C/A (pieces 220, 110, 109, 112), B/D (1112, 1113, 1115) and
  F (2043). F's track lies 1-4 m from C/A's for 400 m and crosses it twice (about -20 m and +50 m). B/D is 10-13 m to the
  other side of C/A, E 8 m on the near side.
- **The order is decided by three pair rules that go round in a circle** (`lineBands.ts#bands`, `rel`, keyed by each
  track's lowest numbered line, summed over the whole network):
  - A/F: mean 3.6 m over 23 samples, under `COINCIDE_M` (6 m), so by number: C/A before F.
  - F/B: 12 m, the ground: F before B/D.
  - A/B: 7.1 m over 374 samples the other way, summed on Central Park West (A and B tracks 8 m apart, 340 samples)
    against 24 samples here: B/D before C/A, opposite to the ground at W 4th St.
  - So `networkOrder`'s Copeland count is a three-way tie (one win each), broken by number: E C A B D F.
- **The flips: a track counted twice.** Within about 50 m of each joint of the C/A and B/D tracks (n1131 at 179 m, n1132 at
  366 m), the walk in `ribbonAt` reaches the track's next piece through F or E, so that track is two candidates. Its
  votes count twice in the tie and the order turns: E B D C A F from 142 to 161 m, E B D F C A from 167 to 218 m, back at
  230 m; E B D C A F again from 331 to 391 m, back at 403 m (`flip-master.txt`, with every pair's decision).
- **The guess, checked**: F does cross C/A twice, within `COINCIDE_M`, and that is one leg of the tie. The crossing itself
  moves nothing (the A/F order is fixed network-wide); what flips the order is the duplicate piece. Without the tie,
  a duplicate is harmless (it ranks next to its twin).
- **0.4.7's leeway** (her 12-11: "if it crosses only for a short distance ... we just draw it as straight"): v0.4.7.2's
  `lineBands.ts` dropped, per line, any ribbon run shorter than `CORRIDOR_MIN_M` (200 m) along its path whose lines
  were in the runs either side (its lines 1678-1696), plus T-2132's hold and T-2140's align. Not lost: T-6079 moved the
  same 200 m rule to `corridors.ts#steadyBeside` (two tracks beside each other under 200 m are not beside), decided once
  per pair of tracks. It misses W 4th St because no track comes or goes there; the order changes with the set of
  pieces, which the 200 m rule does not look at.
- **Whole save** (`flip.mjs ... scan`, every boundary between two samples of one edge): today 103 boundaries turn 239
  line pairs round; 57 pairs turn round and back on one edge, 37 of them within 200 m. With one vote per lowest line
  (below): 77 boundaries, 140 pairs; 11 swap-backs, none within 200 m, 7 within 450 m. W 4th St: one order, E C A B D F,
  from -137 to 428 m.

## Simplest model and invariant
- **Invariant (I-order):** a ribbon's order at a place depends only on which lowest-numbered lines' tracks are there.
  Each counts once, whatever pieces it is drawn on (a track's next piece near a joint, or a line out on one track and back
  on another). So the order changes only where a track joins or leaves, and `steadyBeside` already holds those to
  200 m: 0.4.7's leeway, at 0.4.7's length, with no new mechanism.
- **One candidate per key of the pair rule.** `rel` is keyed by lowest line, so two candidates with the same lowest line
  always have the same wins against the rest; counting them twice can only distort the count. `networkOrder` counts wins
  between groups (distinct lowest lines), one vote per pair of groups, ties by the lower line number as now. Inside a
  group, its tracks go in ground order (`pos`, as they are compared today when lowest lines are equal), then edge id.
- **Why nothing simpler works:**
  - A hold on the order (her "don't swap if they'd swap back quickly", 0.4.7's per-line run drop) repairs the order after
    the fact. It is a second 200 m rule beside `steadyBeside`'s. Done per line, lines disagree (T-2140's reason); done per
    place, it must walk ribbons along tracks across pieces and reach 200 m into the edit memo's dependencies.
  - Dropping a track's own next piece from the walk (`carriesOn`) misses a line out on one track and back on another
    (same lowest line, two tracks, two votes).
  - Breaking the circle (the A/F tie, or the network-wide A/B sum) changes which order she sees, and circles stay
    possible anywhere network-wide rules meet ground that disagrees. Not needed for the flips.

## Changes
- **lineBands.ts#bands, `networkOrder`:** wins over groups (`lo` distinct), one decision per group pair: `relOf` of the two
  lowest lines with the lower line's sign `sg`, else the groups' mean `pos` (`COINCIDE_M`, then the sign rule, as now).
  Members sorted by group rank, then `pos` across the frame, then edge id. `shapeOf` unchanged (it reads the sorted list).
  Update `networkOrder`'s and `shapeOf`'s doc comments (one vote per lowest line).
- **ribbonSlots.test.ts**, new shape 14, "W 4th St (her day-506 save)", modelled on shape 9 (Toompuiestee: tracks cut
  once). Lines 1 and 2 (A, C) on track CA at y 0; 3 (E) at y +8; 4 and 5 (B, D) at y -12; 6 (F) at y -2. All run 0 to
  1000 m east. CA is cut at 400 m and B/D at 600 m (two pieces each, path of both). Elsewhere, 5 km off, a stretch
  2000 m long where an A-only track (line 1) has a B-only track (line 4) 8 m north (her Central Park West). That makes the
  same circle: A/F under 6 m, F/B the ground, A/B from the long stretch.
  - Assert: at every sample of every W 4th track, the ribbon's lines (`read.at`, `read.ids`, each once, turned by the
    flip bit into north-to-south) are one sequence.
  - Run on master first: it must fail near 400 m and 600 m, like her save's 142-218 m. If it does not, stop and report
    what the walk links there.
  - `checkAll` and shapes 1-13 must still pass.
- **trainworld/docs/ui-map.md**, side-by-side paragraph: "the ribbon's order is by how many of the others each track is
  left of" becomes: by how many of the others each track's lowest numbered line is left of, the tracks sharing a lowest
  numbered line counted once (a track's next piece near a joint, a line out on one track and back on another) and in
  their order on the ground. **trainworld/DECISIONS.md**, map look: one vote per lowest line, and why (her W 4th St).

## Readers, from a search (owner: lineBands.ts#bands)
- `networkOrder`: lineBands.ts:1056 (def), :1093 (`shapeOf`, only caller).
- `shapeOf` -> `addShape` (lineBands.ts:284) -> shape pool `ids`/`edges`, read through `RibbonRead.ids`/`.edges`
  (lineBands.ts:1104): ribbonSlots.ts:241 (`placeAt`: slot = position in `ids`), ribbonSlots.test.ts:204. Format
  unchanged; only the order inside a shape changes where groups repeat.
- `relOf` / `relReads` (lineBands.ts:824, :1035-1037): still read once per group pair, so a shape keeps every rule it
  depends on (`holds`, :958).
- Not touched: `LineBands.order` (each edge's own lines, the pairwise line rule, :754-760) and `rel`'s sums (:806-821).

## Deletes
- Nothing. `networkOrder`'s per-candidate loop is replaced by the per-group one.

## What the player will see
Between W 4th St and W Houston St the blue and orange lines stop weaving: one order all the way, E, C, A, B, D, F. B, D
and F are all orange, so F sitting beside B and D (its track is beside C and A) reads as one orange group. The same holds
everywhere a third track runs beside a track that changes pieces (37 short weaves on her save). No new controls or text.
Changelog: one fix item, "Lines drawn side by side no longer swap and swap back where a track changes pieces" (`--fix`,
map area).

## Edit time and derived state
- **Edit time:** no whole-world scan. `networkOrder` runs once per new shape signature, as now, over at most 64
  candidates; grouping makes it O(groups²) instead of O(tracks²). No cache skipped.
- **Derived state:** none new. Shapes stay keyed and kept as today.

## Production files
- `trainworld/app/src/map/lineBands.ts#bands` (`networkOrder`, the doc comment of `shapeOf`)
- `trainworld/app/src/map/ribbonSlots.test.ts#*`
- `trainworld/docs/ui-map.md`, `trainworld/DECISIONS.md`
- **Overlap with t6147:** lineBands.ts (its `addDep`, `newDepPool`, `ribbonAt`, `place`), ribbonSlots.ts, the same test
  file. No shared function; land after T-6147 and rebase the test file.

## Done command and tests
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts` (on master first: shape 14 must fail), then
  `src/map/corridors.test.ts`.
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/t4153-net.mjs 2 12 artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save --traffic`
- Her save, before and after, from the tree root: `node artifacts/trainworld/scratch/plan6148/flip.mjs <tree> <save>
  "^W 4th St" "W Houston" > w4.txt` (one order from -137 to 428 m) and the same with `scan` at the end (the "actual"
  swap-backs within 200 m must be 0; master has 37).
- One game run: `node trainworld/checks/t2222-band-sweep.mjs http://localhost:<port>/ --line`.
- `node trainworld/checks/gates.mjs --change fix`. Budget row: App logic. One before/after sheet of W 4th St at zoom 14,
  15.5 and 17, as `artifacts/trainworld/review/t6147-w4th.png`.

## Estimate and builder
- Similar: T-6117 (lineBands order plus a test shape, 68+/33- lines) 11 min to build; T-6104 7 min. This is about 40
  lines of code, a test shape and two doc lines: **30-40 min, one landing.**
- **Builder: Claude Sonnet.** The rule, the fixture and the expected failure are written out; the check is a test and a
  count. Move it up to Opus if shape 14 does not fail on master.

## Split: the shared ease is its own task
T-6148's second goal ("lines ease apart together where tracks splay", a-35: one ease per ribbon change, stored once)
is not in this landing. It changes `ribbonSlots.ts#lineSlots` and `#sweepKnots`, which T-6147's rework is changing now,
and its size depends on where that rework puts the ribbon ends. Proposed new task, {after:T-6147}, Opus, about 90-120 min:
"Lines of a ribbon ease apart together where its tracks splay". Goal: at a ribbon change every line of the ribbon eases
over one window, stored with the change and read by every line. Plan it once T-6147's Times Sq sheet shows what is left
at the ribbon ends (2-15 px before the rework).

## Left for her eye
- 11 swap-backs of 200-450 m remain on her save (downtown Brooklyn: 4 and 8 while F, W, Q join; Jamaica and Newark:
  LIRR and Amtrak lines). They
  are longer than 0.4.7's 200 m, so 0.4.7 showed them too. Her 12-11 words ("swap back very quickly") could mean one ease
  length (450 m for 6 lines): that would need a hold on the order, a new mechanism. Worth asking only if she points at one.
- At W 4th St, F is drawn beside B and D, not beside C and A where its track is, because of the circle. Same colour, so
  probably invisible; the sheet will show it.

VERDICT: simplest
