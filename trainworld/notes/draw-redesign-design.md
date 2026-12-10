# Line drawing redesign: slots owned by drawn strokes (design, 12-10)

Folds the diagnosis (`artifacts/trainworld/review/draw-regression-diagnosis-2026-12-10.md`) and Carbon's two reviews,
checked against the code (master c8074e334, then 1490f84dd); nothing was run. Paths under `trainworld/app/src/`.
Her ask (12-10): "if theres a solution that just addresses these case and a more general solution lets take the more
general solution."

## Invariant
At every place along a track, the slots side by side are exactly the lines drawn there, one slot per line, in one
order; wherever a line's strokes meet (a node, or the same point mid-piece), they meet at one sideways place, in
Line and Traffic view alike; and every reader (stroke, train, pick, one-way chevron) takes a line's place from the
stroke it is on.

## Simplest model: store once, read everywhere
- **Ribbon at a place, from drawn strokes.** Per piece, per corridor sample (25 m) and cut exactly at stroke window
  ends: the distinct lines whose strokes cover that place, on this track and on the tracks beside it (corridors), in
  the existing network order. Keyed by line, not by stroke (Carbon 1a). Each member carries the stretches of the
  line's strokes there (usually one), so Traffic widths follow stations (T-6060). Tie rule: where two of a line's
  strokes with different stretches cover one place (an out-and-back on two tracks), its slot is as wide as the wider
  of the two, so a line never has two slots in one ribbon.
- **A lone line is a line**: a ribbon of one line draws at `LINE_K`; two or more narrow to the band share.
  `networkLines.ts` line 1111 (alone on its track, full width inside a wider ribbon) goes: since T-6066 that is 1.24
  wide in a 0.8 slot, over its neighbour.
- **One pin per (line, joint).** A joint is a piece-end node, or one point mid-piece (same piece, chainage within the
  sim's `SAME_S`) where two of the line's strokes end. A change point is a joint, or a mid-piece sample boundary,
  where the line's ribbon differs on its two sides; a plain joint (same ribbon both sides) is not one. At a change
  point the pin is the line's slot in the widest ribbon there (ties: the longer piece, then the lower piece id), stored
  as (ribbon, slot) and a sign in the node's tangent frame, so strokes leaving the node either way read it alike
  (Carbon 1a, Bastioni's Y).
- **Ramps along the line, not inside one stroke.** On each narrower side the line eases from the pin to its own slot
  over 30 m at a node (`BAND_RAMP_M`) or 80 m along the track (`CORRIDOR_EASE_M`), capped at half the way to the
  line's next change point, measured along its strokes across plain joints (Carbon 2a, generalised: Bastioni's trunk
  is a chain of 5-40 m pieces, and `StrokeBuilder` drops points under 8 m, `MIN_SEG_M`).
- **Everything else is read from those**: Line view shift = slot pitch from (ribbon, slot); Traffic shift = the same
  slot placed with riders' widths; ribbon middle metres as today; trains project onto their stroke. Nothing per run
  (runs, return legs, the lead row, `bandOf`) is left to choose.

**Derived state kept in sync after edits, and why storing it is worse:**
- Each stroke's knot list (a one-entry band profile over its piece, plus two slot refs and a blend per knot for
  Traffic). It is the renderer's input; working it out per frame would cost every frame. Recomputed for dirty pieces,
  never patched.
- Ramp lengths depend on the next change point along the line, so they are redone with the pins of dirty pieces.
- The pairwise order memo (`OrderMemo`, `readBy`, `walkNow`, as today): an order walks to distant parting nodes;
  redoing it every edit would undo T-4153.

## Carbon's changes, checked
First review, kept: ribbons keyed by line (T-6004 keeps two strokes per line on pushed-apart station pieces, folded
onto one middle by `trackShiftOf`); cuts at mid-piece window and corridor changes (terminal and alt rows end
mid-piece); pins in the node's tangent frame; dirty reaching corridor neighbours (`beside.remade`). Kept, made more
general: ramps across plain joints (capped at half the gap to the next change point); a segment eases wherever its
two ends' ribbons differ, member or stretch (`strokeLod.ts#significance` already breaks at stretch changes); the
graze and splay filter as a read-side `corridors.ts#steadyBeside` (runs under 200 m, `CORRIDOR_MIN_M`), not inside
`besideSamples`, which the schematic also reads. Changed: L1 as a module with only tests breaks "never file half a
layer" (see Landings). Dropped: keeping nodeA/nodeB (they are the derived part's ends, `net.path_nodes(p)`, not a
terminal row's window ends; (piece, chainage) keys mid-piece joints); deleting `bandRuns.ts` (the pairwise order
still follows paths from `expandRuns`); patching `pairSums` as a condition (it scans every pair today too).

Second review (`artifacts/trainworld/review/draw-redesign-carbon2-2026-12-10.md`): every change checked against the
code and kept, folded where it applies (L1's projection traps, L2's line-local Int32, `sameCorridor`, line 1111 and
edit-time bounds, L3's readers, L4's estimate, the tie rule). Renamed: `stretchSlots.ts` is `map/ribbonSlots.ts`
("stretch" means between two stations here; `strokeSlots.ts` is GPU buffer slots).

## Landings
One task each, 90-150 min of one Opus agent, master drawable and no slower after each, every export with its first
consumer and a done test (L1 as a test-only module fails this; merged into the cutover it is ~210 min). Minutes from
similar work: T-6004 build 62 (+300/-250), T-5464 37, T-4153 stages 3/6/9 48/110/71, T-5854 55.

**L1. Trains ride their own stroke's band in both views (~85 min)**
- `map/networkLines.ts#makeSamples`: a sample's shift and metres come from projecting it onto its stroke
  (`rel`, the line's `Strokes.band`), as Traffic trains do already; the profile readers (`bandOf`, `flipOf`,
  `cutsOf` band parts, `profileInto`) go. One projection helper, shared with
  `map/trafficBands.ts#trafficBands` (its `projectSlot` walk), so there is one copy. The helper:
  - walks only the segments of the stroke at `rel`, either way, and flips shift and metres where the sample's travel
    opposes the stroke's direction (a return run on a shared stroke);
  - adds back the stroke's sideways offset from the sample point, so the metres are from the piece's centre line as
    `shiftAt` reads them; `trafficBands.ts` line 404's track-by-track special case then goes.
- `#alikeSamples` compares the stroke bands it copies from, not `c.band`. Keeps the copy-from-`was` and
  constant-band fill fast paths.
- Done: `checks/t1799-bands.mjs` "trains drawn on their line's band" passes on its two NYC saves (Line view, as it
  runs today); a scratch probe (not a new check) on Tallinn day77 in Traffic view, including piece 83 (two strokes
  per line) and a return run on a pair stroke, p95 under 1.5 px; typecheck; gates `--change refactor`; one
  `edit_bench` NYC run asked (no slower). First because afterwards only strokes and Traffic read band profiles
  (about 35 min out of L2).

**L2. Line slots come from drawn strokes, pinned at joints (~155 min, at the top of the range)**
- New `map/ribbonSlots.ts#ribbonSlots`: ribbons per place from drawn strokes, pins, ramps, per-stroke knots and
  Traffic refs; incremental by dirty pieces.
- `map/lineBands.ts#bands`: split so its front half (orders, corridors, pairs, ribbon per sample with its shapes
  and memo) runs alone as `ribbonSlots`' input; `#lineBands` (the per-line sweep) is no longer called.
- `map/corridors.ts#steadyBeside` (new, 2c), with its own per-edge cache: only edges in `beside.remade` and the
  edit's edges, plus plain-joint continuations within 200 m, are filtered again; untouched edges keep the same
  samples object (`lineBands.ts#bands`' `record` compares them by identity).
- `map/networkLines.ts#rowStrokes` (`bandOf`, `ended`, `fwdAt` go: each stroke row reads its own knots),
  `#pieceStrokes`, `#addAlong` (line 1111 goes), `#bandPoints` (the ease rule of 2b; writes the Traffic refs).
- `map/trackStrokes.ts#StrokeBuilder.add` (and its buffer sizing), `map/networkTypes.ts` Strokes,
  `map/strokePost.ts` (`WIDTH`, `FIELDS.lines`): one Int32 per segment, the index of its stroke's knots counted within
  its own line (read with `colour`), never a network-wide id, so untouched lines' cached strokes stay byte-identical.
- `map/trafficBands.ts#trafficBands`: placement per segment from its refs, widths keyed (line, stretch); records,
  the direction pick and `computeRun` go; the patch path (`patch.runs` copies, dirty ribbons) stays.
  `map/demandLayers.ts#fillTrafficRange`: one width per (line, stretch) run (T-6060). `workers/clockPost.ts`: the
  ribbon table replaces `corridor` in `SAME_FIELDS`/`BY_REFERENCE`, and checkNet's `sameCorridor` becomes the ribbon
  table's compare (moved here from L3, since `t4153-net.mjs` runs it on every build).
- Done: new `map/ribbonSlots.test.ts` on four small fixtures (a double split into one-way single side tracks used
  by a return run alone, as Bastioni; a loop off a double, as Kaubamaja; a pushed-apart two-track station piece; a
  chain of 5-15 m pieces at a junction): at every joint each line's strokes have one place in both views; no slot
  without a drawn line; no ramp shorter than min(30 m, half the gap); a lone line is `LINE_K` wide and lines in a
  ribbon of two or more are the band share. `t1799-bands.mjs` and `t4153-net.mjs` pass (order, picks, trains,
  incremental equals whole). One game run (8800 untouched): Kaubamaja Line and Traffic z15-16, Bastioni (her save if she sends it,
  else built by the player's path), the Pallasti-Ulemiste Traffic width step at the station. `edit_bench` and
  `perf_bench` NYC asked. Changelog item (map, fix). Stop at the first unexpected test failure.
- First step: confirm T-6060's cause there (from code: one width per run of a line's segments on one piece, from
  its first segment's stretch, so the step lands at the piece end).

**L3. Delete the per-line band sweep and its checks (~75 min)**
- `map/bandSweep.ts` whole; `map/lineBands.ts` per-line layout (runs, short-run drop, hold, smooth, fit, snap,
  align, line and sample memos, profiles `of`/`back`/`own`/`backOwn`, the recipe table; roughly lines 1586-2493
  and their memo types); `map/bandConstants.ts` constants only those used (`SMOOTH_*`, `HOLD_*`, `ALIGN_*`,
  `SNAP_M`, `RECIPE`, `HOLD_STRIDE`); `perfFlags.ts` `bandTry` and the five `bands*` names.
- Readers: `workers/clock.worker.ts` (`setBandMode`, `setBandCheck`), `workers/clockMain.ts` (`bandLaps`,
  `bandWork`), `workers/clockClient.ts` and `workers/protocolEdits.ts` (`bandMode`), `map/bandRuns.ts#entriesOf`
  (the rest of `bandRuns.ts` stays), `map/network.ts`, `map/bandConstants.test.ts`,
  `map/lineBands.test.ts` (folded into `ribbonSlots.test.ts`), `checks/t1799-bands.mjs`, `checks/t4153-net.mjs`,
  `checks/t2222-band-sweep.mjs`, `checks/INDEX.md`.
- Docs: `trainworld/docs/ui-map.md` side-by-side paragraphs rewritten to the invariant and the two ramps;
  `trainworld/docs/code-map.md`; DECISIONS.md one line (what the short ramp trades).
- Done: nothing imports the sweep; typecheck; gates `--change delete`; t1799 and t4153-net pass. About -2300 lines.

**L4, only if she declines the short steps (~210 min, 180-240; two tasks): eases a fixed length on screen.** The
shader, trains, picking and chevrons ease by on-screen distance (25-40 px, capped at half the ground gap), gentle at
every zoom (T-2058's idea D). Costs: strokes near every change point cut into eased segments on the CPU (the shader
moves only a quad's ends), Traffic pins from main-thread widths, one more value per GPU train sample.

Total L1-L3: 315 min (diagnosis said 270; the two reviews and the extra train landing add about 45).

## Overlap with T-6066 and T-6060
- **T-6066 has landed** (1490f84dd): nothing waits on it. Its one width rule is why L2 removes line 1111 and reads
  `strokeWidth.ts`'s `LINE_K`; L3 edits its `bandConstants.test.ts`, L4 its `rendererShaders.ts`.
- **T-6060 folds into L2**: same rule (Traffic place and width per (line, stretch)) and files (`fillTrafficRange`,
  `trafficBands.ts`). Alone it is one line, but ribbons would still be placed by (line, piece) widths and overlap or
  gap on any piece with a station mid-piece. Close it with L2.

## What the player will see
Before: at Bastioni a line split onto its own single track each way starts a couple of line widths away from where
the shared track leaves off at middle zoom, in both views, and at the Kaubamaja loop in Traffic view the lines sit
off the track toward where a busy line would be, for a few hundred metres, though that line is not on the loop. A
line's thickness in Traffic view can change partway between two stations. After: every line meets itself exactly
where its tracks meet, at every zoom, in both views; only lines that are actually on a track take room on it, so
the Kaubamaja lines are centred on the loop after a short bend near the switch; Traffic thickness changes at
stations. The trade: where lines join or leave a bundle, they now move into their new places within about 30 m of
the switch (80 m where a track comes alongside), instead of curving over 250-800 m. Zoomed in this reads as a short
bend; zoomed out to a whole-city view, bundles step sideways sharply at switches, as they did before her November 2
change. Two pairs of tracks 20-50 m apart for a few hundred metres to 2 km also stop being drawn as one bundle at
middle zoom and show as two. A line alone on its track beside a busier one narrows to a band's width instead of
overlapping its neighbour.

## Edit time
Equal or faster: the per-line sweep (each touched line's whole path laid out again) goes; ribbons, pins and ramps are
redone only on dirty pieces (edited ones, their corridor neighbours, the strokes at their end joints, and strokes
within 160 m along plain joints, twice the longest ramp, since a change point moved 140 m away changes a ramp's cap).
Conditions: the order memo as today; `steadyBeside` refilters only changed edges, keeping the others' samples objects;
`trafficBands` keeps its patch path; unchanged lines keep their knots and line-local Int32s, so caches and stroke
posts still hit. `edit_bench` NYC after L1 and L2, `t4153-net` on her Asia save after L2.

## Memory
Down: the per-line memos, four profile maps and the Traffic recipe table (about 2.8M numbers, about 11 MB on NYC,
held three times: worker, posted copy, main thread) go; added: one Int32 per line segment (about 0.5 MB on NYC)
and a few knots per stroke. Condition: the ribbon table posted by reference as `corridor` is; `perf_bench` NYC after L2.

## Open
- Her call: the short steps near switches reverse her T-2058 words in docs/ui-map.md (lines "never like suddenly turn
  or translate if they don't suddenly turn in the actual track"); T-2058 measured 30 m eases as 50-60 degree jogs at
  zoom 13. Suggested: land L1-L3, she looks on 8800, and L4 (about 3.5 hours) only if the steps look too sharp.
- The Bastioni fixture is built by hand until her save or a diagnostics download arrives.
