# Line drawing redesign: slots owned by drawn strokes (design, 12-10)

Folds the diagnosis, Carbon's three reviews (`artifacts/trainworld/review/draw-*-2026-12-10.md`) and
`notes/T-6076-check.md`, each checked against the code (to 1490f84dd); nothing run. Paths under `trainworld/app/src/`.
Her 12-10: take "the more general solution"; "i agree lines shouldnot step sideways where the track doesn't turn."

## Invariant
At every place along a track, the slots side by side are exactly the lines drawn there, one slot per line, in one
order; wherever a line's strokes meet (a node, or the same point mid-piece), they meet at one sideways place, in
Line and Traffic view alike; every reader (stroke, train, pick, one-way chevron) takes a line's place from the stroke
it is on; and a line moves sideways only gradually on straight track (her T-2058 rule, kept).

## Simplest model: store once, read everywhere
- **Ribbon at a place, from drawn strokes.** Per piece, per corridor sample (25 m) and cut exactly at stroke window
  ends: the distinct lines whose strokes cover that place, on this track and the tracks beside it, in the existing
  network order. Keyed by line, not stroke. Each member carries the stretches of the line's strokes there (usually
  one), so Traffic widths follow stations (T-6060); where two of a line's strokes with different stretches cover one
  place, its slot is as wide as the wider, so a line never has two slots in one ribbon.
- **A lone line is a line**: a ribbon of one line draws at `LINE_K`; two or more narrow to the band share.
  `networkLines.ts` line 1111 goes: since T-6066 it draws a lone line 1.24 wide in a 0.8 slot, over its neighbour.
- **Chains and anchors.** A line's strokes join at joints (a piece-end node, or one point mid-piece: same piece,
  chainage within the sim's `SAME_S`). An anchor is a joint where three or more of its stroke ends meet (it splits,
  as at Bastioni). Between anchors its strokes form chains. At an anchor the line's place is its slot in the widest
  ribbon there (ties: the longer piece, then the lower piece id), stored as (ribbon, slot) with a sign in the node's
  tangent frame, so every branch starts from it.
- **Eases along a chain (the rule that keeps her T-2058 words).** Where a chain's ribbon changes (a node or a corridor
  sample boundary), the line eases from its slot in the wider ribbon to its slot in the narrower one, on the narrower
  side, as an S-curve (today's `sweepKnots` and its smoothstep, kept from `bandSweep.ts`):
  - **Length on the ground**: today's S-curve length (250 m for up to two lines, 50 m more per line beyond, at most
    800 m), shortened only where the track itself curves away: the ease ends where the narrower side's track has
    turned 15 degrees from its heading at the change (T-2058's visible-kink angle), and never under 30 m
    (`BAND_RAMP_M`). On straight track nothing changes from today; on a tram loop it ends inside the first turn.
  - **Close changes add together** (T-2058's rule, kept): eases that overlap are summed into one curve, each knot a
    mix of the slots around it (Traffic mixes the same weights). Stub pieces and plain joints are just distance along
    the chain, so 5-15 m pieces never get a short step (Carbon's stub case), and a throat of several close changes is
    one gentle curve.
  - Lines easing onto the same track at one change take the same length (it is that track's geometry), so a ribbon
    moves as one.
- **What the ease reads**: the piece centre lines (`edgePts`, a to b) of the pieces the chain runs over, walked from
  the change point; the heading at the change is taken over its first 20 m. No new stored state: lengths are worked
  out in the same pass as the knots, from geometry already held.
- **Everything else is read from those**: Line view shift = slot pitch; Traffic shift = the same slots placed with
  riders' widths; ribbon middle metres as today; trains project onto their stroke. Nothing per run (runs, return
  legs, the lead row, `bandOf`) is left to choose.

**Derived state kept in sync after edits, and why storing it is worse:**
- Each stroke's knot list (a one-entry band profile over its piece, plus per knot its slot refs and weights for
  Traffic): the renderer's input; working it out per frame would cost every frame. Redone for dirty chain parts,
  never patched.
- The pairwise order memo (`OrderMemo`, `readBy`, `walkNow`, as today): an order walks to distant parting nodes;
  redoing it every edit would undo T-4153.

## Reviews, checked
First review, kept: ribbons keyed by line (T-6004 keeps two strokes per line on pushed-apart station pieces);
cuts at mid-piece window and corridor changes (terminal and alt rows end mid-piece); pins in the node's tangent
frame; dirty reaching corridor neighbours; eased segments wherever two ends' ribbons differ, member or stretch; the
graze filter outside `besideSamples` (the schematic reads it). Dropped: nodeA/nodeB (the derived part's ends, not a
terminal row's window ends); deleting `bandRuns.ts` (the order follows its paths); `pairSums` patching as a condition.
Second review: all kept (L1's traps, line-local Int32, `sameCorridor` moving with the format change, line 1111,
edit-time bounds, the delete's readers, the tie rule). Third (what changed since live): live's sideways layout is still
what runs; live never drew 0.5's single-track layouts, so going back is out; kept its call to keep 250 m curves on
straight track, shorten them only where the track curves, and keep the 2 km parallel hold. This drops the 30 m ramps
and the screen-length follow-up. Renamed: `stretchSlots.ts` is `map/ribbonSlots.ts` ("stretch" means between two
stations; `strokeSlots.ts` is GPU buffer slots).

## Landings
One task each, 90-150 min of one Opus agent (L2 is shorter, see why), master drawable and no slower after each,
every export with its first consumer and a done test. Minutes from similar work: T-6004 build 62 (+300/-250),
T-5464 37, T-4153 stages 3/6/9 48/110/71, T-5854 55.

**L1 (T-6076). Trains ride their own stroke's band in both views (~90 min)**
- `map/networkLines.ts#makeSamples`: a sample's shift and metres come from projecting it onto its stroke (`rel`,
  the line's `Strokes.band`). `cutsOf` stays and runs first (it sets `rel` for cut entries). One projection helper,
  shared with `map/trafficBands.ts#trafficBands` (its `projectSlot` walk). The helper:
  - bounds the stroke from `rel + strokeBase` by `edge`, `colour` where present (`LineStrokes` omits it), `stretch`
    where present, and segment ends meeting; walks either way, and flips shift and metres where the sample's travel
    opposes the stroke (a return run on a shared stroke);
  - adds back the stroke's sideways offset from the sample point, so the metres are from the piece's centre line as
    `shiftAt` reads them; `trafficBands.ts` line 404's special case goes, and with it `trafficBands`' `sampleBand`
    and `sampleTrack` parameters (callers: `map/demandLayers.ts#buildLayers`, `checks/t4153-net.mjs`).
- Fast paths: copy-from-`was` stays (`#alikeSamples` compares stroke bands, not `c.band`); the constant-band fill
  only on centre-line strokes, since an off-centre rail's metres still need the offset added back.
- Deletes: `bandConstants.ts#profileInto`, `networkLines.ts#sameKnots`, the samples' `fwdAt`/`fwdOf`/`bandEntry`,
  `makeSamples`' `bandOf`/`flipOf`.
- Done: `checks/t1799-bands.mjs` trains-on-band passes on its two NYC saves; `checks/t4153-net.mjs` passes
  (incremental equals whole for `sampleBand` and Traffic); a scratch probe on
  `artifacts/trainworld/tallinn-repro-day77.save` in Traffic view, with piece 83 and a return run on a pair stroke,
  p95 under 1.5 px; typecheck; gates `--change refactor`; `edit_bench` NYC asked.

**L2 (T-6079). Side-by-side tracks steadied once, where they are found (~75 min)**
- New `map/corridors.ts#steadyBeside`, read by `lineBands.ts#bands`' ribbon per sample (its consumer now and in the
  final design): per pair of tracks, presence runs under 200 m (`CORRIDOR_MIN_M`) dropped, and absence runs under
  2 km (`HOLD_RUN_M`) filled where every sample of the gap is within 50 m (`HOLD_M`) of the other track, measured
  against that pair's pieces. Runs continue through plain joints, counted over lined edges (`beside.edges`) only, so
  an unlined siding never changes a node's degree. `besideSamples` (and the schematic) unchanged.
- Output: a `Beside` of its own (filtered `edges` with real `off`, `at`, `rel`, both tracks of a pair alike, and
  `pair` with filled gaps added and dropped grazes removed, since `pairSums` and `shapeOf` read `pair`), plus its own
  `remade`; `lineBands.ts#bands` reads `steady.remade` in its incremental `record` path (lines ~1208-1223), or
  changed samples on continuations would never be recorded.
- Cache on `BesideState` (filtered samples, held partners, node-to-lined-edges map, all kept incrementally), never
  module-level, so `bandCheck`'s fresh state and `?patch=check` stay apart; `shiftBeside` carries it over.
- Dirty edges: `beside.remade`, the edit's edges, their raw neighbours and previously held partners (a reshaped
  edge in a held gap can stay out of `remade`), and plain-joint continuations within 2 km of all of those. Nothing
  dirty: return at once. Untouched edges keep the same samples object (`record` compares by identity).
- Done: a small test (a 1-2 sample graze dropped, a 300 m platform splay and a 1.5 km gap within 50 m filled, a gap
  at 60 m not, a reshaped edge inside a held gap redone on both tracks); `npm run check --prefix trainworld/app`;
  `npx vite-node src/map/lineBands.test.ts` (runs with `setBandCheck(true)`); `t4153-net.mjs` and
  `t1799-bands.mjs` pass; `node trainworld/checks/gates.mjs --change refactor`; `edit_bench` NYC asked.
- Why separate: it takes ~20 min and a hold rule out of L3, which would otherwise pass 150. The sweep's own drop and
  hold still run on it until L4 and do nothing more there.

**L3 (T-6077). Line slots come from drawn strokes, eased along chains (~150 min)**
- New `map/ribbonSlots.ts#ribbonSlots`: ribbons per place, anchors, chains, eases (lengths from piece geometry,
  overlaps summed through `bandSweep.ts#sweepKnots`), per-stroke knots and Traffic refs; incremental.
- `map/lineBands.ts#bands`: split so its front half (orders, corridors, pairs, ribbon per sample) runs alone as
  `ribbonSlots`' input; `#lineBands`' per-line sweep is no longer called.
- `map/networkLines.ts#rowStrokes` (`bandOf`, `ended`, `fwdAt` go), `#pieceStrokes`, `#addAlong` (line 1111 goes),
  `#bandPoints` (eases wherever ribbons differ; writes the Traffic refs).
- `map/trackStrokes.ts#StrokeBuilder.add` (and its sizing), `map/networkTypes.ts` Strokes, `map/strokePost.ts`
  (`WIDTH`, `FIELDS.lines`): one Int32 per segment, its stroke's knots counted within its own line (read with
  `colour`), never a network-wide id, so untouched lines' cached strokes stay byte-identical.
- `map/trafficBands.ts#trafficBands`: placement per segment from its refs, widths keyed (line, stretch); records,
  the direction pick and `computeRun` go; the patch path stays. `map/demandLayers.ts#fillTrafficRange`: one width
  per (line, stretch) run (T-6060). `workers/clockPost.ts`: the ribbon table replaces `corridor` in
  `SAME_FIELDS`/`BY_REFERENCE`, and checkNet's `sameCorridor` becomes its compare.
- Done: new `map/ribbonSlots.test.ts` on five small fixtures (a double split into one-way side tracks used by a
  return run alone, as Bastioni; a tram loop off a double, as Kaubamaja; a pushed-apart station piece; a chain of
  5-15 m pieces at a throat; a straight trunk where one line leaves): each line's strokes meet at one place at
  every joint, both views; no slot without a drawn line; on the straight trunk the ease is the full S-curve length,
  on the loop it ends inside the first turn; a lone line is `LINE_K` wide. `t1799-bands.mjs` and `t4153-net.mjs`
  pass. One game run: Kaubamaja Line and Traffic z15-16, Bastioni (her save if it comes, else built by the
  player's path), the Pallasti-Ulemiste width step at the station. `edit_bench` and `perf_bench` NYC asked.
  Changelog item (map, fix). Stop at the first unexpected test failure.
- First step: confirm T-6060's cause there (from code: one width per run of a line's segments on one piece, from
  its first segment's stretch, so the step lands at the piece end).

**L4. Delete the per-line band sweep and its checks (~75 min)**
- `map/bandSweep.ts` but `sweepKnots` and `S3` (moved next to `ribbonSlots`); `map/lineBands.ts`' per-line layout
  (runs, short-run drop, hold, smooth, fit, snap, align, line and sample memos, profiles `of`/`back`/`own`/`backOwn`,
  the recipe table; roughly lines 1586-2493); `bandConstants.ts` constants no longer read (`HOLD_STRIDE`, `ALIGN_*`,
  `SNAP_M`, `RECIPE`); `perfFlags.ts` `bandTry` and the five `bands*` names.
- Readers: `workers/clock.worker.ts`, `workers/clockMain.ts` (`bandLaps`, `bandWork`), `workers/clockClient.ts` and
  `workers/protocolEdits.ts` (`bandMode`), `map/bandRuns.ts#entriesOf` (the rest stays), `map/network.ts`,
  `map/bandConstants.test.ts`, `map/lineBands.test.ts` (into `ribbonSlots.test.ts`), `checks/t1799-bands.mjs`,
  `checks/t4153-net.mjs`, `checks/t2222-band-sweep.mjs`, `checks/INDEX.md`.
- Docs: `trainworld/docs/ui-map.md` side-by-side paragraphs rewritten to the invariant and the ease rule;
  `trainworld/docs/code-map.md`.
- Done: nothing imports the sweep; typecheck; gates `--change delete`; t1799 and t4153-net pass. About -2000 lines.

Total: 390 min (L1 90, L2 75, L3 150, L4 75). No screen-length landing: the ease rule above keeps her T-2058 rule.

## Overlap with T-6066 and T-6060
- **T-6066 has landed** (1490f84dd): nothing waits on it. Its one width rule is why L3 removes line 1111 and reads
  `strokeWidth.ts`'s `LINE_K`; L4 edits its `bandConstants.test.ts`.
- **T-6060 folds into L3**: same rule (Traffic place and width per (line, stretch)) and files (`fillTrafficRange`,
  `trafficBands.ts`). Alone it is one line, but ribbons would still be placed by (line, piece) widths and overlap or
  gap on any piece with a station mid-piece. Close it with L3.

## What the player will see
Before: at Bastioni a line split onto its own single track each way starts a couple of line widths away from where
the shared track leaves off at middle zoom, in both views; at the Kaubamaja loop in Traffic view the lines sit off
the track toward where a busy line would be for a few hundred metres, though that line is not on the loop; and a
line's thickness in Traffic view can change partway between two stations. After: every line meets itself exactly
where its tracks meet, at every zoom, in both views; only lines actually on a track take room on it; Traffic
thickness changes at stations. Lines still ease sideways over about 250 m on straight track, as today, and tracks up
to 50 m apart still read as one bundle across short gaps. Where the track itself curves away (a tram loop, a branch),
the lines settle into place within the curve, so the Kaubamaja lines are centred on the loop from its first turn. A
line alone on its track beside a busier one narrows to a band's width instead of overlapping its neighbour.

## Edit time
Equal or faster: the per-line sweep (each touched line's whole path laid out again) goes. Ribbons are redone on dirty
pieces (edited ones and their corridor neighbours); knots on the chain parts within 1.6 km of them (twice the
longest ease, since a moved change point can reach an ease that far), stopping at anchors. Conditions: the order memo
as today; `steadyBeside` refilters only changed edges, keeping the others' samples objects; `trafficBands` keeps its
patch path; unchanged lines keep their knots and line-local Int32s, so caches and stroke posts still hit.
`edit_bench` NYC after L1, L2 and L3; `t4153-net` on her Asia save after L3.

## Memory
Down: the per-line memos, four profile maps and the Traffic recipe table (about 2.8M numbers, about 11 MB on NYC,
held three times: worker, posted copy, main thread) go; added: one Int32 per line segment (about 0.5 MB on NYC) and
the knots per stroke. Condition: the ribbon table posted by reference as `corridor` is; `perf_bench` NYC after L3.

## Open
- The Bastioni fixture is built by hand until her save or a diagnostics download arrives.
- Station parts (Opus station-split review): L3 already reads track as cut at stations (ribbons cut at stroke
  windows, which the sim cuts at station parts; widths per (line, stretch)); L2 is geometry only (which tracks lie
  beside which), where a station cut changes nothing, so piece ends are its only joints.
