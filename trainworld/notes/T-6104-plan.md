# T-6104 plan: eases along a chain stay in order (lines never step outward at a short single track)

Written against master e23a35a80 (ribbonSlots after T-6077 and T-6078). Paths are under `trainworld/app/src/map/`
unless they start with `trainworld/`. Rule row enforced: R39 (docs/track-rules.md), with her T-2058 rule as
docs/ui-map.md states it ("Every change of a band's shift is a long S-curve"). A bug fix: no track-rules row changes.
Nothing here was run.

## Simplest model and invariant
- **Invariant: along a chain, each ease starts no earlier and ends no earlier than the one before it.**
  - Then every piece's weight in the sum is between 0 and 1 (they always add to 1), so at every place a line's
    shift, ribbon middle and Traffic mix are a mix of the slots around it, never outside them.
  - Why it holds: two S-curves of one shape whose starts and ends are both in order never cross, so step k's S is at
    least step k+1's everywhere, and the piece between them weighs S(k) - S(k+1), at least 0.
- **The fault is the sum's missing precondition**, not the narrower-side rule. Shape B: the ease at J runs over
  [0, 300] m, the one at Q over [-150, 150]; the second starts and ends before the first, so the single track's
  weight is negative and the lines move away from it.
- **The model: `sweepKnots` orders its eases before summing them.** Each ease's start is raised to the latest start
  of the eases before it; each end is lowered to the earliest end of the eases after it.
  - It only shortens eases, never moves one onto the wider side, and each still covers its own change point (every
    ease contains its change, and changes are in order along the chain).
  - Facing eases at a narrower stretch shorter than them (shape B) both become exactly that stretch. Where the slots
    either side are the same, they cancel: the lines keep their places across the stretch. The reach grows smoothly
    from zero as the stretch gets longer than an ease, so lengthening a passing loop never makes a jump.
  - Close changes still add into one curve (4 -> 3 -> 2 lines within 50 m: the first ease ends where the second
    does, about 320-350 m on, instead of overshooting).
  - A step's reach is at most one ease (SMOOTH_MAX_M, 800 m) away, which the loop's unrolled laps already cover, so a
    circle line's seam stays exact.
  - Steps with no change (pin pieces equal to the chain's first or last span) sit at metre 0 or the chain's end,
    where every ease already lies inside the chain, so the pass needs no exceptions.
- **Why nothing simpler works:**
  - Each ease on the wider side (T-2058's old "fit"): the line slides into a slot beside a line still drawn there.
  - Capping each ease at its narrower piece's length: a throat's close changes become short steps (Carbon's stub
    case), against "close changes add together".
  - Clamping the weights to 0..1 at each place: they no longer add to 1, and Line and Traffic would differ.
  - Widening crossing eases to cover both (the hull): pushes eases onto wider sides, and at Bastioni's pinned
    stroke keeps line 4 off the two-track ribbon's middle for the whole piece.
  - A branch for "single track shorter than an ease": the staircase and pin cases cross too, and it adds a branch.
- **Nothing is stored or repaired.** The eases are worked out per chain on each call, as today.

## Changes
- **ribbonSlots.ts `sweepKnots`:** right after each step's start and end are worked out from `sc` and `sL`, one
  forward pass raises each start to the running latest start, one backward pass lowers each end to the running
  earliest end. Every later use reads the ordered values: the knot places (SMOOTH_KNOTS per ease), the `byLo` and
  `byHi` orders, and the S-curve in `mix` (its place along the ease from the ordered start and length). Its doc
  comment gains the order rule as the why. `easeChain` is unchanged: it still states where each ease wants to be.
- **ribbonSlots.ts header comment:** "cut short only where the track turns" also says "or where it would cross the
  next ease".
- **ribbonSlots.test.ts:**
  - `checkAll`: every Traffic knot of every stroke has recipe weights between 0 and 1 (TOL) that add to 1. This is
    the invariant, on all seven shapes.
  - Fixture 7, shape B, pasted from notes/T-6104.md before the closing `console.error = was;`. It must show: 7 and 22
    side by side all along the single track, and on the doubles either side each line between its three-line slot
    and its two-line one. Also assert the case the model promises: halfway along the single track, 7 is at its
    three-line slot (the two eases cancel).
  - The header's shape list says seven shapes.
- **docs/ui-map.md**, the "Every change of a band's shift" paragraph: after "Changes closer than that are added
  together into one curve", one sentence: the eases stay in order along the chain (one that would cross the next is
  cut to their common stretch), so a line never moves outside the slots on either side, and on a narrower stretch
  shorter than its eases (a short passing loop) the line keeps its place.
- **DECISIONS.md**, map drawing area: crossing eases are cut to their common stretch, not widened or moved to the
  wider side; why (the list above), and the edge below.

## Readers, from a search
| What | Reader (file:line) | Owner |
|---|---|---|
| `sc`, `sL` (each ease's middle and length) | ribbonSlots.ts:440-452 (written in `easeChain`), :457 (passed), :553-562 (`sweepKnots`, knot places and lo/hi), :594 (`mix`) | `sweepKnots` |
| `sweepKnots` | ribbonSlots.ts:457 (only caller) | ribbonSlots.ts |
| `LineSlots.prof` / `traffic` (values change, format does not) | networkLines.ts:1125 (`ribbonSlots` call), :1211 (`sl.prof`), :1319 (`corridor: slotsOut.table`); trafficBands.ts:58 (`readSlotTable`); clockPost.ts:388 (`sameSlotTable`, the patch check) | `ribbonSlots.ts#lineSlots` |
| `ribbonSlots` | networkLines.ts:1125; ribbonSlots.test.ts:48, :240 | ribbonSlots.ts |

The `?patch=check` pass (ribbonSlots.ts:136-141) stays exact: a line is always redone whole, and the pass reads
nothing outside its own chain.

## Deletes
- Nothing in code.
- notes/T-6104.md: its pasted test block, once it is in ribbonSlots.test.ts (the note keeps the fault and a pointer).

## What the player will see
At a short single-track stretch between doubles, a passing loop or a short bridge, where some lines leave the shared
track and rejoin within about 300 m, the lines no longer bulge outward: they keep their places and run straight
across it. On a longer stretch they ease partway towards the narrower arrangement and back, gently, as now. Where
several lines leave within a few tens of metres, the ease no longer overshoots before it settles. Line and Traffic
views alike. No new text. No changelog item: the fault came with unreleased T-6077 (its item c498 in
changelog/next.json already covers the new layout); if the orchestrator wants one, `--fix --area schematic --note
"fixes unreleased T-6077"`.

## Edit time
- Two linear passes over a chain's steps inside `sweepKnots`, which already sorts them: no scan of the world, no loop
  over stops, pairs or lines added, no cache skipped, no whole-save work per edit or preview.
- Which lines are redone after an edit is unchanged (eases only get shorter).

## Derived state
None new. The knots stay derived and redone per dirty line, as today.

## Production files
- `trainworld/app/src/map/ribbonSlots.ts#sweepKnots` (plus the file's header comment)
- `trainworld/app/src/map/ribbonSlots.test.ts#checkAll` (plus fixture 7, a new top-level block, and the header comment)
- `trainworld/docs/ui-map.md`
- `trainworld/DECISIONS.md`
- `trainworld/notes/T-6104.md`

## Done command, tests, fixture
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`
- **Order of work:** add the weight check and fixture 7 first and run on master: fixture 7 must fail (the T-6104.md
  message, and the weight check). If the weight check also fails on fixtures 1-6, that is expected only for
  Bastioni (fixture 1: line 4's pinned stroke, a pin ease of 300 m and a centred one of 60 m, cross at J and Q);
  any other fixture failing there is unexpected: stop and report it with the message.
- **Stop rule:** after the change, all seven fixtures pass, and fixtures 1-6's own checks pass unchanged against
  master's run of the same file. A fixture 1-6 check that newly fails: stop and report (test, expected, got, your read).
- **Fixture:** the scene is T-5464's shape B, built with the test file's own helpers (`net`, `run`, `checkAll`,
  `knotsOf`, `shiftAt`); no Rust scene applies.
- **Budget:** App logic: typecheck plus one game run: Line view at Bastioni on
  `artifacts/trainworld/scratch/bastioni/fetched/bastioni-helsinki-day-97.save` (docs/test-scenes.md "Her saves"), one
  screenshot. No benchmarks.

## Edge and open point
- Where the slots either side of a short narrower stretch differ (one line leaves, another joins a few metres on), the
  move happens within that stretch, so it is as short as the stretch, possibly under 30 m (`BAND_RAMP_M`). Today the
  same case overshoots through the phantom narrower slot. Not seen in her saves; noted in DECISIONS.md, no task.

## Estimate and builder
- Similar finished work on the same files: T-6066 (ribbon width rule, +60/-42 lines) 23.5 min; T-6076 (+110/-121)
  24.3 min (notes/agent-tokens.jsonl; launches.jsonl 660 and 669 to landings 467 and 473, about 30 min each).
- This one: about 15 lines of code, a check, a pasted fixture and two doc sentences: **about 35 min**.
- **Builder: Gemini Neon** (map-look drawing along track; it may run `npm run test:ts`, worker_allowlist.py
  `ts_test_form`), with the Opus review at "Code written". T-6077 and T-6078 on this file were Opus builds; either works.

VERDICT: simplest
