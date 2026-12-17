# T-6807 plan (rewrite 5): a changed pair rule redoes the ribbons that read it, not every edge of its two lines

Rewrite 3 assumed the sim's changed set was too wide; Step 1 showed the end drop's Dirty is 7 edges, 13 nodes, 0 lines.
Rewrite 4 assumed new `EdgeRails` objects for unchanged pieces drove the `buffers` lap; built in tree t6807 it saved ~18 ms of 486.
Both were read, not measured; the DEV step split (tree t6807, notes/T-6807-steps.md) now puts 55% of `buffers` in ribbonSlots.

Read-only plan against master, from notes/T-6807-diagnosis.md, T-6807-bench.md and T-6807-steps.md (tree t6807).
Goals: serves Performance 1 ("The wait after an edit grows with what the edit touches, not with the size of the save")
and Performance 2. Makes no goal less true.

## What is settled

- Bench (`--dist`, NYC, median of 3, same session): end drop built 709 ms on master, 177 on live 0.4.7.4; `buffers`
  486 vs 34. Middle drop `buffers` 55 on master. The tree's rails change moved them 709 -> 719 built, 486 -> 468 buffers.
- DEV split, one sample: end drop `buffers` 599 against 70 on a middle drop. `n.lines.slots` 331 (43 middle),
  `n.lines.loop` 101 (12), `n.lines.bands` 80 (0.7; `b.steady` 54), `n.speeds` 49 (0.4), `n.lines.samples` 23 (2).
  `bw.whole` 12: lineBands' `record` pass finds 12 edges changed, near live's 2 plus the 7-edge crossover.
- `edit_bench` drops stop index 0, so line 1 (NYC "2", lowest id on nearly every edge it uses) loses its first stretch.
- Live 0.4.7.4 has neither T-6078 (`3d2672b9e`, the pair rule and `lows`) nor T-6077 (`631342e6e`, ribbonSlots).

## Where it widens

In order through `networkSteps`: edges (4 rebuilt) and bands' `record` (12 edges) stay narrow. The first stage that goes
from "12 edges, one line" to "everything nearby" is the end of `lineBands.ts#bands`: when any pair rule changed
(`relChanged`, a pair of lines' left/right order, summed over the whole network), it adds **every edge whose lowest line
is either line of the pair** to `ribbon.changed`. Dropping line 1's first stretch removes or shifts the sums of the
pairs that met there, so all of line 1's edges and its partners' join. `ribbonSlots` seeds its corridor walk (`near`)
from that set and redoes every line covering it: the 331 ms. `n.lines.loop` then rebuilds the lines whose slots came out
different (`w.lines` 14).

The pair rule is read only by ribbons holding both lines, and each ribbon's shape already records the rules it read
(`shPool.relFlat`, filled from `relReads`); `holds` uses that record to decide which kept ribbons to rebuild inside
lineBands. `lows` is a second, coarser copy of the same question, keyed by line id instead of by what read the rule.

## Simplest model and invariant

**Invariant: `ribbon.changed` is the edges whose ribbon may differ from the last call's: those whose record changed, and
those whose kept ribbon read a pair rule that changed, by the shape's own record of what it read. A call that reset the
ribbon memo says "any may" (null).** One owner of "which ribbons a rule change reaches": the shape's rule record, read in
one helper by both `holds` and the export.

Why nothing simpler works: deleting `lows` outright leaves slots stale wherever a far rule flips (T-6148's W 4th St case,
ribbonSlots.test.ts section 18, is exactly that). Making each later stage cheaper (the `near` walk, `lineSlots`, the
lines loop) keeps the wrong seed and fixes three places instead of one. The null-on-reset clause is what lets the precise
set be complete: after a reset, kept slots may read ribbons the new pool never built, so the export must say "any";
that matches `RibbonRead.changed`'s own doc ("null: any may"). Track rules: 0 rows added, 0 removed (a drawing memo).

The tree's rails-identity change (`putRails` keeps an `EdgeRails` equal by value) belongs in this landing: same
invariant one stage earlier (identity means changed), already built and reviewed, ~18 ms (about 2.5% of 709).

## Build

**Step 1, probe (Claude bench builder, about 15 min, scratch counters only, removed before landing).** In tree t6807,
DEV Vite: count on the end drop (a) `relChanged` split into came, went and flipped keys, (b) edges `lows` adds beyond
`record`'s 12, (c) in `ribbonSlots`, lines redone and lines whose slots came out different (`sameSlots` false), (d) in
the speeds loop, lines whose `samePhasesOf` failed, and (plan check) (b2) the edges the new helper would add (shapes in
`ribPool.byEdge` whose `relFlat` reads a changed rule), plus `ribbonSlots`' `dirty.size` and `near.size`. One run:
`bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save nyc --only order --steps --no-ledger"`.
Stop rule: if (b) is 0, or (b) minus (b2) is small next to (b) (the helper would add back most of what `lows` adds, as
when a rule with line 1 flipped), the fix saves little; stop and report (the widening is then `near` from 12 edges at a busy
terminus, a different fix). If (c)'s "different" is about 14 lines far from the terminus, the remote redraw is real
(see Not asked for); the fix below still goes, and the report says the lines loop stays.

**Step 2, fix (Astra).**
- `map/lineBands.ts#bands`: lift `holds`' rule half (the per-shape `relFlat` against `relChanged` test, memoised per
  shape) into one helper; `holds` calls it. Replace the `lows` block: when `relChanged` is not empty, every edge in
  `ribPool.byEdge` with a kept slot whose shape the helper names joins `changedEdges` (export only, after the `changedAt`
  stamping, where `lows` sits now). When this call reset the pools (`changedEdges.size > MEMO_EDGES`), `ribbon.changed`
  is null.
- Keep the tree's `workers/railPolylines.ts#sameRails` and `workers/clockMain.ts#putRails#railLists#forget` as built.

Not changed, on purpose: `patchOn` (its whole-path `moved.edges` is filtered by `record` and `besideChanged` by value);
`ribbonSlots` (its seed becomes right); `steadyBeside` (`b.steady` 54 is the new crossover's geometry, real work);
the speeds loop (Step 1 (d) says whether it is the sim retiming lines; a separate task if so).

## Readers, from a search (master)

| Thing | Owner | Readers, and what this plan does |
|---|---|---|
| `lows` | lineBands.ts:1220 | :1221-1222 only. Deleted |
| `relChanged` | lineBands.ts:939-941 | :983, :989 `holds` (now through the helper); :1221 `lows` (replaced by the helper pass) |
| `shPool.relOff` / `relFlat` | lineBands.ts:270-277 pool, :286-287 `addShape` (from `relReads`, :1073-1075) | :988 `holds`. The helper becomes the one reader |
| `ribPool.byEdge` / `.shape` | lineBands.ts `RibbonPool` | :918-919 `dropRecord`, :996-998 `ribbonsOf`, :1225 `place`, :971 `holds`; new: the helper pass reads it |
| `ribbon.changed` | lineBands.ts:1238 | ribbonSlots.ts:103 (null: whole), :117 (`dirty` seed); ribbonSlots.ts:52-53 doc (already says "null: any may"); ribbonSlots.test.ts:345, :920 pass their own set. Unchanged |
| pool reset | lineBands.ts:943-948 | now also makes `changed` null |
| `bandWork` | lineBands.ts:466 | clockMain.ts:1002 copies to `bw.*`. No new field kept |
| `railMerc` (tree change) | clockMain.ts:74 | :131, :435, :442-443, :459-460, :465; downstream identity readers networkEdges.ts:426, :440, :593; lineBands.ts:868-869 `record`. As rewrite 4 listed |

## Deletes

- The `lows` widening in `lineBands.ts#bands` (lines by id), replaced by the helper pass.
- `holds`' inline copy of the rule test (moved into the shared helper).
- The tree's `railMerc.clear()` in `forget(all)` and `railLists`' whole branch (already done in the tree).
- Step 1's scratch counters.

## What the player will see

Removing a line's end stop (group panel, or clicking off an end stop) shows up faster on big saves; on NYC most of the
~600 ms spent laying out lines' places again across Manhattan goes. Any edit that changes which lines run beside which
gets the same. Nothing drawn changes: the `?patch=check` whole-pass compares stay clean.

## Not asked for

- If Step 1 shows lines far from the dropped stop really change places (a pair of lines swapping sides elsewhere in
  Manhattan because their network-wide order flipped), that is visible today on master and was not on 0.4.7.4. Should a
  pair's left/right order stay put unless the edit is where they run together? (A design change to T-2058/T-6078's rule;
  not in this build.)

## Edit time and derived state

Removes work. The helper pass visits every kept ribbon slot once, only when a pair rule changed, memoised per shape: the
same class as the `lows` scan over every edge it replaces. No scan in a loop over stops, pairs or lines, no cache
skipped, no whole-save work per edit. Derived state: none new; `ribbon.changed` gets a stated rule from the record that
already exists.

## Production files

- `trainworld/app/src/map/lineBands.ts#bands`
- `trainworld/app/src/map/ribbonSlots.test.ts#*` (one new section; see tests)
- `trainworld/app/src/workers/railPolylines.ts#sameRails` (tree, built)
- `trainworld/app/src/workers/clockMain.ts#putRails#railLists#forget` (tree, built)
- No sim, no docs change. Changelog: "Removing a line's end stop shows up faster", area lines.

## Done command, tests, stop rules

- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`;
  `node trainworld/checks/gates.mjs --change fix`.
- One unit test, copying section 18 (W 4th St) of ribbonSlots.test.ts: a second lineBands call after shortening the far
  A/B run so one pair rule flips. It must show the slots equal a whole pass (`check` on), and that a line with no ribbon
  reading that rule is not redone. A stale seed shows nowhere else but as a wrong drawing, so it earns its test.
- One game run (App logic budget), NYC, `?patch=check`: drop line 1's end stop from the group panel, then undo. No
  `T-6077 check` or `T-2238 check` errors (the T-4149 line-5 error is master's, filed separately).
- Bench (Edit speed row): one `edit_bench --save nyc --only order --steps` session under `bench_hold.ps1 -Cores 4`, the
  tree's build beside master's and live's `v0474-bench`. Stop rule: the end drop's `n.lines.slots` and built time below
  master's in that session. The task's Goal (within 20% of live) closes only if met; else the report restates what is
  left (master's shared middle-drop gap, 246 vs 143 built; `n.speeds` if Step 1 (d) named it) as the Goal.

## Estimate and builder

About 45 min of agents: 15 for Step 1 (Claude bench builder, holds cores), 20 for Astra (one function and its helper,
one unit test, typecheck, gates, one `?patch=check` run; T-6804 and T-6816 took 8 min each, this has a test), 10 for the
closing bench. Builder: Astra (drawing code, no track rule).

VERDICT: simplest (one helper owns which ribbons a rule change reaches; the export reads it instead of a by-line copy).
