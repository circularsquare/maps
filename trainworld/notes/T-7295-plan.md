# T-7295 plan: her Warsaw save opens with an I5 drawn gap on Line 1

Written against master 820048e91 from notes/T-7295-diagnosis.md and a read of `lineSlots` (app/src/map/ribbonSlots.ts).
Nothing here was run. Paths are under `trainworld/app/src/` unless they say otherwise.

**On T-7254:** its tree (.tw-trees/t7254) does not change ribbonSlots.ts. `git diff master` there touches only
map/rendererShaders.ts (`strokeCorner`, how the shader turns a shifted segment), map/strokeWidth.test.ts, docs/ui-map.md
and the changelog. The drawn-gap check (map/drawnJoins.ts) reads band shifts at stroke ends only, which T-7254 leaves
alone (its own note says so). So this plan applies the same on master and on top of T-7254; no overlap, either order.

## What is wrong
- The check that fires: `drawnJoinBreaks` "drawn gap", 3.60 px at z12, Line 1 (id 4), run 0, pieces 449 -> 449, a pair.
  "parted rails" did not fire, so the two rows' rail ends are within `I5_JOIN_M` (0.5 m) of each other.
- 3.60 px at z12 is close to one slot there (4.06 px), and it is gone with packing off. So the two strokes read
  different slots at the cut: their ends are not in one chain.
- Inside one joint the slot cannot jump: an unpinned two-end joint eases straight across it, and a pinned joint gives
  every end the pin's value (`pinFor`), with the ease starting at the pin on the chain's side. A jump needs the two ends
  to be in **different joints**, each a lone chain end that keeps its own ribbon's slot.
- How two ends 0.5 m apart can miss each other: `lineSlots` first sorts stroke ends into candidate groups by a key, and
  only ends in one group are tested with `near` (`JOINT_M`, 0.5 m). An end inside a piece is keyed
  `p<piece>:<round(metres along / JOINT_M)>`. Rounding cuts the piece into 0.5 m buckets, so two ends 1 cm apart either
  side of a bucket edge (100.24 m and 100.26 m) get different keys and are never tested. That fits a pair stroke ending
  at a share taken from the pair row's window and the next row starting at a share from its own window: equal to within
  float noise, and on a bucket edge only now and then. It also fits "only with packing": with packing off every end's
  origin sits on the piece centre line, both ends take the one slot the line has in network order, and a missed joint
  shows nothing.
- With packing off the same bucket split happens, but harmlessly; so this is the diagnosis's cause 1, a missed join,
  not a pin mismatch. Step 1 confirms it.

## Simplest model and invariant
- **Invariant:** two stroke ends of one line on one piece join (one chain, one slot at the joint) exactly when any of
  their points are within `JOINT_M`; ends at a node join by the same test among that node's ends.
- **Model:** the candidate key says only *where an end can meet others*: a node (`n<node>`, as now) or a piece
  (`p<piece>`). Whether two ends meet is `near` alone. The rounded bucket goes; it was a second, coarser copy of the
  `near` test with edges of its own.
- **Nothing simpler:** widening `JOINT_M`, or also testing the neighbouring bucket, keeps a cut with an edge (or two
  copies of the rule). Joining by row order (`consecutiveRows`) would be a second join mechanism beside the geometric
  one, which branch rows and nodes still need.
- **Node ends stay keyed by node.** `shareOf` (map/networkLines.ts:1171, used by `planOf`) snaps any share within 1e-6 of a
  piece end to exactly 0 or 1, so every end at a node takes the node key. An end a few cm inside a piece is an interior
  end and meets only that piece's ends, as before.
- **Track rules:** R39's "a line's touching strokes slide into one band" and docs/ui-map.md "joined end to end (at a
  node, or at one place on a piece)" already say this. Rows added 0, removed 0; no doc text changes.

## Steps
1. **Dump (5-10 min).** On the builder's own Vite, `node trainworld/checks/play.mjs start
   C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-382.save --port <its port>`, then
   `wait.final()`. Use a temporary log in `lineSlots` for line 4 only: for each live stroke with `e === 449`, print k,
   w0, w1, rev, tracks, its two end keys, `jointAt` of each end, that joint's size, whether it is pinned, and the
   closest distance between its points and the other 449 strokes' points. Remove the log before reporting.
   - **Expected:** two ends within 0.5 m with different `p449:` keys, each in a joint of size 1. Go to step 2.
   - **Same key, not near** (points over 0.5 m apart though "parted rails" passed): stop and report the two ends'
     points and distance. The lead for a new plan is that a pair stroke's points come from the piece's rails
     interpolated by share (`railEnd`) instead of the ends of the rows it draws, the points the I5 check reads.
   - **One joint, pinned or plain:** stop and report both ends' first and last knots (v, m, n). The fault is then in
     the ease or pin, not the join, and needs its own plan.
2. **Fix.** In `lineSlots`, the interior key is the piece alone. Nothing else in the joint grouping changes: the loop
   over each group already unions every pair that passes `near`.
3. **Test** (ribbonSlots.test.ts, one new block after the two T-7090 blocks, copying the first one's net, rails and
   `lineBands` call). Line 1 on one 400 m two-track piece: a pair stroke (tracks 0 and 1) over the first part and a
   one-track stroke after it, the pair's end and the single's start 2 cm apart either side of a bucket edge (about
   100.24 m and 100.26 m). A second line shares the pair part so there is a ribbon. It must show: the pair's last knot
   and the single's first knot have the same slot value `v` (within `TOL`), and their metres `m` differ by the drawn
   origins' offset as in the first T-7090 block. Run it on master first: it must fail there (the claim is the bucket
   split), then pass.
4. **Game run.** Reload her day-382 save after the fix, `wait.final()`: no I5 banner. One screenshot of Line 1 at
   [20.92429, 52.20924], z12, before and after, in artifacts/trainworld/scratch/t7295/.

## Readers, from a search (one owner: `lineSlots`, ribbonSlots.ts)
- `JOINT_M`: ribbonSlots.ts:17 (definition), :616 (the key), :641 (`near`).
- `candidates`: ribbonSlots.ts:611, :617, :642. Nothing outside `lineSlots`.
- `jointAt` / `keyAt` / `joints`: ribbonSlots.ts:640, :646, :648, :653, :655 (grouping); :665 (pins); :689, :694-696,
  :702 (`chain`); :890 (chain starts). All inside `lineSlots`; they read joint ids, not keys, so none changes.
- The checker that reports the gap: drawnJoins.ts:108-110 with `consecutiveRows` (workers/railPolylines.ts:261); it
  reads stroke ends and band values only. Unchanged.
- The slot cache compares input strokes (ribbonSlots.ts:89-104, `sameRowEnds` and the stroke fields), never keys, so a
  kept line is still kept exactly when its strokes are unchanged.

## Deletes
- The rounded share bucket in the interior key (`Math.round(w * len / JOINT_M)`). No other path or fallback exists.

## What the player will see
Line 1 near the west of her Warsaw network no longer steps sideways by about one line width at the cut on that piece
when zoomed out; the red I5 banner is gone on 8800. Anywhere else a line's two strokes met within 0.5 m on a bucket
edge, the line now eases across the cut instead of jumping. No new text.

## Not asked for
None.

## Edit time and derived state
- **Edit time ok.** A candidate group is now a line's interior ends on one piece instead of on one 0.5 m bucket:
  typically 2-6 ends, tested pairwise as now. No whole-world scan, no cache skipped, nothing added per edit.
- **Derived state: none.** Joints are worked out from the plan's strokes on each read, as now.

## Production files
- trainworld/app/src/map/ribbonSlots.ts#lineSlots
- trainworld/app/src/map/ribbonSlots.test.ts (one new top-level block)
- trainworld/changelog/next.json (through `tools/changelog.py add`, area schematic, `--fix`): draft "Lines no longer
  jog sideways partway along a segment of track"
- Read only: map/drawnJoins.ts, map/networkLines.ts (`planOf`, `shareOf`), workers/railPolylines.ts

## Done command and tests
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts` (fails on master with the new block, passes after)
- `npm run test:ts --prefix trainworld/app -- src/map/drawnJoins.test.ts`
- `npm run check --prefix trainworld/app`
- the game run in step 4 (budget row "App logic": typecheck + 1 game run; no benchmarks)
- `node trainworld/checks/gates.mjs --change fix`
- Fixture: the first T-7090 block in ribbonSlots.test.ts (a two-track pair meeting a one-track stroke). Shape from her
  day-382 save, piece 449.

## Size
About 35-40 min for Astra: dump 10, fix 5, test 10-15, game run and report 10. Nearest landing: T-7090, also a joint
fix in `lineSlots` with one test, 22 min from launch to landing (launches.jsonl:1674, landings.jsonl:1185).

VERDICT: simplest
