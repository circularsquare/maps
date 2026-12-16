# T-6269 L6 plan: each place is worked out once per call, and with packing off builds nothing only packing reads

Written 12-16 against master bc31b1de5, read only (nothing run but a reader over a saved profile). Paths are under
`trainworld/app/src/` unless they start with `trainworld/` or `artifacts/`. Inputs: notes/T-6269.md (L1-L4), T-6269-plan.md
("Can this cut reach the goal? No."), T-6751.md, T-6269-bench-resaved-2026-12-16.md, map/ribbonSlots.ts, map/lineBands.ts.

## Where line slots spend a first build (NYC re-saved, Node, packing off)
From `artifacts/trainworld/scratch/t6738/nyc_master.cpuprofile` (T-6738's step 0, 12-16, a tree cut after bc4da4731, the
last change to ribbonSlots.ts; T-6751 since touched only corridors). Inclusive sampled ms, garbage collection not counted:
- `lineSlots` **2256**. Its per-place lookups (`valAt` -> `placeAt`) **1197-1325, about 55%**:
  - the bands' ribbon at each sample, built lazily on first ask (`read.at` -> lineBands.ts `ribbonAt`, `walkOffsets`,
    `fitGroups`, `place`): **445 + 112**;
  - the place's own assembly: `placeAt` self 339, `snapshot` 143, `members` 159, `valAt` self 131: **about 770**.
- Chains (`chain`/`easeChain`/`sweepKnots`/`mix`/`straight`): **631**. Spans, joints, rows: the rest, about 300.
- Garbage collection is 729 ms over the whole 9.6 s profile; `placeAt` allocates per place.

What the profile cannot say: which statements inside `placeAt`/`valAt` carry the 770 ms (the bundle it names is deleted at
exit). Step 0 finds out. From the code, with packing off (the published game; Node too unless port 8800):
- **Dead work per place:** `contacts` (a Float64Array, filled) is written in the merge loop and read only with packing.
  Each member gets its own `bends` array, pushed only with packing. `members` asks `read.at` for each track's sign, used
  only with packing; it is always a hit (the walk's build `put` every member track), so dropping it has no side effect.
- **A string per alone value:** `valAt`'s fallback (line not a member, or no line's run there) calls `ribOf` with a
  joined string key on every span.
- **Repeats:** a part sample (cut by a stroke end) is never cached, so each line on that track works the same place out
  again with the same track, sample and share. On NYC, where most lines have their own track, step 0 counts how often.
- **Flat chains:** a chain whose every value is the alone value (no shift, no middle, no width, no rail offset) is eased
  and swept, and then every knot is dropped by the rows' "unshifted all along" test. Step 0 counts and times them.

## Simplest model and invariant
**Each place (track, sample, and the share it is read at) is worked out once per call, and with packing off a place builds
only what the published game reads.** **Invariant:** the posted first state is byte-identical to master's, packing off and
on, on NYC and Tokyo; an edit gives the same slots as a whole pass (`?patch=check`).

**Why nothing simpler:**
- *Store slots in the save:* a second copy of a drawing derived from track and lines; it differs with the pack switch, old
  saves have none, and checking it costs about what deriving it does (fix plan, 12-13).
- *Draw before slots:* lines jump apart a second later on every load (L3 plan).
- *One value per ribbon stretch instead of per 25 m sample:* fewer places, but the ribbon's middle is read per sample
  (T-6147), so lines move; that needs a look check and her eye. Not one landing.
- *Delete the packing path:* her call (DECISIONS T-6163), and it saves nothing in a published build.
- Memos live for one call, like `places` now: nothing is stored to be repaired after an edit.

## Steps (one landing, all in map/ribbonSlots.ts)
**0. Measure master, 10-15 minutes, before any edit.** Copy `artifacts/trainworld/scratch/t6751/laps.mjs` (it already
takes `off`/a profile path as argv[3] and `pack` as argv[4]) to the worker's scratch with `TREE` set to its tree.
- Two runs each of `nyc` and `tokyo`, packing off, one each with `pack`. Keep the digests and `lines.slots`. Re-baseline:
  master moved since T-6751's digests. Packing on and off must give different digests, or stop and say so.
- One NYC profile. Before exit, copy the `_app-entry.mjs` the profile names into scratch, so a reader can print self ms by
  source line for `placeAt`, `valAt`, `members`, `snapshot`.
- Temporary counters (gone before landing), packing off, both saves: places worked out (whole, part); part places whose
  (track, sample, share) was already worked out this call; `valAt` alone values; chains passing the flat test of step 4
  and the ms spent easing them.
- Write the line table and counts into notes/T-6269.md ("L6 before").

**Rule, decided now:**
- Steps 1 and 2 go in whatever step 0 says (dead or repeated work, from the code).
- Step 3 goes in if repeated part places are at least 10% of places worked out on NYC or Tokyo.
- Step 4 goes in if easing flat chains is at least 5% of `lines.slots` on NYC or Tokyo.
- Stop and report the line table, no edits, if the lines steps 1-2 remove come to under 3% of NYC's `lines.slots` (mean of step 0's two master runs; about 60 ms of today's 2.26 s) and neither 3 nor 4
  qualifies: this landing would be noise, and the next plan starts from that table.

**1. With packing off, `placeAt` and `members` build no packing state.** `contacts` is made and written only with packing;
every member's `bends` is one shared frozen empty list (any late writer then throws in the tests); `members` asks no sign.
The merge loop stays as it is: its join order sets the float sum of the middle.
**2. The alone value's recipe by number.** `valAt`'s fallback finds `ribOf([id], [[key]])` through a per-call memo keyed
by id then key; the first ask still goes through `ribOf`, so recipes are numbered in master's order.
Run the laps and digests (2 each, packing off; 1 each, packing on).
**3. (gated) Part places once per call.** Beside `places`, a per-call memo of part places keyed by track and sample, matched
on the exact share. Whole samples keep today's cache (a whole sample's share may differ by under 1e-9). The repeat reads
nothing that changes within a call, and `walks`/`ribOf` give back the numbers they gave the first time.
**4. (gated) A flat chain is not eased.** In `chain`, with packing off, skip `easeChain` when every span value of its
strokes and its two pins (if any) has shift, middle and width exactly 0 and none of its strokes has a rail profile
(`fixed`). Its strokes keep no knots, which the rows' test treats as master's all-zero knots. The chain's recipe numbers
(`recOf`) never leave the line, so skipping them changes nothing posted.
Run the laps and digests again after each gated step.

**Stop rules (against step 0's master runs, same session):** any digest differs, packing off or on: stop at the first and
name the step. `lines.slots`, mean of 2, below master's on both saves at the end; a step that raised its save's mean is
taken out and named.

## What the player will see
A saved game's map shows up a little sooner on every load. Nothing drawn changes; no new text; no changelog item until
T-6269's total is confirmed by a held run.
- **Measured:** the profile split above; the bench's NYC first map, 10.9-11.7 s on the re-saved save (v0.4.7.2: 7.7 s).
- **Guessed:** steps 1-2 take 80-200 ms of Node's 2.26 s slot lap, steps 3-4 0-150 ms (most likely little on NYC, where
  lines mostly have their own track). Node to browser at 0.73x (L3 plan): **about 0.1-0.25 s off NYC's first map, 1-2%
  of about 11 s.** Tokyo about the same.
- Edits on shared track do slightly less of the same work; no figure claimed.

## Not asked for
None.

## Edit time
No scan of the whole save added, no cache skipped. The memos are made per call (an edit's call covers only the lines it
redoes) and dropped with it, as `places` and `groups` are now. The flat test reads only the chain's own spans.

## Derived state
None added; nothing outlives a call. `?patch=check` builds its own context (ribbonSlots.ts:171), so it checks the memos too.

## Readers, from a search (owner: map/ribbonSlots.ts#context unless named)
- `contacts`: made :358, written :384, :385, read :399 (packing only).
- Per-member `bends`: made :359, into each value :365, pushed :391 (packing only). Value `bends` read :791 (`turned`),
  :819-820 (`sampleAt`), :900 (`differs`); none writes after :391.
- `members`' sign: :317, used :318 (packing only). `read.at` is lineBands.ts#bands' (:1246, `ribbonAt` :1023).
- Alone value: `valAt` :411, through `ribOf` :272-282 into `st.ribId`/`st.ribs` (`SlotState` :68-78).
- `places` :271, :337, :403. `placeAt` caller :408 only; `valAt` caller :469 only (spans). `read.place` :340; tests
  ribbonSlots.test.ts:730, :890 (unchanged).
- Chains: `easeChain` calls :570, :571; pins `pinFor` :542; `fixed` :475, :705, :723-725; the rows' all-zero test
  :764-765; `recOf`/`chainRecs` :744-749, read only into `lineRec` :772.
- `ribbonSlots`: networkLines.ts:1113 (lap :1114) is the only production caller; tests ribbonSlots.test.ts:80, :345, :920,
  :980, :1004, :1027.
- No open tree changes ribbonSlots.ts, lineBands.ts or networkLines.ts (checked 12-16).

## Deletes
- With packing off: the per-place `contacts` array, the per-member `bends` arrays, the sign lookups in `members`.
- The joined-string lookup for each repeat of an alone value.
- If gated in: repeated part places; easing of flat chains.
- No switch, tool or file goes. Step 0's counters come out; its scripts stay in the worker's scratch.

## Production files
- `trainworld/app/src/map/ribbonSlots.ts#context#members#placeAt#valAt#lineSlots#chain`
- `trainworld/notes/T-6269.md` (L6 before and after: line table, counts, laps, digests)
- No docs: no rule changes.

## Tests
- `trainworld/app/src/map/ribbonSlots.test.ts`: runs unchanged, no edits. No new unit test: digests on two real saves,
  packing on and off, check "identical" better than a made-up shape.

## Done check
**Worker:**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (the harness loads the tree's WASM).
- Step 0's laps and digests before and after, as above; fixtures `artifacts/trainworld/scratch/bench6269c/resaved-nyc.save`
  and `resaved-tokyo.save`. All four digests (NYC, Tokyo; packing off, on) match the same session's master runs.
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts` (runs as a dev build: packing on).
- `node trainworld/checks/t4153-net.mjs 2 12 nyc` (edits against whole, `?patch=check`).
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- Budget row: Loading, memory. No benchmark runs in the tree.

**Orchestrator, after landing:** the bench builder, held on 4 cores:
`perf_bench.mjs compare <master dist> <tree dist> --saves nyc-resaved=artifacts/trainworld/scratch/bench6269c/resaved-nyc.save,tokyo --runs 2`.
Judge on `map`; report every number.

## Estimate and builder
**Astra** (app/), **55-75 minutes**: step 0 about 15, steps 1-2 about 10, gated steps about 15-20, laps and digests about
15, checks about 10. Similar: L3 (ribbonSlots.ts, +70/-43, three cuts, step-0 counts and a profile) and T-6751
(corridors.ts, +74/-84, launched 19:51, landed 20:44: about 53 minutes).

## Can this cut reach the goal? No.
It is worth about 0.1-0.25 s against a gap of 1.7-2.5 s (10.9-11.7 s now, 9.2 s is within 20% of v0.4.7.2's 7.7 s).
What is left after it, NYC Node first state, all but rows new since v0.4.7.2 or grown:
1. **Line slots, about 1.9-2.1 s:** ribbon builds 0.45 s (lineBands.ts `ribbonAt`/`place`: per-place objects, sorts, a
   string key per walk), per-place assembly about 0.6 s, chains 0.63 s. Most of it is per 25 m sample by design;
   taking it down by half needs the one-value-per-ribbon-stretch model, a look change for her.
2. **Rows (`state`), about 2.3 s:** `sSamples` 0.88 s, WASM `line_polylines`, `take_changed_lines`, `run_bends`.
3. **Corridors, about 1.24 s** after T-6751, half of it `besideSamples`' search, which v0.4.7.2 also paid.
4. **Garbage collection, about 0.7 s** across the first state; each cut that allocates less takes some.
5. Not checked: whether the bands and slots pass could run beside the rows instead of after them, the one lever of the
   gap's size. That is a design round, not a landing.
6. **Bench noise:** one dist read 13.7 and 17.4 s an hour apart (12-16); judge on a held 2-run compare.

Ask Anita: none.

VERDICT: simplest for this pass: the same output, each place worked out once, nothing built that the published game never
reads. Nothing simpler keeps the drawing; the bigger cuts change what is drawn (her eye) or are a design round.
