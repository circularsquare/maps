# T-6269 L5 plan: the corridors pass asks each question once, and stops summing pairs nobody reads

**Call made mid-build, 12-17 01:22 (orchestrator, answering t6780's question 1):** Confirmed, you're right: T-6751 (769a4febc) already landed this plan; the task was filed by mistake. Make no edits and run nothing more. Report now as a duplicate of T-6751, with Fate: done. Question: "T-6780 duplicates T-6751. Commit 769a4febc already contains all four cuts and reader fixes, with no diff to HEAD in the three files. Notes T-6751.md and b6751.md record matching digests and held NYC results. Should I report duplicate with no edits after corridor test and gates, or is another change intended? I recommend duplicate because master already includes the after state."

Written 12-16 against master c0cb5c7ea, read only (nothing run). Replaces the 12-12 probe plan (landed as 40bac6e7b; its
results are in notes/T-6269.md). Paths are under `trainworld/app/src/` unless they start with `trainworld/` or `artifacts/`.
Inputs: notes/T-6269.md (L1-L4 laps and profiles), T-6269-fix-plan.md, T-6269-L3-plan.md, T-6269-bench-2026-12-16.md,
map/corridors.ts, map/lineBands.ts#bands, and v0.4.7.2's corridors.ts (1270443ae).

## Where the corridors pass spends a first build (NYC re-saved, Node)
- `b.beside` 0.86-0.89 s + `b.steady` 0.74-0.79 s after L1 (notes/T-6269.md "L1 after review"), about 24% of the
  6.75 s first state after T-6738. Browser is about 0.73x Node, so about 1.2 s of the first map.
- v0.4.7.2 had `besideSamples` with the same per-sample search (its corridors.ts `recordsOf` is the same loop). What is
  new since is `steadyBeside` (T-6079) and the edit bookkeeping around both.
- Self times from the NYC profile after L1: `recordsOf` 389-438 ms, `besideSamples` 153-184, `remakeSamples` 119,
  `ownOf` 157-178, `settle` 123-172, `along` 150, `steadyBeside` 90.
- L1 already made each sample's place, partners and nearest piece once per call. What is left is not one big repeat but
  questions asked over and over through hash maps:
  - **`recordsOf`'s inner loop** asks `carry.get(fi)` (does that edge carry this one on?) for every segment in the
    sample's grid cells, before the distance test that throws most of them out. Cells are 90 m and the test radius 30 m,
    so most lookups are for segments that fail on distance anyway.
  - **`settle` and `along`**: every record visit builds keys `g * 2^21 + y` for two `Set`s (`seen`, `smp`). Past edge
    id 1023 those keys are not small integers, so each is a boxed number hashed into a set. Each `along` step calls
    `sameTrack`, which runs `carriesOn` on two `cache.get` lookups, and `carriesOn` allocates three arrays per call.
    The same pair of edges is asked again at every sample of a stretch.
  - **Raw pair sums with no reader**: `besideSamples` sums each pair's offsets (`remakeSamples`' `sums`, `made.sums`)
    and fills `out.pair` with `putPair`, on whole builds and on edits (`besideChanged`'s `oldSums`, `unpair`, `putPair`).
    The only consumer of a `besideSamples` result is `steadyBeside`, which reads `.edges` and `.remade` only and works
    the pairs out again from its own output (`sumsOf`). The diagram (graph.ts) reads `.edges` only. The tests read
    `.pair` only on `steadyBeside`'s output.
- Steady's per-edge window (`ownOf`, 2 km each way, each sample in about 16 windows) is the one structural repeat left.
  It is not in this plan; see "Why nothing simpler".

## Simplest model and invariant
**Each fact the corridors pass uses is worked out once per call and read cheaply after:**
- whether edge f carries edge e on, once per pair of edges that meet (from the edges at e's two nodes);
- a record's settle marks in a per-edge array made on first touch, as `fate` already is;
- each pair's sums once, from the steadied samples;
- the cheap distance test before any lookup.

**Invariant:** the posted first state is byte-identical to master's, packing off and on, on NYC and Tokyo. The edit path
gives the same output as a whole pass (t4153-net, corridors.test.ts "as a whole pass").

**Why nothing simpler:**
- *Store the corridors in the save:* a second copy of a drawing derived from the track. It differs with the pack switch,
  old saves have none, and checking it costs most of deriving it (fix plan, 12-13).
- *Draw before the pass:* lines jump apart a second later on every load (L3 plan).
- *Steady once per track chain instead of per edge window:* it changes which partner pieces group into one track and
  the tie order in `nearest`, so some fills move. That needs a look check and a T-6079 rule reading. The window work it
  removes is only about `ownOf`'s 0.16-0.18 s self time; `settle`/`along` stay once per record either way.
- *Typed arrays for everything (one flat record numbering per call):* an edit would allocate arrays over every record in
  the save. Per-edge arrays made on first touch keep an edit's cost to what it touches.

Track rules: no row added or removed (drawing code only; docs/track-rules.md untouched).

## Steps (one landing; corridors.ts, plus the result type where it is named)
**0. Measure master first, before any edit.** Copy `artifacts/trainworld/scratch/t6738/laps.mjs` to the worker's
scratch. Set `TREE` to its tree and add `pack` as `argv[4]`, setting `location.port = '8800'` before `loadApp`, as
`artifacts/trainworld/scratch/t6269/l3.mjs` does.
- Run it twice each for `nyc` and `tokyo`, packing off, and once each with `pack`. Keep the digests and `b.beside`,
  `b.steady`. Packing on and off must give different digests, or the switch isn't reached: stop and say so.
- Then one NYC profile (the script's profile path argument). Write the self times under `besideSamples` and
  `steadyBeside` into notes/T-6269.md ("L5 before").
- If `recordsOf`, `settle`, `along` and `carriesOn` together are under a third of the two passes' sampled time, stop
  and report the profile: this plan's premise is wrong.

**1. `recordsOf`:** in the per-sample segment loop, the distance test (`d > r * r`) before the `carry` lookup. Both are
filters, and `bestD` and `touched` change only when both pass, so the output is the same.

**2. `carriesOn` once per meeting pair, `steadyBeside#sameTrack`:** per edge on first ask (kept for the call), the edges
at its two nodes (`S.at`) for which `carriesOn` holds. `sameTrack(g, f)` is then `g === f` or f in that short list.
- `carriesOn` is true only when f has one of e's ends, and `S.at` holds every lined edge at a node, so the list is
  exact.
- `carriesOn` itself loops over its two ends without building arrays (same tests, same order).

**3. Settle marks per edge, `steadyBeside#settle`:** one object per edge made on first touch (where `fateOf` makes
`fate` now), holding `fate` and two `Int32Array` stamps: records visited and samples counted. A settle call takes a new
stamp number, and `seen`/`smp` become "stamp equals this call's". The BFS order, `list` and the metres sum stay as they
are.

Run the laps and digests here (2 each, packing off; 1 each, packing on).

**4. Delete the raw pair sums:**
- `besideSamples`' result type drops `pair`; `steadyBeside` takes that type and still returns `Beside` with `pair`.
- `made` holds samples only: `remakeSamples` builds no `sums`.
- `besideSamples` and `besideChanged` make no `putPair`/`unpair` calls and no `oldSums`.
- `diagramGraph` takes the result type without `pair`, and so does the test helper `seeing` in corridors.test.ts. It
  is called on `besideSamples`' raw result (`seeing(raw, 53, 52)`), so typecheck fails until it is widened. Nothing in
  the test's checks or expected values changes.
- Step 3 leaves `KEY_M` unused: delete it (`noUnusedLocals`).
- `lineBands.ts#bands`' empty fallback keeps `pair` (it stands in for `steadyBeside`'s output).
- `putPair`/`unpair` stay; steady uses them.

Run the laps and digests again.

**Stop rules (against master's step 0 runs, same session):**
- Any digest differs from master's, packing off or on: stop at the first one and report which step.
- After step 4, `b.beside + b.steady` (mean of 2) must be below master's on both saves. If not, report the profile. A
  step that raised its save's sum is taken out and named.

## What the player will see
A saved game's map shows up a little sooner on every load.
- **Guess:** about 0.3-0.5 s off NYC's 1.6 s of corridor work in Node, so about 0.2-0.35 s in the browser. That is 2-3%
  of the bench's NYC first map (13.7-17.4 s), or about 3-4% of a re-saved NYC load (about 8.5 s). Tokyo: about
  0.1-0.2 s.
- Edits on shared track do a little less work: steps 1 and 4 also run on every edit. No figure is claimed.
- Nothing drawn changes, and no text changes. No changelog item until T-6269's total is confirmed by a held run.

## Not asked for
None.

## Edit time
- No scan of the whole save added, and no cache skipped.
- The carry-on lists and settle marks are made per edge on first touch and dropped with the call, as `fate` is now.
- Step 4 removes pair work from every edit (`besideChanged`).

## Derived state
None added. One copy removed: the raw pair sums. The pairs exist once, on `steadyBeside`'s output.

## Readers, from a search (owner: map/corridors.ts)
- `Beside.pair` type corridors.ts:45. Raw writes :351, :355, :469, :477 (`putPair` :367, `unpair` :377). Steady's own
  :804, :877, :1180. Read: lineBands.ts:836, :1210 (steady's output); corridors.test.ts:84, :105 (steady's output). No
  other reader: grep of app/src, checks, tools.
- `made` (raw, with `sums`) :122, :192 (`BesideState.made`), :349, :353-355, :460-464, :470, :477, :714-741.
- `besideSamples` callers: lineBands.ts:809; clockPost.ts:91 and checks/diagram-saves.mjs:78 (both into
  `diagramGraph`, graph.ts:134, which reads `.edges` at :209, :239).
- `steadyBeside` caller lineBands.ts:811 (its fallback object there has `pair`); tests corridors.test.ts:51 on.
- Test helper `seeing(b: Beside, ...)` corridors.test.ts:53, called on the raw result at :72 (`raw` from :49).
- `KEY_M` corridors.ts:786, read only in `settle` :934, :943, :944.
- `carriesOn` :247; callers :543, :584 (recordsOf), :918 (`sameTrack`). `sameTrack` read :950, :956.
- `settle` :928, callers :1053, :1071. `fate`/`fateOf` :912-917, read :930, :938, :967.
- The `carry` lookup and distance test: recordsOf :583-590.

## Deletes
- `remakeSamples`' pair `sums`, the raw `made.sums`, the raw `out.pair` and its `putPair`/`unpair`/`oldSums` in
  `besideSamples` and `besideChanged`.
- `settle`'s two per-call `Set`s with boxed keys, and `KEY_M` with them; `carriesOn`'s per-call arrays.
- The `carry` lookup for segments out of range.
- No switch, tool or file goes. The step-0 scripts stay in the worker's scratch.

## Production files
- `trainworld/app/src/map/corridors.ts#Beside#besideSamples#besideChanged#recordsOf#remakeSamples#carriesOn#steadyBeside#BesideState`
- `trainworld/app/src/map/lineBands.ts#bands` (only the result type at the call, if the compiler asks)
- `trainworld/app/src/diagram/graph.ts#diagramGraph` (parameter type)
- `trainworld/app/src/map/corridors.test.ts#seeing` (parameter type only)
- `trainworld/notes/T-6269.md` (L5 before and after: laps, digests, profile table)
- No docs: no rule changes. No new unit test: the digests on two real saves, packing on and off, check "identical"
  better than a made-up shape.

## Done check
**Worker:**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, because the harness loads the tree's WASM.
- The step 0 laps and digests before and after, as above. Fixtures: `artifacts/trainworld/scratch/bench6269c/resaved-nyc.save`
  and `resaved-tokyo.save`.
- `npm run test:ts --prefix trainworld/app -- src/map/corridors.test.ts`: every case passes unchanged. That covers
  edits against a whole pass, deletes, the hold and reach.
- `node trainworld/checks/t4153-net.mjs 2 12 nyc` (edits against whole, `?patch=check`).
- `node trainworld/checks/t2405-diagram-hidden.mjs nyc` (Node, no browser). It feeds `besideSamples`' raw result
  through `diagramGraph` via checks/diagram-saves.mjs, which only exports helpers. It must report the same as on
  master.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- Budget row: Loading, memory. No benchmark runs in the tree.

**Orchestrator, after landing:** the bench builder runs, held on 4 cores:
`perf_bench.mjs compare <master dist> <tree dist> --saves nyc,tokyo,nyc-resaved=artifacts/trainworld/scratch/bench6269c/resaved-nyc.save --runs 2`.
- Judge on `map`; report every number.
- `nyc-resaved` is the save a player loads every time. `nyc` (T-007-real-nyc.save) is a 0.4 save, which master converts
  on every load and v0.4.7.2 doesn't.

## Estimate and builder
- **Astra** (app/), 50-70 minutes: step 0 about 15, steps 1-3 about 20, step 4 about 15, checks and reruns about 15.
- Similar: L1 (corridors.ts, +57/-33, digests and a profile) and L3 (+70/-43), each about an hour with a short review
  round.

## Can this cut reach the goal? No.
It is worth about 0.2-0.35 s of a 6-7 s gap on the bench. The biggest remaining costs of NYC's first map against v0.4.7.2:
1. **The bench save is a 0.4 save, converted on every bench load.** 12-12 probe (steps script, trips on): v0.4.7.2
   7.1 s, master on the original save 13.3 s, master on the re-saved save 9.5 s. So about 3.8 s of that 6.2 s gap was
   the conversion. A player pays it once per old save, which Anita accepted 12-12. Read the goal on `nyc-resaved`. Since
   then L3 and T-6738 took about 1 s of Node work off, so a re-saved NYC load may already be near 20% of v0.4.7.2's.
2. **Line slots** (`n.lines.slots`), about 1.8 s Node after L3, all new since v0.4.7.2: `placeAt`/`valAt`, each
   sample's ribbon looked up.
3. **Rows** (`state`), about 2.3 s Node after T-6738: `sSamples` 0.88 s, then WASM `line_polylines`,
   `take_changed_lines` and `run_bends` (Tokyo's largest call at 0.5 s).
4. **Corridors after this cut**, about 1.2-1.3 s Node. About half is `besideSamples`' search, which v0.4.7.2 also paid.
5. **Bench noise:** the same T-6738 dist read 13.7 s and 17.4 s for NYC's first map an hour apart (12-16). The 66%
   figure is one reading; a 2-run ABBA compare is the least to judge by.

Ask Anita: none.

VERDICT: simplest for what is left in this pass: same output, each question asked once per call, one dead copy deleted.
The per-chain steady model would remove more of the window work, but it changes fills and saves less than this does.
