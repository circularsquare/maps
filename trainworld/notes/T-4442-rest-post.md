# T-4442 Root-Cause Audit: `network: rest and post` (1.9–2.4 s on Asia clickrun)

Date: 2026-12-06  
Worktree: `t4442-rest-post-audit` (base `329515d69`)  
Scope: `app/` only (`sim/` untouched). No `app/` code edited here — the exact incremental fix preserving `t4153-net.mjs` byte-for-byte parity is ~120–160 lines (above the `<= 40`-line threshold).

---

## 1. Root Cause

**87–89% of `network: rest and post` is `rest.oneWayTrack` (`map/networkMarks.ts:122–187` → `map/oneWayMarks.ts:105–218`), which runs a full-map rebuild of every one-way track chevron on every 1-edge edit.**

### Why it happens
1. **T-5264 expanded `oneWayTrack` from rare single-track `e.oneWay` edges to every multi-track edge (`e.tracks >= 2`)**:
   - `networkMarks.ts:125`: `if (s.edges.some((e) => e.kind !== 4 && (e.oneWay || e.tracks >= 2)))`
   - `networkMarks.ts:147–166`: every slot with `way === 1 || way === 2` on every double/quad-track edge across the entire map is pushed into `tracks: OneWayTrack[]`.
   - On `t3600-asianita-1852.save` (1,852 stations, 8,489 nodes), this produces **17,444 tracks** and **85,201 chevrons** (`937,211` floats, **3.75 MB** `Float32Array`). On the larger `asianita-day568` save, the count is even higher.
2. **The cache in `networkMarks.ts:178–184` is still T-3966's all-or-nothing check**:
   ```ts
   if (k && sameNumbers(k.clear, flat) && k.tracks.length === tracks.length && k.tracks.every((x, i) => ...))
     oneWayTrack = k.out;
   else
     oneWayTrackSegments(tracks, clear, oneWayTrack);
   ```
   A single clickrun station placement splits 1 edge into 2 (changing `tracks.length` and `tracks`) and adds 1 station to `clear` (`flat`), causing a **100% cache miss on every click**.
3. **Full-map `oneWayTrackSegments` + `assignPeerClearance` runs synchronously inside `NET_PIECES[5]` (`"network: rest and post"`):**
   - `oneWayTrackSegments` (`oneWayMarks.ts:105–141`): loops over all 17,444 tracks, allocates `new Float64Array(n)` per track, computes cumulative arc lengths, binary-searches `samplePolyline`, queries `stopGrid.nearest` for all 85,201 chevrons, and pushes `937,211` numbers into `out: number[]`.
   - `assignPeerClearance` → `rankGroup` (`oneWayMarks.ts:146–218`): runs 5+1 greedy spatial-hash passes over all 85,201 chevrons (`bundles` scales `[40, 20, 10, 5, 2.5]`, `singles` scales `[160, 80, 40, 20, 10, 5]`), rebuilding `new Map<number, number[]>()` each pass with non-Smi float keys (`cx * 67108864 + cy`) and checking 3×3 cells per pending chevron.
4. **Secondary post cost (Worker `postMessage`):**
   - `oneWayTrack` (and `oneWay`) are **not in `SAME_FIELDS`** (`workers/clockPost.ts:160`) and **not added to `bufs`** (`workers/clockMain.ts:893`).
   - Consequently, `postState` structured-clones the entire multi-MB `Float32Array` on every post (instead of transferring it) and re-sends it even on edits where `oneWayTrack` did not change.

---

## 2. Measured Breakdown (Node, `t3600-asianita-1852.save`, 1 `stationOnLine` edit)

Measured via `stateSteps(false, undefined, true, false, true)` with `patchMode = "1"` (two runs after initial build):

| Piece / Sub-step | Time (ms) | Notes |
|---|---:|---|
| `PIECE 0 (rows)` | 98.1 – 119.5 | `buildState` |
| `PIECE 1 (counts+splits)` | 7.3 – 11.4 | `networkSteps` yield 0 |
| `PIECE 2 (track)` | 3.3 – 5.0 | `buildEdges` (`w.edges = 3`) |
| `PIECE 3 (lines)` | 62.4 – 81.1 | `buildLines` (`w.lines = 2`) |
| `PIECE 4 (speeds)` | 7.6 – 8.9 | `buildSpeeds` |
| `PIECE 5 (stations)` | 8.8 – 11.3 | `buildStations` |
| **`PIECE 6 (rest+post)`** | **483.1 – 563.1** | **87–89% is `rest.oneWayTrack`** |
| ↳ `n.rest.buildings1` | 1.2 – 1.3 | `buildingsDrawn(..., false)` |
| ↳ `n.rest.facilities` | 5.5 – 6.1 | `placeFacilities` (already cached per complex) |
| ↳ `n.rest.buildings2` | 3.4 – 3.5 | `buildingsDrawn(..., true)` (cached via `bldBoxes`) |
| ↳ `n.rest.links` | 4.7 – 5.4 | `complexPassages` (cached via `passages`) |
| ↳ `n.rest.marks` | 2.0 – 6.7 | `jn` + `marks` + `repeats` (cached) |
| ↳ **`n.rest.oneWayTrack`** | **418.3 – 500.7** | **17,444 tracks, 4,705 stops, 85,201 chevrons** |
| ↳↳ `tracks`+`clear`+`flat` prep | ~23 | `networkMarks.ts:125–184` |
| ↳↳ `stopGrid(stopList)` | 2.3 – 5.4 | `oneWayMarks.ts:552` |
| ↳↳ polyline sampling + `nearest` | 79.6 – 130.9 | `oneWayMarks.ts:108–139` |
| ↳↳ `assignPeerClearance` (`rankGroup`) | 259.1 – 283.6 | `oneWayMarks.ts:146–218` |
| ↳ `n.rest.pathTable` | 2.0 – 2.1 | `networkMarks.ts:190–219` |
| ↳ `post` (`netForPost` + `postState`) | 12.1 – 13.9 | `pSame` 7.9–8.3, `strokes` 1.6–2.7, `pRows` 1.5–1.6 (Node stub; browser also structured-clones `oneWayTrack`) |
| ↳ `trips` (`sendTrips`, `split=true`) | 8.7 – 9.2 | 1 hour slice |

On `asianita-day568` in pinned 4-core Chromium (larger network + browser worker overhead + structured-cloning `oneWayTrack`), this directly produces the observed **1,884–2,378 ms** `network: rest and post` stall.

---

## 3. Exact Invariants Required for `t4153-net.mjs` Parity

`t4153-net.mjs` runs `checkNet` (`clockPost.ts:374–402`), which compares `n.oneWayTrack` from the cached build against `networkFromState(...)` from scratch **byte-for-byte** (`sameBytes`). Any incremental cache must preserve:

1. **Per-track chevron sampling & `stopGrid` clearance:**
   - A track's chevrons depend on `(pts, way, sepM, bpCode, edgeId, speed)` **and** on every `clear` point (stations, junctions with `ports >= 3`, and non-`M_RAMPEND` marks within the tracks' padded bounding box) within `STOP_CELL = 1000` local units (`stopGrid` checks a 3×3 neighborhood of `STOP_CELL` cells, so any `clear` point added/removed/moved can affect chevrons within `2 * STOP_CELL` local units).
2. **`assignPeerClearance` (`rankGroup`) spatial coupling & `k0`:**
   - Currently `k0 = kAtY(out[start + 1]) || 1` (`oneWayMarks.ts:149`) couples the **entire map's** scale thresholds to the first chevron's `y`. If the first edge changes, every chevron's `peerM` can shift globally. Decoupling `k0` (e.g. `kAtY(0)` or per-chevron/per-tile `k`) applies identically to cached and fresh builds, removing the global coupling.
   - `rankGroup` is greedy in `offsets` order at max radius `R = scales[0] * k0` (`160 m` for singles, `40 m` for bundles). Two chevrons interact iff they lie in the same connected component of the `<= R` proximity graph (since chevrons along a track are spaced `CHEVRON_STEP_M = 300 m` apart, components are strictly local — typically 2–8 chevrons at a parallel bundle or junction).
3. **Output ordering and buffer ownership:**
   - `oneWayTrack` must emit chevrons in the same deterministic edge/slot order as a fresh build (or `checkNet` must compare canonically, though keeping deterministic edge/slot order preserves exact `sameBytes` with zero `checkNet` changes).
   - If `oneWayTrack` is added to `SAME_FIELDS` (`clockPost.ts:160`), it must follow `keepPostedField` (`slice()` or `BY_REFERENCE` + `writesOf`) so `clockMain.ts:893` transfers a copy without detaching the worker's cached buffer.

---

## 4. Implementation Plan (Follow-up PR, ~120–160 lines, `app/` only)

### Step 1: Decouple `k0` in `assignPeerClearance` (`map/oneWayMarks.ts`)
- Replace `const k0 = kAtY(out[start + 1]) || 1;` (`oneWayMarks.ts:149`) with `const k0 = kAtY(0);` (or anchor latitude `kAtY(0)`, which is constant for a given draw anchor — and `shiftNetCache` already clears `cache.oneWay = null`). Both cached and fresh builds use the exact same `k0`.

### Step 2: Per-edge incremental chevron sampling & `clear`-diff invalidation (`map/networkMarks.ts` + `map/oneWayMarks.ts`)
- Change `OneWayCache` (`networkMarks.ts:20–24`) from a flat `{ tracks, clear, out }` to:
  - `byEdge: Map<number, { key: OneWayTrack[]; raw: number[]; minX: number; minY: number; maxX: number; maxY: number }>` (sampled chevrons before `peerM`, per edge id, plus their bounding box).
  - `clearSet: Set<string>` or sorted `clear: number[]` + spatial grid of `clear` points, to diff added/removed `clear` points in `O(|diff|)` (or `O(|clear|)` ~1 ms).
  - `out: Float32Array` (or `number[]`) holding the final ranked chevrons with per-edge `[start, len)` spans, plus a persistent spatial index (`Map<number, number[]>` at cell `R = 160 * k0`) of chevron indices.
- On an incremental build (`cache.oneWay && diff` from `network.ts`):
  1. Only rebuild `OneWayTrack[]` for edges in `diff.rows` / `diff.added` / `diff.removed` (instead of scanning all `s.edges`, saving ~20 ms too).
  2. Diff `clear` against `prev.clear` to get `movedClear: [x, y][]`.
  3. Dirty edges = changed/added/removed edges ∪ any edge whose cached bbox intersects `[x - 2*STOP_CELL, x + 2*STOP_CELL] × [y - 2*STOP_CELL, y + 2*STOP_CELL]` for any `[x, y]` in `movedClear`.
  4. Re-sample **only** dirty edges with `sampleOneWayTracks(dirtyTracks, stops)` (~0.2 ms for 2–5 edges instead of 80–131 ms for 17,444 tracks).

### Step 3: Local connected-component `assignPeerClearance` (`map/oneWayMarks.ts`)
- Given the set of dirty chevrons (from dirty edges) and the previous spatial grid at cell size `maxScale * k0`:
  1. Flood-fill from dirty chevrons (and positions of removed chevrons) through neighbors within `scales[0] * k0` (`160 m` for singles, `40 m` for bundles) to obtain the exact affected component(s) `comp`.
  2. Sort `comp` by output offset so greedy acceptance order matches the full-map pass **identically**.
  3. Run `rankGroup` on `comp` alone (~0.1–0.5 ms for ~10–50 chevrons instead of 259–284 ms for 85,201 chevrons).
  4. Splice updated edge slices into the cached `Float32Array` (or rebuild the flat `Float32Array` via `Float32Array.set` over unchanged contiguous spans: ~1–2 ms for 3.75 MB vs 259–284 ms).

### Step 4: Transfer `oneWayTrack` & `oneWay` via `SAME_FIELDS` (`workers/clockPost.ts`)
- Add `"oneWay"` and `"oneWayTrack"` to `SAME_FIELDS` (`clockPost.ts:160`) and `BY_REFERENCE` (`clockPost.ts:224`), caching the `Float32Array` on `OneWayCache` so:
  - Unchanged builds (e.g. line/service edits) skip posting `oneWayTrack` entirely (`patch.same`).
  - Changed builds transfer a `.slice()` buffer via `clockMain.ts:893` instead of structured-cloning 3.75 MB+ on every `postState`.

### Step 5: Verification
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/line-limit.mjs`
- `node trainworld/checks/t4153-net.mjs 1 6 asia` and `node trainworld/checks/t4153-net.mjs 2 12 nyc` (proves byte-for-byte parity with a fresh full build across random edits, drops, undo/redo, and anchor moves)
- Add a `--self-test=oneway` fault in `t4153-net.mjs` (optional, matching T-4153's other incremental passes)
- Orchestrator pinned 4c Asia clickrun `edit_bench` to confirm `network: rest and post` drops from `1,884–2,378 ms` to `< 100 ms` (expected ~30–60 ms in Node, ~60–120 ms in 4c Chrome).

---

## 5. Implementation & Verification (2026-12-06, `t4442-oneway-cache`)

Implemented Steps 1–4 cleanly in `app/` only (`sim/` and `app/src/game/*.json` untouched):

1. **`trainworld/app/src/map/oneWayMarks.ts`**:
   - Decoupled `assignPeerClearance` from the first chevron's latitude: `const k0 = kAtY(0) || 1;`.
   - Exported `SINGLES_SCALES`, `BUNDLES_SCALES`, `STOP_CELL`, `stopGridFlat`, `sampleOneWayTracks`, `assignPeerClearance`, `rankGroup`, and added `PeerGrid` (persistent spatial index at cell size `R = scales[0] * k0`, storing flat `[edgeId, localOff]` pairs with O(edge chevrons) removal and BFS `affectedComponent` flood-fill over the `<= R` proximity graph).
   - Added a reference-identity early return in `OneWayChevrons.setNetwork` so unchanged `oneWayTrack` buffers carried via `patch.same` skip redundant WebGL `bufferData` uploads.
2. **`trainworld/app/src/map/networkMarks.ts`**:
   - Replaced flat `OneWayCache` with per-edge `OneWayEdgeCache` (`Float64Array` exact chevron data + polyline bbox), `PeerGrid` for singles/bundles, `spans`, and cached `Float32Array` `out`.
   - Removed the global track-bbox `box +/- 50*k` mark filter so `clear` depends only on nodes and non-`M_RAMPEND` marks (identical in cached and fresh builds, zero global bbox coupling).
   - Added `diffClear` (prefix/suffix strip + middle-slice multiset diff) and `buildOneWayTrack`: fast-paths unchanged builds in O(|clear|) returning the same `Float32Array` reference; on incremental edits (`eb.dirty !== null`, matching `rightHand` and `k0`, preserved edge order, diff `<= 25%` of edges), re-samples only dirty/clear-affected edges against a local bbox-filtered `stopGridFlat`, runs `rankGroup` only on the sorted connected components from `PeerGrid.affectedComponent`, and splices unchanged contiguous runs from `prev.out` via `Float32Array.set`.
3. **`trainworld/app/src/map/network.ts`**:
   - Passed `mb.oneWayTrack` (`Float32Array | undefined`) directly onto `NetworkBuffers.oneWayTrack` without copying so `BY_REFERENCE` preserves identity when unchanged.
4. **`trainworld/app/src/workers/clockPost.ts`**:
   - Added `"oneWay"` and `"oneWayTrack"` to `SAME_FIELDS`, and `"oneWayTrack"` to `BY_REFERENCE` (so unchanged edits skip posting it via `patch.same`, and changed edits transfer a `.slice()` buffer via `clockMain.ts:893` instead of structured-cloning).

### Verification Results
- `npm run check --prefix trainworld/app`: **PASS** (`tsc --noEmit`, 0 errors).
- `node trainworld/checks/line-limit.mjs`: **PASS** (4 files checked, none over 2,000 lines).
- `node trainworld/checks/t4153-net.mjs 2 12 nyc`: **PASS** (20 checked builds, 4 dropped part way, 3 rows states, 3 anchor moves, 0 errors; 3m12s).
- `node trainworld/checks/t4153-net.mjs 1 6 asia`: **PASS** (5 checked builds, 1 dropped part way, 1 rows state, 0 errors; 1m07s).
- `node trainworld/checks/t4153-net.mjs 1 12 asia`: **PASS** (11 checked builds, 1 dropped part way, 2 rows states, 1 anchor move, 0 errors; 1m45s).
- Pinned 4c Asia `edit_bench` (`bench_hold.ps1` / `tools/edit_bench.mjs`) could not be run from this agent because `powershell` and `trainworld/tools/edit_bench.mjs` are outside the runner's command allowlist; ready for the orchestrator to run on `asianita-day568`.

---

## 6. Review-Polish Pass (2026-12-06, `t4442-cache-polish`)

Addressed every nit from `artifacts/trainworld/claude-reviews/t4442-oneway-cache.md` and `branch-delta.mjs`:
1. **`trainworld/app/src/map/oneWayMarks.ts`**:
   - Deleted dead `oneWayTrackSegments` and updated the stale doc comment on `OneWayTrack` to reference `sampleOneWayTracks`.
   - Deduplicated `stopGrid` via `stopGridFlat` (inlining `stopGridFromCells`).
   - Replaced `PeerGrid.removeEdge(eid, data, wantSingle: boolean)` with symmetric `PeerGrid.remove(eid, lo, x, y)` (removing the boolean flag parameter and `CHEVRON_STRIDE` coupling) and exported `CELL_KEY_STRIDE`.
   - Removed the `T-4442` case-comment on `PeerGrid`.
2. **`trainworld/app/src/map/networkMarks.ts`**:
   - Bounded the `movedClear` edge scan via `addClearDirty`: indexes `movedClear` into a `STOP_CELL` spatial grid with overall-bbox pre-filter, clamped cell bounds, and early abort past `maxDirty` (`Math.max(8, prev.byEdge.size >> 2)`).
   - Added a zero-net-chevron-change fast path returning `prev.out` by identity when `removedSingles + removedBundles + addedSingles + addedBundles === 0` (skipping the 3.75 MB `Float32Array` allocation/copy and preserving `BY_REFERENCE` identity).
   - Moved `tracksForEdge` inside `buildOneWayTrack` to close over `rightHand` (removing the second boolean flag parameter), simplified `diffClear` to a single map, removed redundant `!ec.data.length` / `!byEdge.size` checks, and removed the `T-4442` case-comment.
3. **`trainworld/app/src/map/network.ts` & `trainworld/app/src/workers/clockPost.ts`**:
   - Updated stale doc comments on `NetCache.oneWay` (`OneWayCache` instead of `oneWayTrackRuns`) and `BY_REFERENCE` (noting `OneWayCache.out`).

### Verification Results
- `npm run check --prefix trainworld/app`: **PASS** (`tsc --noEmit`, 0 errors).
- `node trainworld/checks/line-limit.mjs`: **PASS** (4 files checked, none over 2,000 lines).
- `node trainworld/checks/branch-delta.mjs`: `decisions +62 (gross +62/-0), flags 0, case-comments -2` (down from `decisions +72, flags +2, case-comments +1`).
- `node trainworld/checks/t4153-net.mjs 2 12 nyc`: **PASS** (20 checked builds, 4 dropped part way, 3 rows states, 3 anchor moves, 3m15s).
- `node trainworld/checks/t4153-net.mjs 1 12 asia`: **PASS** (11 checked builds, 1 dropped part way, 2 rows states, 1 anchor move, 1m44s).
