# Audit of `build-speed-plan-2026-12-03.md`

Audited against [build-speed-plan-2026-12-03.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/build-speed-plan-2026-12-03.md) and the named Python modules. No files were changed and no builds were run.

---

## Proposal 1 — `along.py`: deduplicate identical section geometries

1. **In the code?** Yes. In [along.py](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L111-L193), `compute()` converts every section's points to `xy` ([L122-L124](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L122-L124)), simplifies all of them ([L134](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L134)), explodes all of them into `STRtree` segments ([L137-L141](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L137-L141)), interpolates samples for all of them ([L144-L147](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L144-L147)), and queries every sample against every segment ([L154-L159](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L154-L159)).
2. **Byte-identical?** Yes, **with four strict invariants**:
   - **Inner list order (`j` order):** `write()` ([L199](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L199)) sorts only the outer dict keys (`sorted(along.items())`), *not* the list `out[gids[i]]`. Currently `np.lexsort((fr[P[:, 0]], P[:, 1], S))` ([L165](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L165)) emits entries for section `i` ordered by target section index `j` ascending, then stretch `a` ascending. Expanding from unique geometry pairs `(u_S, u_T)` must emit/sort `out[gids[i]]` by original section index `j` (not by `(u_T, j)`).
   - **Per-section filters (`fams`, `hss`, `owns`):** Do not filter out `(u_S, u_T)` during the tree query unless *no* section pair `(i in u_S, j in u_T)` is compatible; safest is to apply `i != j`, `fams`, `hss`, and `owns` during expansion.
   - **Self-pairs (`u_S == u_T`):** Must be kept in the tree query whenever a unique geometry has `> 1` sections so `i != j` on identical geometry still pair. Keeping it in the query (rather than short-circuiting to `[0, 1000]`) also stays exact if `--d` is ever `< 2.0` (the simplify tolerance).
   - **Keying:** `xy.tobytes()` on C-contiguous `(N, 2)` `float64` arrays from `np.column_stack` ([L123](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L123)) cannot collide across shapes and distinguishes `-0.0` from `+0.0`. `STRtree` hit order changes, but `dwithin` on `(Point, 2-pt LineString)` is exact per pair and dedupe + sort erases tree order. (Note: `n_reg` in the log at [L177](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L177) can change slightly if counted after `MIN_SHARE`/`MIN_M`, which does not affect `along.json`.)
3. **Gain plausible?** Yes. For `ru` (61,569 sections over 24,822 distinct pieces), even with orientation-identical-only dedupe, 2x+ fewer samples and 4x+ fewer pairs is realistic; smaller gains on `de`/`fr` as noted.
4. **Verdict:** **Go with changes** — enforce `j`-index ordering when expanding `out[gids[i]]`, keep `u_S == u_T` in the query for multi-section geometries, and apply `fams`/`hss`/`owns` per section pair at expansion.

---

## Proposal 2 — `along.py`: section-aligned chunking, 1-D `int64` dedupe, stream stretches

1. **In the code?** Yes. In [along.py](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L152-L189), chunks are sliced by fixed `CH = 200000` points ([L154](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L154)), deduped per chunk with `np.unique(..., axis=0)` ([L159](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L159)), concatenated ([L160](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L160)), redundantly deduped globally with `np.unique(P, axis=0)` ([L163](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L163)), and lexsorted globally ([L165](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L165)).
2. **Byte-identical?** Yes, **with two critical fixes**:
   - **Explicit `np.int64` casting (Windows `int32` overflow):** On 64-bit Windows, `np.arange` / integer arrays can be `int32` depending on NumPy version. `pi * nsec + T` will overflow `int32` (`2.4e7 * 6e4 = 1.44e12 > 2.14e9`). Cast explicitly to `np.int64` and use chunk-local indices.
   - **Key bit-order for `(S, T, fr)` sort:** The plan's `pi * nsec + T` sorts by `(pi, T)`, not `(S, T, fr)`. Instead, pack `((S - s0).astype(np.int64) * np.int64(nsec) + T.astype(np.int64)) * np.int64(MAX_SAMPLES) + (pi - sec_start[S]).astype(np.int64)`. Because `fr` is strictly increasing with `pi - sec_start[S]` within each section `S`, a single `np.unique` on that 1-D `int64` key both dedupes and sorts into the exact `(S, T, fr)` order of [L165](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L165).
   - **Chunk `pts` here too:** Also call `shapely.line_interpolate_point` per section-chunk instead of materializing all 24M `Point`s at [L147](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L147).
   - (If combined with Proposal 1, register-disjoint pre-filtering is moot because `owns` is per-section and runs during expansion.)
3. **Gain plausible?** Yes. Dropping the global `np.unique(P, axis=0)`, global `lexsort`, and full-dataset `pts`/`pairs_all` retention directly addresses `ru`'s 16–17 GB RAM peak and post-query CPU time.
4. **Verdict:** **Go with changes** — use explicit `np.int64` packing `((S - s0) * nsec + T) * MAX_SAMPLES + local_k`, and move `shapely.line_interpolate_point` inside the section-chunk loop.

---

## Proposal 3 — `along.py`: replace `line_interpolate_point` with NumPy `searchsorted`

1. **In the code?** Yes. [along.py:147](file:///C:/Users/anita/projects/maps/noritetsu/along.py#L147) calls `shapely.line_interpolate_point` on unsimplified `geos` for every sample all at once.
2. **Byte-identical?** **High risk of failing strict byte-identity.**
   - GEOS computes cumulative segment length sequentially in C++ (`std::hypot` or `std::sqrt`), while NumPy `np.cumsum` / `np.sqrt` can differ by 1 ULP (FMA, SIMD/pairwise sum, `hypot` vs `sqrt`).
   - Repeated consecutive vertices create zero-length segments (duplicate `cumlen` entries), where `searchsorted(side=...)` and division must match GEOS's exact boundary logic.
   - Any 1-ULP shift on a sample sitting right at `30.0 m` flips `dwithin`, changing `along.json` — and even if it passes today, a future GEOS or NumPy update can break it.
   - Meanwhile, chunking `shapely.line_interpolate_point` inside Proposal 2 already captures the memory win with 100% guaranteed identity, and Proposal 1 already cuts the number of interpolated points by 2–5x on `ru`.
3. **Gain plausible?** Overstated once Proposal 1 reduces unique sections and Proposal 2 chunks `pts` for RAM.
4. **Verdict:** **Drop** the NumPy `searchsorted` replacement; keep `shapely.line_interpolate_point` chunked per section-chunk in Proposal 2.

---

## Proposal 4 — `rinf.py`: skip empty `way_rels` / vectorize `rel_scores`

1. **In the code?** Yes. [rinf.py:1422-1442](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L1422-L1442) (`rel_scores`) loops over every segment of every traced section in Python, calling `track.near(..., REL_NEAR_M)` ([L1435](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L1435)) at least once per segment (`k = max(1, int(seg // 100))`), even when `way_rels` is empty or `no_ref(base_of[lid])` is True ([L1459-L1460](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L1459-L1460) immediately discards `scores[lid]`).
2. **Byte-identical?** Yes, with care:
   - Skipping when `not way_rels` (or when no track edge has `int(track.ew[e]) in way_rels`) and skipping `no_ref(base_of[lid])` lines is 100% identical (`{}`).
   - In the vectorized path: keep `dist_m` in Python for `seg` -> `k` (fast, avoids any 1-ULP `np.cos` vs `math.cos` flip at `seg == 100.0`). Build the edge `STRtree` **only over edges with `ew[e] in way_rels`**. Query with a slightly padded bbox (`REL_NEAR_M + 1e-6`), then apply the **exact** distance formula from `Track.near` ([rinf.py:647-651](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L647-L651)) elementwise (`dx, dy`, `L2 = np.maximum(..., 1e-9)`, `t = np.clip(...)`, `d = np.hypot(...)`, `d <= REL_NEAR_M`). Do *not* use GEOS `dwithin`.
   - Dedupe `(sample_idx, rel_id)` with `np.unique` (using `np.int64` if packed) and count hits per `rel_id`. Downstream consumers sort by `(v, r)` ([L1461](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L1461), [L1520](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L1520)), so dict order does not matter.
3. **Gain plausible?** Yes (4–5 min summed across `ru` 65 s, `de` 53 s, `in` 48 s, `pl` 31 s, etc.). Restricting the edge tree to `ew in way_rels` ensures a win even if `ru`/`in` have named (unnumbered) `infra` relations so `way_rels` is non-empty.
4. **Verdict:** **Go with changes** — also skip `no_ref` lines before `rel_scores`, index only edges with `ew in way_rels`, pad bbox by `1e-6`, and keep exact `dist_m` for `k`.

---

## Proposal 5 — `build_model.py`: vectorize `register_way_lines`

1. **In the code?** Yes. [build_model.py:3013-3050](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L3013-L3050) loops `for j in tree.query(buf):` calling `w.intersection(buf).length` ([L3044](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L3044)) and `sec.distance(mid(j))` ([L3046](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L3046)) in Python.
2. **Byte-identical?** Yes:
   - `shapely.intersection(wgeo_arr[hits], buf)`, `shapely.length(...)`, `shapely.line_interpolate_point(wgeo_arr, 0.5, normalized=True)`, and `shapely.distance(sec, mids[hits])` call the same GEOS C functions as their scalar methods.
   - Iterating `hits` in `tree.query(buf)` order preserves `beside` order and `near[j] += got / wlen[j]` summation order.
   - **Trap to avoid:** Do *not* filter `tree.query(buf)` with `predicate="intersects"` before updating `beside`/`dist[j]`: a way whose bbox overlaps `buf` without intersecting `buf` gets `got = 0.0`, which can still update `dist[j]` if another section of the same line intersects way `j` ([L3048-L3049](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L3048-L3049)). However, you **can** do `shapely.prepare(buf)` and only call `shapely.intersection` on `hits[shapely.intersects(buf, wgeo_arr[hits])]` (setting `got = 0.0` for the rest while still computing `dj` for all `hits`) — 100% byte-identical and avoids wasted `GEOSIntersection_r` calls on bbox false positives.
3. **Gain plausible?** **30–50% of ~450 s is optimistic** for vectorization alone, because `GEOSIntersection_r` C++ work and `sec.buffer` dominate Python dispatch (likely 10–20% alone; closer to 25–40% if you add the `prepare(buf)` + `intersects` guard above).
4. **Verdict:** **Go with changes** — add `shapely.prepare(buf)` + `shapely.intersects` to skip `intersection` on disjoint bbox hits while keeping `got = 0.0` and `dj` for every bbox hit.

---

## Proposal 6 — `build_tiles.py`: bulk `tree.query` + vectorized `shapely.intersection`

1. **In the code?** Yes. [build_tiles.py:513-542](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L513-L542) (`tile_features`) loops over `cand` tiles in Python, calls scalar `tree.query(clip)` ([L524](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L524)), and loops `for i in hit: piece = geoms[i].intersection(clip)` ([L528-L529](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L528-L529)).
2. **Byte-identical?** Yes, **with one strict invariant**:
   - **Preserve per-tile `gi` order:** `encode_tile` ([L553-L573](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L553-L573)) writes features to MVT in list order, so reordering `lines` inside a tile changes `.pmtiles` bytes. Bulk `tree.query(clips)` returns `(ti, gi)` ordered by `ti` ascending and, within each `ti`, in the same traversal order as scalar `tree.query(clip)`. Group by `ti` using boundary splits (`np.flatnonzero(ti[1:] != ti[:-1]) + 1`) without re-sorting `gi`.
   - **Memory:** Chunk the bulk `shapely.intersection(geoms_arr[gi], clips[ti])` (e.g. 50k pairs at a time) so z13 on `cn`/`us`/`ru` does not materialize all clipped geometries simultaneously.
   - `shapely.intersection` calls the same `GEOSIntersection_r` as `.intersection`.
3. **Gain plausible?** **20–40% of z10–z13 (~6–10 min) is likely optimistic.** `encode_tile` (pure-Python `mapbox_vector_tile.encode` + constructing a new `LineString(co)` per feature at [L558](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L558) + `gzip.compress` at level 9 at [L573](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L573)) and the Python `LineString`/`simplify` loop ([L485-L497](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L485-L497)) are untouched. Profile `tile_features` vs `encode_tile` on one country first.
4. **Verdict:** **Go with changes** — chunk bulk `intersection`, preserve per-tile `gi` order without re-sorting, and also vectorize `shapely.simplify` in [L485-L497](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L485-L497).

---

## Proposal 7 — `us_register.py` (and `ca`, `au`): spatially index densified way points in `place_stations`

1. **In the code?** Yes. [us_register.py:1389-1401](file:///C:/Users/anita/projects/maps/noritetsu/us_register.py#L1389-L1401) (reused directly by [ca_register.py:59](file:///C:/Users/anita/projects/maps/noritetsu/ca_register.py#L59)) and [au_register.py:829-841](file:///C:/Users/anita/projects/maps/noritetsu/au_register.py#L829-L841) loop per station -> per route -> per way, scanning every way of long-distance routes with a full NumPy mask (and re-scanning shared ways across routes).
2. **Byte-identical?** **Yes, 100%.** Query a strict superset box (pad `ALONG_R_M` by `+ 1e-6` deg), filter to `wid in station_ways`, and apply the exact same mask formula from [us_register.py:1395-1396](file:///C:/Users/anita/projects/maps/noritetsu/us_register.py#L1395-L1396) / [au_register.py:835-836](file:///C:/Users/anita/projects/maps/noritetsu/au_register.py#L835-L836). Both callers immediately run `P = np.unique(np.round(np.vstack(pts), 6), axis=0)` ([us_register.py:1401](file:///C:/Users/anita/projects/maps/noritetsu/us_register.py#L1401), [au_register.py:841](file:///C:/Users/anita/projects/maps/noritetsu/au_register.py#L841)), which sorts and deduplicates, erasing order and multiplicity.
3. **Gain plausible?** Yes — most of `us`'s 188 s, `ca` ~15 s, `au` ~38 s (~240 s total for ~20 lines of code).
4. **Verdict:** **Go.**

---

## Proposal 8 — Graph builds: `rinf.py` grid fill + `build_model.py` `TrackGraph` lazy `dist_m`

1. **In the code?** Yes:
   - [rinf.py:622-629](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L622-L629): Python loop over all edges (2.8M in `ru`) populating `self.grid[(i, j)]`.
   - [build_model.py:2027-2046](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2027-L2046): `TrackGraph.__init__` computes `dist_m(*self.xy[prev], *self.xy[n])` for every edge up front.
2. **Byte-identical?** Yes, with two details:
   - `rinf.py`: `self.grid` is only read in `Track.near` ([rinf.py:641-646](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L641-L646)), which immediately runs `np.unique(np.concatenate(cells))`, so per-cell edge order is irrelevant. Use `np.floor_divide(..., GRID_M).astype(np.int64)` (not truncation) to match Python `int(x // GRID_M)` for negative coordinates.
   - `build_model.py`: `dist_m` ([build_model.py:133-136](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L133-L136)) is symmetric (`lat1 + lat2` commutes; `dx`/`dy` negate; `math.hypot(-dx, -dy) == math.hypot(dx, dy)` in IEEE 754). Computing `dist_m` lazily on first traversal in `path()` ([L2067-L2068](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2067-L2068)) is bit-identical as long as `self.adj[u]` neighbor insertion order is preserved.
3. **Gain plausible?** 20–40 s each for `ru`/`de`/`us`/`cn` is a bit high for just these two loops (~10–25 s is more likely), unless you also clean up the other 2.8M-edge comprehensions in `rinf.py:Track.__init__` (see Missed #3).
4. **Verdict:** **Go with changes** — use `np.floor_divide` in `rinf.py`, preserve `adj[u]` order in `TrackGraph`, and include Missed #3 (`rinf.py:612-618`).

---

## Proposal 9 — `build_model.py`: cache `trace(na, nb)` per line for `_rejoin`

1. **In the code?** Yes. `trace(na, nb)` ([build_model.py:2332-2345](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2332-L2345)) is called inside `place_all`, which `_rejoin` ([L886-L914](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L886-L914), invoked at [L2483-L2495](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2483-L2495)) calls up to `REJOIN_TRIES + 2` times per split line.
2. **Byte-identical?** **Yes, 100%.** `trace` is pure for a given line, and its returned `(xy, ids, how)` arrays are only sliced ([L2437-L2441](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2437-L2441)), never mutated. (Side note: `own` at [L2329](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2329) is shadowed by `own = {rid: ...}` at [L2360](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2360), so `trace()` mutates the stop-set dict by inserting `"g"`; renaming the graph dict to `own_g` is cleaner and identical.)
3. **Gain plausible?** "Small today" — accurate.
4. **Verdict:** **Go.**

---

## Proposal 10 — `au_register.py` seg bboxes + `ownership.py` `wmid`/`mean_dist`

1. **In the code?** Yes:
   - [au_register.py:1224-1231](file:///C:/Users/anita/projects/maps/noritetsu/au_register.py#L1224-L1231) recomputes `np.asarray(seg["pts"])` and min/max per `(kept_pl, seg)`. (The exact same pattern is in [us_register.py:2369-2376](file:///C:/Users/anita/projects/maps/noritetsu/us_register.py#L2369-L2376).)
   - [ownership.py:473-481](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L473-L481) (`mean_dist`) and [ownership.py:557-558](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L557-L558) (`wmid`) call scalar `.interpolate(..., normalized=True)` in list comprehensions.
2. **Byte-identical?** **Yes, 100%.** For `mean_dist` ([L476](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L476)), pass `np.arange(n) / (n - 1)` (not `np.linspace`) to `shapely.line_interpolate_point` to guarantee bit-exact parity with `[i / (n - 1) for i in range(n)]`.
3. **Gain plausible?** Small on its own; as the plan notes, AU's 590 s needs a profile first (`OsmTrack.trace` likely dominates).
4. **Verdict:** **Go** (apply the bbox precompute to [us_register.py:2371-2376](file:///C:/Users/anita/projects/maps/noritetsu/us_register.py#L2371-L2376) too).

---

## Missed

1. **`rinf.py` Pass 2 re-traces every section whose line has no OSM relation (`own_of` missing/empty) — [rinf.py:1332-1349](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L1332-L1349), [1547-1555](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L1547-L1555).**
   - `tr = trace_all(own_of)` runs Dijkstra again for *every* section in Pass 2 even when `own_of.get(s["line"])` is `None` — identical inputs to Pass 1 (`tr1`). In countries with `{'none': N}` (like `ru` and `in`, where `own_of` is empty), Pass 2 duplicates 100% of Pass 1's tracing work; in every other RINF country it duplicates tracing for every unnumbered/relationless line.
   - Reusing `tr1[s["sol"]]` when `not own_of.get(s["line"])` is ~3 lines, **100% byte-identical**, and cuts up to half of RINF's tracing time.
2. **`ownership.py` piece projection (`1,121 s` summed — #3 cost in the plan's table, unaddressed) — [ownership.py:253-320](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L253-L320), [750-757](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L750-L757).**
   - `project()` calls `tree.query_nearest(mids, max_distance=float(pad.max()), ...)` ([L304](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L304)): if a line has even one companion way (`COMP_FAR_M = 600 m` or `DECLARED_FAR_M = 3500 m` vs `OWNER_SEC_M = 160 m`), `pad.max()` inflates the nearest search radius for *every* piece of that line. Partitioning pieces by radius band (normal vs far) is 100% byte-identical.
   - More broadly, `ownership` is 1,121 s total (`cn` 83 s, `ru` 49 s, `in` 39 s), so profiling `segs_of`/`project` vs `directional_pairs` ([L1091-L1150](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L1091-L1150)) is much higher leverage than Proposal 10's `wmid`.
3. **`rinf.py:Track.__init__` per-edge tag comprehensions — [rinf.py:612-618](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L612-L618).**
   - Right above Proposal 8's grid loop, `Track.__init__` does three separate 2.8M-element comprehensions of `self.way_tags[w].get(...)` for `slow`, `fast`, and `lr`. Computing those three booleans *per way* (~10–20x fewer items) and indexing by way is 100% byte-identical.
4. **US `us_register.py` "second track" 148 s (in the plan's table, no proposal) — [us_register.py:2352-2496](file:///C:/Users/anita/projects/maps/noritetsu/us_register.py#L2352-L2496).**
   - That 148 s log delta covers `OsmTrack`, per-line `track.trace`, the uncached bbox loop ([L2371-L2376](file:///C:/Users/anita/projects/maps/noritetsu/us_register.py#L2371-L2376)), and `track_apart_m` ([L1029-L1050](file:///C:/Users/anita/projects/maps/noritetsu/us_register.py#L1029-L1050), scalar `interpolate` + `tree.nearest`). Needs a quick profile alongside AU's 590 s.
5. **Duplicate disk loads of `ways.pkl` / `rels.pkl` / `coords.npz` and `ways.json` / `lines.json`.**
   - `build_model.py` loads `ways.pkl`/`rels.pkl`/`coords.npz` in `build()`, again in [rinf.py:1167](file:///C:/Users/anita/projects/maps/noritetsu/rinf.py#L1167), and a third time in [build_model.py:2968-2973](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2968-L2973) (`register_way_lines`).
   - `build_tiles.py` reads `ways.json` 4 times ([L245](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L245), [L276](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L276), [L287](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L287), [L398](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L398)/[L327](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L327)) and `lines.json` 3 times ([L247](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L247), [L289](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L289), [L350](file:///C:/Users/anita/projects/maps/noritetsu/build_tiles.py#L350)).

---

## Order

Ordered for fastest, lowest-risk, 1–2 core verification on small countries first, then big-country payoff:

1. **Missed #1 (`rinf.py` Pass 2 skip when `own_of` empty/missing):** 3 lines, 100% obviously identical, test on a small RINF country (`be`/`lu`), huge immediate win on `ru`/`in`.
2. **Proposal 2 (`along.py` section-aligned chunking + chunked `line_interpolate_point` + 1-D `int64` `(s_local, T, local_k)` dedupe):** Fixes the 17 GB RAM cliff first so `ru` can actually be A/B tested safely on low memory; test on `be`/`ch` first, then `pl`/`de`/`ru`.
3. **Proposal 1 (`along.py` geometry dedupe, with `j`-order expansion):** Stacks cleanly on Proposal 2 for the biggest single CPU speedup; test on `be`/`ch`, then `pl`/`de`/`ru`.
4. **Proposal 4 (`rinf.py` `rel_scores` skip + `way_rels`-filtered vectorized edge tree):** Clean win on `be`/`cz`/`pl`/`de`/`ru`/`in`.
5. **Proposal 7 (`us_register.py` + `au_register.py` `place_stations` spatial index):** ~240 s saved across `us`/`ca`/`au`; test on `ca` first (small), then `au`/`us`.
6. **Proposal 5 (`build_model.py` `register_way_lines` vectorized + `prepare(buf)`/`intersects` guard):** Test on `be`/`jp`, then `de`/`cn`/`us`.
7. **Proposal 8 + Missed #3 (`rinf.py:Track.__init__` grid + per-way tags, `build_model.py:TrackGraph` lazy `dist_m`):** Test on `be`/`pl`, then `ru`/`de`.
8. **Proposal 6 (`build_tiles.py` chunked bulk `tree.query` + `shapely.intersection` + vectorized `simplify`):** Profile `tile_features` vs `encode_tile` on a small country (`be`/`ch`) first to confirm how much of z10–z13 is actually in `tile_features` before investing further.
9. **Proposals 9 & 10 (`_rejoin` trace cache, `au`/`us` seg bboxes, `ownership.py` `wmid`/`mean_dist`) + profile `ownership.py` (`1,121 s`) and `au_register.py` (`590 s`):** Quick cleanups plus profiling the two biggest remaining unprofiled buckets.

AUDIT DONE
