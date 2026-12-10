# Build speed plan audit: PARTIAL (stopped 2026-12-03 ~16:35 UTC on the coordinator's word)

Code reading only. No runs, no edits, no core claim held. Environment: shapely 2.0.5, GEOS 3.11.4, numpy 2.0.2.
Context seen: ru build_model log 2026-12-03 10:59 shows along starting at 829 s (65,029 sections, 3.13M segments,
24.2M samples) with no finish line. The rebuild3 run (ru us it, -j 3) was still going at 16:33 UTC; 7 GB of 64 GB free.

## along.py (proposals 1-3): checked against the code

- along.compute is pure (reads lines, geoms, foot; mutates nothing), and build_model calls it with no sec_hs,
  so along.json is the only output it touches. Cheap identity test: run new compute on dist/data/<cc> inputs
  (as along.py main does) and compare with the shipped along.json; run old compute from files only where they
  differ, to tell a file-roundtrip effect from a real change. That avoids rebuilding ru twice.
- Order: out[gid] lists come in (S index, T index, fr) order; write() sorts by gid. fr ties in a (S,T) group
  cannot happen (linspace strictly increasing, n >= 3, pairs deduped per sample), so order is fully set.

1. Dedupe identical geometries: GO, with these details.
   - Key on xy.tobytes() (scaled C-contiguous array); same bytes give same LineString, simplify, segments,
     samples, length, ns, gap. dwithin results are exact per pair, independent of tree contents.
   - Keep the (U,U) self pair; expand per section pair skipping i == j, then apply fam, hs, then owns in that
     order (n_reg counted only after fam/hs pass, as now).
   - Unique-level prefilter must be a superset: fam bitmask overlap and "some hs combination compatible".
   - Emit per section i ascending, j ascending inside, so duplicate gids (if any) append in the same order.
2. Chunk by whole sections, 1-D key dedupe, stretches per chunk, drop global np.unique: GO.
   Global np.unique is indeed redundant (chunks have disjoint, increasing pi). Within U, pi order == fr order,
   so lexsort((pi, V, U)) replaces the fr sort. Combine with 1 as one change (same function).
3. Own interpolation instead of line_interpolate_point: GO WITH CHANGES (separate step after 1-2).
   GEOS 3.11 path: InterpolateNormalized = Interpolate(d * Length::ofLine); getLocationForward picks the first
   segment with totalLength + segLen > d (sequential sums = np.cumsum per geometry, NOT one cumsum over the
   concatenation); frac = (d - before)/segLen; point = (p1 - p0)*frac + p0, with frac <= 0 -> p0, frac >= 1 -> p1,
   d <= 0 -> first vertex, past the end -> last vertex. Use searchsorted(cum, d, side="right").
   Verify np.array_equal of every sample against shapely for every country (cheap, no tree); if any differ,
   keep shapely for the points but still build them per chunk (memory win stays).
   The gain guess (~2 min ru) may be low: cost is samples x vertices per section; measure in the 1-2 run first.

## Other proposals (first read only, not fully audited)

4. rinf.py rel_scores: skip-when-empty is exact but only fires when way_rels is empty; every relation in way_rels
   already matters (has a ref or a name), so filtering gains nothing. scores only feed sorted((v, r)) and max((v, r)),
   so dict order is free; vectorizing is exact if the same formula order is kept. Likely GO WITH CHANGES; ru's
   way_rels not yet checked ('none': 1204 does not prove it empty).
5. register_way_lines: per-section shapely.intersection / length / distance arrays keep tree.query order, so
   near[j] summation order is unchanged. Likely GO; modest gain.
6. build_tiles tile_features: bulk query should keep per-tile hit order (same per-geometry GEOS query); out insertion
   order comes from a set of int tuples (deterministic). Not checked whether the writer depends on that order.
   Likely GO, later; needs .pmtiles byte-compare.
7. us_register place_stations: exact if the mask keeps the same operation order (|a-lon| * cos * 111320) and the
   index prefilter is a superset; np.unique makes point order free. Likely GO, us/ca/au only.
8. rinf Track grid vectorize: numpy floor_divide should match Python float //, but compare grid dicts; check nothing
   iterates grid besides near(). TrackGraph lazy dist_m not read yet.
9, 10: not read. 9 is small by the plan's own account; 10 needs a profile first.

## Missed / to note
- rebuild.py docstring says ru peaks near 3 GB; the plan reports 16-17 GB. Not measured here.


## After reading the Gemini Neon audit (2026-12-03 ~16:50 UTC)

Agree with its verdicts, with these notes (the safer path is taken in each):
- P3 dropped (Gemini) where I had "go with changes": safer, and P1+P2 made it unneeded (ru along 209 s now).
- Missed #1 (pass 2 reuses tr1): reuse only when own_of.get(line) is None. Gemini says "missing/empty";
  an empty set is NOT the same call (cf() then charges OFF_LINE_COST on every edge). own_of never holds an
  empty set today, but the code checks "is None".
- P2 key packing: as Gemini, ((S - s0) * nsec + T) * MAX_SAMPLES + k; k < ns <= MAX_SAMPLES so it is exact.
- P4: Gemini's STRtree over relation edges plus exact Track.near formula, done with GEOS dwithin(REL_NEAR_M + 1 cm)
  as the candidate filter (a superset) and Track.near's numpy formula deciding; no_ref lines skipped.
- P8: Track.__init__'s grid loop already used numpy-scalar floor division (self.ax[e] is np.float64), so the
  vectorized floor_divide is the same ufunc. Verified by a check copy that builds both grids.
- build_tiles.py writes dist/data/<cc>/track_extra.json even with --out (mark_track_of_lines). Any tile trial
  must redirect that write; not noted in either audit.


## Phase 2 results (2026-12-03, 1 core, PYTHONHASHSEED=0, OMP_NUM_THREADS=1)

Landed (working tree, uncommitted): rinf.py Missed #1, P4, P8 + Missed #3; along.py P2 + P1; us_register.py and
au_register.py P7; ownership.py P10 (wmid, mean_dist only); tools/rebuild.py memory note.
Not done: P3 (dropped), P5 / P8 TrackGraph / P9 (build_model.py, waiting on the commit), P6 (profiled, not worth it
yet), P10 au/us seg bboxes (place_node inserts into lg.segs during the loop; needs a look first), Missed #2, #4, #5.

Builds (build_model, wall s / peak working set GB, before -> after, all byte-identical):
- be 87/0.83 -> ~70/0.50; cz 161/1.37 -> ~125/0.95; pl 335/3.80 -> 265/1.54 (check build)
- ca 145/0.68 -> 148/0.65 (check build); au 764/1.09 -> 764/0.94 (check build)
- us 682/3.05 -> 563/3.06; de 850/6.83 -> 708/3.53
- ru: today's rebuild 3471 s (2 threads, 3 builds at once), 16-17 GB -> 827 s / 4.27 GB; identical to dist/data/ru
  except key order in aliases.json and geom/r38fd5c1899.json, which also differ between seed-0 and seed-1 builds of
  the same code (hash-seed order, not these changes).
along.compute alone vs shipped along.json, all SAME: be, cz, ie, nl, pl, de, fr, jp, us, cn, ru.
  pl 139 s/3.26 GB -> 44 s/0.59; de 236 s/5.45 GB -> 89 s/1.08; ru >2500 s/16-17 GB -> 209 s/2.64.
Check copies (old and new side by side in one build): P4 scores 0 differ (be, cz, pl); P7 points 0 differ (ca 558,
au 1135, us 1763 stations); P8 flags and grid same (be, cz); P10 wmid same (be, cz).
Tiles profile (cz, orig, 66 s under cProfile): tile_features ~30 s (intersection itself ~7 s, the rest per-piece
shapely property calls), encode_tile ~26 s (mapbox_vector_tile). Bulk query + intersection would save well under 10%.
