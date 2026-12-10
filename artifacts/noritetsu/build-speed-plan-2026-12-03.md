# Build speed plan (code reading, 2026-12-03, agent a67c6fbe60ae56cde)

Rule: output must be byte-identical (lines, stations, foot, ways, along, aliases, geom/*.json, .pmtiles), one change at a time.
Logs summed: about 203 CPU-min over 120 countries (160 build_model, 43 build_tiles).

| Step | Seconds summed | Biggest |
|---|---|---|
| along (along.py) | 1,652 without ru | de 268, pl 161, fr 162, gb 88, jp 54; ru > 1,100 (today) |
| RINF (rinf.py) | 1,197 | "public line numbers": ru 65, de 53, in 48, pl 31 |
| ownership | 1,121 | piece projection: cn 83, ru 49, in 39 |
| register_way_lines | ~450 | cn 106, de 82, us 64 |
| tiles z10-z13 | ~1,800 | cn 387, us 290, de 220 |
| single-country register steps | ~1,400 | au 590, us 336 (stations 188, second track 148), cn 137 |

Memory: ru build_model at 16.3-17.0 GB (rebuild.py docstring says ~3 GB). Mostly along: ~24M shapely Points plus every (sample, section) pair kept to the end.

## Proposals, biggest first

1. along.py compute: identical section geometries measured many times (ru log: 24,822 distinct pieces of rail across 61,569 OSM sections). Group sections by the exact bytes of their coordinate arrays; measure each geometry once against each other geometry (keep the self pair); expand back to sections in index order, applying kind, high-speed and register-owner filters per section pair. Guess: ru 2-5x fewer samples, 4-20x fewer pairs; less for de (22% shared), fr (13%). Only orientation-identical copies collapse. Identity argument: same coordinates give same simplify/interpolate/dwithin results; stretch maths depends only on geometry and length.
2. along.py compute: all chunk pairs kept, then np.unique(P, axis=0) (redundant: chunks never share a sample and each is unique and sorted), then a 3-key lexsort, then a Python loop per (S, T) group. Change: chunk by whole sections; dedupe in-chunk with a 1-D int64 key pi*nsec+T; turn each chunk's groups into stretches straight away; drop the global unique; optionally drop register-disjoint pairs before sorting (de: 152,549 of ~294,000 groups dropped anyway). Guess: large part of ru's time after the first 15 min; memory ~16 GB to a few GB. Identity: final order fully set by (S, T, fr); per-group maths unchanged.
3. along.py: line_interpolate_point walks the whole line per sample (cost per section = samples x vertices). Change: cumulative lengths once per section, place samples with searchsorted using GEOS's arithmetic (sequential sqrt(dx*dx+dy*dy) sums, p0 + frac*(p1-p0)); build shapely points per chunk. Guess: ~2 min ru, 0.5-1 min de/fr/pl, several GB. Identity: np.array_equal of every sample against shapely's for every country; FMA could flip a last bit; if any differ keep shapely for points and still chunk.
4. rinf.py rel_scores: ~100 grid lookups per km in pure Python even when nothing can score (ru, in report {'none': N}). Change: skip when way_rels is empty; else vectorize per line (same sample points, bbox query on an edge tree, same distance formula elementwise, np.unique counts). Guess: 4-5 min summed. Unconfirmed that ru has no numbered relations.
5. build_model.py register_way_lines: w.intersection(buf).length and sec.distance(mid(j)) per (section, way) from Python. Change: shapely.intersection(wgeo_arr[hits], buf), shapely.length, shapely.distance(sec, mids[hits]) per section, midpoints vectorized once. Guess: 30-50% of ~450 s. (The "way fully inside the buffer" shortcut could change last bits: leave out.)
6. build_tiles.py tile_features: per-tile, per-feature intersection in Python. Change: one bulk tree.query over all clip boxes, one vectorized shapely.intersection, same per-tile feature order. Guess: 20-40% of z10-13 (~6-10 min summed). Deferred: numpy MVT writer. Not identical, not proposed: gzip 9 -> 6, clip_by_rect.
7. us_register.py place_stations (also ca, au): per station, per route, per way, a numpy mask over the whole way. Change: concatenate densified way points once with way ids, grid/tree index; per station take points in the box, keep those on its routes' ways, same mask formula. Guess: most of us's 188 s, ca ~15, au ~38. Identity: np.unique sorts and dedupes.
8. Graph builds: rinf.py track graph grid fill loops over 2.8M edges (ru) -> vectorize (near() runs np.unique, so order is free; compare grid dicts). build_model.py TrackGraph computes dist_m for every edge up front -> lazily on first use. Guess: 20-40 s each for ru, de, us, cn.
9. build_model.py build(): _rejoin calls place_all up to REJOIN_TRIES times, each re-running trace() for every gap -> cache trace(na, nb) per line. Small today.
10. au_register.py build: per kept station recomputes np.asarray(seg["pts"]) min/max per segment -> precompute bboxes (au 590 s needs a profile first; OsmTrack.trace may dominate). ownership.py wmid/mean_dist interpolate per way -> vectorize.

Proving identity: build ru, de, fr, pl, jp, us, cn before and after (build_model.py --out A|B or tools/ab.py with its own NORITETSU_AB_DIR; build_tiles.py --out), byte-compare every file; also compare intermediates in a script (along dict, sample coords, RINF grid, scores, sec_ways); record wall time and peak memory.
