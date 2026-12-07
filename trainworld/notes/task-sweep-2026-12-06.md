# Task sweep 2026-12-06 (ready-sweep, read-only): what can start now outside track

Method: every P1/P2 head line in TASKS.md, then P3s that looked self-contained; Context and linked notes read as far as
needed. Board at the time: T-5544, T-5490, T-5550, T-5547 held; rebuild queue running (lock rebuildq-runner, 10 held
rows, 320 planned); landing lock free. Honest finding: almost every P1/P2 task is on the track lane, waiting on Anita's
check on 8800, or waiting on the queue. Few clean starts exist.

## 1. Ready now (in the order to start)

1. **T-5402** [P3, map-look] Reduce OpenFreeMap tile and style load (her 12-03 ask). Bundle style, drop unused sprites and
   ne2_shaded, raise the MapLibre tile cache, one shared Cache API store for pbf tiles. Files: MapLibre setup, BusRoads,
   RoadFeed, ferryWater under app/src (no sim, no track). Opus (a shared-cache design), App logic row: typecheck + 1 game
   run, no benchmarks. Old tree ofm-tile-style-cache is 273 behind, no agent, 3 dirty: rebase it first (agent-tree.mjs
   rebase), brief at notes/brief-ofm-tile-style-cache.md. Do not publish; a player-visible change needs no new text.
2. **T-5257** [P3, small-fixes] Fix mode filtering (tram, bus, ferry items still showing when off). Fix now, keep Choose
   modes hidden: re-enabling is post-0.5 per the task. Files: mode-list and filter code in app/src (market-rows.json etc.
   are only dirty-tree noise). Sonnet (patterned, success is a screenshot). App logic row. Stale tree mode-filtering-fixes
   (277 behind, 13 dirty, no agent) has the earlier work; brief notes/brief-mode-filtering-fixes.md.
3. **T-2511** [P3, schematic-rivers] Diagram sea fallbacks: sea ends in straight cuts at the grid edge. Rule to build is in
   notes/T-2511.md: water touching the grid border runs on past it by min(gap to nearest other part, a constant), with the
   box for placement kept on DiagramWater. Files: app sheetLines.ts (sheetMap), regions.ts placeParts, waterReal.ts. Opus
   (design call, several regions interact). UI row: typecheck + 1 screenshot (NYC real save, ?water on, zoomed out).
   Note: T-2498 (same line, tree diagram-water-cache, stale) touches the same water files; do not run both at once.
4. **T-2714** [P3, census-totals] Census check for countries still on GHSL (Peru, Chile, Ecuador, Saudi, Oman, UAE, Tunisia,
   Korea; Abu Dhabi vs Al Ain). Screening with notes/T-4647/ghsl_steps.py and writing census configs, no pack writes (the
   rebuilds then ride the queue). Files: pipeline admin_totals configs, docs/data-register.md cells, notes. Opus (data
   correctness, source choices). No table row fits (pipeline): a dry screen per country, no benchmarks. Unblocks T-2969.
   Needs reading from data/ only; claim cores if a run passes 2.
5. **T-2426** [P3, islands] Untagged car ferries over 50 km in OSM: measure with QLever/Overpass, then a rule or a decision
   to leave it. Notes say it needs a Python session outside the Gemini allowlist, which Claude has. Files: notes/T-2426.md,
   a pipeline rule only if one is chosen. Opus (rule call). Pipeline: no benchmarks; any rule rides the next rebuild.
   Lowest value on this list; start it last or leave it.

## 2. Nearly ready (the one blocker each)

- T-5501 [P2, cleanup] Retire dead track-purpose code. Blocker: it edits sim/src/track/save.rs and save/decode.rs (and
  trackPurpose.ts), so it is in the track lane; plan is ready in notes/T-5501-prep.md. Start when a track agent is free.
- T-5506 [P3] Expose mirror-status WASM reader. Blocker: edits sim/src/track/wasm/runrows.rs (track lane).
- T-1633 [P3] 26 all-China loads for signature drift (T-1634 landed 12-01, so it is unblocked in principle). Blocker: 26
  big loads need a core claim and stable China packs; t1765-cn (China rebuild) is queued. Run after that, or accept it.
- T-5382 [P2, memory] Stages 3-5 opt-in ghosting. Blocker: "after core cleanup" hold, and a design Anita should see.
- T-5504 [P2], T-4442 [P2], T-5442, T-4153, T-3550, T-3993, T-2498, T-5270 [P1]. Blocker: each needs a perf_bench or
  edit_bench run, held until the rebuild queue clears (T-5270 also waits for the post-freeze pass).
- T-1876 [P3] Australian jobs from the 2016 census. Blocker: Australia is in the queue (T-4686 regrouping); code can be
  written, packs rebuilt after.
- T-3764 [P3] Country batch 4 (Nepal, Bhutan, Sri Lanka). Blocker: world run writes packs; wait for the queue.
- T-5059 [P2] Zones in pieces. Blocker: 5 judgment calls for Anita plus the queue owning packs.
- Design asks (T-5266 emoji cosmetics, T-3654 draw on map, T-3418 isochrone, T-3836 real network names,
  T-3070/3854/3855 demand ideas, T-3853, T-3377, T-3692 bezier). Blocker: design to Anita first.
- T-3346 [P2] Timetables stage 3 onward, T-4242 [P2]. Blocker: "next week's usage" and "loads are faster" tags.
- T-5211 [P2] after the track rework; T-5456, T-5481, T-5489, T-3850, T-5138 after 0.5; T-5218 after 0.5 publish.
- Waiting on Anita (8800 check, OK, or answer): T-5278, T-5265, T-5127, T-5348, T-5349, T-5401, T-5443, T-4501, T-5217,
  T-5213, T-3738, T-3729, T-5520, T-4332 (deploy), T-3659 (after the sync), T-5464 (held until after core cleanup).
- Rebuild-queue or after-rebuild: T-4647, T-3033, T-3375, T-3568, T-3247, T-3077, T-3501, T-4020, T-2106, T-2107, T-2108,
  T-2297, T-3747, T-3754, T-1765, T-1375, T-1193, T-4686, T-4703, T-3434, T-5053 (waits on T-4562's Turkey run).
- Track lane (excluded): T-5126, T-4163, T-5423, T-5472 and the chain after it, T-5486, T-5490, T-5498, T-5529, T-5532,
  T-5537, T-5543, T-5544, T-5545, T-5546, T-3036, T-1948, T-4248, T-5499.

## 3. Archive candidates (Context says done or obsolete)

- T-4724 [P3]: "Cause found and fixed on master (63ad06282)"; only a Safari player's confirmation is left. Close it, or
  keep only if she wants that confirmation.
- T-4373 [P4]: "Not reproduced 11-27"; its Goal is "reopen if another player reports it". Nothing to do; archive.
- T-5213 [P1, releases]: parent of T-5214..T-5217. T-5214, T-5215, T-5216 and T-5243 are in ARCHIVE.md; only T-5217
  remains and is the same Anita-OK hold. Fold the parent into T-5217 and archive it.
- T-2093 [P3]: Part 1 "done 2026-11-03"; Part 2 needs a car-centred US real save that no one has asked for since. Close
  unless she still wants Chicago or Houston.
- T-2872 [P3] ("Build it only when you ask") and T-3866 [P4] (find out what "stationsworld" means, unanswered) are
  parked, not done; leave them.
- T-5053 may be done: its Context says the census_isos fix and test landed; what is left is a dry-run confirmation that
  belongs to T-4562's Turkey replan. Fold it into T-4562.
