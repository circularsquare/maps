# T-7122 plan: long lines and big blueprints get constructed (landing 1 of 2)

**Call made mid-build, 12-19 17:53 (orchestrator, answering t7122's question 1):** Don't quote it: the quoted URL is refused for Gemini workers too (I checked worker_allowlist.py). Since t3196-download-stall.mjs is already in your files, let its first argument be a bare port as well as a URL: when it is all digits, build http://localhost:<port>/?new=1&debug=1&acct=off&notrack inside the script (one line, keep the URL form working). Then run: node trainworld/checks/t3196-download-stall.mjs 6162 (that form is allowed). Question: "Running node trainworld/checks/t3196-download-stall.mjs http://localhost:6162/?new=1&debug=1&acct=off&notrack was refused by the command allowlist (likely because of & in the URL query string). I did not retry or work around it. May I run it with the URL quoted in single quotes, or should I run it another way?"

**Call made mid-build, 12-19 18:16 (orchestrator, to t7122):** Your build failed its Opus review (artifacts/trainworld/claude-reviews/t7122-review.md); the plan was redone as a design round and checked: trainworld/notes/T-7122-plan.md on master (read master's copy) and notes/T-7122-check2.md (two minor notes for you). Rebuild to the revised plan: drop groundLanded and its five bumps; each wait round reads the blueprint's own missing ground (road tiles, zone masks, blocks under it, the two flags) and resets the 20 s idle clock when that changes; let fetchBlueprintGround's rejection propagate so the edit is undone (catch only on a side branch); keep the slow-tile check and remove-and-redraw with its two tightenings; the held-tile case pans the view while Construct waits and must still refuse within 28 s. Rerun typecheck, t3196 (by port), t2613 and the gates, and report.

Written 12-19 against master 44ce0832b; the three fixes from notes/T-7122-check.md are folded in (the slow-tile
fixture's length, how the charge is compared, t2613's port, and no roadFeed.ts edit). Read-only: nothing was run or built. Paths are under `trainworld/app/src/` unless
they start with `trainworld/`. [S] shown by code or a report; [I] inferred.

**Differs from the Goal, plainly:** the Goal says the three "finish without freezing". Landing 1 makes Construct
finish instead of being refused, but the wait while the roads download stays: panels and edits queue behind
Construct as they do today for 20 s, now for as long as the downloads keep arriving (trains keep running). Answering
panels during that wait is a question below. The long delete is a second task (split below): its cause is not in
the code I could read.

## The three reports and their causes
- **Big blueprint can't be built** (riley, Discord #bug-reports 12-18 19:45, "unable to construct blueprints", ~US$250B
  Shenzhen in one go; 20:20 "nvm fixed randomly"). [S] `clock.worker.ts#handleEdit` makes `construct`, `constructAll`,
  `constructLine` and `rebuild` wait on `clockGround.ts#groundForBlueprint`, which waits a fixed 20 s
  (`GROUND_WAIT_MS`) for every zoom-14 road tile, terrain block and water mask under the whole blueprint, then refuses
  with `RoadsMissing` / `TerrainMissing` ("The roads here did not load. Try again."). `RoadFeed` fetches 6 tiles at a
  time (`PARALLEL`). Her own 1,760 km line needed about 800 tiles, about 130 rounds, over 20 s
  (notes/flicker-2026-12-12.md 3: her quotes kept moving until 48 s). The downloads go on after the refusal, so a retry
  later works: riley's "fixed randomly".
- **A line over 600 km crashes** (1797639847-5414ee45, 0.4.7.4, Edge, 16 GB; no save, no diagnostics file).
  [I] The same cap: at 20 s and 6 tiles a round her rate gives about 340 tiles, about 600-750 km of line at
  20-35 N, so Construct line on a longer one is refused. On 0.4.7.4 every blueprint quote and line cost also waited up
  to 20 s ahead of the queue, again after each road burst (fixed in 0.5 by T-6351), which reads as a frozen game.
  Nothing on master crashes at a length: no limit, cap or size near 600 km on the line path (searched `600`, train
  counts are u32, `place_of` allows 65k departures a stretch). natteru runs an 800 km line on 0.5.0.4 (Discord 12-19).
- **Deleting a long track hangs** (1797675733-1040af0b, beta 12-15, Chrome 120, 8 GB). Context only shows the reload
  after it (page open 1 min, `blueprintQuote` waiting 60 s, status loading): a save that takes over a minute to open.
  [S] A delete waits for no ground (`masksFor` covers route, edgePis, moveNode(s) only). The page sends one removal
  check (`removal_report`, a dry run) and one edit (`delete_parts`), never one per piece
  (`game/blueprintPick.ts#removePieces`, `#removeTracks`, `game/remove.ts#removeThing`). The sim's removal planner has
  small loops over the picked pieces inside loops over them (`wasm/links.rs` `whole_remove_targets`
  `targets.iter_mut().find`, `unlink_ops` `gone.contains`, `post_split_removal_ops` `edge_edits.iter().any`), quadratic
  but negligible below thousands of pieces. [I] Two whole-save edits on a save that big is the likeliest wait. Not
  proven: landing 2 (T-7184) measures it.

## Simplest model and invariant (landing 1)
- **Invariant:** Construct waits for the ground under the blueprint for as long as that ground keeps landing, and is
  refused only once the blueprint's own missing ground has not changed for `GROUND_WAIT_MS` (20 s, the same figure,
  now counted from the last change, not from the press). A tile that never answers is still refused at 20 s, as
  T-3196 wants, whatever else (the view, the loaded track) is loading meanwhile.
- **The model is a count read from the blueprint, not a counter kept:** each round reads how much of the
  blueprint's own ground is still missing, from the same sets `blueprintGroundMissing` already reads. No module
  state, no bumps at install sites, and ground landing elsewhere can't reset the clock. (Revised 12-19 after the
  Opus review of the first build, artifacts/trainworld/claude-reviews/t7122-review.md section 1: a global install
  counter also moved for view masks and blocks, `viewMasks` outside the queue, and `retryGround`, so one stalled
  blueprint tile plus a pan held Construct until that tile's own 45 s / 10 min fetch limit. The review holds against
  the code: `clock.worker.ts` handles `view` outside the queue and calls `viewMasks`, which runs `ensureMasks` and
  `ensureBlocks`.)
- **This is already the written rule:** docs/track-and-service.md says Construct "is refused ... while one cannot be
  fetched" and "while one of them could not be had"; only the code caps the whole wait. So no rule changes.
- **Why nothing simpler works:**
  - Building on the roads in hand: a crossing is US$10M (`ROAD_CROSSING_COST`), so a long line would be charged
    billions short, and T-5441 (the final quote equals the charge) breaks.
  - Fetching earlier: the load already starts the blueprint's roads (`openNetwork`, `roadsUnder`), the quote's watch
    fetches the rest (T-6351), drawing fetches them as it goes. riley pressed Construct while they were still coming.
    Earlier cannot help a blueprint drawn and constructed in the same minute.
  - A bigger fixed cap: any figure still refuses a big enough blueprint, and a stalled tile then holds the queue
    longer for nothing.
- **Track rules:** adds 0 rows, removes 0 (no track rule involved).

## Changes (landing 1)
- **workers/clockGround.ts**
  - `blueprintGroundMissing` and one count beside it, one owner: a private `blueprintGroundLeft(need)` giving the
    number still missing: `roadFeed.missing(need.roads)`, the zones of `need` not in `masksIn`, the blocks of
    `terrain_blocks_under(true)` not in `blocksIn`, plus 1 for each of `worldWaterIn` and `terrainIndexIn` not set.
    `blueprintGroundMissing` keeps its kinds and order (the issue name); 0 left means it returns null.
  - `groundForBlueprint`: work out `blueprintGroundNeed` once; return null at once if nothing is left. Start
    `fetchBlueprintGround(need)` and **do not swallow its rejection**: every fetch failure is already caught inside
    `ensureMasks`, `terrainIndexIntoModel`, `ensureBlocks`, `worldWaterIntoModel` and `RoadFeed.load`, so a rejection
    here is a track model crash during an install, and it must still throw out of the edit so `recover` undoes it,
    as it does on master. Attach a `.catch` only on a side branch used for the "settled" flag, so a rejection after
    the loop has already ended is not left unhandled, while the awaited promise still rejects. Then wait in rounds:
    each races the fetch against a short re-check (about 1 s); after each, read `blueprintGroundLeft(need)`; done at
    0 or when the fetch settled; when the count differs from the last round's (down, or up when the terrain index
    lands and names more blocks), reset the 20 s idle clock; refused when it hasn't changed for `GROUND_WAIT_MS`.
    Return `blueprintGroundMissing(need)` as today.
  - The worker's first build's `groundLanded` counter and its five bumps go (see Deletes).
  - `GROUND_WAIT_MS` doc: "Construct is refused once the ground still missing under the blueprint has not changed
    for this long".
- **checks/t3196-download-stall.mjs:** keep the held-tile case (refused `RoadsMissing` within `GROUND_WAIT_MS` plus
  its margin, quote and new line answered after it, trains on time). Add a slow-tile case:
  - Its own, longer blueprint: today's is about 4 km, 3-4 zoom-14 tiles, one round of `PARALLEL` = 6, so no delay
    can both stay under `GROUND_WAIT_MS` per tile and make the set exceed `GROUND_WAIT_MS + MARGIN_MS`. Draw one over
    at least 18 uncached tiles (3+ rounds), at level 0 so road crossings are charged, with each tile answered after a
    fixed delay under 20 s (10 s x 3 rounds = 30 s, over the 28 s).
  - Construct must succeed. Construct is final (no undo), so, as the first build did: remove the track it built
    (`removeEdge` on each new edge) and redraw the same route while the tiles stay in the model; its quote is then
    final at once, and Construct's charge must equal `blueprintTotalNow(v)` at that version. Before Construct the
    quote is an estimate and `blueprintTotalNow` is undefined. Two tightenings from the review: check each
    `removeEdge` answer is ok, and check the redrawn blueprint has the same length as the first (the same route).
  - `figuresPeaks.clock` stays under `CLOCK_QUIET_MS`.
  - **The held-tile case pans the view during Construct's wait** (a `view` message over new ground, so view masks and
    blocks land meanwhile) and still expects `RoadsMissing` within `GROUND_WAIT_MS + MARGIN_MS`: this is the stalled
    tile plus other ground landing that the first build got wrong.
  - The `>= 18` tile count also counts the map's own zoom-14 tiles (the route catches the whole browser context), so
    count only tile requests that come from the worker, or drop that line: the wait past 28 s and the success carry
    the case.
  - Update the check's top comment.
- **docs/track-and-service.md** (the two Construct sentences, terrain and roads): add "however long they take while
  they keep landing; refused once what is still missing under the blueprint hasn't changed for 20 s". **docs/ui-building.md** "Only Construct waits for the
  ground": unchanged.

## Readers, from a search (each with its one owner)
| Thing | Readers | Owner |
|---|---|---|
| `groundForBlueprint` | clock.worker.ts:39 (import), clock.worker.ts:679 (`handleEdit`) | clockGround.ts |
| `GROUND_WAIT_MS` | clockGround.ts:511, :538; checks/t3196-download-stall.mjs:6, :13, :14, :64, :66 (its own copy, by comment) | clockGround.ts |
| `blueprintGroundMissing` | clockGround.ts:529, :539, :545 (`finishEstimate`), :560 (`quoteGroundIn`) | clockGround.ts |
| `fetchBlueprintGround` | clockGround.ts:522, :538, :553 (`watchBlueprintGround`) | clockGround.ts |
| `within` (stays) | clockGround.ts:513, :538, :693 (`inTimeForLoad`) | clockGround.ts |
| `RoadsMissing` / `TerrainMissing` | game/issues.ts:106-107; checks/t3196-download-stall.mjs:67; checks/t2613-terrain-net.mjs:121; checks/t2901-terrain-world.mjs:7, :166 | clockGround.ts |
| sets the count reads | `masksIn`, `blocksIn`, `groundState.worldWaterIn` / `terrainIndexIn`, `roadFeed.missing` (roadFeed.ts:85-87), `terrain_blocks_under(true)` (clockGround.ts:526, :531) | clockGround.ts, roadFeed.ts |

t2613 and t2901 hold a terrain block that never lands: still refused, now 20 s after the count last changed.
Unchanged.

## Deletes
- The fixed whole-wait cap in `groundForBlueprint` (`within(fetchBlueprintGround(need), now + GROUND_WAIT_MS)`).
  `within` stays for the load and the rounds.
- From the first build in .tw-trees/t7122: `groundLanded`, its doc line and its five bumps (`ensureMasks`,
  `terrainIndexIntoModel`, `ensureBlocks`, `worldWaterIntoModel`, the roadFeed add callback), and the
  `.catch(() => {})` on `fetchBlueprintGround`.

## What the player will see
Construct on a very large blueprint, or Construct line on a line of hundreds of km, goes through once the map data
under it has downloaded, at the price the Build tab shows, instead of "The roads here did not load. Try again." While
it downloads, the ground loading tag shows as today, trains keep running, and panels and other edits wait for
Construct (today they wait up to 20 s; now as long as the download takes: about 45 s for her 1,760 km line on her
connection). A download that has really stopped is still refused after 20 s. No new text. One changelog item:
"Construct no longer fails on a very large blueprint or a very long line while the roads under it are still
loading" (area track, `--fix`).

## Not asked for
1. Download road tiles faster: `RoadFeed` runs 6 at a time; more at once (12?) would roughly halve the wait. Raise it?
2. While Construct waits, show "Loading roads, 340 of 800" on the Construct button?
3. Let panels and quotes answer while Construct waits for downloads (the model is at rest then), so nothing else
   looks stuck? Edits would still wait their turn.

## Edit time
No whole-world scan in a loop over stops, pairs or lines, no skipped cache, no new whole-save work per edit or
preview. The blueprint's need is worked out once per Construct, as today. Each round (about 1 s, only while
Construct waits) reads the count: a filter over the need's road keys, zones and the blueprint's blocks
(`terrain_blocks_under(true)`, the call `blueprintGroundMissing` already makes once). Only Construct, Construct line
and Rebuild wait, and only while their ground is missing.

## Derived state
None: the count is read from the sets that already own the ground each round, and nothing is kept between rounds
but the last count and when it changed.

## Production files
- `trainworld/app/src/workers/clockGround.ts#groundForBlueprint#blueprintGroundMissing#blueprintGroundLeft#GROUND_WAIT_MS`
  (and, against the first build, the five bumps it added in `ensureMasks`, `terrainIndexIntoModel`, `ensureBlocks`,
  `worldWaterIntoModel` and the `roadFeed` add callback go back to master's)
- Read only: `trainworld/app/src/workers/roadFeed.ts` (`missing`).
- `trainworld/checks/t3196-download-stall.mjs`
- `trainworld/docs/track-and-service.md`

## Done command and tests
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/t3196-download-stall.mjs http://localhost:<own port>/?new=1&debug=1&acct=off&notrack`: both
  cases pass. **Stop rule:** if the slow-tile case shows the figures-stopped notice, or Construct's charge differs from
  `blueprintTotalNow`, stop and report the figures.
- `node trainworld/checks/t2613-terrain-net.mjs http://localhost:<own port>/` (its default is 6491; a terrain block
  that never lands is still refused).
- `node trainworld/checks/gates.mjs --change fix`
- Fixture: t3196's own new game and drawn blueprint, its zoom-14 tile route made slow instead of held.
- Budget row: App logic (typecheck + 1 game run; the two checks are that run). No benchmarks.

## Split
- **Landing 1 (this plan), T-7122:** title "A long line or big blueprint gets constructed", Goal "Construct on her
  1,760 km line's blueprint, or one needing over 20 s of road tiles, succeeds at the quoted price".
- **Landing 2, filed as T-7184 {L:edit-speed} {goal:P1} "Deleting a long track on a big save doesn't hang":**
  - Context: report 1797675733-1040af0b (beta 12-15): deleting a long track hung until reload, twice. A delete waits
    for no download and sends one dry run and one edit; which step takes the time on a big save is not known.
  - Goal: on her Asia save, deleting the longest built track (and a long box-picked stretch) shows up in seconds, the
    slow step named in notes/T-7122.md.
  - Plan it as an Opus diagnosis first: one ignored native timing test on `asianita-day633.save`
    (`mend_tests::load_real`, T-6954's pattern), laps (`track::scans::lap`) around `removal_report` and `delete_parts`
    for the longest built piece chain, recorded in notes then dropped. Ask jasoncwx for the save.

## Estimate and builder
- Similar: T-6351 (same file, same mechanism, +141/-74) took one Astra run of 5.5 min plus its checks; T-6880's app fix
  was similar.
- Landing 1: about 60-90 lines with the check case, **30-45 min** with the check runs. **Builder: GPT-6.3 Astra** (app
  worker code and a browser check, no sim, no track rules), as T-6351.

VERDICT: simplest
