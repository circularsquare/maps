# T-7118 plan, landing 2: an unjoined end joins the rail it meets, even a joined one

**Call made mid-build, 12-19 18:11 (orchestrator, to t7118b):** review findings: artifacts/trainworld/claude-reviews/t7118b-code-written.md (Opus, VERDICT: PASS, no findings). Run your full tests now (agent_cargo.py test --full, since the change moves routes), fix your own code if anything fails and carry on; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule. Then the gates, and report.

Read-only planner, 12-19, against master at 44ce0832b (landing 1 is 0b335dedd; T-7176, T-7152, T-7175, T-7156 checked:
none touches `meet_pairs`, `lay_joins` or the load heal). Her words: "yes lets please attach any loose ends that match up
exactly. we can fold in R90 sure." (R90 folded in landing 1.) R9's wording, approved ("7118: sure"), stays as is.

**Differs from what was filed (9c).** This joins only track ends drawn meeting a rail across ("match up exactly"). A
track that ends a whole track away from the rail across stays unjoined: the stubs left by deleting a track, by Add a
track (R90, "connections are manual"), by drawing from one picked track (R66), and the outer tracks old saves lost when
first opened in 0.5.0.3 or later. The four player reports (秋分's Taikou Dori, two box reports, Noyaxae) came with no
save, so whether their joints were drawn meeting is unknown; if they are stubs, this landing does not fix them. The
old landing 2 sketch (one fan rule in `store_joins`, `settle_old_joins` and `lay_joins`, a heal for every unpaired end,
a badge) is dropped: joining a stub a track away either moves a placed rail (Track 1) or gives trains a move a track
sideways (Track 3), and a lost merge cannot be told from a deleted track's stub in a save. Old saves not yet opened
are a question under "Not asked for".

**Goals (9b).** No refusal, rollback or moved rail is added. No goal gets less true; Track 3 gets truer.

## What changed since the old plan

- Landing 1 made `Network::meet_pairs_skip` (net/conns.rs) the one owner of "rails that meet are joined": called at
  the end of `lay_joins` on every edit, by the load heal `pair_met_ends` below `MET_PAIRS_LEVEL` (101), by I6 after
  every test edit, and by the `unjoined_meets` export that held-saves.mjs fails on.
- Its one gap: it pairs two ends only when **neither** has a pair. So an end drawn meeting a rail that already has a
  pair (a merge: a quad's outer track eased onto the double's outer rail, which is joined to the quad's inner track)
  stays a dead end the map draws as joined. The same goes for the second of two co-located ends meeting one rail:
  landing 1 pairs one to one.
- Where that happens on master (read from the code): a narrower piece drawn onto a wider end whose outer tracks were
  already narrowed, after the piece they narrowed onto was deleted. `nearest_pairs` gives each drawn track the single
  nearest track across, `store_joins` gives the new narrower piece only the matching tracks and never merges, and
  landing 1 skips the twin because the rail across is paired. The wiki ("Merges") promises the opposite: "with all of
  the incoming tracks joined into it". Landing 1's heal leaves the same twins on old saves.
- Diagnosis writer 4 (`connector_with`, the `na != nb && stored` line) is not reachable after an edit or load: every
  end at a joint has an id once `store_joins` has run (I6 checks it). Left alone.

## Simplest model and invariant

**Invariant: at a node, every track end of a 2+ track piece that has an id, is not linked and has no pair is joined to
the nearest rail across, on another 2+ track piece, that meets it within `LEAD_M`, whether or not that rail already has
a pair, unless `off_track_in` refuses the pair.** At edit time the loose ends laid by that same edit are still left
alone (landing 1's Add a track fallback). This is R9 as worded ("rails of multi-track pieces that meet there are
joined"); landing 1 made it true only where both ends were free.

One change to the owner: a candidate pair is taken, nearest first, when **either** end still has no pair (counting
pairs taken in the same pass), not only when both have none. An end without a pair takes only its nearest; a rail
that already has pairs may take more. `off_track_in` already allows a fan at a taper or a plain joint and refuses
merges at a branch window and crossing pairs, so no new guard.

Why nothing simpler works: leaving it means R9 stays false at every drawn merge, and the twins are dead ends the map
draws joined (the fault T-7118 is about). Patching the writer (`nearest_pairs` or `store_joins` taking co-located
twins) fixes one producer and leaves the old-save twins and the next producer. Draw-time fixes don't reach saves.

## Rule rows (docs/track-rules.md): 0 added, 0 removed, 0 rewritten

R9's text is now exactly what the code does. Its Check column gains the new test. No other row changes: R66 is about
new tracks; the joined twins are R9's. R13 ("joins survive track additions and deletions") still holds: only missing
pairs are added.

## Changes

- **net/conns.rs** `meet_pairs_skip`: the end filter drops "has no pair"; the pairing loop keeps a per-end "has a
  pair" flag, seeded from the stored pairs, and takes a candidate when either flag is unset; loose ends it pairs are
  still returned to be set Auto. Doc comments on `meet_pairs`, `meet_pairs_skip` and `MeetPairs` say the new rule.
  `pair_met_ends` returns nothing (its one caller, `wasm/saves.rs` `load`, ignores the nodes; review note 4).
- **save.rs** `MET_PAIRS_LEVEL` = 102, its doc comment widened; **sim/save-levels/T-7118-2.level** (no new bytes). Saves
  at 101 run the heal again; it is idempotent and only adds pairs.
- **checks/held-saves.mjs** `unjoinedMeets`: throws when the WASM has no `unjoined_meets` export (review note 2: today an
  old build passes silently).
- Unchanged but now wider through the owner: `world/reroute.rs` `lay_joins`, `invariants.rs` `EditProbe::after` (I6),
  `wasm/snapshot.rs` `unjoined_meets`, `wasm/saves.rs` `load`.
- **Docs**: track-and-service.md §6.2: the `lay_joins` sentence ("any remaining unpaired ... one to one") becomes "each
  end still without a pair takes the nearest rail across that meets it, joined or not"; "A new narrower piece takes
  only the matching tracks of a placed wider piece" becomes "... the matching tracks of a placed wider piece, and any
  of its tracks already drawn meeting the new rails"; the `MET_PAIRS_LEVEL` sentence unchanged. track-rules.md R9
  Check column. Wiki "Merges" already says this; no wiki edit.

## Deletes

- `pair_met_ends`' return value (unused).
- The "neither end has a pair" condition in `meet_pairs_skip` (replaced, not kept beside).

## Readers, from a search

Owner of the rule: `Network::meet_pairs_skip` (net/conns.rs:623). Callers: world/reroute.rs:102 (`lay_joins`),
net/conns.rs:619 (`meet_pairs`) and 711 (`pair_met_ends`), invariants.rs:537 (I6), wasm/snapshot.rs:184
(`unjoined_meets`, read by checks/held-saves.mjs:137, 193), wasm/mend_tests.rs:1422, 1445 (asserts `is_empty` and
`>=`, both hold). `MET_PAIRS_LEVEL` (owner save.rs:472): wasm/saves.rs:263, save.rs:473, wasm/mend_tests.rs:1443 (sets
the level to skip the heal; still skips at 102), docs/track-and-service.md:1211.
Owner of node pairs: `Network::set_conns` (`Op::Conns`). Readers of `conns_at(`, non-test: addtrack.rs:705;
compile.rs:423, 780, 1346, 1352, 1404, 1421 (moves, R58 `node_unusable`, `ends_paired`); ends.rs:166, 183; loops.rs:407;
net/conns.rs:223, 455, 572, 632, 721, 775, 779, 941, 957, 988, 1083, 1117, 1450 (`live_conns`, save), 1461, 1487;
save/decode.rs:647; wasm/copy.rs:331; wasm/crossovers.rs:1083-1084; wasm/flyover.rs:502; wasm/links.rs:138;
wasm/manual_crossover.rs:396-397; wasm/oneway.rs:309; wasm/rebuild.rs:32, 751; wasm/route.rs:977, 979, 1744, 1834,
1994, 2155, 2224; wasm/saves.rs:90; world/ops.rs:925; world/reroute.rs:81, 121. All read pairs as stored; an added pair
only adds a move. Two visible readers: R58's badge (compile.rs `node_unusable`) now judges a joined twin like any paired
end, and `leads_at` draws nothing for it (its rails meet).

## What the player will see

Where a wider track narrows onto a narrower one and every track is drawn running into it, every one of those tracks is
joined: a line drawn or changed through the outer tracks finds its way onto the narrower track instead of "No track
joins". This holds after drawing a double onto a narrowed quad end, and on old saves once loaded. Lines already running
keep their routes. If a newly joined outer track runs the wrong way for the track it joins, it gets the usual
converging badge, as any joined end that no train can use. Tracks that end a whole track away from the rail across
look and work as before.

## Not asked for

- Old saves from before 0.5.0.3 that are opened for the first time still drop the outer joins of a four to two joint
  (the outer tracks were joined in 0.5.0.2 and now end short). Should opening such a save keep those joins and bend the
  outer tracks' ends onto the track they join, the way opening old saves already bends other joins (a-2026-12-16-14)?
  It moves those rails once on load, and reverses T-6551's "extra merges dropped" (t6150's old clip case). I'd do it
  as its own small task only if players still bring 0.5.0.2 saves; three reports did, all before 12-16.
- Idea: a track that ends beside a narrower track with nothing to join could draw a short end mark, so a stub reads as
  an end instead of as joined (landing 1's call was no badge; this is a mark on the track end, not a warning).

## Edit time and derived state

Per edit, `meet_pairs_skip` reads the same touched nodes as in landing 1, pairwise over at most 32 ends a node, with
`off_track_in` once per taken candidate: no whole-world scan, no loop over stops or lines, no cache skipped. The load
heal scans every node once, saves below 102 only. Derived state: none.

## Done command, tests, fixture

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (moves change), then `agent_cargo.py wasm`, then
  `node trainworld/checks/gates.mjs --change fix`. At landing the orchestrator runs `held-saves.mjs` (load path) and the
  NYC figure run beside it. Budget row: Trip figures, sim. No benchmark.
- New test, join_tests.rs `t7118_a_merge_that_meets_is_joined`: as `t7118_an_edit_joins_rails_that_meet`, laid the
  game's way with `add_route`: a double, then a quad drawn off its end (R66: extras join the outermost, eased onto it).
  It must show: the joint first has four pairs; an `Op::Conns` storing them without one outer pair ends with that pair
  back; the outer quad track carries on onto the double (`track_on`). Run it on master first: it must fail there (if
  the joint has only two pairs to start with, stop and report: the fixture is not a merge).
- Stop rules: any Add a track test (`addtrack_tests.rs`, `connect_tests.rs`, the t7175 tests) whose outcome changes: stop
  and report. Any existing test whose expected pairs change: stop and ask, with the test and both pair lists. I6's
  "rails meet unjoined" firing in a suite test means a writer outside `lay_joins`: report test and writer, no loosening.
  held-saves: no route changes, no rail lost, zero unjoined meets.

## Production files

- trainworld/sim/src/track/net/conns.rs#meet_pairs_skip#meet_pairs#pair_met_ends#MeetPairs
- trainworld/sim/src/track/save.rs#MET_PAIRS_LEVEL
- trainworld/sim/save-levels/T-7118-2.level
- trainworld/checks/held-saves.mjs#unjoinedMeets
- trainworld/sim/src/track/wasm/join_tests.rs#t7118_a_merge_that_meets_is_joined
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md

## Estimate

About 40 minutes, Gemini Neon. Similar: T-7117 (37+21 lines, one track step with a test) and T-7176 (13+21); this is
about 25 lines of code, one test, two doc sentences, plus the full suite and a WASM build. After it lands, T-7118's Goal
as filed ("every rail that lines up is joined") holds, and the task closes; the old-save question above would be a new
task if she says yes.

VERDICT: simplest (one condition in the one owner landing 1 made, from "both ends free" to "either end free")
