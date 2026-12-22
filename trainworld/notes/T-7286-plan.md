# T-7286 plan: delete the old Left/Right join model (and T-6746's load pass)

**Call made mid-build, 12-20 14:46 (orchestrator, to t7286):** review findings: trainworld/notes/T-7286-review.md (Opus). Mid-build call (orch 12) on its PLAN CHANGE: settle_side_joins pairs a single set to run one way with the tracks that carry its way, and uses the saved side only for automatic-way singles, so old saves' lines keep running. Fix the other findings too: way_conns in oneway_plan reads ways from before the edit; link_vote must not count pairs to single-track pieces; the conversion test must narrow a pair to both tracks; the Delete path narrows when it writes Link; stale comments. Then fix your two failing tests' setup (lay track the game's way), the full agent_cargo.py test --full, held-saves.mjs --landing (any route change: stop and report, don't pin), and gates. Ask before changing an existing test's expected result.

**Call made mid-build, 12-20 14:55 (orchestrator, answering t7286's question 1):** A. R12 and her 12-16 yes (goal T6) win: remove way_conns from oneway_plan, so reversing a track keeps its joins as laid, as on master; change only your own new laying test to assert that. The three existing tests stay as they are and must pass. Note in your report that the plan's check gap 2 is dropped for R12. Then the full suite, held-saves --landing and gates, and report. Question: "Full suite after review fixes: 1201 passed, 3 failed (t6487_setting_a_way_keeps_the_link, t3103_badge_only_where_moves_cross, t7117_set_way_carries_past_a_crossover_end). All 3 fail because plan item 1 (check gap 2) wired way_conns into oneway_plan, which moves a linked single onto the other track on One way. That directly contradicts T-6487 / rule R12 (her 12-16 yes, goal T6: reversing a track never moves what it joins). Options: (A) remove way_conns from oneway_plan (keeping joins as laid per R12, as master and T-7286-check.md option 1 do) and update the new laying test to assert reversing k"

**Call made mid-build, 12-20 15:43 (orchestrator, to t7286):** Diagnosis (Opus, notes/T-7286-diagnosis.md in your tree; read it): turning old Left/Right joins into Join::Link cuts the second track and moves the load mend; on all four failing saves, loading old codes 1 and 2 as Join::Auto matches master (NY 14968.6 with L0 running, game-212 3133616.9, Helsinki L10 turns at its station). Orchestrator's call: decode old codes 1 and 2 as Join::Auto and delete old_side_joins, settle_side_joins and their calls (world/load.rs, wasm/copy.rs paste, the decode sites). Player-set ways stay in the record; automatic ways may change on load (her a-48). Change t7286_old_side_joins_convert_to_link_on_load to expect Auto (this expected-result change is approved here). Then rebuild your WASM (agent_cargo.py wasm), run held-saves.mjs --landing --new trainworld/app/src/wasm/track, the full Rust suite and the gates, and report. If held-saves still fails, stop and report the failures; pin nothing. The general rule still holds: ask before any other expected result, a loosened check or a rule changes.

**Call made mid-build, 12-20 16:17 (orchestrator, to t7286):** Diagnosis 2 (Opus, notes/T-7286-diagnosis2.md in your tree; read it). All 4 failures are the tree's; master's verdict is clean. Orchestrator's calls: (1) Keep decoding old codes 1/2 as Join::Auto. (2) NY boblovespi L29 and game-212 L24 come from deleting the side lock in the load pair repair: record each side-joined end (edge << 1 | end, left) in a load-only list, used only by pair_window/off_track_in during the load repair to lock the branch window to the saved side as master's join_side/join_locked did, and cleared right after that repair. No Link, no way vote, nothing stored after load. (3) Sao Paulo day-925 L16 and L17 stay as the tree routes them: L16 is an accepted change (automatic singles load two-way, her a-48), L17 is a route master gets wrong (T-7253); I pin both at landing with the reason, you pin nothing. Then agent_cargo.py wasm, held-saves.mjs --landing --new trainworld/app/src/wasm/track, the full Rust suite and the gates, and report. If anything other than SP L16/L17 still fails, stop and report it.

**Call made mid-build, 12-20 22:39 (orchestrator, to t7286):** The landing's rebase onto master stopped on one conflict: sim/src/track/net/copy.rs, which master has deleted (T-7291). Your tree is mid-rebase. Take master's side: the file goes (git rm trainworld/sim/src/track/net/copy.rs), then run: node trainworld/checks/agent-tree.mjs continue t7286. If anything still names it, or anything new on master uses the side joins you deleted, fix that too. Then run the closing checks. Held saves should show one accepted change only, Sao Paulo day-925 line 16; report any other.

**Call made mid-build, 12-20 23:27 (orchestrator, answering t7286's question 1):** Yes, B. It only changes the test's setup and keeps every expected result: a stored Join::Link is how a player's join is held once your change lands, while the old side codes load as automatic. Conditions: do the link after part 4, so parts 1 to 4 still test the save as it loads; make it through the call the game uses, not by writing the field; assert that E1744 is still two-way (0) after the link and before E1745 is toggled, so step 5 really goes 0, 1, 0; one comment line on why the link is there. If E1744 is already 1 straight after the link, stop and report that instead. Then finish the closing steps and report. If agent_cargo.py stops saying it cannot create cores.json.lock from inside the sandbox, that is two jobs meeting at the lock: run the same command again. Question: "After rebasing onto master, 1206 of 1207 tests pass; the 1 failure is the new test t7253_sao_paulo_line2_reaches_its_middle_stop (called by t7112_ways_after_an_edit_match_a_reload) at oneway_tests.rs:844: assert_eq!(a.w.net.edge_way(1744), 1, E1744 derives one-way when E1745 is automatic) got 0. Parts 1-4 (Line 17 route, no mid-run reversal, save/reload match) all pass. On master E1744 only derived 1 when E1745 became automatic because E1744 end 1 in t7253-sao-paulo-day-925.save had a legacy Left/Right side join (confirmed in T-7286-diagnosis2.md: 1744.1). Under T-7286 legacy Left/Right codes "

Written 12-20 against master b403f54e4. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `checks/`. Nothing here was run.

**This differs from the review's scope, on purpose.** The review counted ~250-300 lines across `pair_window`/`connector_with`, `has_auto_off_track_step` and the side joins. Only the side joins (`Join::Left`/`Join::Right`) and T-6746's scan are an old model kept beside the new one. The rest stays:
- `pair_window` / `connector(.., false)` / `convert_node` are the laying rule that picks the first joins for new track (T-6551 plan, "Deleting `pair_window` outright is not possible"); every edit then stores them (`store_joins`). Not an old model.
- `conns_old`, `has_auto_off_track_step`, `drop_cross_pairs`, `settle_old_joins` are the converter for saves below `STORED_JOINS_LEVEL`. Its order (repairs read the save's own joins before settling) is what keeps the 1,871 held-save lines running (DECISIONS 12-15, T-6605: 56 lines broke when it ran otherwise). Converting earlier is a separate, riskier task, not filed.

## History check
- Side joins came from T-3137 (11-11, her T-3135 design: a single branching off one side of a double takes its way from the join). T-4826 (11-30) added track-end ids and pairs; T-4039 (12-02) already calls Left/Right "legacy"; docs/track-and-service.md:282 says new joins use `Join::Link` plus a pair, "older saves keep legacy ... 1 left / 2 right". Nothing in DECISIONS, ARCHIVE or notes says she asked to keep them. Her T-3135 behaviour (the single's way follows the track it joins) is kept below, read from pairs.
- But they are still written today: `oneway::set_way` writes a side join when a single is drawn with a picked one-way direction onto the end of a double (`draw.rs` `finish_single_way`), and when Delete leaves one track of a double (`links.rs` reduce). Those writers move to `Join::Link`.
- T-6746 (her P4 idea): `lay_old_loops`' end scan (loops.rs:565-574) converts loop joints still on Auto. At level 94+ every end has an id, so `loop_link_ops` skips them; below 94, `settle_old_joins` later runs the same `convert_node`. It goes; `laid_parts` keep their link ops.

## Simplest model and invariant
- **A single that meets one track of a wider piece is `Join::Link`, with its stored pair to that track only. `Join` is Auto, Loose or Link; no join records a side.**
- Today the side is a second record beside the pairs: a one-way single drawn onto a double's end keeps a fan pair to both tracks (way_conns leaves a fan alone when one mate fits) plus a side join that the way rule, the drawing and the terminal bays read. Storing it once as the pair removes the side readers.
- Why Link and not a new "joined" helper on Auto pairs: an Auto single beside a through double is paired 1-to-1 by the laying rule yet runs both ways (T-6146, `beside_through`). Only Link tells "joined to one track" apart from that, and Link already means exactly this everywhere (`link_vote`, `linked_target`, `edge_join_code` 3, `joined_to`).
- Why nothing simpler: deleting side joins without the Link conversion changes old saves' single-track ways and terminal bays; keeping both is the old model beside the new.
- Track rules: rows added 0, removed 0 (no row names side joins). docs/track-and-service.md:280-284 is rewritten in place.

## Changes
1. **Laying writes Link.** `wasm/oneway.rs` `set_way`: where it set `join_for_end`, set `Join::Link` (same conditions: counts, not apart, not `beside_through`). `way_conns`: for a Link single whose mates on a 2+ piece include one that fits its way, drop the mates that don't (today it `continue`s). This only drops pairs no train can use given the ways.
   - **One way moves the link (check gap 2).** Today One way (`oneway_plan`) leaves joins as laid, which worked because the old side join kept its fan pair to both tracks. A narrowed Link would be left on the track now running against it, so `oneway_plan` appends `way_conns` of its own edge ops (it already moves a Link single with no fitting mate to the partner or nearest fitting track). This also moves the pair of a link-tool single reversed with One way, which today stays on the wrong-way track; that's the sane reading of R68, not a new rule.
2. **Readers.**
   - `ways.rs` `end_vote`: Auto at a counted end votes Both (what `join_away` gave an unsided end). Link keeps `link_vote`.
   - `ends.rs` `end_target`: the side branch goes; a Link single already reaches its one paired track through `reached`. `holds_double_apart` goes (only an old two-way sided single used it; see "What the player will see").
   - `net/conns.rs` `pair_window`: `join_side`/`high_pos` from rank alone; `PairWindow::join_locked` and its two uses in `off_track_in` go (every end there has an id after load).
   - `wasm/rebuild.rs` `joined_to`: the `side_join_applies` half goes; Link half stays.
   - **`wasm/oneway.rs` `edge_join_code` keeps sending 1 left / 2 right (check gap 1).** app/src/map/stationSide.ts:41 reads `j === 2` to put a single-track station's platform on the side of the track it leaves. So for a counted Link end the code becomes 1 or 2, read from its paired track on the 2+ piece across (the inverse of `join_away`'s slot rule: left iff `(slot == 0) == (o & 1 == 1)`); 3 is no longer sent. Converted ends get their saved side back, so the app needs no change. A link-tool single's station, today always drawn as "left" (3 fails `j === 2`), gets its real side. Comments updated: app/src/workers/protocolState.ts:181, wasm/oneway.rs:42-43 and :465-466.
   - `loops.rs` `loop_tracks`, `extend_tracks`, `tracks.rs` `widening_recs`: the side-stripping line goes (`join` copied as is, as for Link today).
3. **Save files.** `tracks.rs` `Join`: `Left`, `Right`, `side`, `of_side` go; `code` writes 0 (Auto, Link) or 3 (Loose); `of_code` reads 1 and 2 as Auto. `save.rs` `join_in` and the three decode sites (decode.rs:295-296, :477-478, :546) also push `(edge << 1 | end, left)` for codes 1/2 into a load-only `Network::old_side_joins` (with lines in net/store.rs `new` and net/copy.rs `copy_network`, beside `links_old`). decode.rs:483 tests the raw 2-bit code (`j & 3 != 0`), not `*at != Join::Auto`, so a corrupt code 1/2 with the link bit still counts as unknown. No new save level: new saves never write 1 or 2, so the list is non-empty only for an older save or clip.
4. **Conversion, new `Network::settle_side_joins`** (net/conns.rs, beside `settle_old_joins`), run in `world/load.rs` `reload_with` right after the first derive when `old_side_joins` is non-empty, and in `wasm/copy.rs` `paste` for an old clip. Per listed end, where it is single and `join_applies`:
   - converts its node first if any end lacks an id (`convert_node`, as `settle_old_joins` would later);
   - a single the player pinned both ways (`oneway_of` 3): stays Auto, fan kept (it needs both tracks);
   - otherwise: `Join::Link`, and on each 2+ piece across, its pair is to that piece's outermost track on the saved side only (`join_away`'s slot rule: slot 0 or m-1), added if missing. That is the track the old way vote and the old drawing read, so the run's way and its drawn end stay.
   - Running before the load repairs means they see the same ways the old model gave. Clears the list.
   - **Derive again at once (check gap 3).** In `reload_with` it sits between the first `derive` and `mark_old_branches`, followed by a derive of what it touched, so the branch marks and every load repair read the compiled Link and pairs. In `paste`, before the clip's own derive.
5. **`loops.rs` `lay_old_loops`** (T-6746): the whole-network `on_loop` scan goes; `loop_link_ops` runs on `laid_parts`' end nodes only.
6. **checks/held-saves.mjs** `loadName`: add `settle_side_joins`.
7. **Docs**: track-and-service.md:280-284 (one sentence: a single joined to one track is linked, its pair to that track; older saves' left/right joins are linked on load), :373 (`join_away` -> `link_vote`); `tracks.rs` and `net/conns.rs` head comments; `Join::Auto`'s doc ("meets what its node's pairs name").

## Deletes
- ways.rs `side_join_applies`, `join_away`, `join_for_end`, `join_for`, and the unused test helper `join_codes` (~100 lines).
- tracks.rs `Join::Left`, `Join::Right`, `Join::side`, `Join::of_side`, the code arms, `widening_recs`' strip (~25).
- ends.rs side branch of `end_target`, `holds_double_apart` (~18). net/conns.rs `join_side`, `join_locked` (~10). loops.rs two strips and the T-6746 scan (~12). oneway.rs/rebuild.rs side halves (~5).
- **About 170 production lines go, about 60 come** (conversion ~30, decode list and field ~10, way_conns narrowing and One way call ~8, Link side code ~8): **net about -110.** Tests: vias_tests.rs:505 and :572 set side joins by hand; they set `Join::Link` plus the pair instead (same assertions).

## Readers, from a search (owner first)
```
Join::Left/Right/side  tracks.rs:22-89 (owner) :532  ends.rs:412-413  loops.rs:347 :458  net/conns.rs:350
                       wasm/oneway.rs:458  ways.rs:44-131 :763  tests: vias_tests.rs:505 :572
side_join_applies      ways.rs:46 (owner)  ends.rs:397 :412  wasm/oneway.rs:473  wasm/rebuild.rs:473
join_away/for_end/for  ways.rs:55 :92 :763 (owner) :204  wasm/oneway.rs:458
join_locked            net/conns.rs:196 (owner) :324 :356 :366 :502 :527
oneway::set_way        wasm/oneway.rs:451 (owner)  wasm/draw.rs:632  wasm/links.rs:1259
way_conns              wasm/oneway.rs:283 (owner)  wasm/draw.rs:637  (new: wasm/oneway.rs oneway_plan :395)
join codes in files    save.rs:689-694 join_in (owner)  save/decode.rs:295-296 :477-478 :546  save/encode.rs:205 :352
end_join               ways.rs:34 (owner)  bundle_ways.rs:223  wasm/oneway.rs:474-475  wasm/route.rs:2154  trackedit_tests.rs:10
edge_join_code         wasm/oneway.rs:467 (owner)  :46 join_edges  wasm/kept.rs:379  kept_tests.rs:141
app join code, nonzero  terminalBays.ts:22 :67  networkEdges.ts:352  stationTool.ts:778-779
app join code, side     stationSide.ts:36 :41 (`j === 2` is right)
old_side_joins field    net.rs (owner)  net/store.rs:223  net/copy.rs:237
lay_old_loops scan     loops.rs:565-581 (owner)  world/load.rs:136
```

## What the player will see
Nothing on a game made now: a single drawn one-way onto a double's end is linked to the track carrying its way instead of side-joined, with the same way, drawing and terminal bays. On an older save, a one-way single joined left or right of a double loads linked to that track, same way, same lines. One rare case changes: a single joined to one side and then pinned both ways (way 3) loses the join flag, so a terminal bay can appear at its end and the double's other track closes onto it in the drawing; its moves and lines are unchanged. Two small fixes ride along: a single linked with the link tool and then reversed with One way moves its link onto the track now carrying its way (today it stays on the wrong-way track), and a station on such a single draws its platform on the side of the track it leaves (today always the same side).

## Not asked for
None.

## Edit time and derived state
- Edit time: `way_conns` filters the mates it already lists; `end_vote` does less (no scan of pieces across). No new scans. The conversion runs once on an old load, per listed end.
- Derived state: none. `old_side_joins` is load-only and emptied by the conversion.

## Production files
- `trainworld/sim/src/track/tracks.rs#Join#code#of_code#side#of_side#widening_recs`
- `trainworld/sim/src/track/ways.rs#side_join_applies#join_away#join_for_end#join_for#join_codes#end_vote#end_joined_away`
- `trainworld/sim/src/track/ends.rs#holds_double_apart#end_target`
- `trainworld/sim/src/track/net/conns.rs#PairWindow#pair_window#off_track_in#settle_side_joins`
- `trainworld/sim/src/track/net.rs#Network` (field `old_side_joins`), `trainworld/sim/src/track/net/store.rs#new`, `trainworld/sim/src/track/net/copy.rs#copy_network`
- `trainworld/sim/src/track/save.rs#join_in`, `trainworld/sim/src/track/save/decode.rs#read_old_body#read_body`
- `trainworld/sim/src/track/wasm/oneway.rs#set_way#way_conns#oneway_plan#edge_join_code#join_edges`, `trainworld/sim/src/track/wasm/rebuild.rs#joined_to`
- `trainworld/app/src/workers/protocolState.ts` (comment at :181 only)
- `trainworld/sim/src/track/loops.rs#loop_tracks#extend_tracks#lay_old_loops`
- `trainworld/sim/src/track/world/load.rs#reload_with`, `trainworld/sim/src/track/wasm/copy.rs#paste`
- `trainworld/sim/src/track/wasm/vias_tests.rs`, `trainworld/sim/src/track/wasm/conns_tests.rs` (new test)
- `trainworld/checks/held-saves.mjs`, `trainworld/docs/track-and-service.md`

## Tests and done command
- **New test** (conns_tests.rs): `vias_tests.rs`' bypass (d1 Right at end a, d3 Left at end b) saved with the side codes written by hand into an encoded save (the decode path), loaded: both ends are Link, each paired only to the track on its saved side, `edge_way` of d1/pass/d3 and `join_edges` equal to master's figures printed in the same run from the master build, and every line still runs.
- **Laying** (new, conns_tests.rs): a double laid with `add_route`, then a single drawn one-way from its loose end through `add_route` with a picked way (the `finish_single_way` path; `kept_tests.rs`' setup lays doubles and deletes a track, so it is not this fixture). The single's end is Link, paired only to the carrying track; `join_edges` gives 1 or 2 matching that track's side. Then One way reverses it: the pair is on the other track and the line over it still runs.
- **Station side**: in the conversion test, `join_edges` for d1 is 2 and for d3 is 1 (their saved sides), the values stationSide.ts:41 reads.
- **Stop rules**: `held-saves.mjs --landing` reports no route, rail or stopped-line change against the pinned reference; any change is reported, never pinned. The full suite's expected results unchanged.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --landing --new <tree wasm dir>`
- `npm run check --prefix trainworld/app`; `node trainworld/checks/boot-smoke.mjs --city nyc`; `node trainworld/checks/gates.mjs --change delete`
- Budget row: "Trip figures, sim" (full suite: it touches how ways are read). No benchmarks.

## Estimate and builder
- Gemini Neon. About **80-90 min**: readers and deletes 25, conversion and decode list 25, tests 15, full suite plus held saves 20. Nearest: T-6551 (Opus, ~170 min over four runs, +724/-162, much larger); T-7128 (+205/-26, one landing).
- If the held-saves run shows changes from the conversion, stop after it and report which lines; the deletes wait for that answer rather than landing with a pinned change.
- Closes T-6746 too.

VERDICT: simplest
