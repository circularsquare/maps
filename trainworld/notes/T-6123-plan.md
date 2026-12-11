# T-6123 plan: a stop click prices every slot (and every platform, as it already does)

**Call before build (12-11, orchestrator 6, her answer to a-2026-12-11-4: "yeah this is fine, build with speedup"):**
option (b): the bounded search is part of this landing, not a follow-up. Each search takes the best round trip found so
far as its upper bound (`search` already takes `ub`) and stops once it can't beat it; the answer is unchanged. A test
shows the bounded and unbounded searches pick the same slot on the plan's fixtures.

Written 12-11 against master 5c547eb02. Read-only: nothing here was run. Paths are under `trainworld/sim/src/track/`
unless they start with `docs/` or `trainworld/`. Rows enforced: D4 (quickest slot and platform, every one priced),
R53 (waypoint in the quickest hop); E22 and E24 go. Her words (12-11): "so i think we can just check all of them ...
it's linear in cost right?"

## Simplest model and invariant
- **Invariant:** a stop click, a platform click, a shift-click, Sort stops' replayed clicks and an unpinned waypoint
  each price every candidate place (every slot of the stop order from `slot_orders`, every insert position of the one
  run in step 4, every hop for a waypoint) on the one router, and take the quickest. Nothing is cut by straight-line
  distance.
- **Platforms are already all priced.** Each route search lets an Auto stop stand at any platform of the station that
  serves its direction (`Pass::stops`, net/cycle.rs; the 1.5 s lean picks among equals). A clicked platform is the
  player's pick (rank 1), priced once per slot. The shortlist was over slots of the stop list, never platforms.
- **Why nothing simpler:** this is the deletion of the shortcut; the pass-through slot (`stopped_at`, `passed_slots`,
  `passed_hops`) is already one of the slots, so its special inclusion goes too.

## Is the cost linear? (the edit-time question)
- **Yes, in the number of slots, not platforms.** Each slot is one candidate in `choose_runs_in`, and each candidate
  is one whole-line route search (`route_on_track`, `CycleInput::route`, `route_cycle`) plus `autofill_in`'s own
  `plain_cycle` where the line has stations on one-way track (E23, 2 more per unplaced one). The scan test counts
  9-12 searches for today's 5 candidates: about 2 per slot.
- A station's platform count doesn't enter: a 16-platform station costs the same per search as a 2-platform one.
- **What grows is the line's stops:** an open line of n stops has n+1 slots, a circle 2(n-1) (both ways round), an
  exact line's one-run insert up to n+1 per run, a waypoint n-1 hops per run. Each search also grows with the line's
  length, as today's five did.
- **A 16-platform station** on a 10-stop line: 11 slots against 5, about 2x. On a 19-stop line about 4x.
- **Her NYC line 1 (49 stops, the scan test's line):** 50 slots against 5, about 10x. Today's scan-test prints
  (notes/T-5686.md, T-5687.md, native test build): hover 0.04-0.07 s with 9-10 searches, click 0.10-0.15 s with
  11-12, waypoint 0.06-0.08 s with 8, Sort stops 0.39-1.47 s with 190-287. Expected after: hover and click about
  90-110 searches, roughly 0.4-0.8 s; waypoint about 50-100 (these were cheap: 52 took 0.08 s before T-5877), about
  0.1-0.2 s; slower in the browser.
- **Sort stops grows faster:** it replays one click per station on a growing partial line, so its total is about
  (2n+1)/15 times today's, about 6-7x on line 1: from about 1.5 s to several seconds, up to about 9 s.
- **Follow-up only if it feels slow** (not this landing): pass the best seconds so far into each search as its upper
  bound (`search` already takes `ub`), so places far off the line stop at their first step. Same answer, fewer steps.

## Places that change
- **wasm/route_search.rs:** `shortlist` and `SHORTLIST_K` go. `slot_orders` stays as the whole candidate list.
- **wasm/lines.rs `slot_cands`:** candidates are `slot_orders` as they are; the `stopped_at` push goes (its order is
  already a slot). Doc comment drops "four nearest". Readers `sort_stops`, `one_way_stop`, `best_runs` unchanged.
- **wasm/platforms.rs `plan_click`:** step 3's bases are every `slot_orders` order (the pass-through-first list and
  the literal 4 go); step 4's `shortlist_run` keeps every position that passes `no_adj` (the pass/rest split, the
  `passed_slots` call and the literal 4 go; rename it, e.g. `run_inserts`). Comments citing E22 go.
- **wasm/vias.rs:** `run_hop_cands` returns every hop, `prefer` first (the sort by added metres, the truncate, the
  `passed` and `via_xy` parameters go); `via_slot` loses `passed_hops`, `fwd_passed`, `ret_passed` and its `via_xy`.
  Doc comments on both say "every hop".
- **wasm/scan_tests.rs `edit_scans_real_nyc`:** the stop hover, stop click, waypoint and sort rows reset by the
  file's own rule (max(2n, n + 10) of the passing run) with the dated counts in the comment; the head comment says
  these four phases scale with the line's stops by her 12-11 answer. The hover assert ("must exercise
  shortlist") becomes: hover runs more route searches than any shortlist could (more than 12).
- **Docs:** track-rules.md: E22 and E24 rows go, D4 and its Part A text lose the target mark; track-and-service.md
  three passages (platform buttons "straight-line nearest up to four", waypoint "four hops nearest", stop-insertion
  pricing "four straight-line-nearest slots"); ui-building.md map-click paragraph ("four straight-line-nearest
  insertion slots").

## Readers (grep on master)
| Thing | Owner | Readers |
|---|---|---|
| `shortlist` | wasm/route_search.rs:284 | lines.rs:1447; platforms.rs:952, :1029 (all go) |
| `SHORTLIST_K` | wasm/route_search.rs:280 | vias.rs:154 (doc), :193, :195, :267, :279 (all go); track-rules.md:120, :127 |
| `slot_orders` | wasm/route_search.rs:263 | lines.rs:1447, platforms.rs:948 (stay, now whole) |
| `slot_indices` | wasm/route_search.rs:251 | route_search.rs:266, platforms.rs:1017 (unchanged) |
| `slot_cands` | wasm/lines.rs:1438 | lines.rs:131 (`sort_stops`), :583 (`one_way_stop`), :1154 (`best_runs`) |
| `stopped_at` | wasm/lines.rs:1563 | lines.rs:319 (`stop_passed`), :919 (marker tiers) stay; :1448, platforms.rs:947 go |
| `passed_slots` | wasm/lines.rs:1532 | lines.rs:1568 (`stopped_at`) stays; platforms.rs:1014 goes |
| `run_hop_cands` | wasm/vias.rs:160 | vias.rs:285, :289 |
| `via_hop_added_m` | vias.rs:143 (not wasm) | vias.rs:174 stays; wasm/vias.rs:194 goes |
| Scan budgets | wasm/scan_tests.rs:15-26 | :128 hover assert |
| Rule text | docs/track-rules.md:117 (D4), :120 (E22), :127 (E24) | track-and-service.md:1613-1614, :1665-1666, :1756; ui-building.md:1215-1216 |

## Deletes
- `shortlist`, `SHORTLIST_K` (route_search.rs); the three literal `4`s that copied it (lines.rs, platforms.rs x2).
- The pass-through-first inclusion in `slot_cands` and `plan_click` step 3; the `passed_slots` split in step 4.
- `run_hop_cands`'s sort, truncate and `passed`/`via_xy` parameters; `via_slot`'s `passed_hops` closure and the
  `fwd_passed`/`ret_passed` lists.
- Track-rules rows E22 and E24, and the "four nearest" wording in three docs.

## What the player will see
A stop, platform or waypoint clicked onto a long or winding line goes where the round trip is quickest, even when
that place is far down the stop list; before, only the four places nearest in a straight line were tried, so it could
land in a slower one. Sort stops can find a quicker order. Hovering and clicking stations on long lines takes longer:
about ten times today's work on a 49-stop line, and Sort stops on such a line several seconds. No new player text.
One changelog item (area: lines, `--fix`). Her 12-11 answer is the decision on the rule.

## Edit time
Slower, by her choice: linear in the line's stop count (see above), quadratic-ish for Sort stops. No whole-world scan
is added; the counted scans are route searches per slot.

## Derived state
None. Candidates are built and priced per edit; nothing is stored.

## Production files
- `trainworld/sim/src/track/wasm/route_search.rs#shortlist` (deleted, with `SHORTLIST_K`)
- `trainworld/sim/src/track/wasm/lines.rs#slot_cands`
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click`
- `trainworld/sim/src/track/wasm/vias.rs#run_hop_cands#via_slot`
- Tests: `trainworld/sim/src/track/wasm/scan_tests.rs#edit_scans_real_nyc`
- Docs: docs/track-rules.md, docs/track-and-service.md, docs/ui-building.md.
- Overlap: none of these files is in t6111's or t6107's lists; route_search.rs and platforms.rs call
  `return_path`/`back_path` in net/paths.rs, which t6107 changes (compile risk only; I can't see its tree).
  route_search.rs is also in T-6120 (different function).

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (clicks land differently: her 12-08 rule)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture`: report the
  four phases' seconds and route-search counts, old and new.
- `node trainworld/checks/gates.mjs --change fix`
- Fixture: the real NYC save in edit_scans_real_nyc (line 1, station 38), already in the test. No new scene.
- **Stop rules:** if the sort phase passes the 10 s wall-time backstop, stop and report the times (don't raise it).
  If a test that pinned a slot choice fails, stop and report it (test, expected, got, which is right).
- Budget rows: "Trip figures, sim" plus "Edit speed": ask the orchestrator for one `edit_bench` NYC run on the tree
  (its builder, with the core hold), new build only.

## Estimate
About 60-75 min, Gemini Neon. Similar: T-5877 (waypoint shortlist onto the router, +167/-180, 93 min from launch to
landing, launches.jsonl:652, landings.jsonl:463); T-5686 (a deletion, +171/-272). This is mostly deletion, about
+40/-110 lines, plus the budget reset and four doc passages.

## Shared owner with T-6120?
No (see T-6120-plan.md). Two landings, either order.

VERDICT: simplest
edit time: slower by her choice, about 10x route searches per click or hover on NYC line 1, Sort stops about 6-7x
derived state: none
visible: clicks and waypoints land in the quickest place on long lines; longer waits on long lines
gaps: her 4x figure assumed platforms; the count is the line's stops, so line 1 is about 10x and Sort stops much more
