# Orchestrator diary, trainworld

Older entries moved out of handoff.md on 2026-11-16 (T-3451 recommendation 4). New entries go at the top.

## 2026-12-04/06, gemini-orch (d84276ac, 2026-12-04 14:48 - 2026-12-06 00:07 UTC), handoff after compaction
- Shipped & published `v0.4.7.2` (`1270443ae`, tag `v0.4.7.2`, data `2026-11-25`, 12/12 live verify PASS, synced to `master` `08e250c78` & `trainsworld-export` `b7dece2`, `T-5470` archived).
- Landed major deletion & encapsulation wave up to `e8e81031a` (~-4.6k non-test lines, ~-29.4k total lines deleted including `checks/old/`): `T-5493` Pass 2 (`9834fe3c8`), `tasks-floor-3-5` (`44a9758e1`), `prune-dead-checks` (`486fbd50f`), `fix-allow-fewer-test` (`799574225`, Hydrogen 4/4 trial), `app-deadcode-cleanup` (`3e86b0d26`), `prune-dead-tools` (`6485ac28b`), `prune-stale-checks-p2` (`8ba65eaf5`), `t5472-deletes-fix` (`4d49543d1`), `t5414-ui-noturn` (`1ebf59597`), `map-dead-exports-m1` (`62bfc97e4`), `fix-track-rules-docs` (`2aa07cb8c`), `app-map-ui-layer-fix` (`b8d199245`), `demand-host-collapse` (`ebcb79e4c`, -999 non-test lines), `clock-state-owned` (`e5e623577`, -143 non-test lines), and `sim-demand-api-split` (`e8e81031a`, moves-only split of 3,014L `api.rs`).
- **Fable consults:** (1) `notes/fable-arch-encapsulation-2026-12-05.md` (codebase encapsulation/unidirectional-flow audit -> filed `T-5494` one-way money [P2], `T-5495` declared clock-worker scheduler [P3], widened `T-5475`); (2) `notes/T-5495-fable-review.md` (caught `take` collapse bug & missing phases in `notes/T-5495-design.md`, recommended narrowing `T-5495` to Slice 1 only — awaiting Anita's yes). Opus also completed `notes/T-5494-design.md` (ready for Fable review) and `notes/T-5484-design.md` (approved by Anita).
- Recorded Anita's 12-05 calls in `DECISIONS.md` & `docs/orchestrator.md` (Fable<->Carbon major-design review rule, `MIN_AGENTS=3/TARGET_AGENTS=5`, `T-5484` Option A + drop 300 m stand-in, `T-5486` strict downstream crossover proposer, widened `T-5475`, compartmentalized pre-rework save loading).
- Handing off via `next_gemini_orch.py trainworld` with `strict-cycle-option-a-p9` (`T-5414` Neon) and `save-upgrade-design` (Opus) finishing inside this tab.

## 2026-12-04, gemini-orch (bd55de3d, 00:04-06:03 UTC, 359 min), cycling at ~500k
- Landed 20 commits on master (up to `4c41753ea`, `LEVEL 71` `LTE2`): `T-5417` design (`902a92a85`) + Stage 0 `impact.ts`/56 tests/`impact.*` strings (`fd1c67932`, `"Continue"` `2763dace8`), `T-5418` design (`07ee77242`) + Stage 1 continuous corridors `net/corridor.rs` (`aa3e53c46`) + Stage 2 windowed `TrackEase` `LEVEL 71` `LTE2` + TS `edge_runs`/`trackStrokes` (`a4a2cf2ed`, Neon saves+code R2 `PASS`, archived), `T-5415` Stage 1 Option B stub turns + `throat.rs` + `net/cycle.rs` (`8a205c811`, archived), `T-5414` `Network::steps_on` (`333056dc7`) + Option A load-mend design (`cf1cb8f06`) + `save_net.py --level` & exact 555-test G1-G5 triage (`8030f6239`), `T-5419` Tallinn check (`9ffda4e76`, `3d1b4b1db`, `checks/lib.mjs` `9beb78ceb`), `T-5423` Rust test audit (`57644d426`) + Stage 0 `--lib` ~30% speedup (`6e4cbe072`) + Stage 1 test fold (`5da32ffb5`), filtered `agent_cargo.py test` (`0ab09c00c`), `TARGET_AGENTS=3`/`MIN_AGENTS=1`/`allow-fewer` (`dd21de26e`, Stop hook `dd0853177`), `T-5425` Piccadilly Line playtest plan (`a68f86c4d`) + MCP safe PNG `screenshot`/`export_save` (`ecca48b76`), `T-5424`/`T-5426` wrong-way cost & balloon-loop design (`4c41753ea`), and umbrella cleanup archiving `T-3444`/`T-4758` and splitting `T-5420..T-5422` (`0f7127906`).
- Recorded Anita's 12-03 calls in `DECISIONS.md` (`T-5417` Q6/Q7, `T-5414` Option A pre-v0.5 load mend after measuring NYC 8/109 & Tallinn 4/14, `T-5415`/`T-5424` Option c wrong-way running cost), saved her Tallinn day-75 repro to `artifacts/trainworld/tallinn-repro-day75.save`, and filed `T-5425` (full Piccadilly Line `claude_play.py`) and `T-5426` (balloon-loop 2-stops-on-loop).
- Handed off cleanly with 0 mid-flight landings and `crossovers-ladder-delete-cont` (`T-5420`, +557/−4,727 lines) running its full Rust test pass (`task-1128`). Spawned successor via `next_gemini_orch.py trainworld`.

## 2026-12-03, gemini-orch (4aee38c7, 14:12-17:30 UTC, 198 min), cycling at ~504k
- Landed 22 commits on master (up to `2b5505b2f`, plus `T-5350` landing in flight) and rebuilt `8800` at `37e5638d`: `T-5327`, `T-5325`, `T-5244` S4, `T-5294`, `T-5297`, `T-5308` (Antigravity watchdog re-enabled + `SKILL.md` §3 updated), `T-5283`, `T-5362` (isolated `claude_agent.py` worker perms + `agent_cargo.py --tree`, zero prompts verified), `T-5273`, `T-5342`, `T-5355`, `T-5274`, `T-5343`, `T-5349` S1, `T-5335`, `T-5341`, `T-5340`, `T-5375` (fixed `agent-tree.mjs` AB-BA `landing.lock`/`wasm-rebuild` deadlock), `T-5356`, `T-3514` S1, `T-3033`, `T-5387` (`claude_play.py` lockdown), `T-4153` S14, `T-5331`, `T-5212`.
- Cleared 36.8 GB stale Rust target caches (`C:` 13.8 GB -> ~80 GB free); wired `invariant fix` keyword/ritual into `CLAUDE.md`, `docs/orchestrator.md`, and `brief.py --invariant`; ran Opus Area 3 Audits A & B (`v05-audit-{pathfinding-exact,track-stations-saves}.md`) filing `T-5393`/`T-5394`/`T-5395`; filed post-0.5 memory task `T-5382`.
- **Fable consult (`trainworld/notes/track-rule-precedence.md`, $3.48):** asked for a strict rule-precedence hierarchy across track geometry, turnbacks, exact stops, and line drawing per Anita's 12-03 note. Changed approach: exposed exact root causes for `T-5401` (`eased_off_at` piece-length taper), `T-5357`/`T-5348` (4 conflicting ladders -> single cost-ranked `turn_candidates`), `T-5265` (`T-5235` `mix(SINGLE, DOUBLE, lfd)` conflict), and `T-5398` (`slotPx = wLine` vs `SINGLE_WIDTH`). Recorded in `DECISIONS.md`.
- Handed off with 8 active workers (`T-5390`, `T-5395`, `T-5401`, `T-5349` S2, `T-5265`, `T-5393`, `T-5348-fix`, `T-5398`) + `beta-save-delete-isolation` (`T-5217`) ready to land; successor spawned via `next_gemini_orch.py` (which also picks up Anita's newly added `Downloads/` workspace folder).

## 2026-11-30/12-01, gemini-orch (5a7197c1, 23:44-00:31 UTC), cycling at ~495k
- Landed `island-spread-overlap` (T-5088, `2ab5959f3`, `c181`), `quad-panel` (T-3335, `6319d562b`, `c182`), `split-wasm` (T-5106, `d29f3075f`, fixed `wiki/upkeep.md`), `split-clock-worker` (T-5109 Stage 2, `fea7f15d3`), `tapering-design` (T-3979 design + ask `a-2026-11-30-23`, `ad5448ec9`), `check-track-reports` (T-4859, `b1a50ece7`), and `split-service` (T-5111 Stage 1, `f37975faf`, fixed `wiki/scheduling.md`), with `extend-adjacent-tracks` (T-5091/T-5007, Opus saves audit passed) finishing in `task-377`. Ran daily `check_resources.py` (23:55 UTC). On Anita's ask to cut orchestrator token burn to 2.5-5h/session, audited `c2e5d290` + Antigravity hooks via `flash` `research` subagents and applied `PreInvocation` 200k/fast-burn/40k/code-read/polling nudges in `.agents/hooks.json` + `.agents/hooks/orchestrator_agy.py` and trimmed `.agents/skills/orchestrate-trainworld/SKILL.md` + `docs/orchestrator.md`. Recorded her 11-30 track/crossover/exact-stops calls in `DECISIONS.md` and saved her 3 screenshots (`T-5119`/`T-5120`) in `artifacts/trainworld/`. Finished `wiki-final` (T-2854), `airport-hand-packs` (T-4876), `frames-during-calc` (T-4142), `station-timetables-design` (T-3780) ready to land; launched `spread-loose-ends` (T-5089), `split-zones-stage6` (T-3373), `headway-none-display` (T-5115), `zone-pieces-10k` (T-5059); spawned successor via `next_gemini_orch.py`.

## 2026-11-30, gemini-orch (c2e5d290, 22:46-23:40 UTC), cycling at ~502k
- Waited for c3d84d0a to finish its 4 landings, launched & verified `station-picture-gaps` (T-5035), `switchback-design` (T-4860), and `move-track-design` (T-4864); adopted & verified `split-service` (T-5111 Stage 1), `split-wasm` (T-5106), `island-spread-overlap` (T-5088), `extend-adjacent-tracks` (T-5091), and `quad-panel` (T-3335). Landed T-5035 (`e1a5fd683`), T-4860 design (`d8bf0d7ae`), T-4864 design (`5e1610f7a`), T-5092 (`fe8054b24`, `c180`), with T-5111 Stage 1, T-5106, and T-5088 finishing in `task-357`. Investigated Discord/twfeedback for Swat (promoted T-3373 to P1 for 0.5), Noyaxae (filed T-5115), Zerokrush (left as-is), and individual train counts (filed T-5116). Filed asks `a-2026-11-30-21` (T-4860) and `a-2026-11-30-22` (T-4864), launched `split-clock-worker` (T-5109 Stage 2) and `passing-rebase` (T-3972), prepped 6 next-wave briefs, and spawned successor via `next_gemini_orch.py`.

## 2026-11-30, gemini-orch (c3d84d0a, 20:53-22:44 UTC), cycling at ~504k
- Landed 12 commits: T-5100 (twboard wrap), T-5059 (zone exclaves fix), T-5056 (27 queue holds lifted + t5056-ca-edit dropped), T-3969/T-3348/T-340 (flying splits, c175), T-5044 (save-levels BASE + *.level files), T-5097 (ferries/buses on tram track fix), T-5009 (Select bar Single/Double on 3+ tracks, c176), T-4985 (wiki auto-build at landing), T-3975 (crossover placer Stage 1), T-4865 (track spacing 4-20 m, c177), T-4948 (quiet check fix), T-5112 (single-track residue bugs, c178). Ran `track-code-survey` (`pro` model -> `research/track-code-organization-2026-11-30.md`), filed T-5105..T-5114 on Anita's yes, updated `_ORCH_ALLOW_RE` on her yes, and spawned successor via `next_gemini_orch.py` while finishing 4 in-flight landings + `faint-platforms` test.

## 2026-11-30, maps-26 (07:01-11:25 UTC, account 2), cycling at ~500k
- Landed 17 changes overnight (list on handoff's Updated line); master's sim broke once (T-4775 + T-3971, fixed 5e84735f9) and T-4996 now compiles sim at landing. Save numbers handed out in a fixed order to stop collisions. Advisor: not called this session. Successor started with next_orchestrator.py.

## 2026-11-30, maps-26 takeover (07:01 UTC, from maps-a9 cycling at 500k)
- maps-a9 done at 07:01, Previous line deleted; its eight agents and the T-4929 Gemini review adopted. Her-words lines moved here from handoff.md (done or superseded):
- 11-29 ~20:55 UTC: home from 12:40pm her time; asked for a summary of what happened since (sent, with all open asks).
- 11-29 ~17:25 UTC: heading out within 20 min, reachable through her messenger (maps-a2); work continues: merge, 8800 rebuild, the T-4026 + share-cap server deploy (her yes), then post-merge tasks.
- 11-29 17:04 UTC: server deploy yes (T-4026 save check, "now or right after the merge lands"): do it right after the merge, with e6151ca's share cap. T-4758 (same-way platforms) must be in before the 0.5 publish.
- 11-29 ~17:00 UTC: merge tw/track into master NOW, gates waived ("why can we not just merge? ... these new features could just go in after"); T-4749, T-4757, T-4711 etc. go in after on master. Merge first, features after, from now on.
- 11-29 ~14:55 UTC: merge first: "ideally we stop doing things that require extra merging and just prioritize the merge itself". Hold master landings that touch tw/track's changed files (track, stations, lines, saves) until T-4521 lands; new briefs avoid them. Load slowdown expected but NYC (all double track) should get a fast path (T-4745). Share cap: drop or pack the ledger, raise to the save cap (T-3642). No unzoned land in replans (DECISIONS). Beta shelved. Next update is 0.5.
- 11-29 ~03:39 UTC: T-3033 outline rule yes, the three shrinks yes (held jobs released); the free-cores start rule loosened to more than 6 free (tasks.py SPARE_CORES). Asked how close track rework is to merging / being on 8800.

## 2026-11-23, maps-44 (12:41-14:15 UTC, VS Code panel; handed over at her ask, likely to a Code Mode terminal tab)
- Her goals: solve speedups, loading/crashes, track rework; 2-8 agents; speed judged on real saves only; advisor only for big design calls; never ask when to publish.
- Landed T-4056 (bus reach 600 m), T-4068 (Shift+click skips confirmation), T-4076 (touch track on Firefox Android), T-4077/78/81 (community), T-4072/73 (stuck loads, lost graphics), T-3688 (Hokkaido four regions); T-4024 Add a track on tw/track. Server 4f71a2f then 79777f5 deployed: the first was premature (her: should have waited for the sandbox follow-up). Triage T-4071 (15 crash reports, 5 groups). Ridecheck T-4058 found the branch-rider flaw (T-4064, her yes).
- Advisor: not available in this session; none called.

## 2026-11-22, maps-cb (16:42 UTC - 11-23 02:50 UTC)
- Took over from maps-17, whose process was already gone (its four agents died with it; nothing landed). Usage at 97%: paused all but T-4041 and T-4045, then spent the rest on T-4041 at her word.
- Landed T-4041 (first arrival, 0.75 softening, late joins), T-4050 (evenly spaced shared platforms), T-4054 stage 1, load bar skew and fill at end; batch checkers 14 and 15 passed; 8800 fa196b91; pushed. Found T-4055 (stale final, older bug). Filed T-4046-T-4055 from her pad and reports.
- Advisor: not called by me this session (agents called it about 10 times in all).

## 2026-11-17, maps-58 (16:41-18:14 UTC)
- Took over from maps-60 (handed its agents over un-landed). Landed 14 pieces of work (list in handoff Agents), 8800 rebuilt once (dc1be574), master pushed. Built the finish command (T-3554), the checks/lib playtest harness (T-3556 stage 1), short ask titles on the board.
- Her calls: report length 15 lines and only new asks in final messages ("catch me up" reads asks.json); 3/4/5 periods game-wide by default (T-3542); trains-drawn-apart postponed past v0.4.0 (keep train shape); passing stations get both platforms back; one-way pair stops one-way each (T-3565); trams path like rail; shoreline swap + OSM water for TIGER packs on a later night; currency in save P4; harness stages 2-3 P4.
- Lesson: agents left with background jobs re-sent reports up to five times; briefs now say stop them, and TaskStop after a report. My own long foreground waits made her wait 25 minutes: background them.
- Advisor: not called this session.

## 2026-11-17, maps-60 (14:40-16:40 UTC)
- Took over from maps-b8, landed its piecelimit, stationedit, busboard, shore, settle (squash) and my trackrebuild (+ levels/tram follow-up), helplist (+4 entries), reclaim, snapicon, tracklook, tramlag (T-3535), complexpick; 8800 rebuilt five times, last a0e4157b; master pushed.
- Her calls: public repo becomes the real one after v0.4.0 (T-3523); single-track cap fix 1 (T-3526); shore 12 m OK; c086 "350 MB"; BA-Montevideo water fix later, low priority; tram slowness (T-3531) was machine load.
- weekend checker FAILED on headway lines; weekend2 fixing. Advisor: not called this session.

## 2026-11-17, maps-b8 (11:13-14:40 UTC)
- Took over from maps-44; landed nightwrap's runs (948e61f3), T-3505, T-2627/T-2777, T-3480 (by hand, Renkon co-author), T-3520, T-3510, terrain default; posted PR 17-20 replies (17, 20 closed).
- Replies to post at the next open-source sync (her OK given):
  - PR 1: "Thanks for this, Renkon! It's in the game now as a setting, Buses obey one-way streets, off by default so existing bus routes don't change. We kept your routing as it was, made the arrows lighter and start them at zoom 15. You're credited as co-author on the commit. It goes out with the next update, and we'll close this with a link once the public repo syncs."
  - Issue 8: "Thanks for reporting this. The next update adds a setting, Buses obey one-way streets, that keeps bus routes going the way one-way streets and roundabouts run. It's off by default; turn it on in Settings > Show. We'll close this once it's out."
- The trainsfan agent kept re-notifying after finishing; stopped with TaskStop.

## 2026-11-16, maps-7e and maps-d7 (copied from handoff.md as it stood at 18:05 UTC)


Orchestrator: session f7c8626c-6b89-4b09-983c-732243e787e9, name maps-d7 [e8137b], since 2026-11-16 15:36 UTC
Previous: session 76388cba-0327-41aa-a4e4-4e7d7376bf41, name maps-7e [2cdf3c], handed over 2026-11-16 15:36 UTC, finishing in-flight work
Updated: 2026-11-16 15:38 UTC (she is starting a new orchestrator now)

## maps-d7 (new orchestrator, 15:38 UTC)
- Board inbox watch armed by maps-d7 (Monitor, re-arm every 30 min). Pending was empty at 15:36.
- 15:48 maps-7e stopped running commands (its permission rules were stale, prompting Anita) and handed all landing
  to maps-d7. Landed by it: glyph, b5, pick2 9f354228, sc 3a8603c3. Landed by maps-d7: doc 78fb0d5b, c2 77e9d121,
  pushed c7ca1a82. c3, e1, feeders, shenzhen still run and report to maps-7e, which forwards them; maps-d7 lands.
  maps-d7 agents: lintfix aaef44c2544b34f27 (lint tree mid-rebase: resolve, then I run rebase --continue and land),
  tidy adfe01689f8db5dd4 (archive pick2/sc/doc/c2/c1 tasks; find where c1's market_check.py went).
  c2 offered picker plan2 batch D (demand workers): held, not small fixes.
- 16:08 all of maps-7e's trees landed except feeders and shenzhen (c3 9d3cd02d, lint b22b9a13, c1 a1d5b113, e1
  b4fd4d98); tidy archived 20 (353 open). Smoke PASS on master b4fd4d98; master ab041040 pushed; 8800 = ab041040
  (frozen 20261113-013559), swapped 16:10. .tw-trees/c1 remove failed (something holds files): retry later.
- Running (maps-d7): bug-a ac57e25e3f3cf585b (T-3429 T-3353 T-3354 T-1681), bug-b adc9785ca19e09c3a (T-3431 T-1072
  T-3410 T-1791), bug-c a02274cc2e5549664 (T-3150 T-702 T-691 T-2148), each in .tw-trees/<name>, ports 6111/6121/6131.
  Before landing: restore the four app/src/game json files in the tree (they copied the main tree's).
- serve.py: the board rebuild runs with CREATE_NO_WINDOW (it was the python window she saw); serve restarted 15:54.
  Committing serve.py was refused by the permission check twice: uncommitted, ask her. Watcher also caught
  a scheduled task outside trainworld: graffiti's scripts/backup_paint.bat ("npm run backup-paint", Task Scheduler)
  opens a cmd window at 11:15 local; tell her, it's not ours to change.
- schem a4c88ef4ea564313f (Opus, .tw-trees/schem, port 6141): T-3448 player's NYC schematic in islands (filed
  16:21 from a report she passed via maps-4a). bug-c: nothing fixed (T-691 resumed for station refusal wording).
- T-3449 landed 16:33 (board.js cec4dba4; tree removed). serve.py holds its /twboard/_paste endpoint and the window fix,
  live (serve restarted 16:29) but UNCOMMITTED: the permission check refused committing serve.py three times; ask her.
  T-2724 closed on her word; T-3358 rivers back to P2 ready (she called rivers and squished cities the pressing issues).
- 16:41: bug-b landed T-1072 (sim; wasm rebuilt); bug-c landed T-691; sweep closed 4; master 717476c4 pushed. 348 open.
  Running: bug-a (T-3429 refusal message), bug-d a9e69f3784d4ceef7 (T-3252, T-1863; tree bug-d, port 6151),
  bug-e a6ade6052ca9999d7 (T-3042, T-1875, T-3101; tree bug-e, port 6161), schem.
- 17:03: bug-a landed T-3429 (sim); shenzhen committed 404768f5 and T-3428 archived; smoke PASS; 8800 = 404768f5 on
  LIVE data (no freeze); pushed. Shenzhen left six python scan processes (its scratchpad shenzhen/scan_all.py, ~3
  cores); its stop was refused by the permission check, so not stopped by me either: ask Anita. Its proposal for her
  call: a coastal-only gap scan (~2 h, 3 cores) then rebuilds (Lingang, Binhai, Macau, HK, Dubai, Singapore, Incheon,
  Osaka Bay): overnight material.
- 17:30: bug-d landed T-3252 + T-1863 (sim); schem landed the mask download fix dc184b11, T-3448 waits on her
  (A/B/C; review/nyc-schematic-far.png). Running: bug-e, bug-f a7d62b4a99930fbfd (T-2698, T-2757; tree bug-f, port 6171).
- 17:56 (Anita back 17:31; her answers): feeders LANDED c9db1359 (T-3426 archived; follow-up T-3454 feedsample
  aca180a7fbc3e6ae7, Opus, tree t3454-base reverts the fix for "before"). T-3448 decided: one schematic per region,
  regions joined by rail draw as one, nearest first then all: agent regions ac47cdc31cb8469fc (Opus, tree regions,
  6181); option B queued as T-3453. T-3410 folded into T-3079 (waypoints). T-1791 yes, hover only: agent hover
  a8e322d9d6dcef870 (tree hover, 6191). Shenzhen scans stopped on her OK. serve.py committed 15a54121 on her OK.
  Coastal gap scan queued as T-3455 for an overnight run on her word. Also from her pad: T-3450 Shiga (agent names
  acde25cc42203d034, Opus), T-3451 workflow review DONE (Fable, notes/T-3451.md; her calls pending), T-3452 code
  tour DONE (notes/code-tour.md, review/code-tour.png). bug-e landed T-3042 (+T-3101 part), bug-f landed T-2698.
  8800 = 943dfbb3.
- sweep a30f41793d9dfc434 (Sonnet, no tree): closing already-done/untrue/duplicate tasks below T-1500 (no waits, no taking).
- shenzhen (16:36, interim): shz rebuilt and joined (45 packs gated), no longer writing data/packs (8800 may use live
  data again); join's market step timed out (1801 s) so no new freeze; market files checked fine. Its uncommitted files
  (osm_units.py + test, registry.json, market-rows.json, outlines/realms) are to commit after its full report; note the
  main tree's zone-names/realms/registry also hold T-3399's plan edits: split by key when committing.
- T-3426 feeders: table relayed 16:10 (fix brings most corridors closer to real, NY-Philadelphia overshoots on
  commute legs); maps-7e put "land as is?" to Anita; land on her yes, then file the two follow-ups in notes/T-3426.md.
- Anita 16:00: away working on other stuff, no frequent reports until she says she's back.
- Handed to maps-d7: feeders T-3426 (land only after Anita sees the recalibration table; maps-7e forwards it),
  shenzhen T-3428 (its report forwarded; 8800 rebuilds frozen at 20261113-013559 until then), T-3399 (Anita 15:38 UTC, her 10:30am:
  "i will let you know when its time for that, otherwise dont worry about it": wait for her word; commit the plan
  edits when it starts). shonei-server pushed and T-2396 closed by maps-7e on
  her word.
- Stale below, checked 15:36: perdir landed as e79a5cd6 (no tree now); trees hotfix, hotfix031, stop-freeze-034 are
  gone (branches hotfix-stop-freeze-034 and tw/hotfix-10d remain); "State" 8800/master lines are older than "In flight"
  (8800 = b6c40df5, origin = b6c40df5, master 14 ahead).

Read trainworld/CLAUDE.md, docs/orchestrator.md and TASKS.md first. Earlier detail: this file's git history.

## State
- **Live = v0.3.5**, published by the saves session on Anita's explicit go, 2026-11-15: Safari gzip fix, maps
  bfe58c54, website c9b74a8, public source 6b8ef91. Pages run 43772084654 succeeded; live entry, clock worker and
  gzip worker SHA-256 match the tested build. Data stays 2026-11-13, freeze 20261113-013559. Release tree
  `.tw-trees/safari-save-035`, built package `artifacts/trainworld/publish/v0.3.5/dist`. 8800 was not swapped.
- **Previous live v0.3.4**: Anita published it herself 11-15 (with GPT) from branch `hotfix-stop-freeze-034` (66ef6ca1, tree
  .tw-trees/stop-freeze-034, built on the v0.3.3 release b2897ae2): fixes freezes when editing stops on large saves
  (T-3385; hidden stop rows fed negative measurements). Website 3205539 + her later "intercity" 74f6a57. v0.3.3 went out
  11-13 ~14:00Z (data 2026-11-13; terrain v2 on R2 at terrain-world/v2).
- **Master bfe58c54** (Safari save fix and v0.3.5 changelog; not pushed to maps). Board commits through 70cfd8af precede it; before them 6feec4b4, pushed (11-15): her v0.3.4 fix 0bb9fcfa; her freeze diagnostics 43b3acbe (off unless
  `?diagnostics=1`; T-3385 archived); v0.3.4 changelog translated 6feec4b4 (live v0.3.4 shows those two lines in
  English until the next publish). Typecheck and i18n clean.
- Uncommitted on purpose: perdir's DECISIONS line (2026-11-13, T-3348 stage 1): commit it when per-direction stops land.
- **8800** = 6feec4b4 from freeze 20261113-013559, smoke PASS (12,581,681 rail trips a day).
- Her release tree .tw-trees/stop-freeze-034 (branch hotfix-stop-freeze-034) is the previous release; keep it like hotfix031.
- **Server** shonei-server 8391326 deployed 11-13 16:28Z, pushed (twstats 15-minute playtime ring).
- **Open source**: github.com/circularsquare/trainsworld, last sync 6b8ef91 (maps bfe58c54; sync commits credit
  contributors). R2 data answers CORS `*` (forks can read it). Each publish: export.py, then `git push` there.
- **PRs**: #2 peanutmow: part 1 landed 19a7f1e2 (co-author), reply posted, left open for a settle revision (T-3387).
  #1 Renkon (bus one-way streets: she leans no, maybe an advanced toggle) and #3 CinnamonVII (run the built stretch
  of a partly built line: low priority) unanswered; she'll look Monday. Reply practice: docs/orchestrator.md.
- No agents running, no core claims. Data: nothing running; newest freeze 20261113-013559.

## In flight (maps-7e, updated 2026-11-16 15:32 UTC)
- Her plan: today "get the number of open tasks down, by handling straight forward tasks" (413 -> 377 by 15:30);
  tonight T-3399 Central America + Venezuela, then gla/lis/pot rebuilds (Lisbon/Glasgow gaps); tomorrow small tasks or
  the fare-setting system. Complex track work waits for T-3444 (her track rework notes; "later"). Quad work paused.
- Running agents (each in .tw-trees/<name>, landed with agent-tree.mjs land; i18n JSON conflicts merge by key):
  b5 a2cfa4b348a666bad (ferry/bus fixes T-3400, T-3419, T-3370), lint ab8cc3eadbb592dd4 (T-3443), c1 a7d543ca2406b54e8
  (checks/calib), c2 a88de27a9451b413c (loading; then start batch D from C:\Users\anita\AppData\Local\Temp\claude\dce1fefcc1d43aef\76388cba-0327-41aa-a4e4-4e7d7376bf41\scratchpad\picker\plan2.md), c3 a3a3eb40021a0bccf (label/frame costs),
  e1 a90d0ff7fa52b0379 (edit cost), sc ac2e02d431120b572 (schematic; looks-changes stop at screenshots for her), doc ab9e2a1110a3b25f6,
  T-3442 glyph fix landed 15:36. pick2 a4b7e53eb725fe978 (T-3406, T-3407, her picks), feeders af151363ff713e9bf (T-3426: calibrate against real corridors
  before landing; fix in .tw-trees/feeders), shenzhen a05e93ee1c13bd90f (T-3428 shz rebuild + Pearl River join writing
  data/packs: 8800 rebuilds use snap8800.py <hash> 20261113-013559 until it reports).
- Held: picker plan2 batch R (realnet rebuilds), B8 world_run scripts (after T-3399), B10 track panels (after T-3444).
- T-3399 ready: powershell -File trainworld\tools\country\start_hidden.ps1 C:\Users\anita\AppData\Local\Temp\claude\dce1fefcc1d43aef\76388cba-0327-41aa-a4e4-4e7d7376bf41\scratchpad\countries\tonight.cmd (waits for locks,
  ~10 cores, ~4 h + 1.5 h stage 2; NO-STAGE2 in the kit folder skips gla/lis/pot); log artifacts/trainworld/t3399-tonight.log.
  She OK'd it 15:33 UTC: start in her evening, not now ("it is only 10:30am"). Countries' plan edits are uncommitted in the main tree (world_plan.py/.json, zone-names.json,
  realms.json, data-register.md, notes/T-3399.md): commit them when the run starts.
- shonei-server deployed 15:34 UTC on her yes (T-3402 paging + T-3440 size caps; service active). NOT pushed: a push
  needs her word (asked). noritetsu/dist account.js + privacy.html (T-993 text, her "Your cloud saved trainsworld games...")
  uncommitted, hers.
- 8800 = b6c40df5 (frozen data). master pushed b6c40df5; later commits unpushed (push regularly).
- Permission rules she approved are in maps/.claude/settings.json; routine commands: snap8800.py, restart_serve.py,
  git -C <maps> commit/add/push, agent-tree.mjs. Avoid git checkout/reset/branch -D, ad-hoc kills, PowerShell steps.
- Waiting on her: T-3426 recalibration table; T-2396 (still unclear to her: explain with a screenshot, or close); shonei-server push;
  T-3442 if the glyph agent needs more; T-3435 fast ferry (later); per-direction refusal wording (stage 4).

## Earlier (maps-b8)
- T-3390 done by agent lines (Opus, id a75a19621b6669315): 58 lines in LINES.md, every task tagged, 11 done tasks
  archived; 35 close candidates wait on her in notes/T-3390.md "For Anita". Unfiled TODO.md items listed there too.
- T-3391 and T-3392 (board stages 1-2) built; serve.py restarted 16:08Z with the inbox endpoint (root serve.py is
  modified, uncommitted, outside trainworld: her commit). **Board inbox watch**: Monitor on
  `venv/Scripts/python.exe -u trainworld/board/watch.py` (30 min max, re-arm on expiry); on "batch ready",
  `watch.py pending`, apply (notes/T-3391.md "Stage 2" table), `watch.py handled <ids> --by <name> --note "..."`.
  A new orchestrator arms it at takeover. T-3393 (player requests, paste box) built too; whole board committed
  7c47580f (not pushed). Board data files with player text are gitignored (trainworld/.gitignore). No agents running.
  Agent board (id a75091c86d0c851a1, 365k tokens) knows the board code: resume it for board follow-ups.
  Format they share: notes/T-3389.md "Format (decided)".
  notes/board-live.json is the orchestrator's: update it when agents start or finish.
- Anita 11-15: "its sunday so im not gonna use usage for anything else today. lets start it up, and when we run out,
  we run out, and ill resume tomorrow morning right away at the same point." Board only today, no player bugs.
  Crash: "crash is fixed, i think. people are saying its nice :)".

- Agent board resumed 17:55Z for task-id links everywhere and an inline notes view (registers `twnotes` on 8800).
- Tomorrow (her words, "thats something we should do tmr"): T-3394, every task as title / need from Anita /
  context / goal / other info. Proposed shape: indented sub-bullets under each task line in TASKS.md (grep -A finds
  them); likely one Sonnet agent per area reading each task's notes. Waits on her pick.

- Saves session 11-15: the Safari client fix and checks are committed as bfe58c54 and published as v0.3.5
  on Anita's explicit request. Source smoke and exact release smoke in light/dark all passed (28 checks each),
  plus the compiled file-picker/save/reopen check. T-3395 automatic detection/pinned recovery remains open;
  tools/ops/archive_bad_saves.py and private incident notes remain uncommitted. Recovery archives exist on
  the server and, with Anita's explicit destination approval, in ignored artifacts/trainworld/save-recovery/2026-11-15.
  Jordan's two damaged games have no cloud predecessors; only original-device local backups might survive.
  See notes/jordan-save-investigation-2026-11-15.md. Scratch pad is T-3396 (renumbered; T-3395 was taken).

- 11-16 12:40Z resumed after the usage limit. v0.3.5 (her Safari save fix, bfe58c54) is live. Running: pad
  (Sonnet, id a0f0e9e24e5e22a04) finishing T-3396 then board fixes (wider panel, scroll kept on Back, no scroll
  jumps, worktrees in the strip); lines (Opus, id a75a19621b6669315) applying her close answers (in my message to it
  and her chat 11-16) and filing TODO.md short-term items as T-3398..T-3440; shape (Opus, id af72987d247ffa2b4)
  T-3394 pilot of 14 tasks + tools/restructure_tasks.py, no TASKS.md edits. After the pilot: show her, then fan out
  by area (block files, one apply). Board must then render the fields.
- 11-16 ~13:40Z: lines done (31 archived, T-3398..T-3420 filed), pad done (T-3396, 06a9b440, serve.py restarted).
  Shape pilot done: notes/T-3394.md, tools/restructure_tasks.py (uncommitted). Rollout estimate ~25 agent-hours,
  8 Sonnet agents ~3 h wall, by area (demand split in 2-3, performance in 2): waits on her OK of shape and cost.
  pad agent rendering the fields on the board meanwhile. After the rollout: CLAUDE.md Tasks rule, TASKS.md and
  Someday headers, docs/orchestrator.md filing; `--retag T-3345` (stale waits).

- **11-16 ~14:30Z PAUSED by Anita** ("lets pause work, i'd liek to try to turn on code mode"). No agents running.
  Her plan for this week when work resumes (her words): "lets limit work to straight-forward bug investigation (can
  give up if seems hard) and kanban. also track visibility since it seems easy enoguh." So, to launch on resume:
  1. T-3394 rollout, all tasks ("lets do all the new task layouts ... keep the mini sections very short"). Brief:
     notes/T-3394.md "Rollout brief". Nine Sonnet agents were launched then stopped at once by the pause (nothing
     written); relaunch them, each with a fresh snapshot of TASKS.md and these line sets: track (all track lines);
     schedule + community lines (skip T-3395, T-3397); schematic + interface lines; ops lines (skip T-3394); demand A
     region-redraws, borders, islands, new-countries, airports; demand B jobs-places, census-totals, attractions,
     wealth-split, world-rebuild; demand C demand-ideas, route-choice, ridership-checks, car-free; perf A
     solve-speed, solve-consistency, frame-rate; perf B edit-speed, loading, memory. Block files in
     scratchpad\rollout\<name>.md; then one apply with --keep-old notes/tasks-before-T-3394.md; then the CLAUDE.md
     Tasks rule, TASKS.md and Someday headers, orchestrator.md filing rule; retag T-3345.
  2. T-3424 changelog on the board + table column resize (resume or brief a board agent: notes/T-3391.md).
  3. Bug investigation, give up if hard, in worktrees: T-3421 ramp speed, T-3422 blueprint flyover, T-3411, T-3412,
     T-3379, T-3380, T-3381, T-3383, T-3386, T-3403.
  4. T-3420 line and level visibility to her design (in the task line).
  T-3264 approved by her ("yes this soudns good") but not to start this week. T-3213 and T-688 closed 11-16.

## Parked work in trees
- .tw-trees/perdir (tw/perdir from f8119117): T-3348 stage 1, per-direction stops, sim half built and tested (her
  split-legs case runs both ways). Missing: demand per run (2-3 h, plan in that tree's notes/T-3348.md "Stage 1 as
  built"), the stop marker at the return station, a named refusal on removing it. Her: hold if it costs much more.
- .tw-trees/tt2 (T-3346 stage 2, timetables; timetables are hidden behind ?timetables since v0.3.3).
- .tw-trees/hotfix, hotfix031: old release trees, removable.

## Next (her call; she's planning a reorganisation first)
1. T-3389, her board (TODO.md "first thing"): design proposal in notes/T-3389.md sent to her 11-15 15:30Z, waiting on
   her picks (own board vs beads, area list). Then per-direction stops' demand half (she wants to continue it).
   TODO.md's "continue trying to find fix for crash" looks like the T-3385 freeze v0.3.4 fixed; asked her.
2. P2 bugs from players: T-3379 single-to-double kink, T-3380 delete ghost on single, T-3381 complex name in the
   corner notice, T-3383 "busy single track" wording (+ the 24m00s check), T-3386 inferred one-way lost at a station.
3. T-3376 industrial jobs (Jurong 128k vs ~27k real; "semi high prio"), T-3388 London edits take 4 s.
4. Later/design: T-3378 BRT and bus balance, T-3377 mods (levels 2-4), T-3382 where people play, T-3384 waypoints,
   T-3375 zero-resident units beside a metro, T-3358 rivers (paused by her). Next free id T-3397 (check TASKS.md first: another session files ids too).

## Anita's standing asks
- This week (Anita 11-16 15:45 UTC): small isolated fixes, getting the open-task count down, merging duplicates.
  Quad work stopped (its tasks now wait on T-3444). Region redraws and other pack rebuilds are compute-heavy: batch
  them into an overnight run, not daytime agents. T-3399 starts only on her word ("i will let you know when its time").
- No visible windows on her screen: start background processes hidden (start_hidden.ps1 or CREATE_NO_WINDOW); she
  saw python consoles popping 11-16 (maps-d7 tracing the source).
- Every publish and server deploy needs her "yes" to that exact action; none overnight.
- A game change a player asks for (numbers, what can be built) waits for her word (CLAUDE.md).
- Replies on contributor PRs: written for a person, offers not requests, she sees each first.
- Cores: the ledger's cap.

## Advisor calls (trial)
- 2026-11-17 10:00 UTC, maps-44: whether to land T-3512 after setchk's partial pass (stop-on-whole never fired, no unpinned level change, one hang with the old-path flags). Changed things: T-3512 held for a second round; T-3069 given a checker it would otherwise have skipped (hand-drawn tram turn rule, monorail/funicular); a like-for-like memory figure asked for T-3503; master smoke's t1053 no longer counted as noise.
- 2026-11-17 11:20 UTC, maps-b8: takeover plan (which tasks to start beside nightwrap and settle2). Changed things: briefs re-read from exact task blocks (my first grep had mixed in the next tasks' fields); bubfold told to keep off settle2's files and not rebuild packs; Rust agents held to CARGO_BUILD_JOBS=2 while settle2 times solves; PRs 17-21 surveyed against PR 12's earlier decisions instead of from scratch; T-3512's taking mark fixed to settle2.
- 2026-11-17 ~14:20 UTC, maps-b8: how to fit weekend train counts in (PR 13 narrow cut vs Detailed mode). Changed things: save levels split 20/21 with one owner of the server check file; PR 13 port checked first; her 11-12 shape over the PR's; changelog tense fixed and the CLAUDE.md rule changed; a master smoke and a terrain memory check before publish.
- 2026-11-17 ~21:50 UTC, maps-45: how to help the one-way pair work (T-3565) converge, with her T-3595 repro on the same Caracas line. Changed things: extendfix narrowed to her repro and told to test master against the onewaystops tree before fixing; onewaystops given one consolidated brief (position-based model, normal editing only, no save change, a Rust click-order permutation test) and a context check; save check against shonei-server's test before the deploy ask; translators' merges to be committed before landing farebase.
- 2026-11-17 ~21:35 UTC, maps-1c: T-3565 fresh start (continue the old tree or not) and takeover plan. Changed things: fresh tree off master with the old tree as a read-only quarry; partner rule kept pending her answer (asked); click-order test equal up to direction, stated in the brief; T-3565 agent kept off T-3595's cause; reviewers' merges vs the farebase landing settled with maps-45 (landing is mine); the 4 stale keys translators kept unchanged added to every review; server save check not called clear on TestTwSaveCheckFollowsTheGame alone.
- 2026-11-18 ~05:20 UTC, maps-ca: deploy.py --skip-data preflight failed on yhu/suc missing from data/packs mid night run. Changed things: compared the whole registry with R2 2026-11-18 first (all present) and the game json diff since v0.4.0 (registry unchanged); fixed the check to read R2 at --version under --skip-data instead of skipping it; reran the dry run to the end (R2 and terrain gates) before the real upload.
- 2026-11-18 ~13:05 UTC, maps-4f: how to build a workflow / code-and-test trimming / agent-tools proposal for her. Changed things: rank by measured cost from our own records (today's agent transcripts, handoff-log repeats, check usage) before any outside research; read T-3451, T-1114 and T-3556 for earlier recommendations first; classify the 333 checks rather than delete by 'not in smoke'; dead code by tool, verified on our TS/Rust versions; a design to her, not work started.
- 2026-11-18 ~20:47 UTC, maps-76: next step after the fare cap landed, and how to answer her comments A/B question. Changed things: smoke on master started at once (8 landings since the last), changelog asks moved into asks.py, profitpts checked directly, the pad split into T-3725/T-3726 and nothing started; the comments test proposal made blind (no task ids), stripped by script, scored on the real fix's tests first, with a same-arm noise run.
- 2026-11-19 ~00:05 UTC, maps-3f: order of T-3542 (five periods, her v0.4.3 wish) vs porting T-3346 stage 2 (tree tt2, stale). Changed things: read notes/T-3542.md stages first (stage 0 needs nothing from tt2), so T-3542 stage 0 goes first, stage-only brief on Opus, the level count in one named constant for the later port, a save-level bump called out; reminded me the train-adjustments ask, sharepreview's asks and a smoke on master were owed.
- 2026-11-19 ~14:27 UTC, maps-6f: takeover sanity check (disk, A/B start, ids, stall answer). Changed: re-read disk (it had swung back to 23 GB), checked T-3765 for id clashes, traced the T-3726 stall to its {after:v0.4.2 publish} tag, handoff times corrected.
- 2026-11-19 ~17:35 UTC, maps-e8: how to restore Rus's game to the account and make it a pipeline. Changed: no hand edits on the box, a create-only admin route through the server's own write path, prove the new id survives the old tombstone on a local server first, ship with the pending a-15 deploy; backup fetch stays her yes each time; filed as T-3789.
- 2026-11-20 ~03:15 UTC, maps-60: what to try next on schematic rivers (T-3358), at her ask. Changed: split banks (layout) from the river's shape (drawing); route each river after the layout end to end with stations as the only hard obstacle (bank from the ground) and lines as a cost, so it can't come out in pieces; a gate count as the first kill test; a three-version sheet before anything lands; looked at prototype 2's picture first (the raw blobby river was what she disliked, the lines read fine).
- 2026-11-20 ~08:35 UTC, maps-60 [6ba449]: whether to land T-3803 option 1 after editchk's inconclusive round (new code 2 of 4 solo t2766 runs failed on three different assertions, HEAD 0 of 3). Changed: not landed and not filed under editfirst's stated cost (only one failure fits it); a fresh Opus agent (editdiag) runs ABBA network counts, the refusal slip and an independent money split, with a land / change-window-plus-DECISIONS / fix rule; T-3842 to land alone with its own smoke when iraniraq's hold lifts.
- 2026-11-21 16:30 UTC maps-ac advisor: fullrate4's report (count edits 0.7-2.2 s vs 63-124 ms). Advice: don't land; own checker counting boarding steps per edit on London/T-007/fresh, check live real-network starts for cash lost at load. Changed: started fullchk instead of landing.
- 2026-11-22 03:45 UTC maps-5a advisor: the Muzaffarpur job failed on a Geofabrik 404 at takeover; fix the downloader or restore? Changed: no code change tonight (the index URL 404'd too); the 20 Nov dated extract placed by hand, resumed from wave 1, a waiter on FAILED/DONE, the downloader fix filed as T-4027 naming all five places and the world_plan.py id trap.

- 2026-11-24 18:50 UTC (maps-1c) advisor: she said 8800 feels broken on her Asia save (1 s between track clicks, stations 1 s to show, deleted track flickers back) and asked why we can't silo the working area. Advice: our benches don't measure her conditions (one worker, edits during whole re-solves); measure her case on head vs v0.4.5 with an Opus agent (asiafeel), suspect T-4210; tell her plainly the silo idea is T-4153/T-4214 C/T-2188; waiting clicks makes clicks correct, not faster. Changed: launched asiafeel instead of a new design round.
- 2026-11-25 04:19 UTC maps-c5 advisor: her "silo off what's on screen" ask after the hold was rejected; how to answer honestly. Advice: reply at once from measured facts, drop the hold (it wouldn't reach 100 ms anyway), state the unknown plainly with the measuring as the condition for a yes or no, explain the 35 MB simply, don't take her conditional "no" as a DECISIONS rewrite yet. Changed: replied that way and started editmeasure, then answerfirst.

- 2026-11-28 03:55 UTC, maps-dd to maps-d2 (not reachable by SendMessage across logins): done, nothing mid-landing. Still running in maps-dd's tab, yours from the inbox: tracksync (T-3444 sync into tw/track), copysel (T-1447), prs (contributor PRs, Ankara; replies are hers to see first). Country run Uzbekistan PID 30372, stop after the Levant and Yemen. Open with her: land the shifting stages switched off (asks.py). realgaps holds T-4514 unlanded on purpose. T-4563: a stop hook's note buries the last message to her; repeat what she needs in the final message. Previous line deleted.
- 2026-11-28 03:56 UTC, her answer reached maps-dd after the handover: train shifting T-4543-T-4560 yes, land switched off, switch everything on at once ("so calcultaing trips doesnt take much longer for custom schedule than it does for the evenly spaced current schedule? in that case awesome :D lets do it"). T-4543's {waits:Anita} can come off.

- 2026-11-28 12:45 UTC, maps-f0 (account 2) took over from maps-d2 without a handoff: maps-d2 ran on account 1 (maps-dd's next_orchestrator.py call had no --account, default 1) and hit that account's spend limit at about 07:00 UTC ("weekly limit resets Nov 30, 5am" her time); it and its seven agents stopped mid-work. All 25 reports it left unread had been acted on (marked read). Restarted on their trees and notes: doubleup T-4542, trackfix T-4520, pagestage5b T-4284, phonemem2 T-3160, shift5 T-4547, countryrun T-3764 (KZ run had finished gated; join not done). T-4581 for the account default.

- 2026-11-28 15:27 UTC, maps-f0 to maps-87: done, nothing mid-landing. Landed today: T-4542, T-4583, T-4547, T-3160 stages 8 and 9, T-4284 stage 5, T-4426, T-4585 diagnostics, T-4431 stage 1, T-4555, T-4604, T-4586, T-4401, T-4606, T-4607, T-4610, T-4613, T-4501, T-4548, T-4549, UZ+KZ; into tw/track T-4520, T-4037 g3b, T-4067. Still running in maps-f0's tab, yours from the inbox: staleworker (T-4618, done, tree to land before the next 8800 rebuild), pick4518, shift8, shiftarrows, linefare, tokyodrop, benchhold, borders (answering her one-ratio question), geminidesign, geminibubbles. Previous line deleted.
- 2026-11-28 18:51 UTC, maps-87: context near 500k at a clean point (all landed, smoke passed at d6257bcdd); started the successor with next_orchestrator.py (account 2, Code Mode). Still running in maps-87's tab, the successor's to adopt from the inbox: pick4608b (T-4608), merge3961 (T-3961, saves review before landing), space4553 (T-4553), bub4625 (T-4625). Advisor: not called this session.
- 2026-11-29 21:40 UTC, maps-a8 advisor: her ask to explain the track model and why cases like quads and loop terminals don't fall out. Advice: delegate the explanation (Opus, against the code, two options compared), hold Gemini on scope05's plan, stage F and new 0.5 stages until she picks a model; running stages go on; hold the PH keep job so the Istanbul exit steps get their window. Changed: started explain05 instead of explaining myself; scope05 told its plan is provisional; F held.
- 2026-11-30 14:39 UTC, maps-0f advisor (takeover): before launching agents on the failed t4659-es and world-sweep's report. Advice: state the failure left before any retry, no restore, no queue releases; scope the queue agent to Spain first and send the housekeeping as a follow-up; disk is a second blocker; close T-3011/T-3375 only if packs show the goal met; file the sweep's questions as asks. Changed: queue-unstick's brief scoped and limited as advised; sweep-second told the close bar.

Stalled: session a97fbd78-0e3a-4495-b167-2760daadf104, name gemini-orch, unanswered tool call for 34 minutes: run_command (BypassSandbox): venv\Scripts\python.exe trainworld/tools/claude_agent.py run eased-corridor-join-fix --brief trainworld/notes/brief-e..., seen 2026-12-04 07:24 UTC by the watchdog

Stalled: session 2a913c65-41fe-4746-8c9a-e0c3d3a0b4ec, name gemini-orch, unanswered tool call for 159 minutes: run_command (BypassSandbox): venv\Scripts\python.exe trainworld/tools/claude_agent.py run crossovers-ladder-delete-s2a --brief trainworld/notes/br..., seen 2026-12-04 10:24 UTC by the watchdog

- 2026-12-07 00:25 UTC (`fbd52169`): Consulted Fable ([worker-supervision-fable.md](artifacts/trainworld/claude-reviews/worker-supervision-fable.md)) on Anita's question about catching nontrivial worker blockers early. Changed approach from manual 10-15m check-ins (polling) to: (1) `agent_cargo.py` per-tree run log + 3-soft/6-hard rerun cap + `watch.py` `spinning:` signal, (2) unified worker allowlist across Gemini/Claude (fixing `check|tested`, worker-created scripts, `tasks.py` contradiction), (3) 5 pre-launch questions via `--decisions` only on 5 nontrivial triggers; put 3 questions to Anita (`a-2026-12-06-26`).
- 2026-12-07 01:36 UTC (`fbd52169`): Consulted Fable ([track-core-lane-fable.md](artifacts/trainworld/claude-reviews/track-core-lane-fable.md)) on refining the "1 Track core writer" rule. Anita approved with cap 3 (instead of 2) and frequent re-classification of active work as blocking (structural) vs contained/parallelizable; recorded in `docs/orchestrator.md`, `docs/orchestrator-ref.md`, and `DECISIONS.md`.
- 12-07 13:23 maps-2a: Spain freeze blockers checked by an Opus read-only agent; analysis in notes/T-5705.md (no freeze since 11-30; whole-world check against HEAD).
- 2026-12-08 20:15 maps-e4: advisor at takeover (claims, T-5827 on Opus, T-5681 filing, background timeouts). Changed: background helper calls now carry a $-level timeout; T-5681 design goes to her as a whole before T-5685 builds (its PASS line is the designer's, Fable's file is FAIL on the first version); stalled world asks go in the message; 16 px question filed as an ask.

Stalled: session beb01bcf-9fe9-4cae-88d7-e7e9016d1f92, name world, quiet for 250 minutes with 1 agents listed, seen 2026-12-14 13:24 UTC by the watchdog

Stalled: session c25b79bf-b928-4220-bf01-7cacc4b7c236, name trainworld, hit its usage limit on account 1, seen 2026-12-20 12:24 UTC by the watchdog

Stalled: session ff571e64-be24-4ab7-8b2f-0c3b636b9d04, name world, hit its usage limit on account 1, seen 2026-12-20 13:24 UTC by the watchdog

- 12-21 17:55 (trainworld orchestrator 16): compaction trial started. First compaction 17:29 at 369k: the handoff was 35 min old (missed two landings, two closed tasks, three started ones); nothing lost, the summary had them.
- 12-21 18:12 (trainworld orchestrator 16): second compaction. Handoff was 8 minutes old; nothing lost or done twice so far.
- 12-21 19:16 (trainworld orchestrator 16): third compaction (about 19:13). Handoff was 10 minutes old and missed two landings under way and two resumes; the summary and the messages kept after it had them. Nothing lost or done twice.
- 12-21 20:20 (trainworld orchestrator 16): fourth compaction (about 20:13). Handoff was about 30 minutes old and missed one landing, a new P1 bug and two diagnoses; the summary and the messages kept after it had them. Nothing lost or done twice.
- 12-21 21:00 (trainworld orchestrator 16): fifth compaction (about 20:58). Handoff was 2 minutes old and missed one finished build and its failed landing; the summary had stopped earlier, but the messages kept after it had everything. Nothing lost or done twice.
- 12-21 22:20 (trainworld orchestrator 16): sixth compaction (about 22:00). Handoff was 5 minutes old and missed one build start and a landing under way; the summary and the messages kept after it had them. Nothing lost or done twice.
- 12-21 22:52 (trainworld orchestrator 16): seventh compaction (about 22:50). Handoff was a minute old and missed nothing; the summary had stopped about 22:30, but the messages kept after it had the rest. Nothing lost or done twice. (The line above says about 22:00; it was 22:08.)
- 12-22 01:00 (trainworld orchestrator 16): eighth compaction (about 00:55). Handoff was 40 minutes old and missed one landing, one build start and two reports; the messages kept after the summary had them. The summary had stopped at 00:15 and its next steps were already done. Nothing lost or done twice.
- 12-22 02:30 (trainworld orchestrator 16): ninth compaction (about 02:10). Handoff was two hours old and missed two landings, three build starts and most of 0.5.0.6's checks; the summary and the messages kept after it had them. Nothing lost or done twice, but I re-read the handoff only six turns later, not first.
- 12-22 04:05 (trainworld orchestrator 16): tenth compaction (about 03:30). Handoff was an hour old and missed two landings, two build starts and the redraw's new order; the summary had them all. Nothing lost or done twice, but I re-read the handoff about a dozen turns later, not first, for the second time running.
- 12-22 05:25 (trainworld orchestrator 16): eleventh compaction (about 05:10). Handoff was an hour old and missed three landings, two build starts and four plans; the summary and the messages kept after it had them. Nothing lost or done twice. Re-read the handoff about eight events later, not first: messages kept after the summary carry the work straight on.
- 12-22 06:40 (trainworld orchestrator 16): twelfth compaction (about 06:00). Handoff was 35 minutes old and missed three landings, three build starts and 0.5.0.6's rebuild; the summary had them, and the handoff was updated from it at 06:25. Nothing lost or done twice. Re-read the handoff about a dozen events later, not first, for the fourth time.
- 12-22 07:55 (trainworld orchestrator 16): thirteenth compaction (about 07:35). Handoff was 40 minutes old and missed two landings, one build start, three reports and T-7437's plan; the summary and the messages kept after it had them. Nothing lost; one step repeated (T-7372's review was started before its report was swept, so it was refused and run again). Re-read the handoff about eight events later, not first, for the fifth time.
- 12-22 08:42 (trainworld orchestrator 16): fourteenth compaction (about 08:35). Handoff was fresh and the messages kept after it carried the work on. Nothing lost or done twice. Re-read the handoff at the first turn after it, but some eight kept events late counting from the cut.
- 12-22 09:59 (trainworld orchestrator 16): fifteenth compaction (about 09:40). Handoff was a few minutes old and the messages kept after it carried the work on. Nothing lost or done twice. Re-read the handoff at the first turn after the cut, but some fifteen kept events late counting from it.
- 12-22 11:06 (trainworld orchestrator 16): sixteenth compaction (about 11:00). Handoff was minutes old. Nothing lost or repeated, but the rereading (handoff, this doc, her words, status) came only after four events and one answer to her, not first.
- 12-22 12:05 (trainworld orchestrator 16): seventeenth compaction (about 11:42, then again about 12:00 while a report was being handled). Nothing lost or repeated; the full rereading came some eight events after the first cut, right after the second.
- 12-22 12:36 (trainworld orchestrator 16): eighteenth compaction (about 12:33). Handoff was minutes old. Nothing lost. One slip: a task was filed under an id taken seconds earlier (T-7456), so two runs started on it; the second failed at once and changed nothing. The rereading came after several kept events again.
- 12-22 13:12 (trainworld orchestrator 16): nineteenth compaction (about 13:05, then again about 13:10 before a watch line). Handoff was minutes old. Nothing lost or repeated; the full rereading came after some eight kept events the first time, right after the cut the second time.
- 12-22 14:20 (trainworld orchestrator 16): twentieth compaction (about 13:50). Handoff was minutes old. Nothing lost or repeated; the full rereading came after some ten kept events again.
- 2026-12-22 14:50: orchestrator 16's twenty-first compaction. Anita's question was answered first; the handoff, docs and status were reread only at about 15:00, after two of her messages and one report. Nothing lost.
- 2026-12-22 15:35: orchestrator 16 hands over by Anita's word (12-22 15:18), after 21 compactions, before a reboot. Handoff rewritten whole.
- 12-22 17:45 (trainworld orchestrator 15): first compaction of this session (about 15:50, at 367k, automatic). The handoff was an hour old in places and missed two landings under way; the summary and the messages kept after it had them. Nothing lost. One slip: a bare `reports.py sweep` re-filed about 100 old reports and 12 old questions, undone the same minute.
- 12-22 orch 15, compaction trial: compacted about 16:33, 17:2x and 18:1x; nothing lost or done twice so far.
- 12-22 orch 15, compaction trial: compacted about 19:20. One slip after it: the split task was first numbered T-7495, which world data already held, and one commit message names it wrong (b559f6415; put right in f72e1d17e). Look the next id up, don't trust the summary's.
- 12-22 orch 15, compaction trial: compacted about 20:30, 21:35 and 22:33. Nothing lost or done twice. One slip near the third: a refused landing (T-7496, exit 0, "set aside" in its log) was called landed, to a builder and to Anita; corrected within minutes. The handoff was half an hour behind after it.
- 2026-12-22 ~23:10, orchestrator 15: a compaction while answering "what are the open questions?". Nothing lost in it. Found by her right after: 8 of 9 open questions had never been filed with asks.py, over the whole evening, so the board showed one (not the compaction's doing; the rule in docs/orchestrator.md item 6 was not followed).
- 2026-12-22 23:40 (orch 15): compacted; handoff reread about 15 min late, nothing lost or repeated.
- 2026-12-23 ~01:45 and ~02:05 (orch 15): compacted twice; handoff reread 02:08, about 20 min after the first. Nothing lost or repeated.
- 2026-12-23 ~03:40 (orch 15): compacted; handoff, orchestrator.md and her words reread 04:30, about 50 min late. Nothing lost or repeated.
- 2026-12-23 ~05:20 (orch 15): compacted; handoff, orchestrator.md and her words reread 05:43. Nothing lost or repeated.
- 2026-12-23 ~07:18 (orch 15): compacted; handoff, orchestrator.md and her words reread 07:20, before acting. Nothing lost or repeated.
- 2026-12-23 ~10:15 (orch 15): compacted; handoff, orchestrator.md and her words reread 10:20. One answered ask from a builder's report (0.4.7.4 speed) was still open on the board; closed. Nothing lost or repeated.
- 2026-12-23 ~11:18 (orch 15): compacted; handoff and the release plan reread 11:42, about 25 min late; nothing lost or repeated.
- 2026-12-23 12:57 orch 15 compacted again; reread handoff, orchestrator doc and plan before acting; nothing lost or repeated so far.
- 2026-12-23 ~13:38 orch 15 compacted again; reread handoff, orchestrator doc, plan and her words at 13:59, after five of her or agents' messages were handled from the summary; nothing lost or repeated.
- 2026-12-23 ~14:55 orch 15 compacted again; reread handoff, orchestrator doc and plan at 15:05, after about eight messages were handled from the summary; nothing lost or repeated. Times written in the handoff between 14:00 and 15:05 run up to 45 min ahead of the clock.
- 12-23 ~15:50 compaction (orch 15): handoff reread first thing, nothing lost.
- 2026-12-23 ~17:43 orch 15 compacted again; reread handoff, orchestrator doc, her words and status at 18:07, after about ten agent messages were handled from the summary; nothing lost or repeated.
- 2026-12-23 ~21:43 orch 15 compacted again (fourth since 18:07; the ones at about 20:00 and 21:33 were not noted): handoff item 6a2, orchestrator doc and status reread 21:45; nothing lost or repeated.
- 2026-12-23 22:27 orch 15 compacted again (sixth tonight); handoff item 6a2 reread 22:36; nothing lost
