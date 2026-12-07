# Orchestrator handoff, trainworld

Orchestrator: session 87ff5e5a-b92d-4dec-920d-c5d7e28b55bc, name maps-3c, account 1, since 2026-12-07 03:02
Updated: 2026-12-07 03:06
## In flight (maps-52, handing over at 2026-12-07 03:01)
Landed tonight (maps-52): T-5595 board answers, T-5577 worker-stops, T-5589 figure diff perms, T-5586 board split, T-5593 ports any shore, T-5575 design rounds, T-5598 worker wildcards, T-5587 gate warns, T-5580 pair figures, T-5578 track ends, T-5590 scene library, T-5565 bus speeds (new save level), T-5583 port-rule hooks, T-5581 panel Vietnamese font, T-5573+T-5588 long trips power 8, T-5591+T-5546 station flip. brief.py --invariant now uses library scenes (her 12-07). Master 2ac2cf9bd.
- 8800 rebuild at 2ac2cf9bd started 03:00 (snap8800 --live --broken-packs; log in maps-52's scratchpad snapbuild.log). --broken-packs because a few dozen Middle East zones' packs don't fit the committed registry (the main tree's uncommitted game json fits them). After it: write her try list (see Morning).
- platform-joints-r2 (T-5579+T-5574, Opus, tree platform-joints): one shared join step for station placement, Construct and the price trial, after Neon FAIL x4 (blueprint loop never joined; built neighbour; two anchors; construct_cost showing $0M). Then Neon re-review + NYC figure diff (does any rail move on load?), land.
- loop-lengthen (T-5596): r2 done (only the taken end reshaped; no rail jump; 1605 pass). Neon re-review running -> artifacts/trainworld/gemini/t5596-audit-r2.md; then land.
- scene-migrate (T-5599 stage 1, Opus): new library scene (single into 150 m curve + loop station) + move the most-copied home-made test setups; test-only.
- t5600-design (T-5600): design written (report r-0d83d9f7, tree t5600-design notes/T-5600-design.md). Next: Fable review of it, then put to her if it changes saves or is a big design; then build.
- trip-rows (T-5594): code done in tree trip-rows (long trips in legs both ways, LONG_LEGS); needs Neon code audit + one game run via play.mjs (its own probe was refused) + her string OK. Strings and Neon's "legs reads like transfer segments" flag go to her.
- zenmaru-ext (T-5597, tree zenmaru-ext, uncommitted, built by Agent-tool helpers): extended font + glyphs.py builds map glyphs from it (Noto only for whole non-Latin scripts); build_pbf_glyphs 1.5.1 and skia-pathops installed. Land on her OK of artifacts/trainworld/review/zenmaru-map-sheet.png, after a Neon audit. Weak: dot below and breve+acute faint at z10.
- dense-countryside (T-5584): stage 1 list done (tree dense-countryside, notes/T-5584.md); stage 2 waits on her.
- border-plan (T-5548): plan revised per Fable + Carbon (tree border-plan notes/T-5548-plan.md; copy artifacts/trainworld/review/T-5548-plan.md). Stage A (targets + zero-code trials, Japan first) waits on her OK.
- Trees to remove once safe: load-by-distance, css-split (maps-63 shells held them), track-survey, t5600-design after report, diagram-water-cache stays parked.

## In flight (maps-3c, from 2026-12-07 03:02)
- maps-52 finishing the 8800 snap build at 2ac2cf9bd; landings, commits and 8800 wait until its Previous line goes.
- loop-lengthen (T-5596): Neon r2 PASS (artifacts/trainworld/gemini/t5596-audit-r2.md); land first once Previous is gone.
- avg-load-distance (T-5572, Sonnet, claude_agent): distance-weighted Average load; NYC top-5 line shifts for her.
- Neon audits running: T-5594 Neon PASS (t5594-audit.md); Agent-tool helper doing its NYC-Philadelphia game run; then strings via Neon text pass to her (she found "legs" confusing on a-39: consider wording without it). T-5597 Neon PASS (t5597-audit.md): lands on her OK of the map sheet. T-5594 still needs one NYC-Philadelphia game run by an Agent-tool helper.
- Fable reviewing T-5600 design (A: geometry axis vs B: stored axis) -> artifacts/trainworld/review/T-5600-fable-review.md; then put A/B to her with Fable's view.
- Board fix (uncommitted, mine): board-requests.js called an undefined stamp(); now padStamp. Commit with the next round.
- My call: T-5571 airport moves go ahead without the Shijiazhuang move (already dropped in its notes).

## Next (3 lanes)
- Track core: land platform-joints-r2 and loop-lengthen -> T-5490 (switch rule checks on, structural, alone; sort failures into groups first; real bugs filed) -> T-5600 build (after Fable on its design) -> T-5472 -> T-5484 -> T-5486/T-5537/T-5475. T-5501 (retire track purpose, ~25 files, structural) alone, last. T-5592 folds into T-5600.
- App / UI: T-5594 audit + game run + land; T-5597 land on her OK; board "stamp is not defined" bug in Player requests (reportItem, pasteItem: use padStamp), not filed yet.
- Checks / data: T-5599 stages; T-5548 stage A on her OK; T-5584 stage 2 on her OK; T-5571 airport rebuild jobs (notes/T-5571/rebuildq-jobs.json); T-5582's 8 Vietnam pair merges.
- Workers can't run new pipeline scripts they write, nor git checkout/restore: use an Agent-tool helper (orchestrator permissions) for those; helpers can edit code. Files fetched for a worker go in artifacts/trainworld/scratch/<agent>/.

## Morning for her (not yet told unless marked)
- 8800 try list once rebuilt: bus speeds (long-distance faster in empty areas; save level raised: saves made there may not load if reverted), ports on any shore in Auto, pair hover = trip panel, track ends meet after passing tracks, station flip keeps platforms, long trips at power 8, Vietnamese letters in panels, plus maps-63's: One Track select (T-5553), faster basemap (T-5402), water depth (T-2754), outlines once (T-5564), track count keeps rails (T-5544), Auto stops only on routes (T-5570), trip panel (T-5569), wording (T-5568). After T-5544 is on 8800, ask her to recheck her I3 "(preview)" alerts (notes/T-5544-anita-breaks-2026-12-06.json), "partly fixed" if so.
- Told her already (just repeat if asked): border plan + 2 asks; dense countryside ask; Zen Maru proof sheet; design-round counting ask; T-5594 homes ask.
- Not yet told: Zen Maru map sheet OK to land (told at 02:34, in the For you); T-5594 strings + "legs" flag; NYC figure diff for long trips (told: long trips +10.5%, total -0.002%).

## Her words (2026-12-07)
- Never count only what came up in the new tab at a takeover: run `watch.py pending` first and ask the old session for what she told it (6 board answers were lost at this handover; now in docs/orchestrator.md "At takeover start").
- An ask with no reply from a third party for 5 days is dead: close it (a-45, the timeout player: close 2026-12-12).
- Border factor fitting before the Europe re-solve. Her idea: drop city-border demand falloff entirely ("randomass borders"); Fable is writing notes/border-falloff-question.md for her.
- Ports in Auto: any shore (T-5593). Long trips both ways: whatever matches parallel cases (T-5594). Neon review on every task.
- Gates: branch-count warns, boot retries (T-5587), spare-cores nag off, other nags kept, chores keep task numbers. Steepness 8 (T-5573 stage 2 running).
- Border falloff: "lets try out no cut ... drop the cut/step everywhere and refit countries to match travel censuses ... for countries without travel censuses we can use a default value, or if theres like income correlation we can use a default value given their avg income." NJ/Camden: "not useful as data and we should stop thinking about it so much". "raise the us state cut from 0.23 to like 0.3". "can delete near line fade and continuous city list". "yes country borders definitely keep cut".
- Map font: "i'd like to keep the cute map font. would we be able to extend the font ourselves?" (search for font-making tools). Noto switch does not land.
- Handovers: "please make sure the handoff to next orchestrator doesnt miss anything ... maybe just send everything again if ur not sure if it got through" (now in docs/orchestrator.md "Your own cycling").
- She asked how track rework will fail and how we'll help; I answered (failure list: setups, mass failures on switch-on, report-less timeouts, guesses, post-green review rounds, stale trees, refusals, T-5472 size). Report in the morning which track workers stalled.
- She asked why the board stalled: watch.py bug (T-5595), tell her when landed.
- Morning for her: 8800 rebuilt + try list; T-5548 plan (Fable-reviewed) + Carbon review of Fable's note; font extension plan (research/font-extension.md); T-5581 sheet; T-5568 strings still unacknowledged.

## Her words (2026-12-06)
- Track workers are the main priority; watch them; tell her when one stalls (now a standing call).
- Neon audit on every finished code task except UI/CSS-only, text-only, docs/notes, agent tooling/checks.
- No change to repeated-run gating without her explicit OK. Design rounds don't count as tries.
- Long trips: same curve as city trips, own steepness, a bit steeper; guesses (not targets) 120 km/h line 50-70% of trips between served places, 60 km/h about 5%.
- Leave LaGuardia and Istanbul staff as is. China zones: keep metro areas whole. Ports in Auto: open (a-48).
- Any text she reviews gets a Neon pass first (`docs/text-style.md`, the style guide). Units "18 m", "3.2 km"; rates "per hour" or "/ hour"; "turn back"; durations "1h 5min".
- Gemini through `agy` is fine for a Claude orchestrator. Agent count 1-7; lots of parallel non-track work is fine. Track lane: structural alone, up to 3 small fixes.
- A task stopped at the 6-run ceiling goes to her at once; unanswered, raise it at her next general-update ask. At the ceiling with nothing wrong, split by landing.
- Test asks say "partly fixed" when they are. Schematic frozen (an outside contributor on schematic water).
- Disk: no scheduled cleanup; region OSM downloads deleted once shipped; no external drive.
- Buses: long-distance buses should feel viable on low-demand corridors players pick over trains; she likes speed rising as the area empties; city buses stay slow.
- Airports: she doesn't care about rail share; fix specific airports across a city boundary from the city they serve.
- Open question to her (not an ask file item): Neon audit on every finished task, or keep reviews to save/money changes plus the pre-publish pass.

## Only a person knows
- Persistent processes, don't kill: `serve.py` (8800), `reserve_cores.ps1`, `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers can now rebase their own tree (T-5551, once landed).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- `upnext short "<reason>"` now quiets the Up next nag when nothing is ready (T-5557 + hook patch).
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
- Parked: `diagram-water-cache` (schematic freeze).
