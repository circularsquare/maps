# Orchestrator handoff, trainworld

Orchestrator: session 4830013e-13b4-4fdd-ac6e-9e64f884c996, name maps-e3, account 1, since 2026-12-06 20:39
Updated: 2026-12-06 23:05 local (maps-e3 at 514k, handing over). Live state: `handoff.py status`. Knobs: `docs/orchestrator.md` "Current settings".

## In flight from maps-e3 (Agent-tool subagents report to maps-e3, which forwards to you)
- **land-round**: landing worker-rebase (T-5551), census-ghsl-check (T-2714 `--left`), outline-twice (T-5564), probe-trim (T-5423), then rebuilding 8800. The T-5557 hook patch is already applied. Once 8800 is up, tell Anita what to try: One track select fixes (T-5553), faster basemap (T-5402), water depth in the cross section (T-2754), outline files once per load (T-5564).
- **auto-stops-on-routes** (T-5570, tree of that name, Opus): Auto mode places stops only where their mode runs. Its strings need a Neon pass before Anita sees them.
- **airport-rail-oddities** (T-5567, tree of that name, Opus): LaGuardia rail riders with no link; Istanbul staff top-up.
- **keep-rails-r2** (T-5544 run 2, claude_agent, inbox): 4->2 side rule + station loop meeting double. My call, told Anita: the single stays, the loop's new track goes on the side lining up with the double; a platform across a non-aligned joint is refused. After it lands, ask her to recheck her I3 "(preview)" alerts (`notes/T-5544-anita-breaks-2026-12-06.json`), saying "partly fixed" if it is.
- **wording-sweep** (T-5568, Gemini Neon, inbox): her unit/rate/turn back/duration calls across the game.

## Next
1. Track: T-5544 lands -> T-5490 Stage B (I0-I4 on for all tests, T-5545's 8 tests skipped naming it, measuring run of `artifacts/trainworld/t5490/run2-parked-sim.patch`; plan `notes/T-5490-run3-diagnosis.md`) -> T-5472 -> T-5484 -> T-5537/T-5486. T-5546, T-5501, T-5442 wait for T-5544.
2. Rebuild queue: `t2426-ferries` added. T-2714 jobs per `notes/T-2714.md` (PE, CL, SA, OM, KR rows; Egypt on its replan). Europe re-solve jobs per `notes/T-5549-state.md` if Anita says go (open ask). Queue stalls under 60 GB free.
3. Buses T-5565: design `notes/T-5565-design.md` (+ Fable review). Waiting on her answers (speed rising with openness, busways, Articulated numbers, whether to look at the long-trip rule). Build is 2-3 h once she answers; strings via Neon.
4. Trip panel T-5569 (`notes/T-5569.md`) and crowding hover T-5572 (`notes/T-5572.md`) wait on her answers; their label drafts need Neon first.
5. Airports T-5571: a world_plan.py check (airport over 1M passengers in another zone than its city), then plan edits, Munich first. Mine to decide, tell her after. China prefecture lines is her open question.
6. T-4153: one last measuring run with her OK (`--anita-ok "yeah fine for one more run"`) once the queue frees cores.
7. Disk: T-5561 (hard links, after T-5558) later.

## Her words (2026-12-06)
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
