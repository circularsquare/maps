# Orchestrator handoff, trainworld world data

Orchestrator: session 7efad927-1bca-4472-b5d0-66adcde48838, name world data orch 14, account 1, since 2026-12-16 14:38
Updated: 2026-12-16 14:46

Rules live in docs/orchestrator-world.md (and docs/orchestrator.md with its per-moment files); this file is only what
is true now. Live state: `venv\Scripts\python.exe trainworld/tools/handoff.py status`, `tools/rebuildq.py status`.

## Now (12-16 14:45; times local)

- **China (T-6709, plan notes/T-6709-plan.md):** job 4 ended clean 15:02 (all 11 rerun rows gated, qie built).
  Units re-checked 15:15 (28 units all *-cn-*, foreign packs only fixed). Job 5 `t6709-cn-solve` queued 15:19 (file
  artifacts/trainworld/scratch/orchestrator/rq-t6709-solve.json, locks own), runner up (pid 42308); started 15:45 once
  disk freed (log artifacts/trainworld/rebuildq/t6709-cn-solve-20261216-154541.log). 16:20: Anhui (431 s) and
  Jingjinji (685 s) solved and gated. Nothing else writes packs until job 5 ends; pipeline landings are refused
  while it runs (T-6753 waits). Look at it about 17:45 (2 h in). Disk asks closed: t6360/t6329 scratch copies
  (6.3 + 31.5 GB) are still there if space runs short; deleting them needs her yes. After job 5: plan section 4's checks, fit numbers to her (now against the with-cut game before). T-4044
  stays open until China ships on it.
- **Long trips:**
  - T-6732 (smooth S-curve handover, per-country multipliers US 0.910/2.001, JP 0.802/1.833, blend 0.856/1.917,
    Europe 1.149/3.899; Brazil takes the blend (her 17:45; Neon t6732 resumed to drop BR's own levels); pull dropped; resort boost its own factor; domestic only): Neon `t6732` started
    14:37 (brief artifacts/trainworld/scratch/orchestrator/brief-t6732.md). Opus review's 3 fixes done, full done command
    green (r-28ad6677, 16:03; Fate left: the market pass and after-check). France's domestic 300 km+ floor kept at the
    plan's 0.0073 (published bands); T-6742 stage 0's EMP microdata says 0.00805 without commuting, so Europe's kT may be
    about 10% low: tell her with the after-check. **Open:** how the pass runs from t6732's code (sim/app changes land
    through the trainworld orchestrator; master's packs lack zone_dg/zone_dt until the pass, and the new build.rs refuses
    that with non-unit levels), Settled with trainworld orchestrator 14 (16:10): run the pass from t6732's code as
    a world queue job after China's job 5; t6732 stays parked; when the pass reports, message them and they land code and
    WASM at once in one finish. Before the pass writes: confirm master's code loads the pass output without error (sim
    has no deny_unknown_fields, so extra zone_dg/zone_dt are fine; still check whether the pass drops or renames any
    field master's Rust or marketRule.ts reads, e.g. the pull fields in market-rows.json: a read-only helper). If master
    can't read it: code and data land in one finish, output copied in at landing. Its 2.3 h market-only pass is a queue job after China's job 5, from its
    tree's code, then the plan's after-check. Ack a-2026-12-16-29 open with her.
  - T-6742 (long trips by purpose: social, business, tourism, outings): stage 0 landed 15:16 (8041342db, survey rows
    by_purpose and purpose_shares; Neon review fixes in). Left: stage 2, the build. Stage 1 split: T-6753 (read-only
    fit, purpose_fit.py) done 16:20 with Neon's 7 fixes, tree t6753 parked: land with `finish t6753 --task T-6753`
    once China's solve ends (pipeline landings refused while it runs). Results in notes/T-6753.md in the tree. T-6754
    (the go or no-go report) launches after T-6753 lands; her yes 17:45 to a fourth shape (steep power near, flatter
    power far, joined smoothly) goes in its brief first (notes/T-6742.md). Her calls: notes/T-6742.md.
  - T-6741 (demand explorer): brief ready (artifacts/trainworld/scratch/orchestrator/brief-t6741.md, stage 1, Astra,
    check fixes in it); launch refused because t6732 holds pipeline/longtrip_fit.py: launch once T-6732 lands, with
    the tasks.py launch line in the brief's notes (files: longtrip_fit.py, test_longtrip_fit.py, demandview
    index.html + helper.py, gtmdview build.py + data.json, serve.py). Main orchestrator told not to hold slots for it.
    At landing: copy serve.py over by hand, `serve.py add twdemand`, restart 8800, screenshot.
  - T-6730 (trips abroad per border, generous overall): research helper wrote research/trips-abroad-by-border.md.
  - T-6716 left open for her calls and the 2.3 h pass; rerun `longtrip_fit.py --check` once China's market files are
    back. pair_counts.py jp/us into worker_allowlist PIPELINE_READS after a Neon or Opus look at the rule.
  - T-6740 (trip counts by what's nearby, Yakutsk): her "leave as is for now".
- **Commute reach backlog (T-6293):** Mexico 5 km shipped 02:06. Next after China: Brazil 5 (its subset settled
  slowly, watch it), Korea 5 (notes/T-6293-asia.md), the US (California's 17 packs at 7 km first, notes/T-6293-us.md),
  the Philippines 5 (ceilings only).
- **Queue:** everything else held. Area jobs fold into each country's no-cut rebuild; India's rebuild scales its 2011
  census to state projections (her 12-16). Jobs under closed tasks (t1933-us, t4065-pull, t4366-*, t4722-*, t4876-*):
  fold into their countries' rebuilds or drop. t3747-br and t4876-ahw-ir failed (ahw names 84 zones after the
  conversion: check before any `again`).
- **Open with the main orchestrator:** T-6694 (seamless list in the Rust solver) is theirs; T-6700 done but `tasks.py
  done` refuses it (report r-4730fe43): ask them how it closes.
- **Standbys:** B is local_4749b0b7; A's replacement started 17:40 (local_0f8fc555).
- **Tooling note for her (told 12-16):** the launch retry counter counts a run stopped at her hold as failed.

## Which countries have had their no-cut solve

- **Done:** the 31 European countries in borders.json `commute_reach_km`, Japan, Indonesia (5 km), Bolivia (default
  10 km, both airport halves shipped 12-15 23:45, fit numbers flat).
- **Not yet, in player-priority order:** China (queued next), Korea, the US, the rest of East and Southeast Asia, then
  everything else. Estimate for the rest: about 70 machine hours at 6 cores, 2-3 weeks by calendar
  (notes/T-5548-remaining-estimate.md).

## Her words, still holding

- Priorities are mine ("theyre mostly just to help you keep track", 12-13).
- A country with no survey: inside the five surveyed countries' real range or within 40% of its nearer end; the range
  (pipeline/fit_ranges.json) "shouldn't move from where we have it now unless u confirm with me" (12-13).
- Reach: floor about 5 km; rising with GDP per head is a pattern she expects, not a rule (12-15).
- Wroclaw car times: ignore. Car speed 0.75x and population 1.25x: no. Airports and tourist spots fold into T-3270.

## From trainworld

Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-15 01:05 (orchestrator 0), T-5059's 5 judgment calls (Greater Cairo's new cities, Al-Kharga, Lesosibirsk, Trairao;
  ask a-2026-12-15-3), her words: "zone pieces: i dont particularly care about these places. we should do them on next
  rebuild of these regions." Fold each call into that region's next rebuild.
- 12-12 10:10 (orchestrator 9), players' place requests, her "yeah we can add these as build queue, none that high
  prio": Scranton and Wilkes-Barre (report 1797019689), Palau and Micronesia (1797045625), Sakhalin north of
  Poronaysk has no trips (1796725019), Chicago's real network in sandbox (1796695391).
- 12-12 09:40 (orchestrator 9), feedback sort's data bugs, yours to file or fold
  (artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md bugs 11-13): Shanghai and Nanjing real
  networks differ from the real ones (reports 1796716289, 1796717491); Macau's land sits mostly in Zhuhai's zone
  (1796956127, China's after-check); North Korea's Chagang province shows as Jeogang-do (Discord 1581283195847049350).

## Only a person knows

- Never run a pipeline script with --help: realms.py has none and started a real run (12-14).
- A shell `cd` into a tree moves the app session's folder there for good; use `git -C` and full paths.
- start_hidden.ps1 over a live runner starts nothing; read the runner log's last line after a restart.
- An Astra (codex) agent's report arrives as a `[report, automatic]` message; still run `reports.py list` after a resume.
- `tasks.py launch` and the agent start go in separate calls, the start only if the launch succeeded.
- Workers can't run `rebuildq.py check` or anything on main's data: run those yourself at landing; never put them in a brief.
- Workers can't run a new pipeline script (worker_allowlist PIPELINE_READS): run it for them in their tree after
  reading what it writes.
- A pipeline data step (realgraph, realauto build, fit_board measure) is ours; fit_board and realauto need plain
  `python` (no -I).
- Worktrees pick up main's uncommitted game json (market-rows.json, registry.json) while a run writes them: they are
  never a worker's change; a landing leaves them out.
- `world_run.py <kind> --dry` takes under a minute for builds, about 9 minutes when it lists solve units.
- The venv has no pytest: tests run as `-m unittest discover -s trainworld/pipeline -p <file>`.
- WebSearch is capped per session (200, subagents share it): give research helpers a search budget.
- Persistent, don't kill: the queue runner and serve.py on 8800 (restart only with tools/ops/restart_serve.py).
- Uncommitted on purpose: `pipeline/world_plan.json` and the files runs write in `app/src/game/`.
- Standbys: two, 'standby: world data A' and the one started 12-16 ~01:25 (local_4749b0b7). docs/orchestrator/handover.md.- Edits under .claude: the settings changer session (local_d759d2b7-072a-409d-a8c1-4f4b897130a9); it asks her itself.
- t4876-ahw-ir (failed, Isfahan airport staff) names 84 zones after the conversion: check before any `again`.
