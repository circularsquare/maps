# Orchestrator handoff, trainworld world data

Orchestrator: session b561b053-7c01-45fa-89e2-386192de9ecc, name world data orch 14, account 1, since 2026-12-11 14:26
Updated: 2026-12-12 04:10 (local clock, UTC-5). Took over from world data orch 9 (2e934148), which wound down for
the account swap and is no longer running; nothing of its was in flight.

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run once after any resume or takeover so queue and worker
messages reach you), `tools/rebuildq.py status`. Main orchestrator: **trainworld orchestrator 23** (after 21; told of the kept freeze 12-11 ~23:50).
Older history: git log of this file (12-10 17:01 to 12-11 09:50: orch 17's night).

## The v0.5 beta shipped freeze 20261211-152850 (12-12 ~00:40)
- Verified live; 23 cleared its keep mark, so normal rotation applies. Newest freeze 20261212-003948 (Okinawa).

## Paused for an account swap (her 12-11 ~14:15: "anything that doesnt need agent supevision they can keep going
## i guess. we're just swapping accounts. just make sure we can pick up again neatly ont he other side")
- Still running unsupervised: the first Drive upload (cmd pid 9920, log
  artifacts/trainworld/scratch/orchestrator/backup-drive-1211.log, which stays empty; the real log is
  %USERPROFILE%\backups\trainworld\logs\20261211-141044.log, rclone sync, 5-10 h; started 14:10, in the Drive sync
  step at 14:26). When it ends: Drive restore check (mza's 5 files from gdrive:trainworld-backup/current/freeze/packs, rclone check).
- t6177 (Morocco test) stopped cleanly 14:3x: switch + test done in tree t6177 (Neon review PASS), no figures yet;
  no processes left, core claim released, live data untouched. To finish (~15 min, 2 cores): a builder in tree t6177
  runs scratch/t6177 trial.py res9, trial.py merged, compare.py (writes compare.md), cleanup.py (steps in the tree's
  notes/T-6177.md). Then the result goes to her to decide on skipping Europe's full rebuilds.
  **14:28 orch 14:** resumed as builder t6177b; it finished 14:50: res-9 and merged solves identical to the person
  (artifacts/trainworld/scratch/t6177/compare.md, tree notes/T-6177.md). Put to her 14:52 ("Europe: skip the full
  rebuilds?", a-53); her ~15:00 "sure": Europe skips them (`--merged-solve`); t6177 landing 15:0x.
  T-6182 landed 9a48a2e65 (Opus review PASS). Queue job t4823-vn-market (join --market-only --from-log, ~45 min)
  started 14:33 by the runner (cmd pid 16148, artifacts/trainworld/scratch/orchestrator/rebuildq-run-vn-1211.cmd),
  FAILED 15:10 only at market_drives (os.replace of data/packs/market-drives.bin refused, WinError 5, while a
  landing read data/packs; register, corridors, freeze and sync went through on the old drives table). `again`,
  rerunning whole from 15:11 (same runner, pid 16148). Second Windows file clash of the day (10:14 was the gate):
  Her 15:14 "i thought we already did a fix for this. lets do the tooling fix yes": the 20 s retry already exists, so
  filed T-6185 (P1, root cause: who holds data/packs files open that long); Opus design round t6185 running from 15:16
  (run artifacts/trainworld/claude/builders/t6185-20261211-151558), then plan check, then build.
  Rerun failed the same way 15:20 (only drives; freeze 20261211-152128 made on the old table): the holder is
  persistent. Holder (t6185, 15:3x): node pid 26676, `checks/dev-nowatch.mjs 5202`, a main-orch agent's Vite from
  15:13 (stalled stream in vite.config.ts's /packs middleware). Asked trainworld orchestrator 14 to stop it; check
  with artifacts/trainworld/scratch/t6185/holders.py <path> before the retry. Stopped 15:2x by orch 14's t6180; drive
  table, corridors, freeze 20261211-vn-drives running by hand from 15:26 (cmd pid 11500, log
  artifacts/trainworld/scratch/orchestrator/vn-drives-1211.log; claim vn-drives released by the cmd).
  Done 15:28: drives (0 unrouted), corridors, freeze 20261211-152850. t4823-vn and t4823-vn-market left the queue file;
  a Sonnet helper is updating the TH/VN people cells in docs/data-register.md (T-4823 already archived).
  T-6185 design done (tree t6185, plan notes/T-6185-plan.md, VERDICT simplest): POSIX rename in replace_atomic, ~20
  writers moved to it plus a gates check; stage 3 (vite.config.ts stream.pipeline) is the main orch's: file it for
  them after the Neon plan check. Check FAIL with 5 fixes, plan revised, committed 2d5391cdd (notes/T-6185-plan.md,
  -check.md); build of stages 1-2 running in t6185 (same Opus builder, resumed ~16:00). Stage 3 filed as T-6190 for
  trainworld orchestrator 14 (told). T-6185 landed 4c0bdbc39 ~15:58 (Opus review PASS; Rust's rename already POSIX).
  notes/T-4823-th-fault-diag.md's cause marked disproved; the 10:14 fault's real cause is unknown. Then: only `world_run.py step market_drives build`,
  `step @corridors`, and a freeze, not the whole job.
  world_cores back to 6 at 14:52. Its market step redoes every row's market rows (sim sources changed since the
  last copy, T-2095), so expect longer than 45 min; at 14:42 no errors. Look at 14:38 and if still going 16:33; read its log for
  simbin errors (first on T-6175's cache). When it ships: drop t4823-vn's failed record from the queue file, close
  T-4823's leftovers (data-register cells for Thailand and Vietnam). t4876-hoc-vn removed (nha rebuilt in t4823-vn).
  t6182 (Neon) reported done 14:2x, report r-1409cbd4, tree t6182 not yet reviewed: Opus review (`claude_audit.py --tree t6182
  --model opus`), land it, then queue Vietnam's market-only job (below).
- Queue runner not running; nothing ready (Bangladesh held, her 12-11: not in the idle gap).

## Running workers (one line each)
- t6173 (Opus tw-builder, tree open): Netherlands rows in (6 ODiN 2019 bands, tests pass). England, France, Italy wait
  on her ask a-48 (use WebFetch's saved copies, in ~/.claude/projects/C--Users-anita-projects-maps/<session>/tool-results/,
  names in fetched/bands-from-web.md: copy them into artifacts/trainworld/scratch/t6173/fetched/ on her yes); Germany waits
  on her MiD download into that folder. Then resume the builder (SendMessage, this session).
- t6174 (Opus tw-builder): stopped the same way; FR-DE test passes (~0.058). Research helper writing
  artifacts/trainworld/scratch/t6174/fetched/border-counts-from-web.md; then resume. Its notes/T-6174.md (in the tree) proposes `pairs` in net_commuting.json.
- Speed survey done (notes/T-5548-europe-speed.md): orch 9 took #2 (one Europe join after --no-join country jobs;
  eu-ch, eu-lu whole) and #3 (T-6175); #1 (merged-pack solves, ~30 h saved) is her ask "Europe: skip the full rebuilds?".
  Plan revised (eu-prep, --no-join country jobs, one eu-join ~8 h; ~34 h total). When the European --no-join jobs
  start, tell the trainworld orchestrator (notes/handoff.md "From world data"): no publish freeze between them and eu-join.
- **The Europe rebuild plan** (her name, 12-11): notes/europe-rebuild-plan.md, her plain summary; keep it current.
  She asked to go step by step and discuss before acting (12-11 ~14:00); she said go for the Morocco test and T-5960.
  E2/E3 start only on her go.
- t6177 (Opus tw-builder, 13:50): Morocco trial, two dry solves of cas-ma (res-9 vs merged packs) (T-6177).
- Helper plan-t5960 (Opus): notes/T-5960-plan.md, long-trip refit on all-mode counts plus the cross-border floor;
  then Neon check, then her look before any build.
- Landed: T-6174 (1ec8a371a), T-6175 (305433397), T-6173 (8fb00c105).
- t6175 (Neon, 13:16, trivial): the frozen sim copy keyed on content so the gate's rates test compiles once (T-6175).
- Queue: t4823-vn FAILED 14:03 at the market step (rows built and shipped, not frozen); runner ended, nothing ready
  (Bangladesh held). Helper diagnosing to notes/T-4823-vn-market-diag.md (lead: T-6175/T-6162 landed mid-run).
  Cause: register.py refused knd (retired from plan, still registered; notes/T-4823-vn-market-diag.md). t6182 (Neon,
  14:08) fixes register.py; after landing, queue a market-only job: world_run.py join --market-only --from-log
  artifacts/trainworld/world_run/20261211-115543/join.market.log; check its log for simbin errors (first use of T-6175's
  cache). Her 12-11: no Bangladesh in the idle gap.
- Was: t4823-th done ~11:55 (67 rows shipped). At T-4823's close
  (after VN) update docs/data-register.md's Thailand and Vietnam people cells (census by amphoe/district, not GHSL alone).
- Was: t4823-th rerun from ~10:35 (runner cmd pid 27068, artifacts/trainworld/scratch/orchestrator/rebuildq-run-th-1211.cmd);
  10:14 fault was the gate reading a pack while the 8800 swap deleted its old dist links (notes/T-4823-th-fault-diag.md;
  fix if it repeats: retrying byte reader in shared_lock.py used by pack_gate.pack_hashes). Look at 5 min and 2 h.
- T-6160 landed (6ebdd1112). First disk run ok 10:22; restore check ok (mza's 5 files, 0 differences); task
  "trainworld nightly backup" registered (04:00). Left: her sign-in (ask a-33), then the first Drive upload by hand, detached.
- Drive sign-in: rclone's shared Google client is rate-limited; she is making her own OAuth client ("rclone backup"
  project, Testing mode, herself as test user: Google signs it out every 7 days, so when the backup status line says
  Drive failed, ask her to run `rclone config reconnect gdrive:`). Signed in ~11:20 12-11; first Drive upload started
  (cmd pid 36544, log artifacts/trainworld/scratch/orchestrator/backup-drive-1211.log, 34 GB, 5-10 h). Check it ends ok,
  then the Drive restore check (mza's 5 files from gdrive:trainworld-backup/current/freeze/packs, rclone check), then close T-6160's leftovers.

## Next
0. **T-6245 done** (Okinawa with Naha airport): Japan's join ended clean 00:41, freeze 20261212-003948; oka 34,722
   airport outings a day (Naha 27,929; was 6,794). Changelog item c556 added 12-12 after the beta went live (23 cleared 152850's keep). Was: one changelog item AFTER the v0.5 beta's publish (23 was
   deploying 12-12 ~00:40 from next.json; the beta ships 152850, without Naha): `changelog.py add "Naha airport's
   passengers now travel to and from it in Okinawa" --area <demand area> --task T-6245`.
0b. **T-6255 done** (c42f90f8c, cca6c1860): `freeze.py keep <stamp> "<why>"` / `--off`; 152850 marked.
0c. **Overnight 12-12 (her ~01:35 before bed: start Bangladesh or Peru to use the cores; no strict order, rule now
   in docs/orchestrator-world.md):** runner started ~01:37 (cmd artifacts/trainworld/scratch/orchestrator/
   rebuildq-run-bd-1212.cmd): t3033-bd-w2 (Bangladesh, 141 rows, ~10 h), then Peru's t4687-pe-* chain follows.
   First try 01:35 refused at once by the 15 GB OSM cap: t4876-mos-ru (covered by t5657-ru, marked only in a hold, so
   the sweep kept Russia's downloads) dropped from the queue; sweep-osm deleted Russia central, Volga, northwestern
   (4.55 GB); bd-w2 again; at ~01:50 it waited on cores (13 of 14 held by the main orchestrator's Rust builds and a bench).
   Still kept for queued jobs: Vietnam and Philippines (t1193-dry/-rest, to drop at E4), Thailand (t4366-origins).
   Bangladesh started 01:40 on 4 cores (log artifacts/trainworld/rebuildq/t3033-bd-w2-20261212-013939.log); look
   ~2 h in. T-5960 L1 landed cc11ed96f (23 pair rows as floors, pairs() reader); left open for L2, the fit. MITMA
   answered 403 to scripts: her ask, the week of GAU daily files in artifacts/trainworld/scratch/t5960/fetched/README.md.
   L2's calls before its brief (notes/T-5960.md): cross-border rows are all partial-mode (may floors bind
   open_area_border? my lean: yes, the least value meeting floors is the 12-09 floors rule); no all-mode Paris - Lyon;
   Madrid - Valencia at 302 km. **T-6263 E2/E3 done** (t5548eu, landing ~04:10 behind 23's t6268, notes/T-5548.md
   section L): one curve, pow 1.0, 16 km, no flat end, fits NL, England, Germany, France, Italy within ~20% in most
   bands; every European country takes it (her 12-07 a-2026-12-07-5, "follow with the rest of the world"). Open:
   her yes on the tables, and ask a-2026-12-12-12 (Italy sends ~3x the census's commuters between its areas at no
   cut, same factor at every distance: keep Italy's cut, own factor, or ship). Then E4: Europe into
   kernel::flat_near_km (sim/, the main orch's) and the 31 packs on 1.8/80 plus par, lon, ber hand configs.
   **12-12 ~09:30, her steer on Europe:** no-cut figures are the primary ones; never rebuild a region with a cut
   (DECISIONS.md Demand 12-12); one commute curve worldwide if more countries bear it out; a fit board with one number
   per country on scatter plots. Running: t5548nc (Sonnet, T-6263, no-cut solves for England, Germany, France plus
   no-cut bands for NL and IT; told to drop the Italy 0.32 run), t6294 (Opus design round, Italy without a cut),
   t6292 (Opus design round, fit board mockup on 8800 as twfit + plan), t6293r (Sonnet web helper, US NHTS, India
   census B-28, one more developing country, to artifacts/trainworld/scratch/t6293/). Her yes on Europe's curve waits
   on these. t6293r done ~10:00 (artifacts/trainworld/scratch/t6293/sources.md): India census B-28 good (commute km
   bands); US only coarse passive-data bands (NHTS distance tables need a browser: asked her for the 2022 public-use
   trip file into scratch/t6293/fetched/us); Mexico commute time only; South Africa NHTS 2020 PDF refused scripts
   (asked her). Plan of record for the cut: notes/no-cut-plan.md (12-12). T-6292 design landed 80571ec92 (plan
   notes/T-6292-plan.md; mockup http://localhost:8800/twfit/ from artifacts/trainworld/scratch/t6292/board, data.js
   written by scratch measure.py: rerun it when t5548nc's no-cut figures land); asks filed on its numbers and gate.
   **~13:00:** T-6298 landed (plan notes/no-cut-plan.md; detail T-5548-europe-plan.md; 4 plans archived; DECISIONS,
   LINES, tasks applied on master; T-1193 and T-765 closed, t1193-* jobs dropped). Continuous-city list kept until
   the last country with a cut switches (my call). t6307 design round started. Egypt gate done; eg-join next.
   Leftovers it named: T-5548-europe-plan's queue paste still describes whole-unit rebuilds (rewrite for
   --merged-solve before any paste); 13 queue holds cite "T-5548's values commit" (now per-country switches);
   T-5865 (--far-km tests) maybe delete.
   **t5960f stopped ~13:40, tree kept, not landed:** longtrip_fit.py built (+ market_zones Field.with_rule, test,
   rule text) but never run: worker hook refuses it (not in worker_allowlist PIPELINE_READS). Asked her to allow
   `"longtrip_fit.py": ("--check", "--fit")`. On her yes: allow it, resume t5960f (SendMessage) to run --check then
   --fit --out artifacts/trainworld/t5960, then land. My call: GAMMA_CAP 3 read as a gamma ceiling is fine. Note: the
   touristy tilt lifts Madrid - Barcelona ~12%, Milan - Rome ~22% over L1's ratios.
   **T-6307 plan landed ~14:00** (notes/T-6307-plan.md, my calls appended: rule B, UK ONS capped, US kept, cap on
   national table only). Neon plan check running in background (out notes/T-6307-check.md, log scratchpad
   t6307-check.log); on VERDICT simplest, launch the Sonnet build (60-90 min). Fit board census targets need a
   counts_home_workers flag (rides T-6292).
   **~14:15:** her yes: Italy 1.9x fine (marked on the fit board); longtrip_fit.py --check/--fit added to
   worker_allowlist PIPELINE_READS (committed). t5960f resumed to run check then fit (table to artifacts/trainworld/t5960/).
   T-6307 check PASS WITH FIXES (folded into the plan); build t6307b (Sonnet) started.
   **~15:20:** review FAIL (scale_pack leaves gravity unscaled, so the --through re-merge's read_pack check refuses
   it); t6307b resumed with the four fixes. Her yes on the long-trip fit (0.74 / 0.55): t5960f resumed to make the
   "anchor only where the pull acts" rule, rerun, then land (values later, with the world pass). Asks a-12, a-80 closed.
   **t6307b built ~15:00 (tree kept):** tests and gates pass; Opus review running in background (out
   artifacts/trainworld/review/t6307b-review.md). Land only after the review passes AND no join is running (it changes
   world_run.solve_staged; t4876-eg-join running now). Must land before Europe's re-solve.
   **t5960f done ~14:40, tree kept, not landed:** --check 1.000 on 23 rows; plan rule gives gamma 2.58 (Madrid -
   Valencia at 302 km sets it: unusable); without it gamma 0.74, window 300-700, open_area_border 0.55. Tables
   copied to artifacts/trainworld/t5960/table.md (and table-plan-rule.md). Ask a-2026-12-12-80. On her yes: the rule
   "an anchor counts only where the pull acts on it" into longtrip_fit.py and the rule text (resume t5960f), land,
   then the values landing timed with the world pass.
   T-6294 Italy diagnosis landed c90f1dc35 (left open for her calls, ask filed): 3.15x = 1.27 commuter count x 1.6
   reach x 1.55 real province-line effect; jobs not the cause. T-6298 (consistency pass, Opus) started ~11:10 in tree
   t6298 (rebased). Egypt: ngh, qia, all relaxed (setbuilt.py); t4876-eg-gate then t4876-eg-join queued.
   **Her 12-12 ~11:30-12:00:** per-country commute reach, ~10 km default, Italy 9 km, leave Italy's 1.6x; WFH share
   everywhere it's published, capped 0.20 (T-6307; helper t6307r collecting to scratch/t6307/); T-5960 L2 go, border
   floors soft (least factor meeting 3 in 4 pairs). All passed to t6298 for DECISIONS/no-cut-plan (it holds them).
   **t5960f builder run created, NOT started (board at 7)**: when a slot frees, `tasks.py launch t5960f --task T-5960
   --tree t5960f --model opus --files trainworld/pipeline/longtrip_fit.py#*,trainworld/pipeline/test_longtrip_fit.py#*,trainworld/notes/T-5960.md`
   then the Agent call from artifacts/trainworld/claude/builders/t5960f-20261212-101828. L2 writes no live values.
   t5960f STARTED ~12:20 (slot freed by t6307r). WFH figures in (scratch/t6307/wfh.csv, 42 rows; Italy only 2.7%).
   **t6307 design round run created, NOT started (board at 7)**: `tasks.py launch t6307 --task T-6307 --tree t6307
   --model opus --design --files trainworld/notes/T-6307-plan.md`, then the Agent call from
   artifacts/trainworld/claude/builders/t6307-20261212-102202.
   T-6293: South Africa NHTS 2020 PDF from her, whole, at artifacts/trainworld/scratch/t6293/fetched/other/za/.
   nhts.ornl.gov didn't respond for her 12-12 ~10:40: **remind her to retry the US NHTS 2022 CSV download** at a later
   check-in. The ROSA P 2022 summary is in (fetched/us/), averages only, no bands (sources.md); the 2017 trip file is
   the one to ask for (pre-pandemic).
   **Her 12-12 ~10:20:** US state lines lose their cut; a country ships no-cut only after its no-cut solve is looked
   at (survey within 40%, else sanity checks still to define); airport rebuilds finish with the old cut and are
   re-solved later; documents made consistent first. Recorded: DECISIONS.md Demand 12-12, notes/no-cut-plan.md
   (now country-by-country switching). T-6298 (consistency pass, Opus) filed with plan; builder run
   t6298-20261212-094950 created but NOT started: board at 7. When a slot frees: `tasks.py launch t6298 --task T-6298
   --tree t6298 --model opus --files <as before>`, then the Agent call from artifacts/trainworld/claude/builders/t6298-20261212-094950. The 12-07 ask a-2026-12-07-5 was about re-solving the world with no cut, not the curve: don't cite it for that.
   **Bangladesh done 04:43** (all 141 rows shipped, joint group com-bd passed, freeze 20261212-044218, run commit
   a4c5daa95; backup batch 20261212-013947 can go once restore.py lists it clean). Peru: t4687-pe-plan done 04:44,
   t4687-pe-retire started 04:44:50, t4687-pe-build follows on its own. **Peru done 07:14** (26 rows, joint group
   lim-pe passed, freeze 20261212-071314; changelog c564; T-6050 closed).
   **07:20, cores idle, so by her rule 11 T-4876 airport jobs lifted** with --rows widened to every unit member
   lacking a res-9 copy (scratchpad widen.py / widen.json, the resgap method): Kazakhstan 28, Egypt 73, Tunisia 16,
   Argentina's cor-ar 39, Chile's san-cl 15, Ecuador 18, Iran 84, Malaysia's kta-my 8, Israel 4, Tasmania cln 1,
   Bintulu 1 (~287 rows). Runner restarted (cmd pid 29892); Egypt first, from 07:22. Left held: Seoul (hand pack,
   join --reseam like Japan), Riyadh (same unit as t3033-sa waves: fold), Goa (India's plan chain), Europe and China
   (T-5548 no-cut).
1. **Queue order (her 12-11):** Vietnam done (freeze 20261211-152850); next Europe's T-5548/T-5549 rebuilds
   (notes/T-5548-europe-plan.md: E1 survey targets + E-B border factors now, no cores; E2/E3 on 1 core; her yes; E4
   values landing after vn; E5 dry solves; 19 held queue jobs, ~63 h on 6 cores). Neon plan check running to
   notes/T-5548-europe-check.md. Orch 9's call: if E4 isn't in when vn ends, Bangladesh runs in the gap. Then Bangladesh t3033-bd-w2 (held with her
   words) and Peru's chain after it. `rebuildq.py check` flags t4876-hoc-vn "folded into a started job" while vn runs;
   harmless (vn's end marks it done), the check is too strict for a fold made before the start.
2. **T-6160 (P1, her 12-11 ~09:40 "ok, lets do drive backup"):** nightly hard-link snapshot of data/packs, data/built
   (minus data/built/solve), hand-fetched raw sources and the uncommitted run files (pipeline/world_plan.json,
   borders.json), keep 7, newest synced to her Google Drive by rclone. Needs a plan + Neon check, then a Neon build
   (tooling) with an Opus review. She does rclone's one-time Google sign-in: give her the exact command when ready.
   She asked "we dont need to back up any code things cuz those are on github right?": orch 17 answered yes for
   committed code, but the run-written files kept uncommitted (list below) are not on GitHub, so they are in the backup.
3. **v0.5 beta:** ships freeze 20261211-152850 (090028 rotated out); see the hold at the top. She accepts
   Bangladesh's Feni Sadar hole (in no zone until t3033-bd-w2 ships).
4. **Peru queued** (2785e199b): t4687-pe-plan, -retire, -build after t3033-bd-w2. Background: the replan retired 22, not 8: 8 from the gate, 10 from T-2714's census switch, 4 from
   changed district outlines; no code fault (notes/T-4687-replan-diag.md). 24 zones + Lima/Arequipa vs her 30.
   Zonediff pe1211 on 8800 /zonediff/ (proposals: artifacts/trainworld/scratch/orchestrator/zonediff-pe-1211.json).
   If yes: retire job (notes/T-4686/kit/retire.py, 22 ids) then t4687-pe-build, after setting lim, are, hma to module
   admin_totals + archetype C. If no: restore Peru's 31 rows from fc49a241d by hand, keep.py, fresh dry run. Either
   way notes/T-4686/kit/dry.py must set plan_zones.OUT, not world_plan.OUT.
5. **Res-9 widening (daytime planning):** t2869-jak (sur-id, 143 without copies; png must build before tak),
   t3375-kyi (29), t5571-in-w1, t5571-in-vns-w1, t5571-bo-w1, t5571-pk-w1, t5571-kh-ret + t5571-kh-build (fold with
   t2107-kh; ret held so knd's land isn't out while phn waits), every t4876-* and T-6051..T-6055 wave whose hold
   names res9. Method and checker: artifacts/trainworld/scratch/resgap/ (resgap.py, resgap-2026-12-11.md).
6. **T-5933 closure:** delete the unmoved-data/work guard in pipeline/built_dirs.py and notes/T-5933/move.py; queue
   Russia's solve_region job (notes/T-5933.md).
7. **T-6161 landed** (6760d85b5; queue edits cb5623d75): new jobs that rebuild rows another unfinished job holds need
   `folded_into` or `again_after` (with a different --rebuild tag); commands rebuildq can't read need `rows`.
8. **Smaller, open:** T-2108 close after `admin_totals.py jobs NZ` vs notes/T-2108.md's dry table; T-6056 (PH census on
   the new PH ids); szo's WARN pop_vs_ghsl_other 1.78; t4562-ankara needs its setup_sim.py copy before lifting; T-6033
   (worldwide exclaves) plan later; T-6047 after release work.
9. **Standbys:** B local_326a8e1e-219c-41c3-baad-abc877b7856d, new one local_604b38ef-efce-49ea-abc9-8ba95eb65aa4
   (started 12-11 by orch 9; names itself A). Old A became orch 9.

## From trainworld
Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-12 10:10 (orchestrator 9), her answer on players' place requests: "yeah we can add these as build queue, none that high prio": Scranton and Wilkes-Barre (report 1797019689), Palau and Micronesia (1797045625), Sakhalin north of Poronaysk has no trips (1796725019), Chicago's real network in sandbox (1796695391).
- 12-12 09:40 (orchestrator 9), feedback sort's data bugs, yours to file or fold (evidence: artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md bugs 11-13): Shanghai and Nanjing real networks differ from the real ones (reports 1796716289, 1796717491; the Shanghai player offers an improved version); Macau's land sits mostly in Zhuhai's zone (1796956127); North Korea's Chagang province shows as Jeogang-do (Discord 1581283195847049350, 1581288029849395261; OSM has it right). Also the players' demand-number requests (same file, "For Anita to decide", Demand numbers line: long trips low, airports and tourist spots low, Luxembourg cross-border, Wroclaw car times, car speed and population) are yours to put to her; I left them out of my design list.

## Only a person knows
- Persistent, don't kill: the queue runner (`rebuildq.py run`, started 03:17 via start_hidden on
  artifacts/trainworld/scratch/orchestrator/rebuildq-run-8800.cmd, cmd pid 9100; restart the same way, which clears
  STOP) and serve.py on 8800 (restart only with tools/ops/restart_serve.py).
- Uncommitted on purpose: `pipeline/{world_plan,borders}.json` and the files runs write in `app/src/game/`
  (`local-splits`, `market-rows`, `registry`, `zone-aliases`, `zone-names`.json).
- Main-orch handovers leave reports in the old inbox: a `[report, automatic] ... inbox did not answer` for a track
  task goes to the newest trainworld orchestrator (ListAgents), asking it to run handoff.py status.
- My own session was unloaded twice and missed queue messages (23:08, 02:xx): after any resume, run handoff.py status.
- Scratch for successors in artifacts/trainworld/scratch/orchestrator/: world_cores.py, stage_blocks.py /
  stage_archive.py, joint-file rebuild scripts and staged copy (`rebuild_joint_files.py`, `dry_check.py`, `staging/`).
