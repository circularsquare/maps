# Orchestrator handoff, trainworld world data

Orchestrator: session 01a55796-4b12-4b66-9a48-23eb0ee823a2, name world data orch 22, account 1 (app), since 2026-12-24 22:04
Updated: 2026-12-25 11:26

State only; rules in docs/orchestrator-world.md (shortened 12-24, her yes). Live: `handoff.py status`, `rebuildq.py status`. Main orchestrator:
trainworld orchestrator 22, local_8b1baca6-c8e7-41c7-a7ad-854d966f1339 (or its successor); tell it when a job starts and ends. World data takes 4 cores while Anita is up, 6 when she's in bed.
Successor: `reports.py register <your session id>` at takeover, else builders' reports aren't recorded (a missed one: `reports.py sweep --session <id> --since <UTC time>`).

## Next

1. **8800 is on freeze 20261224-234151** since 12-25 09:41. Undo copy data/work/pre-T7774 may go once nobody finds Düsseldorf or Munich wrong. T-7721 (Nepal, Bhutan) is closed; the leaderboard tables for the server wait for the trainworld orchestrator's deploy.
2. **Running since 12-25 10:07: t7814-hon-sin** (T-7814, 4 cores, about 1 h 45): Hong Kong and Singapore built again with published district jobs (rule T-7689, landed), solved, market update, freeze. At the end: both gates; shares against pipeline/district_jobs.csv; the crossings to Shenzhen and Johor Bahru beside freeze 20261224-234151 (report, tune nothing); freeze name to the trainworld orchestrator. If Singapore's densest cell passes the gate's 80,000 (estimate 79,031), undo the batch with the command the log prints and ask Anita; don't raise the limit. The runner ends by itself when the queue is empty: start it again after each `add` (start_hidden.ps1 with scratch/orchestrator/rebuildq-run.cmd, from PowerShell).
3. **Builders 12-25 10:58** (at most two, core cap 14): t6435 (Neon, `handoff.py status --world`; reviewed and ready; touches pipeline/, so it lands with no queue job live; tools/ops/test_disk.py not run: workers are refused there, say so in the landing) and t6921 (Astra, campuses and ferries off Overpass; before landing I run its conversion and the hand packs' fill, and read its list of moved main campuses, notes/T-6921-plan.md sections 5-6). Before any commit, look at artifacts/trainworld/landing.lock and wait while it is held.
   **After t7814, in this order**: its end checks; land t6435; the missed nightly backup by hand (`tools/ops/nightly_backup.py`, about an hour: it only runs while Anita is signed in to Windows, and the PC reset at 00:40; the Drive sign-in worked at 10:40, may lapse about 12-26, notes/backup-403-2026-12-20.md).
   T-7813 (near-line fade in sim/) is the trainworld orchestrator's to build; I pick the date, just before a planned market step. Europe's next recalculation takes T-7559's first step (zone-fixes-by-country.md).
   **Trips abroad are no longer held** (Anita, 12-25 10:59, typed in the trips abroad session, read in its record: "and yeah things are no longer on hold. i dont see any issues with current plan"). Nothing to start yet: that session is redoing the final figures (short border hops at 30%, holiday shares in, the ceiling gone but for the 8 official counts) and the plan is checked again after. Mine then: T-7797 once the trainworld orchestrator's T-7788 and T-7789 have landed, T-7798 once the new figures are checked.
   **Next builder, when the board has room: T-6846 landing H1** (hotel rooms and the holiday list; notes/T-7600-holidays.md "H1"; moves no trip): `artifacts/trainworld/scratch/orchestrator/start-t6846h1.py`, refused 12-25 11:24 with the board full. The other model reviews the landing, the allowlist line for `hotel_rooms.py --dry` with it (the plan's fixes since its check were read by nobody else). Before landing, compare the abroad column with r16/shares70.json again; then I run hotel_rooms.py. H2 waits for T-7797; H3 for the switch and Anita's yes to the home list, which the T-7600 session asks.
5. **Africa and Sri Lanka, T-3764, after 4 January 2027** (the GHSL tile server is down until then; fetch no tile before, a bad one gets saved). Plans: notes/T-3764-sahel.md (Libya, Senegal, Gambia, Cape Verde, Guinea-Bissau, Guinea, Mauritania, Mali: 73 zones, 75.7M) and
   notes/T-3764-himalaya.md (Sri Lanka, 11 zones). One batch. Her words: "maybe we could do mauritania/senegal/mali, that area? + libya", "after this round of africa, we can do nepal bhutan and sri lanka yeah".
   Realms from her drawn map ("for regions maybe we coudl do this?"): Mauritania; Senegal, Gambia, Cape Verde; Guinea-Bissau, Guinea, Sierra Leone, Liberia; Ivory Coast; Mali, Burkina Faso (as I read it, she hasn't confirmed); Ghana, Togo, Benin; Niger; Nigeria as it is. Libya alone (mine).
   Playbook: docs/adding-a-country.md.
6. **Long trips (hold lifted 12-25, item 3): one update** for domestic (T-7600, settled 12-24: "oh ok. yeah sure it's settled ... it's not ok to release without trips abroad. i want to have this, trips abroad, holiday places all integrated and released at once"), abroad (T-6730) and holiday places (T-6846). Order: notes/T-7600-joint.md.
   T-7788, T-7789 are the trainworld orchestrator's (T-7789, landing B, needs one short plan look first: the plan's last edit, 81560057b, gave it the nearby rate too, after the checks; brief.py won't warn), and so is T-7796 (sandbox border values); T-7790 is held for the switch days. Trips abroad no longer needs a 3 h data pass; whether holiday places do is for the T-7600 session. Agree dates around Africa. Nothing that changes a trip lands alone. T-6846: don't build on tree t6846's visitors rule, but keep the tree.
   Mine in T-6730 (notes/T-6730-plan.md, all Opus): T-7797 (landing B after T-7789; about 50 min, then a 10 min fill with the queue empty, rows, corridor file, freeze; its four sim fields are the trainworld orchestrator's to build, told 12-24), T-7798 (A3, after B's rows and before the holiday data pass; the rule stays as Anita agreed it, no new factors, relayed 12-24;
   my run writes border_factors.json, which has no numbers for Nepal and Bhutan as origins yet), then F's pipeline half in the switch days, then G. After F every new country needs rows, the border fit, then rows again: add that to docs/adding-a-country.md with F, and it counts for Africa if F comes first. Run `border_fit.py` before `gtmdview_plan.py`. Files made with the UN Tourism file (scratch/t6730-plan: r7_similar_all.csv, r7_region.json, target_now in r7_similar_gtmd.csv) go nowhere public. Until the switch 0.5.1's far levels hold (longhaul.json).
   Planning sessions talk to her directly, their reports are not relayed: Trips abroad `local_2cc28477-83d9-4966-b04d-472df0c75f04`, Domestic `local_1b8fe9d4-cc0a-4f89-9f81-07c2f47ec267`, New modes `local_718e044f-6446-4216-9503-d6f55c6fb004`. Say "domestic", not "at home", to her.
7. **T-7627, flights again**: 1,342 zones' direct flights name redrawn places. The `--air` job touches nearly every country and measures each after (US 17 min): a night of its own; first look whether the long measuring can be skipped. Its heal_market half lands after that job.
8. **Smaller**: T-7722 (Indian zones give back Nepali and Bhutanese land), T-7723 (hill driving), T-5549, T-7690 (income floor 0.02), T-7178, T-7217, T-4020; notes/zone-fixes-by-country.md before any country's run
   (three small places in no region since 0.4.7.4 are listed there: Sharurah, near Dalian, Formosa). The rest of the docs review: notes/docs-review/world.md. Register row 197 is stale (Chile, Saudi Arabia, Oman, Kuwait, Qatar are scaled). To question: the half share for farm and family workers (borders.json `vulnerable_at_home`).

## Her standing words

- Pausing: "the main orchestator should be able to pause these basically whenever to land higher prio stuff"; "we dont necessarily need to be running anything ... if theyre low we can totally start stuff."
- Redraws: "we should maybe be a bit more cautious about these region redraws. they might annoy some people." Riders: "i think its unavoidable that some updates will ahve people lose 10% of their riders."
- Fits: "accepting coutnries urself with these conditions is fine yes. in general, not jsut for today." Her 1.2 factor comes after everything else fits; don't bring it up.
- World data edits no code ("yes lets bolck world data from editing code and leave scratch unblocked"); workers do. Models: no Fable; Helium where we used Sonnet; Astra for close checks maybe.
- Changelog: "please dont put stuff in changelog without thinking about it". Tasks: "most drops should require thought". The Windows watchdog task stays off without her word. Nigeria isn't a priority.
- **With her, unanswered**: two questions for the player Baltin (is Calculate intercity trips on, where did riders drop) and the Spain player's city, version and that setting (notes/T-7634.md). Nobody but Anita writes to players. No other question of mine is open.

## Keep

- Freezes 20261223-183010 (live, 0.5.1) and 20261224-212851; trees t6846, t5900 and r051. **For good**: gdrive:trainworld-backup/keep/world-before-2026-12-09.tar.gz. pre-T6995's retired/ (147 files, in no freeze); its pre/ (1 GB) may go. scratch/commute-check/fetched (179 MB) may go.
- Uncommitted on purpose: pipeline/world_plan.json, files runs write in app/src/game/. Never run `realnet.py ship` for nyc hon tor ber mos osa mad sai fuk before T-7569.
- registry.json's `legacyFrame` has no reader (T-7289): drop it with the next registry change. A job resumed after a sim landing gets its solve stage dropped first. A second zone needing Moose Jaw's `gate_relax` on school_rate goes to her.

## From trainworld

- 12-21: player reports, one each, not urgent: Shijiazhuang airport is placed far off (g364); Shenyang tram Line 5 should be #353F8D (g366); trips favour city centres more, Shanghai (g365); Kinmen has no demand with bus, rail and ferry. Text: notes/board-reports.jsonl.
- 12-18: every built dist logs a 404 for pack "nig" (Niigata) at load; its files are there. Look again on a fresh dist.
