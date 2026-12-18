# Orchestrator handoff, trainworld world data

Orchestrator: session 5073d4d8-4944-48d2-9c41-955afbd042e0, name world data orch 18, account 1, since 2026-12-17 18:27
Updated: 2026-12-18 00:45

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

## Next (12-18 00:45, times local)

1. **Levant (T-6853, Syria/Lebanon/Jordan).** Zones live on T-6927's rule (SY 13, LB 3 Saida/Tripoli/Baalbek, JO 3
   Irbid/Jerash/Aqaba, plus city rows); desk rows applied (desk.py --go: names, Wadi Araba -> aqa, Arwad -> ttu,
   Tripoli origin, jobs relax, beu admin_totals/C). Uncommitted on purpose: world_plan.json, zone-names.json, and
   realms.json (syria own realm; LB, JO in levant; rides the build's freeze). Test build passed. Full build job
   t6853-build running (batch 20261218-002506, 4 cores): amm PARKED on pop_vs_fua 1.66; relaxed 00:40 with setbuilt
   (GHS-FUA 2015 vs 2025 growth, scratch/amm-diag/). When the job ends: `rebuildq.py again t6853-build --why ...`
   re-gates only amm. Then solve, tiers, after-checks (notes/T-6853-plan.md, runbook notes/T-6853.md); tell her.
   Kit scratch/t6853kit can go (`setup_sim.py <kit> remove`).
2. **Core cap 16 for the night** (her ok 00:00): SET BACK to 14 in the morning (`python cores.py cap 14`).
3. **Attractions (T-6922).** Code landed (5 sitelinks every kind, no cap: her "drop the cap and see how it goes").
   Job t6922-harvest running (resumed ~22:00, 11+/403; Geofabrik slow, 0.3-1.5 MB/s, scratch/geofab-speed/), then
   t6922-fetch follows (~75 min) writing scratch/t6922/attractions.json + report.txt. Then a builder does landing 2
   (notes/T-6922.md: build, report, same-run master comparison, Leeds/London/Kyoto added lists, lon*cos(lat) shear
   fix in budget/osm_dedupe/osm_budget, keep the 163 counted kinds dropped for a park tag). Tell her the added count.
   If the harvest still crawls in the morning: a planet file from a fast mirror is the option (her call).
4. **US (T-6814).** Nine metros built, gated, registered (fix 54684467a). Next: split the solve (job 2, plan section 4)
   into its own task, queue it, tell trainworld orch 22 when build + solve are done. NYC real-save check to her
   before any publish.
5. **T-6950 (P2, setup_sim pipeline junction):** edit made in tree t6950; its verification (setup_sim.py on a
   scratch kit) was refused by the worker hook, NOT run for it. Add one narrow allowlist rule (tools/worker_allowlist.py
   py_runs: tools/country/setup_sim.py with a kit under the worker's own scratch) after a Neon/Opus review, then
   resume builder agent a012f5bbb36fdf5df (or fresh), review, land.
6. **Overpass** down all day (23:50 still). Hourly light check: artifacts/trainworld/scratch/orchestrator/overpass_ping.py.
   Her "ok can raise to 9, set back to 7 once overpass is back": launches pass `--her-ok "<those words>"`.
   T-6921 (P3): ferries and campus off Overpass, plus a free-slot wait for realnet (her "rate limit ourselves").
7. **T-6730 per-border factors.** L2 T-6846 visitors: read scratch/t6846/visitors-dry.log, then a fresh builder
   fills the hand list (brief notes/T-6846.md); see notes/T-6730.md for L3/L4.
8. **Demand docs (T-6852, T-6870)** when slots allow. Plan ahead: the rest of East and Southeast Asia, Brazil 5.
- **Landed 12-17 evening:** T-6920 (extracts, not Overpass), T-6853 stages (nearest split 284d6e1a6, runbook),
  T-6922 code e1aab8bff, T-6927 zone size from land e349e57fb (new countries only; DECISIONS), US name fix.
- **Filed:** T-6923 (P3, stuck-browser check fails on master), T-6929 (P3, landing lock only for jobs using the
  landed files), T-6950. T-6928 closed declined (her: small shape moves fine).
- **Open with her:** flagship-park pull (parks with 5+ sitelinks draw tourist trips: offered to plan it, an ack);
  a-22 (ack T-6730); retry-limit change for review-fix relaunches (asked, unanswered).
- **Queue:** the rest held, folding into each country's no-cut rebuild; jobs under closed tasks: fold or drop.
- **Trees mine:** t6846, t6950 (agent), t6732 kept. Not mine: t5900, t6366, t6305, t6431, t6438.
- **Uncommitted on purpose:** `pipeline/world_plan.json`, files runs write in `app/src/game/` (see item 1).
- **Standbys:** A local_9cb22b80, B local_c337b49b. Using one: replace it on her next turn.

## From trainworld

Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-15 01:05 (orchestrator 0), T-5059's 5 calls (Greater Cairo's new cities, Al-Kharga, Lesosibirsk, Trairao; ask
  a-2026-12-15-3), her words: "zone pieces: i dont particularly care about these places. we should do them on next
  rebuild of these regions." Fold each call into that region's next rebuild.
- 12-12 10:10 (orchestrator 9), players' place requests, her "yeah we can add these as build queue, none that high
  prio": Scranton and Wilkes-Barre (1797019689), Palau and Micronesia (1797045625), Sakhalin north of Poronaysk
  (1796725019), Chicago's real network in sandbox (1796695391).
- 12-12 09:40 (orchestrator 9), data bugs (artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md 11-13):
  Shanghai and Nanjing real networks differ (1796716289, 1796717491); Macau's land mostly in Zhuhai's zone (1796956127,
  China's after-check); North Korea's Chagang shows as Jeogang-do (Discord 1581283195847049350).
