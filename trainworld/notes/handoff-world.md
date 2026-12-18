# Orchestrator handoff, trainworld world data

Orchestrator: session c49c722f-6e41-4934-88c1-fc9d0ef8eba6, name world data orch 0, account 1, since 2026-12-18 00:42
Updated: 2026-12-18 08:32

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

## Next (12-18 00:45, times local)

1. **Levant (T-6853, Syria/Lebanon/Jordan).** Zones live on T-6927's rule (SY 13, LB 3 Saida/Tripoli/Baalbek, JO 3
   Irbid/Jerash/Aqaba, plus city rows); desk rows applied (desk.py --go: names, Wadi Araba -> aqa, Arwad -> ttu,
   Tripoli origin, jobs relax, beu admin_totals/C). Uncommitted on purpose: world_plan.json, zone-names.json, and
   realms.json (syria own realm; LB, JO in levant; rides the build's freeze). Test build passed. Full build job
   Build done 00:51, all 23 gated (commit 4eb8886b7). Backup pre-T6853/prejoin made (163 packs, 1.6 GB). Solve job
   Solve done 02:24 (commit 3c800af9c), all 23 shipped. Fit held on Europe's default far range (12% vs 22-28%); her
   12-18 "ok yes ship at 5km reach": SY, LB, JO approved 09:33 (freeze 20261218-093247, publishable; ask answered).
   Filed T-6975 (no hold on a borrowed range). JO|PS stays 0.05 (her: no thoughts). Running: queue job t6853-tiers.
   No-game after-checks all pass (scratch/t6853after: stale 0, market_check 0, origins tpl 11 km, gaps 0, build_inputs
   0, admin_totals LB 18/18 median 1.00x; admin_totals needs no -I). Tiers done
   (8132daf86: daa, amm easy; beu, alp, hms, ird medium). country_table run (shonei-server's three tables changed,
   uncommitted; redeploy waits for her). Changelog c792. pre-T6853 backup deleted. Post-solve game checks skipped: the
   gate loaded all 23 before the solve, market_check passed after; main runs smoke before publish. Docs builder t6853d
   (Sonnet, agent a129009bd96f22a55) on data-register + DECISIONS; then finish (closes T-6853).
2. **Core cap** back to 14 (08:32), after her night-only 16.
3. **Attractions (T-6922).** Code landed (5 sitelinks every kind, no cap: her "drop the cap and see how it goes").
   Harvest done 08:29 (391/391, rc 0). Fetch failed 08:52: SY/LB/JO extracts had no places file (shipped after the
   harvest's list). fetch.cmd now runs the harvest first (skips done); re-run done 09:02: scratch/t6922/attractions.json + report.txt (24,873 Wikidata + 16,772 OSM). Builder t6922
   (Opus, agent a89b4afd4a1b7a199, brief scratch/orchestrator/t6922-brief2.md) code landed 54ee3fc17 (--left;
   wrapped grid, park rule on both sides: 336 Wikidata, 1,692 OSM; Neon fixes in). Queue job t6922-fill2 running
   (~35 min; the first t6922-fill faulted on a .cmd without cmd /c). Then resume the builder (agent a89b4afd4a1b7a199)
   in a new tree for the retune (plan as written: SEEN 1.08 then lower UNLISTED; ~34k Wikidata rows, visits +46%) and
   the build. Wat Arun etc. need a Wikidata class look (follow-up).
   (notes/T-6922.md: build, report, same-run master comparison, Leeds/London/Kyoto added lists, lon*cos(lat) shear
   fix in budget/osm_dedupe/osm_budget, keep the 163 counted kinds dropped for a park tag). Tell her the added count.
4. **US (T-6814).** Nine metros built, gated, registered (fix 54684467a). Next: split the solve (job 2, plan section 4)
   into its own task, queue it, tell trainworld orch 22 when build + solve are done. NYC real-save check to her
   before any publish.
5. **T-6950 landed** 8bfbe9cd3 (01:42; Neon review: land). Old kit scratch/t6853kit removed.
6. **Overpass** down all day (23:50 still). Light check, now by hand at wakeups (orch 18's hourly one stopped): artifacts/trainworld/scratch/orchestrator/overpass_ping.py.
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
- **Trees mine:** t6922 (builder running), t6846, t6732 kept. Not mine: t5900, t6366, t6305, t6431, t6438.
- **Uncommitted on purpose:** `pipeline/world_plan.json`, files runs write in `app/src/game/` (see item 1).
- **Standbys:** A used 00:42 (became world data orch 0); B local_c337b49b. Starting A's replacement (12-18 09:15, her turn) was blocked by the auto mode check; asked her to approve.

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
