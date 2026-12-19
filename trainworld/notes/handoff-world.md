# Orchestrator handoff, trainworld world data

Orchestrator: session c49c722f-6e41-4934-88c1-fc9d0ef8eba6, name world data orch 0, account 1, since 2026-12-18 00:42
Updated: 2026-12-18 21:42

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

## Next (12-18 00:45, times local)

1. **Levant (T-6853) DONE, archived 7c731da43** (23 zones, approved 12-18 at 5 km, freeze 20261218-093247). Leaderboard
   tables: first deploy refused (merged-away ids dropped); T-6985 landed 201f278ae, tables recommitted af1805b in
   shonei-server (Go test ok), orch 9 deploys and pushes (her yes 12-18). Levant docs done (7c731da43). TR, IQ, IL, PS, SA re-measure on their new market files (fit board) when next measured.
2. **Core cap** back to 14 (08:32), after her night-only 16.
3. **Attractions (T-6922) DONE, archived 678123288**: 31,799 -> 50,805 rows (Wikidata 13,302 -> 34,017, OSM 18,497
   -> 16,788), visits 11.2B -> 16.6B a year, SEEN 1.08 (her 12-18: "attractions floor of 5: sounds fine. triple places
   seems fine"). Changelog c793. Follow-ups filed: T-6986 (closed places + check() back to master's line, carried
   done-when 3), T-6987 (Bangkok temples' classes).
   Next on the queue (asked her 12-18): US solve T-6814 after today's beta (8800 reads packs live).
4b. **No-cut conversions of countries with held fixes**: status table notes/no-cut-plan.md "Countries with held fixes"; one task per country T-6988..T-6997 (UA, KH,
   TH/MM, TR, IN, PK, SA, CA, BR, HT); held jobs now hold `--until` their country task. Done 12-18: all
   ten measured with cut on the fit board; reaches proposed for all (table; findings in scratch/nocut-reach-a and -b;
   Canada's 2016 flows from her download: stage 2 at 15 km on the Montreal-Ottawa-Quebec set). Ukraine DONE 12-18
   (between 1.73 -> 1.19, approved 796a5269b; docs T-7010). Cambodia solved and shipped 12-18
   (one job, t5571-kh-build; T-2107 closed): between 5.50 -> 4.94 against census about 0.8, flows mostly phn out to
   Samraong Tong, S'ang, Bati. She accepted it ("prob fine to just keep going"); T-6989 closed; T-7040 done (commute length, not phn's zone).
   T-7041 LANDED f959e7cca (her yes, half share, rural by WB rural share): borders.json vulnerable_at_home has TR,
   MM; India to be listed at its solve. Thailand DONE (3.24). Turkey DONE 21:34 (approved, freeze
   20261218-213453: trips 2.55 -> 2.44, far 0.156 -> 0.123, between 1.89 -> 0.77; T-6991, T-4562 closed; docs
   T-7073; TH and KH docs T-7074). Myanmar running (t6990-mm-solve from 21:39, runner bon5e5g2b): check its fit
   (with cut 3.00) at the end, then close T-6990. Backups of approved runs deleted 21:39 (disk 45 GB). Then prepare
   India, Pakistan (add mwh's rebuild), SA, BR, HT, CA.
4. **US (T-6814).** Nine metros built, gated, registered (fix 54684467a). Next: split the solve (job 2, plan section 4)
   into its own task, queue it, tell trainworld orch 22 when build + solve are done. NYC real-save check to her
   before any publish.
5. **T-6950 landed** 8bfbe9cd3 (01:42; Neon review: land). Old kit scratch/t6853kit removed.
6. **Overpass** down all day (23:50 still). Light check, now by hand at wakeups (orch 18's hourly one stopped): artifacts/trainworld/scratch/orchestrator/overpass_ping.py.
   Her "ok can raise to 9, set back to 7 once overpass is back": launches pass `--her-ok "<those words>"`.
   T-6921 (P3): ferries and campus off Overpass, plus a free-slot wait for realnet (her "rate limit ourselves").
7. **T-6730 per-border factors.** L2 T-6846 visitors: read scratch/t6846/visitors-dry.log, then a fresh builder
   fills the hand list (brief notes/T-6846.md); see notes/T-6730.md for L3/L4.
7b. **Attractions T-7070** (her 12-18: each country's tourists to its own places; Mecca and Medina by the General
   Authority's counts, halved, her word on the halving asked): plan notes/T-7070.md, Neon check passed with fixes
   (49881fd9e). Builder t7070 (Opus, tree t7070) running from 21:04, with T-6986 (gone places) and a kind column for
   T-7064 (answer to pass to trainworld in handoff.md "From world data"). Close T-6986 with it. Asked her where she
   Her calls since (plan's top): tourist weight fitted for accuracy only, halving yes, Mecca and Medina exempt from
   the 10% area limit (AREA_MAX 45 visits per resident a year), per-city report in every build; Rome's 25% is the
   city trips panel, checked at landing. Builder waited on world cores while Turkey ran (told to wait). Offered her:
   attraction distance fix after T-6846 (tourists from hotels, short decay).
8. **Demand docs (T-6852, T-6870)** when slots allow. Plan ahead: the rest of East and Southeast Asia, Brazil 5.
- **Landed 12-17 evening:** T-6920 (extracts, not Overpass), T-6853 stages (nearest split 284d6e1a6, runbook),
  T-6922 code e1aab8bff, T-6927 zone size from land e349e57fb (new countries only; DECISIONS), US name fix.
- **Filed:** T-6923 (P3, stuck-browser check fails on master), T-6929 (P3, landing lock only for jobs using the
  landed files), T-6950. T-6928 closed declined (her: small shape moves fine).
- **Open with her:** flagship-park pull (parks with 5+ sitelinks draw tourist trips: offered to plan it, an ack);
  a-22 (ack T-6730); retry-limit change for review-fix relaunches (asked, unanswered).
- **Queue:** the rest held until their country's no-cut task.
- **Trees mine:** t6846, t6732 kept; t7070 (builder running). Not mine: t5900, t6366, t6305, t6431, t6438.
- **Uncommitted on purpose:** `pipeline/world_plan.json`, files runs write in `app/src/game/` (see item 1).
- **Standbys:** A used 00:42 (became world data orch 0); B local_c337b49b; A's replacement local_271292cf (started 12-18 on her yes).

## From trainworld

Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-18 18:20 (orchestrator 17): every built dist (master and trees) logs a 404 for city pack "nig" at load (bench2,
  artifacts/trainworld/scratch/bmaster/b2/runs). A pack listed but not shipped? Yours if it is in the freeze or registry.
- 12-15 01:05 (orchestrator 0), T-5059's 5 calls (Greater Cairo's new cities, Al-Kharga, Lesosibirsk, Trairao; ask
  a-2026-12-15-3), her words: "zone pieces: i dont particularly care about these places. we should do them on next
  rebuild of these regions." Fold each call into that region's next rebuild.
- 12-12 10:10 (orchestrator 9), players' place requests, her "yeah we can add these as build queue, none that high
  prio": Scranton and Wilkes-Barre (1797019689), Palau and Micronesia (1797045625), Sakhalin north of Poronaysk
  (1796725019), Chicago's real network in sandbox (1796695391).
- 12-12 09:40 (orchestrator 9), data bugs (artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md 11-13):
  Shanghai and Nanjing real networks differ (1796716289, 1796717491); Macau's land mostly in Zhuhai's zone (1796956127,
  China's after-check); North Korea's Chagang shows as Jeogang-do (Discord 1581283195847049350).
