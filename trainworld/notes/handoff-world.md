# Orchestrator handoff, trainworld world data

Orchestrator: session b2e01da0-912e-4c28-9b81-41729f22f891, name world data orch 13, account 1, since 2026-12-17 13:48
Updated: 2026-12-17 18:30

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

## Next (12-17 18:30, times local)

1. **Overpass has been down since ~16:00** (private.coffee and kumi answer an HTML "osm3s_osm_base No such file" page,
   overpass-api.de times out). Her: check hourly, light (one tiny POST); a background timer in orch 13 fires ~19:05.
   Her "ok can raise to 9, set back to 7 once overpass is back": launches pass `--her-ok "<those words>"`; stop
   citing it once Overpass is back or T-6920 lands.
2. **T-6920 (P2): builds read terminals, medical, hospital buildings and parks from extracts, not Overpass.** Only
   the nine US hand configs and Toronto still called Overpass (tier 0 rows read the extract since T-277/T-363).
   Astra t6920 built it (r-619150d1: New Haven medical identical, Worcester matches); resumed 18:25 on two holds:
   Wekepeke park now the relation (accepted), and the stuck-browser runner check (does it fail on master too, after
   T-6885?). On its report: Neon review, land, delete ~170 dead US park tile caches (notes/T-6920.md), then step 3.
   T-6921 (P3, after T-6920): car ferry ways and campus outlines off Overpass (her "whenever").
3. **US (T-6814, P2): t6814-us-build stopped 16:15** (Overpass). Faults on the way, all fixed: gate game 240 s ->
   T-6885 (600 s, one try), gate alert at run end -> T-6886, Overpass non-JSON crash -> T-6887, first-visit view
   hard-coded Manhattan (nyc unregistered = dead space, demand never starts) -> T-6888 (trainworld). Downloads and
   reads cached; nine metros still planned, their packs unregistered (trainworld orch 15 told: use the freeze
   data/frozen/20261217-103605 for NYC figure diffs meanwhile; tell it when build + solve are done). Queue cores 2
   (`rebuildq.py cores 2`; back to 6 after). After T-6920 lands: `rebuildq.py again t6814-us-build --why ...`,
   runner via start_hidden.ps1 artifacts\trainworld\scratch\orchestrator\rebuildq-run-40gb.cmd. Then job 2 solve
   (notes/T-6814-plan.md section 4; fit vs with-cut row trips 3.152, far 0.234, between 4.212; to her only if between
   outside 1.99-4.64, far < 0.157 or trips move > 2%); NYC real-save riders check to her before any publish; twdemand.
4. **Syria, Lebanon, Jordan (T-6853).** Desk files done in tree t6853 (lebanon_lrp.py, country_rules LBN/SYR/JOR with
   min_density 0 as MEX, borders.json: reach 5, IL|SY and IL|LB 0, JO|PS default 0.05, IQ|SY open). Dry 1 read:
   scratch/t6853-dry1-read/ (SY 19, JO 10, LB 6 zones). Dry 2 done (scratch/t6853/lev2.json, dry2.log, not read yet).
   Next: read Dry 2 (dead space gone?), preflight (country_preflight.py each, state_gaps.py SYR,LBN,JOR), then the
   plan's desk rows (live plan, names, realms, origins, setbuilt) and the test build. Decide before LB builds: Sour
   (Tyre) takes Chouf through a fill_gaps coastal strip (Sidon's seafront) - general fill_gaps split or a hand move.
   Wadi Araba and Arwad in no row (join by hand). Jordan renames (geoBoundaries names on wrong shapes) in the Dry 1
   read. Her: Syria pre-war, "the best we can do without any weird bespoke complexity". Needs no Overpass.
5. **T-6730 per-border factors** (notes/T-6730.md). L1 T-6845 LANDED (115ce26d2). L2 T-6846 visitors: sweep done
   (403/403); market_visitors.py --dry ran from tree t6846 (scratch/t6846/visitors-dry.log, ended ~18:00, read it);
   then a fresh builder fills the hand list (brief notes/T-6846.md), I run the writing command; before finish
   checkout app/src/game/ in the tree and copy its data/work/osm_hotels to the main tree; then rerun border_fit.py and
   change gtmdview_plan.py places_json per t6846's report. L3 = T-6730 game switch (trainworld orch). L4 T-6847.
6. **T-6922 (P2, her "lets look into it"):** Discord: Leeds lacks the Royal Armouries, City Museum and Art Gallery in
   attractions.json. Opus helper in orch 13 diagnosing (scratch/t6922-diag/); forward its result. Route I suggested
   for players: add visitor counts to Wikidata (P1174); in-game custom POIs would be a feature, hers.
7. **Demand docs (T-6852):** notes/T-6852-plan.md, 11 files to 2. Start T-6852 (Neon) and T-6870 (Opus) when slots allow.
8. **Plan ahead:** after Syria/Lebanon/Jordan, the rest of East and Southeast Asia (Brazil 5 also pending).
- **Open asks of hers (world):** a-22 (ack T-6730). Unanswered in chat: retry-limit change (a review-fix relaunch of
  T-6845 counted as a retry; file it?).
- **Commute reach (T-6293):** done for Europe's 31, Japan, Indonesia 5, Bolivia 10, Mexico 5, China 8, Korea 5, the
  Philippines 5. Left: US 25 (step 3), Brazil, the rest of East and Southeast Asia, then the world.
- **Queue:** the rest held, folding into each country's no-cut rebuild. Jobs under closed tasks (t1933-us,
  t4065-pull, t4366-*, t4722-*, t4876-*): fold or drop. Failed: t3747-br; t4876-ahw-ir.
- **Trees mine:** t6846, t6853, t6920 (agent), t6732 kept. Not mine: t5900, t6366, t6305, t6431, t6438.
- **Uncommitted on purpose:** `pipeline/world_plan.json`, files runs write in `app/src/game/`.
- **Ask the main orchestrator** how T-6700 closes (`tasks.py done` refuses it, r-4730fe43).
- **Standbys:** A local_95557f1a (started 15:40); B local_c337b49b. Using one: replace it on her next turn.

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
