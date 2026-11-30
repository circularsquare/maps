# Task sweep: world data (agent world-sweep, 2026-11-30)

Lines: region-redraws, borders, census-totals, jobs-places. Read each task's notes, the world plan (pipeline/world_plan.json
rows), the registry, borders.json, the pipeline code they name and `rebuildq.py status` (14:09 UTC); no data runs, no
benchmarks. Applied her 11-30 rule: an open task's Goal says what the rest gives a player, or it closes.

## For Anita

- 61 were open on these four lines (plus 11 at P4, which don't count as open). 38 are left: 13 closed (Mexico-US 0.08
  done, 12 too small to notice or no longer real) and 10 folded into the tasks that keep their work.
- 14 of the 38 are finished agent work that only needs a run: 12 sit in the rebuild queue, 2 have jobs written but not
  queued (Ankara-Sincan, the stale seamless solves).
- The queue is stuck right now: Madrid and Barcelona's rebuild (t4659-es) failed at 10:48 UTC and everything behind it
  waits (Uzbekistan, Iraq, Kuwait, Qatar, Morocco, Kyrgyzstan, Thailand, Vietnam census rebuilds), and 41 GB free is
  under the queue's 60 GB floor.
- Real work left besides runs: Turkey's and Egypt's replans, a census check of the eight countries still on satellite
  population, better job sources for Moscow, Australia, Canada's four metros and universities, two medical fixes
  (multipolygon hospitals, China's countryside), islands left out of zones, and three calls that are yours.

## The tasks

Open P2/P3 first, then P4 (not counted as open). "Queued" means a job in notes/rebuildq.json.

| id | title | verdict | why | what a player gets |
|---|---|---|---|---|
| **Region redraws** | | | | |
| T-4647 | Tashkent's Sergeli far denser than the centre (P2) | kept, Context updated | queued (t4647-uz-plan, t4647-uz) but blocked: t4659-es failed (exit 3) | Tashkent's 12 districts at their census figures, Sergeli no longer denser than the centre |
| T-3033 | Split rows cut by a neighbour's outline (P2) | kept | about 40 jobs queued (t3033-*), most ready, held up by disk | zones in one piece: Jinghai County (852k) with Tianjin, Shah Kot (342k) with Safdarabad, Kota Banjar with Tasikmalaya |
| T-3375 | Empty units beside metros join them (P2) | **second opinion, I'd close** | the rule is built and runs at every zones plan (adding a country runs one); filed from Singapore's Jurong, fixed by hand; the scan found no other port or industrial estate. Left: Kyiv's five hromadas (1,524 people), Konya's Tuzlukcu (inside T-2296's replan), Lions Bay (empty, rides T-1375) | about 7,000 people in three dark patches |
| T-4562 | Ankara takes in Sincan | kept, Context and Goal updated | kit and its queue entry (notes/T-4562/rebuildq-job.json) ready but not queued; batch3764 no longer holds the packs | Sincan in Ankara's zone, Turkey on PR 45's work-from-home share and airport counts, contributor credited |
| T-3701 | Merge Carora into a neighbour | kept, Goal added | tsx parked, so dark | Carora's 0.20M people in the game |
| T-3754 | La Gonave zone ships relaxed | kept | queued, held for the orchestrator's backup step | La Gonave island (Haiti) gets a zone |
| T-1765 | Origins on the densest pixel, far from town | kept | queued, held (5 h, 7 GB backup); its hold still names batch3764 | 61 Chinese county zones centred on their town, not up to 235 km off |
| T-1375 | Replan Canada after the ring cut fix | kept | queued, held; the job it waited on (t4686-ph-replan) is done | Abbotsford and Chilliwack one zone, Whistler with Vancouver |
| T-4686 | Australia and Philippines regroupings | kept | running (t4686-ph-retire) | Canberra and Iligan one piece each |
| T-3434 | Sabang Island rebuild of the Banda Aceh zone | kept | queued after t3033-id | Weh Island's 31,710 people in the game |
| T-3530 | Coastal land for Japan's hand packs | kept | real: Japan's hand builders have no reclaimed-land step | Haneda's island inside Tokyo's zone (7,404 people of reclaimed coast left out now) |
| T-3942 | Norway zone borders | kept | player complaint, not started | Stavanger its own zone, the islands with Ostfold |
| T-2969 | Kharga oasis needs its own zone | kept | still shares a zone with a valley district 200 km off; waits for Egypt's replan | Kharga (0.1M) its own zone |
| T-2966 | Reach-country dead space | kept, Goal rewritten | still dead space | Altamira, Itaituba, Sharurah, Dawid Kruiper (118,000-145,000 each) in the game |
| T-3011 | Cairo border misses the Nile | **second opinion, I'd close** | since T-3671 downtown, Zamalek and Gezira are inside; only the river's two channels (160 m and 440 m) are outside, since no unit covers water | the Nile drawn inside Cairo's outline, nothing else |
| T-4918 | Inhabited islands left out of zones (was: the rest of the Andamans) | kept, T-2726 folded in, retitled | her 11-30 island rule | the Andamans beyond Port Blair, Lakshadweep, Con Dao, Fernando de Noronha, Misu-dong in the game |
| T-1232 | osm_units.enclaves can drop land | **second opinion** | Ninghe's 4,645 people sit in tag's outline by a hand fix that tag's next rebuild loses; may be the same cause as Isfahan's strip (T-3843) | if the same cause, 70,000-137,000 people at Isfahan; if not, close |
| T-2726 | Small units still in no zone | folded into T-4918 | same work, mostly islands joining a neighbour at each country's rebuild; Chukotka dropped (35k across the 180th meridian, dead space by rule) | in T-4918 |
| T-3660 | Two Egyptian units into mif and aai | closed, too small | 634 people; Lago de Atitlan moved into T-1376, Canada's small units ride T-1375 | none felt |
| T-1878 | Planner never splits far-apart pieces | closed, covered by T-3033 | split_zones.py lists rows whose pieces lie apart (Darwin's 708 people) | in T-3033 |
| T-1879 | Metro rule for 1M+ cities GHSL misses | closed | Adelaide, the one case, done by hand; no other found | none |
| T-985 | Wei and Linquan solve_region wrong | closed, too small | Wei's old row is gone (wih spans the Hebei-Henan line); Linquan sits on the Henan line | none felt |
| **Borders** | | | | |
| T-2578 | Mexico-US border factor 0.08 | done | 0.08 in borders.json, Tijuana rebuilt and Mexico re-solved 11-29 (d241468df) | shipped: about 1.0M crossings a day, as the US counts |
| T-1193 | Rerun the 42 stale seamless solves | kept, T-2112 folded in | jobs in notes/T-1193/rebuildq-jobs.json, not queued; the queued India, Indonesia, Bangladesh and Philippines joins may clear some first | more commuters across 42 lines through one city: Jakarta-Karawang, Dhaka-Savar, Johannesburg-Ekurhuleni at factor 1 |
| T-4053 | Border factors where crossing is easy | kept, T-810, T-429, T-2713 folded in; design is yours | all the same 0.05 default, too low where crossing is open or the language is shared | Bogota-Quito, Luxembourg, Geneva, Basel, Paris-Brussels and twin towns near their counted crossings |
| T-3489 | Commute border factor by direction | **question for her, I'd close** | your 11-29 on Mexico-US: "no direction, keep it simple"; a day's rail loads count both directions alike | only which way the morning peak runs across Hong Kong-Shenzhen, Macau-Zhuhai, Johor-Singapore |
| T-932 | Held neighbours left off solve margins | **second opinion**, Context and Goal updated | still how joins work; measured: Ireland's rows moved 28% after GB's re-solve; every queued country rebuild holds its neighbours | border zones' commuters stay put when a neighbour is solved again |
| T-2112 | Rerun Uzbekistan's seamless solve | folded into T-1193 | t4647-uz rebuilds all 36 UZ rows with a join that runs seams first, so its own job isn't needed | in T-4647's run |
| T-810 | Open EU border commutes too damped | folded into T-4053 | same factor | in T-4053 |
| T-429 | Low cross-border long trips in Europe | folded into T-4053 | same factor | in T-4053 |
| T-2713 | Border factors for open twin towns | folded into T-4053 | same factor | in T-4053 |
| **Census totals** | | | | |
| T-4044 | China's populations brought to the newest figures | kept | your 11-22 "next week" | fast-growing cities and new districts (Qiantang, Binhu, Tianfu) at their 2024 size |
| T-2106 | Indonesia and Philippines on census totals | kept | queued (Indonesia after t3033-id; Philippines held for new row ids after T-4686) | 112 rows that move over 10% (Indonesia's 77.2M to 82.8M in them) |
| T-2107 | Cambodia's five rows on the 2019 census | kept | queued, ready | five rows each moving over 10% |
| T-2296 | Replan Turkey's zones on census totals | kept, Goal rewritten | needs T-2302's retire procedure; clashes with T-4562 | Adana one 1.41M zone, none over the 1.5M cap |
| T-2297 | Russia's rows rebuilt on the 2021 census | kept, Context updated | your yes 11-29; jobs ready in the queue | Perm from about 140k to 1.03M people, 60 more rows at census figures |
| T-2714 | Census check for the countries still on GHSL | kept, T-2967, T-2968, T-1243 folded in, retitled | screen first with T-4647's tool; a config only where a district is 2x off, as T-4823 did | cities at their real size where GHSL misplaces people; Abu Dhabi and Al Ain separate zones (one 3.1M zone now) |
| T-771 | Spain module from phone trip tables and INE grid | kept, Goal added; would move to P4 | a whole country module | Spain's trips fitted to the ministry's phone counts |
| T-2967 | Egypt by kism and markaz | folded into T-2714 | screened like the others | in T-2714 |
| T-2968 | Tunisia by delegation | folded into T-2714 | same | in T-2714 |
| T-1243 | Korea's registration counts for plan rows | folded into T-2714 | same | in T-2714 |
| T-2985 | Israel's people on the end-2024 register | closed, too small | two to three years of growth, about 5%; Israel rebuilt 11-30 | none felt |
| T-785 | France's countryside zones | closed | no measured gap; GHSL is good in the EU | none felt |
| T-2083 | Eurostat 1 km census grid for the EU | closed, too small | its own context says the gain is small | none felt |
| T-996 | GHSL population spikes in Dazhou and Benxi | closed, done | both rebuilt after T-1150's bound (dch 10-25, pns 11-26), gated with no relax | done |
| **Jobs, schools and hospitals** | | | | |
| T-2108 | Rebuild New Zealand's packs on employee-count jobs | kept | queued, ready | Wellington's centre with about 5% of jobs |
| T-3747 | Brazil rebuild for RAIS jobs | kept | queued, night only | jobs in Brazil's 177 rows at real workplaces |
| T-3215 | Canada's planned rows take census jobs | kept, Goal rewritten | after Canada's rebuild | UBC about 12,500 jobs (6,360 now), SFU about 10,000 (3,400) |
| T-1876 | Australian jobs from the 2016 census | kept, Goal rewritten | on the proxy; no gap measured yet | commuters going to Sydney's and Melbourne's real job centres |
| T-203 | Hospitals mapped as multipolygons get medical trips | kept, T-548 folded in, retitled | enrich_medical.py's out geom tags still drops relation members, in every pack | big hospital campuses mapped as relations get their visits |
| T-1258 | Medical sites in China's countryside | kept, Goal added | 528 of 742 packs send every medical outing to a neighbour pack | medical trips stay in their own county |
| T-791 | Moscow's jobs are too even | kept, Context updated | your "definitely noticeable"; Moscow isn't among T-2297's rows | Moscow's jobs bunched where they are |
| T-315 | Tier 0 universities sized by their own enrolment | kept, T-1019 folded in, retitled | Toronto's test: 10.7% of students on the wrong campus | students on the right campuses |
| T-853 | Tertiary share for Kosovo | kept, Goal added; would move to P4 | one zone | Prizren's university at a real student count (933 for 0.9M now) |
| T-765 | Work at home in archetype D packs | kept, **question for her** | still 0 wherever a country module sets none, most countries now | commuters cut by published work-from-home shares (0.10-0.27) |
| T-548 | Rerun hospital beds pool after T-203 | folded into T-203 | same job | in T-203 |
| T-1019 | Schools, colleges and airports for planned US rows | folded into T-315 (IPEDS) | NCES schools dropped, airports covered by the passenger counts | in T-315 |
| T-1034 | Planned US rows' home end from LODES | closed, too small | people against worker homes move few commuters | none felt |
| T-142 | Private schools in US packs | closed, too small | about a tenth of pupils, next to public schools | none felt |
| T-235 | Rerun the park draw on new population | closed, too small | parks beside prisons and nursing homes in nine packs | none felt |
| T-578 | Older tier 0 packs on current job rules | closed | they pass the gate; London unchanged by the newer cap; no gap measured | none felt |
| **P4 (not counted as open)** | | | | |
| T-1376 | Madeleine Islands zone fails the park check | Context updated; would move to P3 | Solola (0.56M) is dark; the park check was relaxed since, so a retry may pass | Solola's 0.56M and Lago de Atitlan in the game |
| T-3843 | Isfahan's north strip in no zone | Context and Goal updated; would move to P3 | 70,000-137,000 people in no pack; Duhok rides Iraq's census rebuild (T-4656) | the strip's people in the game |
| T-4685 | Mirwah and Mehrabpur names in capitals | unchanged | t4366-origins (ready) rebuilds Mirwah: its name could be fixed before it runs | normal-case names |
| T-1027 | Coarse zone outlines overlap | unchanged | the shade copes | none felt |
| T-462 | Japan zone tooling fixes | unchanged | tooling; T-3530 may need part of it | none directly |
| T-1344 | One-city data sources | unchanged | | |
| T-507 | Nigeria from GRID3 | unchanged | T-4647's screen: 10.5M people in Nigerian units off 3x | |
| T-505, T-506, T-508, T-461 | (universities FR/DE, Brazil school census, Overture Places, Japan's jobs total) | unchanged | | |

## Questions for her

- T-4053, border factors where crossing is easy: how should they work (one multiplier for a shared language, a factor per
  open border fitted on counts, or both)? I'd fit per border where a count exists (Luxembourg, Geneva, Basel, the twin
  towns) and leave a language rule out until those are in.
- T-765, work from home: cut commuters by each country's published share (Eurostat 0.10-0.12, Scotland and Wales 0.27)
  where a country has none? I'd say yes, EU and UK first.
- T-3489, commute factor by direction: keep, or drop after your 11-29 "no direction, keep it simple"? I'd drop it: a day's
  rail loads count both directions alike.

## Would move (priorities are hers)

- T-1376 P4 to P3: Solola's 0.56M people are dark.
- T-3843 P4 to P3: 70,000-137,000 people at Isfahan in no pack.
- T-771 and T-853 P3 to P4: a whole Spain module; one Kosovo zone's students.
- T-3375 P2: close (second opinion below), or P3 if kept.

## Second opinion

- T-3375: close? The rule is in; what is left is about 7,000 people and no job site.
- T-3011: close? Only the river channels are outside Cairo's outline. Or ask her whether she still sees the gap on 8800.
- T-932: keep? It is measured (28%), but no player has reported it.
- T-1232 with T-3843: one bug (land between two outlines in no pack)? If yes, fold T-1232 into T-3843; if not, close T-1232.

## For the orchestrator

- **The queue**: t4659-es failed (exit 3) at 10:48 UTC; t4647-uz-plan and the IQ, KW, QA, MA, KG, TH, VN census jobs wait
  on it (handoff Next 6 still says "mid-run"). Disk is 41 GB free against the queue's 60 GB floor.
- **Jobs written but not queued**: T-4562's notes/T-4562/rebuildq-job.json; T-1193's three in notes/T-1193/rebuildq-jobs.json
  (rerun notes/T-1193/stale_seams.py after the queued IND, IDN, BGD, PH joins first: they may clear some pairs).
  t2112-uz-seams is not needed: t4647-uz's join does it.
- **Order clashes**: Turkey (T-4562's spec names today's ids; T-2296's replan retires 36 of them: one order, or Sincan
  inside the replan). Canada (t3033-ca-w1 to w3 are ready ahead of the held t1375-ca-replan, which regroups about 30 rows;
  T-3215's census jobs come after both). Egypt (T-2969 and T-2714's Egypt part wait on one replan).
- **Stale holds**: t1765-cn's hold names batch3764; t1375-ca-replan's after job is done.
- **T-4685**: Mirwah's normal-case name could go into zone-names.json before t4366-origins (ready) rebuilds it.
- **TASKS.md**: T-4918 sits under "China's next rebuild" though it is India's (left in place, other sweeps were editing).

## Budget

No data runs or benchmarks. Read: notes of every task above, pipeline/world_plan.json, borders.json, admin_totals.py
configs, usa.py, tier0.py, enrich_medical.py, overpass.py, rebuildq.py status. Advisor called once, before acting (this
was bookkeeping; trainworld/CLAUDE.md keeps it for design calls): it changed the sweep to check every "queued" claim
against the status, fold by country, and send tasks carrying her words to a second opinion instead of closing them.

## Second opinions (agent sweep-second, 2026-11-30)

Checked against the packs, world_plan.json and the code; nothing run.

- **T-3375 kept, not closed.** The Goal is not met. world_plan.json has no `metro_fill` record for CAN, TUR or UKR (the rule landed 11-29 and no zones plan has run since), and Tuzlukcu (5,694 people) and the five Kyiv hromadas (Yasnohorodska 509, Rovivska 335, Liubymivska 157, Bohdanivska 273, Rudnie-Dymerska 250 = 1,524, group Ivankiv) are still in the dead lists. Konya's part is already in T-2296's Goal; Lions Bay rides T-1375's replan (it runs the rule). Only Kyiv has no carrier. Rewritten with tasks.py left to say so. The orchestrator can close it if 1,524 people in the Kyiv exclusion-zone hromadas is not worth a Ukraine replan (the sweep's lean); priority is hers.
- **T-3011 closed.** Measured on data/packs/cai.boundary.geojson (2026-11-18 build, T-3671's Qasr Al-Nile in cai's units): along 30.044 N the outline is out for 31.221-31.2225 (about 150 m) and 31.229-31.2335 (about 450 m) and in everywhere else, so both banks, Gezira and Zamalek are inside. The Goal ("lines up with the Nile, keeps Gezira and Zamalek") is met; the water itself stays out because no unit covers it. If she wants the channels filled, that is a new task.
- **T-932 kept, unchanged.** docs/zones.md (fixed neighbours, around line 446) still says a held neighbour's rows are not rebalanced and keeps its last solve until solved again; world-run.md says every join holds the neighbours fixed. Nothing since T-928's measurement changes that. The Context the sweep wrote already says it.
- **T-1232 folded into T-3843.** Not the same mechanism on the surface: Ninghe is a hole in yut's outline that tag's geoBoundaries unit overlaps but tag's OSM units never reach (enclaves drops it); Isfahan's strip is a gap between bcs's and isf's outlines (neither pack outline has a hole there; the point sits 1.6 km from isf and 3 km from bcs). The cause is the same kind, though: land a row's plan units hold that no outline reaches, and the fix (osm_units hands it to the holding row) covers both. Ninghe is safe until tag is rebuilt (tag built 10-24 with the hand fix; yut is no longer registered). T-3843 retitled "Land in no outline at Isfahan and Ninghe" with Ninghe in its Context and Goal; priority stays P3.

## Queue housekeeping (agent queue-unstick, 2026-11-30 ~15:00 UTC)

Done in notes/rebuildq.json (`rebuildq.py check`: 152 jobs, all well formed):
- t4686-ph-build and t4686-ph-succ moved above t4659-es (`again` run on it; cause in notes/T-4659.md).
- The seven non-Morocco census plan jobs (uz, iq, kw, qa, kg, th, vn) after []; t4656-ma-plan after t4659-es only.
- t1765-cn: hold gone (it named batch3764), need_gb 7 for its backup, night only as before.
- t1375-ca-replan: its done after dropped; hold kept, reworded to the real reason (below).
- T-1193 queued after t2106-ph: t1193-stale (stale_seams.py, read only) after t3033-in-k2-w4, t2106-id-east, t3434-id,
  t3033-bd-w2, t3033-ph-w2 and t4686-ph-succ; t1193-dry after it; t1193-in and t1193-rest held until their --ids are cut
  to the packs t1193-stale still lists (`join --reseam --ids` solves exactly the ids given, stale or not).
- t4876-ank-tr held for the Turkey run. T-4562's job not queued.
- Not done: deleting pre-T4659/20261129-164047 (cn, 3.67 GB) and 20261129-140543 (ist, 2.13 GB); the permission check
  refused the rm. Both shipped and committed (5842f07b6).

**Turkey, one run that builds each row once.** T-2296's replan keeps ank and sic (metros, same units) and retires 36
zone ids; PR 45's module only reaches a row when it is rebuilt, so every Turkish row needs one build anyway. One run:
the live replan, T-4562's plan edit on top (sic into ank, module turkey on every kept row; new rows take it from
ARCHETYPE TUR), retire sic and the 36, build all 77, one TR join, successors (sic to ank plus the 36), aliases.
t4876-ank-tr's rows (bdm retires, gai and tsu rebuild) ride inside it. Held with the replan, so nothing is queued
now; it needs a kit joining ankara.ps1's steps to T-2302's retire. Faster for Sincan but two TR joins: Ankara alone now
with module turkey added to t4562-tur-ankara.json (ank is not rebuilt by the replan), the rest with the replan later.

**Canada.** The replan's dry run retires 31 ids including ago, kel, dry, leb, mdc and hli, and sets van and cag planned:
every row of t3033-ca-w1 to w3 and t4876-tor-ca. Order: T-3215's code if ready, t1375-ca-replan, then one Canada run
(`run --rows <the planned CA rows>,mon,edm --rebuild`; rebuild_rows takes planned rows), one join. t3033-ca-plan, w1-w3
and t4876-tor-ca are still ready in the queue; holding them avoids a double build (not done: "propose" only).

**Egypt.** T-2714's Egypt screen (read only, notes/T-4647/ghsl_steps.py) first; a markaz config only where a 50,000+
district is 2x off; then a dry replan that shows Kharga alone (a rule change first if not, T-2969); then one replan,
build and join, with t4876-asy-eg (hud, shl) inside it if their ids survive. Nothing queued.

Other rows two pending jobs build: mso (t4823-th, t4366-origins), nha (t4823-vn, t4876-hoc-vn), boy, khy, krs, uzh
(t3033-ru waves and t2297-ru).
