# The no-cut plan

Plain summary for Anita: the plan of record for taking the commuter cut off, the Europe round (her "Europe
rebuild plan") included. When anything below changes, change it here first; the working detail (code, settings,
queue jobs) is notes/T-5548-europe-plan.md, the reasons in DECISIONS.md Demand.

## The rule (decided)

- No commuter cut between a country's own zones, anywhere in the world (her 12-07; again 12-12: "i basically never
  want to rebuild a region with cuts"). Zone lines are the game's own, so they shouldn't hold commuters back.
- US state lines count as zone lines: their cut goes too (her 12-12, "lets remove the state boundaries").
- A solve with a cut is a point of comparison only. A country that misses its census gets another function, never a
  cut under another name (Italy).
- Instead of the cut, each country has one **commute reach** (her 12-12): the length of its commute curve (how fast
  commuting falls off with distance), one shape everywhere (pow 1.0, no flat near end). It is set so the country's
  trips by distance match its travel survey and its commuters between zones its census; about 10 km for a country
  with neither ("something like a 10km default"). Japan 10 km, Italy 9, the other surveyed European countries 16
  unless their no-cut solves say otherwise.
- Fewer commuters where people work from home: every country with a published work-from-home share takes it off its
  commuters, capped at 20% (her 12-12, T-6307); a country with no figure stays at 0. Taken instead of T-6294's idea
  of counting only commuters with a fixed workplace.
- What a reach leaves is left in: Italy keeps about 1.6x its census's commuters between zones, a real province-line
  effect in the census, with no line factor (her 12-12, "we can leave the 1.6 times in").
- **A country ships with no cut only after its no-cut solve has been looked at** (her 12-12): against its travel
  survey, each number within 40%, where it has one. With no survey: its census commuting between zones within 40%
  where the census publishes one, and each fit-board number set against the surveyed countries' range; a number
  outside that range is judged on whether it is reasonable for how people there really travel (her 12-12: "does this
  feel intuitively reasonable given the real world situation of the country ... maybe even relying on stereotypes"),
  with one line why, and shown to her at the look. The fit board (T-6292) is where it is looked at.
- Country borders keep a factor: 0.05 by default, 0.07 on Europe's open land borders (her 12-11; it lands with
  Europe's re-solve), 0.08 Mexico-US, 0 where a border is closed.

**Like for like, always** (her 12-12): every comparison sets the same kind of thing side by side: commutes against
commutes (a census of workers, India's distance to work), all trips against all trips (a travel survey), people
against people or trips against trips, and the same day (average or weekday). Where a source can only be matched
roughly, the fit board says so beside the number.

## Done

- Japan: no cut, reach 10 km; shipped 12-10.
- Europe's survey targets and open-border factor (12-11); full rebuilds skipped for Europe, re-solving the existing
  zones instead (her yes to the Morocco test, 12-11).
- Europe's reach measured with zones solved alone: 16 km (12-12, notes/T-5548.md section L).
- Fit board designed, mockup at http://localhost:8800/twfit/ (12-12, T-6292).
- Italy diagnosed (12-12, notes/T-6294.md): its 3.15x the census's commuters between zones is too many commuters
  (1.27x; the work-from-home share takes some off), too long a reach (about 1.6x; 9 km fixes it) and the
  province-line effect (about 1.55x, left in).

## Open, in the order they get answered

1. **Europe with no cut** (T-6263, running): every surveyed country's trips by distance and census commuters, solved
   with no cut. These are the figures her yes rests on, not the zones-alone ones.
2. **Each country's reach** (T-6293): more countries (India found; the US waits on her download) on the fit board,
   to compare reaches and see whether the 10 km default follows something simple (income, density).
3. **The fit board's numbers and when it holds a re-solve** (her asks a-2026-12-12-30, -31).
4. **Checks for a country with no travel survey**: settled 12-12 (the rule above); for Europe the comparables are the
   five surveyed countries, their real range with 40% slack, stored as fixed numbers (her 12-13, DECISIONS.md). Warnings beside them: a zone
   sending an implausible share of its workers to one other zone, or an average commute far outside any surveyed
   country's.

## How countries switch

Each country switches to no cut on its own, when it has been looked at (not one switch for the world). Until then a
country keeps the old cut, and a rebuild of it ships with the old cut (the airport rebuilds of 12-12, her OK) and
takes no cut at its next re-solve after it is looked at. A re-solve recalculates commuting on the zones already built;
it is not a rebuild.

## Europe (her "Europe rebuild plan")

What players get once Europe's re-solve ships:
- Commuting no longer halved at the lines between a country's zones (more trips between the Ruhr cities, across the
  Randstad, around Milan and Venice, at the edges of London and Paris), with each country's reach from its travel
  survey: the Netherlands (ODiN 2019), England (NTS 2019), Germany (MiD 2017), France (EMP 2019), Italy (Audimob 2019
  and its census).
- Open land borders at 0.07 for commutes and everyday outings (her 12-11, T-6174); Italy-Slovenia stays 0.05.
- The cross-border hotspots at their published counts, as named rows: Luxembourg (about 229k cross-border workers,
  about 6k in the game today), Geneva, Basel, Ticino (414k across the Swiss cantons).
- Fixes that ride along: the 23 held rows rebuilt in the same round (about 20 European airports' staff figures;
  Munich's airport, Erding, into Munich's zone).
- Long trips, side by side (her 12-11; the fit her yes of 12-12): T-5960 refits the long-trip pull on all-mode counts
  and the cross-border long-trip factor (0.5 today; its rule in DECISIONS.md Demand 12-12). If its values are in before Europe's re-solve they ride along, otherwise
  one market-only pass picks them up later.

Not in it: the one-way cross-border flows (into the Netherlands from Germany and Belgium, from France into Belgium);
the game keeps them too even, and only named rows like Luxembourg's would fix them; not planned.

Machine time: the re-solve on merged packs takes about 20 h on 6 cores (est.). That is up from 12-15 h because all
31 open-area countries switch together and the airport rebuilds stay one job per country. Switzerland and
Luxembourg go first, then her look at them, then the rest of Europe together. The settings, the jobs and the
fit-board hold are in notes/T-6263-plan.md.

## Order from here

1. Measure (open items 1-2), then her yes on Europe's figures.
2. One settings change: the reaches, the open-border factor, and the country-by-country switch. The old tools
   that softened the cut (the continuous-city list, the near-line fade) stay while any country still has its cut,
   since they only soften it there (China's, India's and Indonesia's twin cities would otherwise get the full cut at
   their next solve), and go with the last country's switch (orchestrator's call 12-12, T-6298).
3. Europe re-solved: Switzerland and Luxembourg first, then the rest of Europe together, then the check against the
   published cross-border counts (T-5549).
4. The rest of the world, country by country as each is looked at: China next, then the US with its state lines
   (her 12-13: "lets do china before US actually").

## Countries with held fixes (her 12-18: "we should have these prepared")

A held fix is not parked: each country's no-cut fit is prepared ahead, so its fixes and its no-cut solve run as one
queue job. Prepared means: (1) a reach from its census or survey (commuters between our zones, or trip shares by
distance, as notes/T-6293.md and T-6293-asia.md did), else by analogy with measured countries, never under her 5 km
floor; written to borders.json `commute_reach_km`; (2) its with-cut game measured on the fit board ("before");
(3) the combined job written and its held jobs folded into it. Update this table at every step; order by player
priority (docs/orchestrator-world.md). Done countries leave the table.

| Country | Task | Held jobs | Reach | Fit board | Combined job |
|---|---|---|---|---|---|
| Ukraine | T-6988 | t3375-kyi | 5 km: census 2001 has oblast of work only, 0.41 per 100 in another oblast, mostly inside kyi; live between 1.73 (scratch/nocut-reach-a/findings.md) | with cut 12-18, between 1.73 | DONE 12-18: t3375-kyi solved all 30 at 5 km no cut; between 1.73 -> 1.19, trips 2.45 -> 2.44; approved 796a5269b. Docs still to do |
| Cambodia | T-6989 | t2107-kh, t5571-kh-ret, t5571-kh-build | 5 km: census 2008 place of work, ~0.8 per 100 between our packs, between Brazil and Mexico (scratch/nocut-reach-b/findings.md) | with cut 12-18, between 5.92 | SOLVED 12-18 (t5571-kh-build, unit mmo-kh of 20 after knd retired; KH 5 019a8ff18): between 5.50 -> 4.94 against census about 0.8; the board took it without a hold (change under its bar). The biggest flows run from phn out to Samraong Tong, S'ang and Bati. Accepted by her 12-18 ("prob fine to just keep going"); T-6989 closed; why is T-7040 (her guess: phn's zone too small). |
| Thailand, Myanmar | T-6990 | t4366-mso-plan, t4366-origins (after T-6646) | 5 km each by analogy: none open (scratch/nocut-reach-b/findings.md) | with cut 12-18, between TH 4.03, MM 3.00 | prepared 12-18: TH 5 and MM 5 in borders.json; t4366-mso-plan then t4366-origins (now mso only, task T-6990), whose join solves Thailand with Myanmar; mso plan edit dry-run clean. TH DONE 12-18 (t4366-origins, unit mug-th; between 4.03 -> 3.24, trips 2.68 -> 2.67, board took it); TH solved before T-7041, so not in vulnerable_at_home. MM is its own unit (yan-mm, 58 packs): t6990-mm-solve queued after Turkey, MM 0.5 in vulnerable_at_home |
| Turkey | T-6991 | t4562-ankara, t4876-ank-tr | 5 km by analogy with Korea and Mexico (orch 0, 12-18): the 2011 survey's province-of-work table isn't open; live between 1.89 (scratch/nocut-reach-a/findings.md) | with cut 12-18, between 1.89 | running from 12-18 19:01 (TR 0.5 in vulnerable_at_home): TR 5 in borders.json; t4562-ankara (kit ankara.ps1 -All: plan edit, retire sic, build 72 rows, solve TR) with t4876-ank-tr folded in; dry run clean; sim copy scratch/t4562sim; the kit now ignores the runner's own lock and uses the queue's core grant |
| India | T-6992 | t3033-in-*, t5059-in-plan, t4876-mum-in-maharashtra, t5571-in-* | ~5 km, census 2011 B-28 (T-6293); not in borders.json | with cut 12-18, between 5.79 | no |
| Pakistan | T-6993 | t3033-pk-*, t4366-mwh-plan, t5571-pk-* | 5 km by analogy with India: none open (scratch/nocut-reach-b/findings.md) | with cut 12-18, between 4.20 | no; t4366-mwh-plan now under T-6993, and mwh's rebuild (cut out of t4366-origins 12-18) must be added to Pakistan's combined job |
| Saudi Arabia | T-6994 | t3033-sa-*, t4876-riy-sa | 10 km, written as a choice: no census figure; Riyadh's work trip ~21.6 km from phone data, high income, drives (scratch/nocut-reach-b/findings.md) | with cut 12-18, between 1.41 | no |
| Canada | T-6995 | t1375-ca-replan, t5059-ca-*, t4876-tor-ca | 15 km first, 18-20 km likely: census 2016 flows ~2.2 per 100 between our packs (2021, a lockdown month: 1.60), live 1.74. Stage 2: Montreal-Ottawa-Quebec set (mon sij sre shb gat ota kio que) at 15 km against ~2.4, then the line through 0.4; Golden Horseshoe the check (~2.4, live 1.35) (scratch/nocut-reach-a/findings.md) | with cut 12-18, between 1.74 | no |
| Brazil | T-6996 | t3747-br (failed 12-09) | 5 km, census 2010 centre-west (T-6293); not in borders.json | at 10 km (T-6732 rule) | no |
| Haiti | T-6997 | t3754-relax, t3754-run | 5 km by analogy: none open (scratch/nocut-reach-b/findings.md) | with cut 12-18, between 3.84 | no |
| (all zones) | T-4722 | t4722-spikes, t4722-outlines | outlines only, no solve: not a no-cut job | | |
