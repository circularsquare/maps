# T-6730 planning session: where it stands (12-28, 10:00; everything below the first section is history)

## Now (12-28): finished, it is in the game's code
The new trips abroad are on master with the rest of the long trips switch (b9808a32b; T-6730, T-7796 and T-7797 closed in `ARCHIVE.md`). This session has no question open with Anita, nothing running and nothing uncommitted.
- **The rule as built:** `T-6730-plan.md`, "What it gives" and above; the build, `T-7796-plan.md`. Her decisions in her words: the table in `T-6730.md`.
- **Pairs far over their real figure** (India - Bangladesh 5.5 times): read 12-27, the rule works as meant, no change (`T-6730-lift-check.md`, with the smallest change if she ever wants them lower).
- **Her page of border numbers before and after:** `artifacts/trainworld/review/border-ratios.html` (in artifacts only, not in git).
- **Known and accepted:** nearby trips take most of a country pair's total, so big cities further in come out low (Paris - Barcelona); she wants no more work on single pairs.
- **Her standing words for any new round:** the last factor (1.2) is never an input and isn't brought up with her; no new factors put to her; one plain point at a time.

**Left, none of it blocking:**
- Visitor figures for four holiday places are from memory or part guess: Okinawa, Sapporo, Las Vegas, Marrakesh (`T-6730-plan.md`, "To look up"). Worth it only if one of them looks wrong in the game.
- Border commutes in Europe (7% to 10%, published worker counts) are T-7559's: `T-7559-plan.md`, world data's run, night of 12-28.
- Files made from UN Tourism's workbook stay private: `r7_similar_all.csv`, `r7_region.json` and the `target_now` column of `r7_similar_gtmd.csv` in `artifacts/trainworld/scratch/t6730-plan/`. Keep that folder: the figures' scripts are only there.

## Earlier (12-25): decided, the hold is off
Hers, to this session: "yeah this seems fine. lets do it." and "and yeah things are no longer on hold. i dont see any issues with current plan". Passed to the orchestrator word for word. The plan holds everything decided; final figures in `scratch/t6730-plan/r16/`. Plan check running on it; A3 and F wait for that. The section below is what came before.

## Before (12-24, late night, to 12-25): not decided, everything stopped
**Her words, last thing: "i dont think anything is decided. i dont think the orcchestrator should be doing anything."** Both orchestrators and T-7600 told to start nothing. Below, "agreed" and "free to build" are this session's reading, now withdrawn. What to do next: wait for her,
and go through it with her one plain point at a time.
Only her own word to the trainworld orchestrator lifts the hold (T-6730, T-7600, T-6846, T-7787 to T-7790, T-7796 to T-7798): never send it "agreed" or "lifted" for her. Start from what she thinks is open.
12-25, to this session: "we can resume any work for stuff that doesnt have to do with abroad ig. i think everythign else is settled yeah". Passed on word for word; trips abroad stays held.
12-25, her ask: were the holiday mistakes here also made for domestic? Checked (`artifacts/trainworld/scratch/t6730-plan/r15/domloss.txt`), sent to T-7600: no scaling above real; other places lose 0 to 15% a country, single ones up to 30%; places sized from an airport's flyers alone (Catania, Palermo, Kota Kinabalu) are worth a look.
12-25, hers, relayed by T-7600: "maybe lets try 70% list for both domestic and international?" Done for abroad (`T-6730-plan.md`, "The list"; review list rewritten by `r15/write70.py`). Something to try; the hold stays.
12-25, her worry: "a bit concerned abt batam cuz like its the type of place where people have def built trains and they will see them drop". Measured (scratch `r15/links41.txt`, `bat42.py`, `saves44.py`), both ways a day: Singapore - Batam long trips 168,900 now, 31,400 new (-81%); everyday trips and commutes add about 14,000 and don't change, so all trips about 183,000 to 46,000 (-75%). Real, Singapore and all of Indonesia: 26,600.
Not only Batam: Vienna - Bratislava -81%, Copenhagen - Malmo -72%, Helsinki - Tallinn -73%, London - Paris -61%, Hong Kong - Shenzhen -48% (long trips only); San Diego - Tijuana +73%. Of 135 player games we hold, 5 opened both Singapore and Batam, 11 both Hong Kong and Shenzhen. She said yes to the Batam drop with a line about it in the update notes (12-25: "yes its fine"), and asked why border towns drop so much ("vienna bratislava and helsinki tallinn are also sad drops").
**Found then: the new version is under real counts at three busy borders (causes corrected just below)** (scratch `r15/link45.txt`). All trips a day over the whole border, both ways, commutes and everyday trips in: now / new / counted. Austria - Slovakia 94,100 / 31,600 / 50,000 (BRAWISIMO survey, average workday, half of it work; corp.at CORP2015_93.pdf);
Finland - Estonia 50,500 / 14,400 / about 20,000 (Helsinki - Tallinn ferries 7.2-7.5M in 2024, other nationalities in it); Denmark - Sweden 178,000 / 67,100 / over 100,000 (bridge and ferry "private trips", 2023, the operator by The Local; people or vehicles not said). Cause: the target is an overnight survey times a day-trip multiple, which misses short day trips (wrong as a general cause, see next).
Fix without a new factor, put to her: use such counts as the real figure, as for the 35 official pairs, and look for more at popular borders. Take the game's own commutes and everyday trips off a count first. GTMD's all visits are no way out: six times our targets on the 37 land pairs set by surveys (Austria - Czechia 681,000 a day). Batam's own international ferries: 4.8M in 2024, 13,000 a day against 46,800 new, so Batam stays high.
**Causes, split per border (12-25; she said "i dont wanna jump to a patch just yet" and asked why, so nothing is proposed now):**
- Finland - Estonia and Denmark - Sweden: the ceiling at GTMD's all visits. Overnight count x day-trip multiple / GTMD / used: FI>EE 10,130 x 2.51 = 25,426 / 7,399 / 10,130; SE>DK 35,896 / 26,654 / 26,654; DK>SE 23,582 / 11,631 / 11,631. So day trips are cut, all of them for FI>EE.
  The ceiling holds 110 of 380 survey pairs, and on 95 of those GTMD's all visits are below the overnight count alone, which can't be. It costs 67,600 legs a day of 2.09M, more than half on five directions (FI>EE, DK>SE, SE>DK, IE>GB, HU>RO).
- Austria - Slovakia: not the target. The survey's 50,000 a workday (October 2013) hold 16,600 trips to and from a workplace, about 13,300 on the average day; the game has 8,000. ("25,000 work trips", told to Anita 12-25, had business and school trips in it.) The other 33,000 compare with 23,600 in the new version. Commutes: T-7559.
12-25, hers: "does this ceiling actually help anywhere? seems like maybe might be better to get rid of it", and she asked for an agent on the Austria - Slovakia commutes (`scratch/t6730-plan/r16-commutes/`). Ceiling tested (`r15/ceil46.txt`), 120 directions held:
- Where the ceiling is an official count of all visitors (8 directions) it does the work: HK>CN 506,000 to the counted 311,000, CN>MO 223,000 to 153,000, SG>MY 209,000 to 90,000. Keep.
- Where it is GTMD's all visits (112): 143,000 legs a day, 1.4% of the world's real figure, 76,000 of it US - Mexico both ways. 73 pairs that don't touch have flights to compare: middle 1.61 times flights with it, 1.63 without, so no help seen. It hurts Denmark - Sweden and Finland - Estonia.
- Without it Finland - Estonia goes 11,500 to 28,300 against about 20,000 ferry passengers (over in place of under); Denmark - Sweden 38,300 to 59,500, about 84,000 with everything in against over 100,000. **She then dropped the GTMD ceiling** ("ok. i think lets drop this ceiling i think it would juts be more fun this way"); the official counts stay. In the plan (A3). Long and all trips, Copenhagen - Malmo 147,000 to 64,000, Helsinki - Tallinn 32,500 to 19,000. The hold stays.

**Scan of big drops (12-25; hers: "im pertty happy with holiday list too", "with dropped ceiling im pretty happy with things overall", "another general scan of anything that is being dropped by a ton").** Long trips, 70% list, no GTMD ceiling: `r15/scan48.py`, `sum49.txt` (place pairs, places, countries, 135 player games), `fly50.txt` (against flights), `games52.py`.
- 964 place pairs abroad over 2,000 a day now: 95 fall over 90%, 267 by 75-90%, 379 by 50-75%, 144 by less, 79 rise.
- Airport groups over 1,500 now and 350 km up: 553 of 1,157 fall over 75%, and on 485 of those today is over three times the flights. 93 end under half the flights (74 with the nearby kind at 30%): Paris - Madrid 14,400 to 1,500 (30%: 3,900; flights 5,300), Paris - Barcelona 13,800 to 1,500 (3,900; 5,600), Seoul - Tokyo 83,500 to 10,100 (18,000; 18,800), Seoul - Osaka 35,500 to 6,700 (10,900; 14,600), Singapore - Jakarta 7,500 to 1,300 (3,700; 9,300).
- Places, all long trips with domestic as today: Batam -67%, Ticino -54%, Singapore -47%, Hong Kong -45%, Doha -43%, Seoul -32%, Tokyo -26%, Paris -23%.
- Domestic (T-7600's final2.txt, before its 70% list): New York - Los Angeles -81%, Shanghai - Guangzhou -79%, Beijing - Shanghai -76% (8,200 against 23,600 by air alone), Hanoi - Ho Chi Minh City -74%, Tokyo - Fukuoka -59%, Tokyo - Osaka -46%.
- Games with both opened: Tokyo - Osaka 20, Osaka - Fukuoka and Tokyo - Fukuoka 11, Hong Kong - Shenzhen 11, Shanghai - Guangzhou 6, Beijing - Shanghai 5, Singapore - Batam 5, Tokyo - Seoul 3.
**The 30% is hers now** (12-25: "um ok. uh. yes i think 30% idea fine."), in the plan's rule. She asked in the same message:
- Why Paris - Barcelona is low: France - Spain keeps its counted total (84,000 a day new, today 203,000), and 59% of it lands within 300 km (46% with the 30%); past 600 km 9,700, with the 30% 24,000, flights 32,000 (`r15/pb53.py`).
- Why 7% for commutes and whether to raise it: T-7559.md, last bullet. Not decided.
- Beijing - Shanghai: 8,200 is the domestic plan before income by region, which is in the same update (`T-7600-joint.md`, step 2) and brings it to 14,500 to 16,000 (`scratch/t7600/s2/income2/near.txt`). Real about 50,000 with rail, 23,600 by air. The scan above left income by region out, so its domestic lines are too low for rich cities.
**Open with her (not decided):** (2) Jakarta's 75% drop from the holiday list; she isn't sure about it.
Tests, `r14/`: `nb36.txt` (neighbor countries' long trips against flights: at 1,000-5,000 km the middle pair goes 0.41 to 0.80 of flights, at 600-1,000 km 0.60 to 0.98; US - Mexico gets worse, 121,300 to 223,500 against 76,400), `rho31.txt` (holiday shares must be solved after the 30%, else Cancun is 60% over),
`id33.txt` (Indonesia by place), `k34new.txt` (holiday places set at their real visitors, with no part of the country's extra; its trips are printed 1.2 too high): Bali 74% to 60%, Jakarta 6,100 to 9,800, 12,600 with the 30% too; real about 13,800 trips a day. Batam stays about 3.6 to 3.9 times real either way.
Indonesia's extra (`ex35.py`): real 79,300 trips a day by foreign visitors, 36,700 extra, 21,800 of it from Singapore, nearly all to Batam.
**Her words, 12-25: "you shoudl basically never be thinking about 1.2 ... it happens *after everything* and should not be cconsidered as an input to anything."** Every new figure leaves it out; no design is weighed with it, and it isn't brought up with her.

Her last word: "i think domestic rule as it is times one number per country pair makes sense yes." No pot of its own for abroad; countries draw by people x income as at the domestic end. `T-6730-plan.md` is the plan, `T-6730-check.md` its check
(PASS WITH FIXES, all in). Landings: D (sandbox values above 1), B (`near_open`), A3 (the fit), F (the switch), G (leftovers); no world-sum data pass. The holiday list for visitors from abroad is drafted and put to her:
`artifacts/trainworld/review/holiday-places-abroad.md` (r14/abroad18.py, write18.py). Told: T-7600, world data, the trainworld orchestrator. **Open:** her look at that list; look up the four figures marked weak.

**After that:** a factor of 0.3 for nearby trips over a border was put to her and dropped ("why are you just introducing new factors?"). The model stays as agreed: the domestic rule x one number per pair, no new factors. A3 is free to build. Pairs that drop most: `r14/drop21.txt`.

## Hand-over (12-24, 22:00): she moves to her other account; start here
The session that wrote this is the trips abroad planning session (she talks to it directly about the design; it builds nothing,
edits only `notes/T-6730*.md` and `T-7559.md`, commits them by explicit path, never pushes). Its last design question to her
is the table described under "Next step".

**Decided, her words (12-24, late, to this session; full text at the top of T-6730.md)**
- "No borders" = the domestic rules with the whole world as one country: "yeah i think thats the only reasonable meaning of no
  borders. are there problems you think would arise if we used this?" She has been told the problems (below).
- Density abroad as domestic (nothing leaving, 0.75 arriving, shared inside the destination country): "yeah".
- Faraway trips fall with distance at 1.4 as domestic: "yeah. if we need to change the curve we can maybe do so but it would
  ideally be a change to the shared curve for consistency".
- Richer regions make more faraway trips abroad: "yes i think so, consistent". (T-7600 stores one factor a place, mean 1 inside
  each country; F reads it.)
- From before and still standing: how targets are set, the lift 0.07527 x income^0.5 (sections below).
- Relayed: domestic, trips abroad and holiday places go out in one update; the joint order is `T-7600-joint.md`.

**Open, hers**
1. The size of the faraway pot abroad. At domestic's W it is too small: Norway's, New Zealand's and Iceland's real trips beat
   the whole of "no borders", and big cities make too few. My recommendation: 2.5 x W (about 5.7 trips a year at US income), one
   number for the world, trips abroad only; W for domestic untouched. She has seen that 2.5 is being tested, not a question yet.
2. How a country draws visitors: people x the country's income factor in place of plain people (nearer the real figures:
   the slope on destination income falls from +1.20 to +0.52 on GTMD's pairs, +0.70 to +0.15 on the 287 counted ones, the last
   too few to settle it). Changes a line agreed with T-7600 (T-7600-joint.md section 6); T-7600 was told it may change.
3. Big cities stay under real after both: Tokyo 35% of Japan's trips abroad with regional income (real about 45%, people about 30%),
   Mexico City 8 to 10% (17% of people). Cause: one border number scales a pair's nearby and faraway trips together, so the
   real total fills up near the border. A border number of its own for nearby and for faraway might fix it; not tested, and it
   is one more thing in the model. My leaning: accept it, say so to her.
4. Each holiday place's share of visitors from abroad: I draft the list (top 50 or so) once T-7600 sends the final rooms rule.
5. The multiplier, last.
Told to her as staying wrong: India to Bangladesh about 45,000 a day against a real 3,800 (nearby trips over a crowded border).

**The last run, done 12-24, 22:10 (new session): `cand`** = pot 2.5 x W + draw by people x income + regional income on the leaving side.
Dry, nothing written to the pipeline. Whole output: `artifacts/trainworld/scratch/t6730-plan/r14/report.md`, "The candidate". Rerun with
`start_head.py calc8.py` in that folder (it reads the committed market rows; a rebuild in progress breaks `start.py`). Keep the `.npz` files, `calc3.py` to
`calc5.py`, `rows_head.json` and `scratch/t7600/s2/income2/place_income.csv` (none is in git).
- World at x1.2: 15.43M a day (today 19.40M, targets 10.47M; the landed fit 16.02M). Pot at 2 x W 15.10M, at 3 x W 15.77M: its size hardly moves the total.
- Per person per year, today / real / cand: Netherlands 12.5 / 4.7 / 7.1, France 6.5 / 1.7 / 2.9, Britain 3.0 / 3.4 / 4.4, US 0.92 / 0.91 / 1.34, Japan
  1.87 / 0.47 / 0.82, China 0.09 / 0.21 / 0.31, India 0.03 / 0.04 / 0.09, Egypt 1.34 / 0.15 / 0.26, Norway 3.5 / 7.4 / 9.3, New Zealand 1.1 / 1.9 / 2.5.
- Real beats the whole of no border only in Iceland (1.17) and Macau (1.12), so Norway and New Zealand are mended.
- Big cities, share of the country's trips abroad: Tokyo 36% (people 31.5%), Paris 16% (18.8%), London 28% (21.7%), New York 7.6% (6.7%), Mexico City
  11.5% (17.2%), Bangkok 22% (27.4%). Tokyo to Korea 9,524 a day (today 44,763; the landed fit 14,656).
- India to Bangladesh 48,427 (real 3,796), Japan to China 69,604 (14,995), China to India 44,071 (1,859), US to Canada 190,131 (108,947).
- **The day-trip multiple has to follow the model**: held at the old mix, US to Mexico's own overnight trips come out 25% over the count, Germany to Austria's 9%.

**Next step.** The table was put to her 12-24 night with open points 1 and 2 as one question ("ok to go with this version?") and point 3 stated as
staying wrong. No answer yet. After her yes: rewrite T-6730-plan.md (yardstick, density, distance, regional income, landings A3, B, C, D, F, G as in
T-7600-joint.md; E and everything for "elsewhere" gone), have it checked, send T-7600 what changed (draw by people x income: joint file section 6).

**She asked where 2.5 comes from (12-24 night).** It was a hand pick: only 2, 2.5 and 3 had been tried. Seven sizes since (r14/nb9.py, nb9.txt, with
the candidate's other two rules): Norway's real trips fit under no border from about 1.6 x W, New Zealand's and Britain's from 1.25; Iceland needs about
3, Macau more than 3. Totals at x1.2: 14.78M at 1.5, 15.10M at 2, 15.43M at 2.5, 15.77M at 3. No count of no-border trips exists to fit it to. My
recommendation is now **2 x W**: the smallest round size that works for all but Iceland and Macau, and nearest domestic. Awaiting her answer.

**Then she questioned the bigger pot itself (12-24 night):** "can't we just have international border multiplieres go above 1.0x? then norway can get a
2.5x or something?" and "im wondering if we need "pots" at all for abroad. i thought we were just applying multipliers per country pair." She is right:
numbers over 1 are needed at every size (41% of trips at 1 x W, 29% at 2, 25% at 2.5), so "real must fit under no border" was no reason for a bigger pot.
**My recommendation is now 1 x W: the domestic rule over the whole world, its own size, times one number a pair; no number of its own for abroad.** It
replaces the 2 x W and 2.5 x W recommendations here. Her answer is awaited, on this and on richer countries drawing more visitors.
- 1 x W against 2 x W (r14/one10.txt): 14.49M against 15.10M a day; Norway 8.9 / 9.1, Japan 0.66 / 0.77; Mexico City 7.4% / 10.5% of Mexico's trips abroad,
  Tokyo 35.1% / 36.1%; Tokyo to Korea 5,341 / 8,345. Norway to Spain's number is 14 at 1 x W, Norway to Sweden's 0.87.
- Without pots (r14/nopot11.txt; no division by the place's own world sum, same no-border total). Faraway only: nearly the same everywhere (14.48M), but
  Tokyo 29.8%, Mexico City 4.5%. Nearby too: dense borders grow: Netherlands 6.9 to 9.0 a person (real 4.7), China to Hong Kong 320,000 to 426,000
  (real 240,000), Germany to Netherlands 130,000 to 179,000 (real 85,000). So the pots stay as part of the shared rule, mostly for nearby trips.
- If she wants it simpler still: the faraway sum could go for one world number, at the cost of the two city shares above.

**For the rewrite, from the T-7600 session (12-24 night, after its plan check; details T-7600-joint.md section 4, T-7600-plan.md landing B and "Order
around the switch"):** its landing B gives all four numbers of a place (leaving and arriving, nearby and faraway) for a domestic or an abroad pair, so F
changes only the answers abroad and visitors need no pass of their own (85 min). The four switches (domestic, income by region, visitors, F) are ONE
landing, with rows, refits and the border fit done in the tree before it. F's proof "domestic equal to the digit" needs a domestic side in cmp_rows.py,
which that session writes. The rooms rule is still open with her: hold the list of visitor shares until it sends her answer.

**Loose end closed:** T-6846's task says not to build the old visitors rule; it is planned in the T-7600 session.

## (12-23, late evening, and earlier on 12-24)

For whoever picks this up. Her calls are the table at the top of T-6730.md, with her words; the plan is T-6730-plan.md;
its third check is T-6730-check.md (pass with fixes, fixes made). This file is only the state.

## Wanted again: one update with domestic and holiday places (12-24, late)
Relayed by the T-7600 session (her words at the top of T-6730.md). This replaces "on hold" below: the design is to be finished
with her and built; domestic, trips abroad and holiday places switch on together. What I sent T-7600 for the joint order (my
view, not her word):
- **Landings that move no trip** (may go to master when ready): A1, A2 (in); a new fit landing for her design calls (density,
  distance, the yardstick; pipeline only, the game reads none of it); B (the sim accepts the two world sums, unread); C (the
  pipeline writes them, the fit counts from the rows; the pass writes new arrays beside the old ones); D (sandbox values above 1).
  **Switches:** F, and the visitors switch. **After:** G.
- **E is not built twice:** T-7600's landing B adds the same "which side is this pair on" helper; it should return both rates
  (nearby and faraway). At a joint switch the faraway rate abroad needs no second field: domestic stops reading `t` and abroad's
  moves to the world sum in the same step. Only the nearby rate needs two (`g` on today's sum for domestic, `g_ab` on the world sum).
- **Dropped from B, C, F:** `zone_ag`, `zone_at`, `--abroad`, `dep`, `place_elsewhere_split`, `country_parts.py` ("elsewhere"
  goes in T-7600's landing 0). **G keeps** the four border numbers in `longhaul.json` and `market_zones.Field` (domestic's
  nearby share reads them); only the registry rule and the game lose them.
- **One data pass** (2.5 to 3 h of machine time) serves the world sums and visitors if it runs after the visitors layer and her
  design calls exist, since both world sums depend on them (visitors inside the sum, density averaged, the distance power).
- **Still hers, in order:** (1) what "no borders" means now that country levels are gone; my leaning: the domestic rules with
  the whole world as one country (numbers being run, r14 "World as one country"); this replaces the two-world-numbers question.
  (2) density abroad as domestic (none leaving, 0.75 arriving, shared inside the destination country): taken as hers, a confirm.
  (3) faraway distance abroad as strong as domestic (1.4 against 0.703): the counts are country to country, so they can only
  say whether border numbers still trend with distance; in the same run. (4) visitors' share from abroad per place (a draft
  list from me). (5) the multiplier, last. Not in this update unless she says: everyday trips over borders (T-7559).

## On hold, and not final (12-23, about 23:05)
Relayed by world data orch 22 (which now runs world data), not said to this session: "none of the new long trips stuff is
finalized, we aren't looking at that yet. just go ahead with resolving with no cut when u can". So:
- Nothing after landing A2 gets built. A1 (T-7577) and A2 change no trips in the game; B to G wait for her.
- Nobody asks her to look at the trips abroad figures (the "Before and after" tab included) until she picks it up.
- Everything under "Settled" below is what she agreed in the 12-23 design talk; treat it as the standing draft she may
  reopen, not as a closed design. The plan's own text is unchanged.
- Owed to her when she comes back, not before: A2's real world total, expected about 1% above 15.89M (an estimate).
- Also for then (12-24, relayed by the T-7600 session; her words and the list are at the top of T-6730.md): three ways
  domestic and abroad would differ under T-7600's model, which she agreed should all be addressed. The one that moves
  this plan's figures is the density term at half strength abroad too: the fit is run again on it. T-7600 accepted my
  answers (abroad stays as today, the near level pinned, the open-area list kept). Open there: one nearby pot shared by
  domestic and abroad; if she takes it, nearby trips abroad stay on today's shared sum and landings B, C and F need a
  second look for the ground part.

## Agreed with her in the 12-23 design talk (see "On hold" above)
- How a pair's target is set: the ladder in the plan's "How a pair's target is set" (counts first, GTMD held to no border on
  neighbours, official counts in two kinds, the similar pair where GTMD lacks a direction or there is no figure, flights as
  a floor, Eurostat scaled up for children).
- The lift: a share of the gap to no border that rises mildly with the origin's income, 0.07527 x income^0.5, the world's
  total lift as a flat 5% gives.
- The multiplier: 1.2 ("ok idk i think we can do 1.2x multiple."). Long trips abroad come to 15.89M a day, 18% under
  today's 19.34M. Earlier she had said trips abroad shouldn't drop overall; she chose 1.2 with the table in front of her and
  was told it is one stored number, easy to move.
- The similar-pair rule scales by GTMD's own totals, with no UN Tourism file (its terms may not allow it in a public
  project): no new source to build, 0.8% of the world's plan. Files made from the UN file must not go anywhere public
  (r7_similar_all.csv, r7_region.json, the target_now column of r7_similar_gtmd.csv).
- Official counts: 35 in use after two like-for-like rounds, all but Iran to Iraq and Argentina to Paraguay read at source.

## Done
- The final run is the ninth pass: artifacts/trainworld/scratch/t6730-plan/r2_neigh9-final.txt, every pair in
  r2_final_pairs9.csv, its tests and counts in r2_rule2_test9.txt, what moved in r2_neigh9-moved.txt, made by r2_neigh.py
  (earlier passes kept as r2_neigh_pass1.py to _pass8.py).
- The plan follows it (fifth update) and has the third check's fixes.
- Supporting files in the same scratch folder: r10_official.json, r8_counts_verdict.md and r10_counts_verdict.md (official
  counts, checked for like against like), r9_lookups.md (the second look-ups), r7_noun.md (the similar-pair rule and its
  test), r2_income.md (income and the lift),
  r3_*.txt (ways tried and dropped), r4_hotspots.md and r6_counts_*.md (the look-ups), r2_sources.md.

## Next steps (the build, after 0.5.1; scheduling is the world data orchestrator's)
1. Landings A1, A2, C, G are the world data orchestrator's; B, D, E, F the trainworld orchestrator's. Trips in the game
   change only at F. An ack is due for the second normaliser and for income in the lift (complicating factors in demand).
2. Her look comes twice, both only once she has picked the design up again (see "On hold"): the twtrips "Before and
   after" tab that A2 rebuilds, and at F the top rows for five countries she picks.
3. T-7559 (everyday trips over borders) is the follow-on: its notes hold her idea (long plus everyday adds up to all
   visits), the join with this plan (the hold at all visits on 14 busy borders), and the faults found in how everyday trips
   over borders are added up.
4. T-7600 (domestic long trips) ties in through the origin's domestic level, which sets "no border". What holds is in the
   plan's "Simplest model", last bullet: A1 keeps today's four far numbers as the fit's own, F goes out in the same update
   as T-7600's change, and one world far number (about 2.25) is kept as a later tidy-up, not asked of her.
   The evening of 12-23, in order, so nobody repeats it:
   - T-7600's session asked what the level is; answered (the fit needs a level without the country's size in it).
   - It sent rough levels, 0.899 near and 1.1 far for every origin; the fit rerun gave 14.55M at x1.2 (-8.4%). It then
     withdrew them (a slip in its script).
   - It settled a home design with her that had no far level per unit of reach and a world near level of 0.90; I put two
     yardsticks to her (one world pair 0.90 / 2.4, or the four blends). She then withdrew the near part of that design
     ("shorter long trips are all spent at home" is not what she meant), so that question to her is moot as asked.
   - Words she asked for: "domestic" or "inside the country", and "trips abroad"; not "stay home" or "at home".
   - 12-24, evening: T-7600's second session reported the model she chose there (two pots; domestic trips compete only
     inside the country, nearby by reach and faraway by share of the country, one world number each; the per-country
     levels kR, kT go). It asked what that means for the fit. My answers, a view and not her word:
     - Abroad keeps today's stored sums and today's budget and weights, used for trips abroad only, so trips abroad and
       the fit's unit legs do not move (the fit uses today's rates times today's sum over the world sum, which is
       budget over the world sum). No new sum over foreign places only: a border factor would then cancel for every
       country, the Bangladesh fault everywhere. The world sum of this plan replaces today's at F, when she picks
       trips abroad up again.
     - The far level is already the fit's own (landed, 38a267d6b). If the rule's levels go, the near level is pinned
       the same way (0.856, open area 1.149, US 0.910, Japan 0.802) and the open-area list kept; figures then hold
       exactly. Two world numbers (near 0.90, far 2.4, run f24) give the same 15.89M and would match "nothing per
       country"; hers to choose when she comes back to trips abroad.
     - What assumes levels: border_fit.py's read of the rule's near level and open-area list, and its domestic legs in
       "today's legs"; in the unbuilt landings, the text "at home: today's rule, untouched", the border weight kept as
       the weight at home, E's helper and G's "a scenario is levels only". B, C, D, F do not.
   - 12-24, late: T-7600's session asked, at her request, how holiday places would work for trips abroad (its lean: a
     boost that multiplies a place's draw, same shape as the density boost, nearby and faraway). My answers, a view:
     - Her 12-17 calls already cover it and say "add", not "multiply" (T-6730.md "Her 12-17, on resorts"; this plan's
       "L2. Visitors"; T-6846): visitors added to a place's draw, nearby and faraway both, one count per place with a
       share from abroad. Asked that session to show her those words, since she may want something different now.
     - Inside the sharing, so it moves trips and adds none. Between two counted countries the total is the real count
       either way; holiday places decide where in the country the trips land. Border numbers into holiday countries
       fall after a refit; only uncounted pairs and the lift move in trips. Not measured.
     - Order: any, as long as the border fit is rerun in the same update as a change to the weights abroad. A rerun
       is not a second round of design. She had doubted the "tuning abroad twice" claim; I agree with her doubt.
   Reruns: scratch `r11_levels.py <tag> <near, or -1 to keep> <far>` then `r11_compare.py`, about 10 s each; output
   r11_compare.txt. The ninth pass's own files are untouched.

## Limits this session worked under
Edits and commits only to trainworld/notes/T-6730*.md and T-7559.md, by explicit path; no push. Scripts on one core in the
scratch folder. WebSearch for this session is nearly used up (about 150 of 200).
