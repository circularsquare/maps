# T-7600 planning session: state

Session: "domestic long trips planning (T-7600)", started 2026-12-23 by the world data orchestrator
(local_f52f6ae6-68d2-4be7-983e-b2f839e341d1). Anita talks to it directly. Brief: the session's first message; rules:
docs/orchestrator/planning-session.md. Her calls: the table at the top of notes/T-7600.md. Findings: the same file,
"Planning session, 12-23".

## Where it stands (12-23, about 17:15)

- Point 1 done: the Tokyo pairs are measured right; Japan's real figure is 4.8 per 1,000 over 300 km (exact, MLIT's
  table), against the row's 7.2 and the game's 8.4.
- Her leans (calls table, 12-23 ~17:10): unsurveyed countries drop consistently (China near 5, India near 2.5); a
  level should not depend on trips abroad; crowding must not scale a country's total.
- Shown to her: the candidate "T x income x far share" with T = 12 (T-7600.md, "A candidate for what sets a
  country's total"), and that levels alone can't give China both its total and its big pairs.
- 12-23 ~17:20: she agreed the concept with a flat 1.2x. Open: the world number, the far share's form, where trips go inside a country.

## Next, in order

1. Her answers (below).
2. Point 4, where trips go inside a country: China first (the near kind's 300-700 km trips against the trunk pairs),
   then Russia and Turkey. What real China does by distance band: rail by distance, air, the holiday flow counts.
3. Point 3: real figures for China, Turkey, Russia, India, Pakistan, Indonesia, Mexico, Brazil with Japan's 13% car
   share in mind. Leads: research/long-trips-by-income.md, research/intercity-pair-counts.md. Helpers allowed; no name,
   email or project name in requests; no further downloads without her OK.
4. Test the candidate on more countries with a figure (Germany, Spain, Britain, Australia's pairs, Korea) and fix the
   far share for countries whose cities are very far apart.
5. Point 5: T-6742 (purposes), T-6730 (trips abroad holds trips at home unchanged; setting totals directly keeps that).
6. Plan in notes/T-7600-plan.md, plan check, landings with owner, order, minutes; then message the orchestrator.

## Asked of her, unanswered

Nothing. 12-23 ~17:40: "yes lets go separate"; Jeju probably needs a resort boost.

## Running and waiting

- All four helpers are back (china/, testset/, unsurveyed/, small/). Was: unsurveyed/ (India, Pakistan, Indonesia, Mexico, Brazil) and small/ (small countries' home trips of 25-50,
  50-100, 100-300 km; Switzerland's trips abroad), each ending in report.md under artifacts/trainworld/scratch/t7600/.
  About 150 of the session's 200 web searches are used; small/ was given 30.
- The trips abroad session answered 12-23 ~18:05 (T-7600.md "Point 5: the trips abroad session's answers"). Owed to it and to the
  orchestrator: the sums T-7600 wants stored in T-6730's landing C pass, named before C is briefed; candidate levels per
  country when they exist (its script reruns in a minute).
- Asked of her 12-23 ~17:55: the interim dampening (eight countries at far level 1.2), and ship-and-follow or slip.

## The design so far (agreed in concept; numbers and forms open)

1. Separate: home trips never depend on what is abroad. Home-only sharing-out.
2. A country's home total is set directly. Over 300 km: world number x income factor x far share, with her flat 1.2x
   (14.4 in all). Misses to fix: Canada and Russia (too high), Korea (Jeju).
3. 25-300 km: first test done (T-7600.md "First test of separate sharing"): home-only sharing with one world level
   works for most; open is a small stay-home constant (Ireland, Austria, Singapore against Germany, Britain). Next: the
   same test at zone level, the 25-100 km band with the local layer counted in, and Europe's far level under the rule.
4. Crowding and density only move trips inside a country.
5. Where trips go inside a country: a little more on trunk pairs (China: Beijing's pairs), a general rule for holiday
   places with published visitors (Jeju, Florida, Gold Coast).
6. Japan and the US follow the same rule (Japan's row was 1.5x high).

## Limits to remember

- One core until about 21:00 on 12-23 (release 0.5.1 and its speed comparison); after that `python cores.py list` and ask
  the world data orchestrator before anything over one core.
- Write only in artifacts/trainworld/scratch/t7600/ and notes/T-7600*.md; commit those notes by explicit path; never push.
- Scripts (each under 2 minutes, one core, run from trainworld/ with ../venv/Scripts/python.exe): jp.py (Japan's pairs
  against MLIT), jp2.py (small pairs' room; the parts of each country's far trips, reads cnlong/rates.json and u.json),
  us.py (US pairs by distance), tilt.py (countries with the tourist tilt), jpnat.py (Japan from MLIT's table; run with -I and the csv path), geo.py (far shares). Outputs beside them as .txt and .json.

## The interim dampening, who does what (12-23 ~18:15, from the world data orchestrator)

- If she says yes: pass her exact words and the final list of pairs to the world data orchestrator at once
  (local_f52f6ae6-68d2-4be7-983e-b2f839e341d1). It builds, not this session. List as recommended: CN, IN, ID, PK, BD,
  EG, PH [0.856, 1.2]; JP [0.802, 1.2].
- Its read of the code: longhaul.json, `market_zones.py --rows` (every row), the corridor file, a new freeze. No zone files. Not run.
- The release is the trainworld orchestrator's; whether a new freeze fits tonight is not known. Promise her nothing on timing.
- It pins today's levels for the trips abroad fit, so the dampening moves only trips at home.

## 12-23 ~18:40

- Her conditional yes on the dampening and her words on abroad are in the calls table and were sent to the world data
  orchestrator (with the final list) and the trips abroad session.
- Running: the double check (a fresh Opus reviewer, output in artifacts/trainworld/scratch/t7600/check/). When it
  reports: send its verdict to the orchestrator at once (it builds; it must not land before the verdict), then tell her.
- Landing order she set: T-7600's real change and the trips abroad fit land together in one later update, the abroad
  fit run on T-7600's size-free levels.

## 12-23 ~19:00

- The dampening is decided and handed over: adjusted list with the world data orchestrator, her words passed on. This
  session has nothing more to do on it unless the orchestrator asks. Timing against tonight's release: the orchestrators'.
- Back to the design. Next: the near kind's home-only test at zone level and with the 25-100 km band; the far share's
  misses (Canada, Russia, Korea); candidate size-free levels per country for the trips abroad session; then the plan.
- Her "idrc about smoothness" (12-23) means the plan need not keep T-6732's 0.25 turn limit as a gate.
