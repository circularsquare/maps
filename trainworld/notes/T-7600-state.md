# T-7600 planning session: state

Session: "domestic long trips planning (T-7600)", started 2026-12-23 by the world data orchestrator
(local_f52f6ae6-68d2-4be7-983e-b2f839e341d1). Anita talks to it directly. Brief: the session's first message; rules:
docs/orchestrator/planning-session.md. Her calls: the table at the top of notes/T-7600.md. Findings: the same file,
"Planning session, 12-23".

## Where it stands (12-23, about 18:30)

- Point 1 done: the Tokyo pairs are measured right; Japan's real figure is 4.8 per 1,000 over 300 km (exact, MLIT's
  table), against the row's 7.2 and the game's 8.4.
- Her leans (calls table, 12-23 ~18:00): unsurveyed countries drop consistently (China near 5, India near 2.5); a
  level should not depend on trips abroad; crowding must not scale a country's total.
- Shown to her: the candidate "T x income x far share" with T = 12 (T-7600.md, "A candidate for what sets a
  country's total"), and that levels alone can't give China both its total and its big pairs.
- 12-23 ~18:40: she agreed the concept with a flat 1.2x. Open: the world number, the far share's form, where trips go inside a country.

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

- 12-23 ~19:45: go separate (home trips set by the country's own income and size, abroad by T-6730), small countries
  included? My recommendation is yes. If yes: extend the rule to 25-300 km, and agree the shared market pass and what
  "domestic level" means in T-6730's border formula with the trips abroad session (local_b36dd195-1aad-4e10-be88-3d83bdd9cd66).

## Running

The unsurveyed helper (India, Pakistan, Indonesia, Mexico, Brazil), started 12-23 ~18:45, report in
artifacts/trainworld/scratch/t7600/unsurveyed/report.md. The china and testset helpers are back (T-7600.md, "Helpers' figures").

## Limits to remember

- One core until about 21:00 on 12-23 (release 0.5.1 and its speed comparison); after that `python cores.py list` and ask
  the world data orchestrator before anything over one core.
- Write only in artifacts/trainworld/scratch/t7600/ and notes/T-7600*.md; commit those notes by explicit path; never push.
- Scripts (each under 2 minutes, one core, run from trainworld/ with ../venv/Scripts/python.exe): jp.py (Japan's pairs
  against MLIT), jp2.py (small pairs' room; the parts of each country's far trips, reads cnlong/rates.json and u.json),
  us.py (US pairs by distance), tilt.py (countries with the tourist tilt), jpnat.py (Japan from MLIT's table; run with -I and the csv path), geo.py (far shares). Outputs beside them as .txt and .json.
