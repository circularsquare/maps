# T-7600 planning session: state

Session: "domestic long trips planning (T-7600)", started 2026-12-23 by the world data orchestrator
(local_f52f6ae6-68d2-4be7-983e-b2f839e341d1). Anita talks to it directly. Brief: the session's first message; rules:
docs/orchestrator/planning-session.md. Her calls: the table at the top of notes/T-7600.md. Findings: the same file,
"Planning session, 12-23".

## Where it stands (12-23, about 17:45)

- Read: CLAUDE.md, planning-session.md, T-7600.md, regional.md 5.1, T-6732-plan.md, T-3254-national.md and -pairs.md,
  T-6742.md, T-5960-level-plan.md, T-6716.md, T-6754.md (top), T-1508.md, longtrip_fit.py, DECISIONS.md's long-trip lines.
- Point 1 (are the measurements right): done as far as it goes without a download. The Tokyo pairs are measured right;
  Japan's far level looks about 1.6x too high. Open: MLIT's prefecture table for the exact national figure (needs her OK).
- First table shown to her 12-23: countries (game against real, at full income too) and pairs. Waiting on her reaction.
- Nothing decided. Her three 12-23 messages are in the calls table.

## Next, in order

1. Her answers to the first table's questions (below).
2. Point 3: real figures for China, Turkey, Russia, India, Pakistan, Indonesia, Mexico, Brazil, car travel included.
   Leads: research/long-trips-by-income.md (India NSS, Brazil PNAD Turismo, Thailand, South Africa, Turkey's household
   tourism survey); China's holiday "cross-regional flows" (Ministry of Transport, with self-drive); research/intercity-pair-counts.md
   (India DGCA air pairs, Brazil ANTT bus tickets). Helpers are allowed; no name, email or project name in requests;
   no data downloads without her OK.
3. Point 2: what a country's level should mean. Candidate to put to her, not decided: the level is stated on the result
   (domestic trips over 300 km a resident at full income), so it doesn't depend on how many trips the rule sends abroad
   or on crowding; small countries need a geography term or a "never raised" rule. The orchestrator's cap is one form of it.
4. Point 4: the split between pairs inside a country (China: Beijing's pairs low against Shanghai's southern pairs).
5. Point 5: fit with T-6742 (purposes) and T-6730 (trips abroad holds trips at home unchanged).
6. Plan in notes/T-7600-plan.md, plan check (docs/orchestrator/plan-check.md), landings with owner, order, minutes;
   then message the world data orchestrator.

## Asked of her 12-23, unanswered

- OK to download MLIT's 2015 prefecture table from e-Stat (147 KB, open)?
- For a country with no survey: as many trips over 300 km a person, at its income, as the surveyed countries, or more?
- Are the seven US/Japan-tied features the ones she meant, and which bother her most?

## Limits to remember

- One core until about 21:00 on 12-23 (release 0.5.1 and its speed comparison); after that `python cores.py list` and ask
  the world data orchestrator before anything over one core.
- Write only in artifacts/trainworld/scratch/t7600/ and notes/T-7600*.md; commit those notes by explicit path; never push.
- Scripts (each under 2 minutes, one core, run from trainworld/ with ../venv/Scripts/python.exe): jp.py (Japan's pairs
  against MLIT), jp2.py (small pairs' room; the parts of each country's far trips, reads cnlong/rates.json and u.json),
  us.py (US pairs by distance), tilt.py (countries with the tourist tilt). Outputs beside them as .txt and .json.
