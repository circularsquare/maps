# T-7600: hand-over to the next planning session (2026-12-24, 22:00)

Written because Anita is moving to her other Claude account. It replaces the first hand-over (same file, in git before this commit). You need no chat history: this file and what it names is all.
You own `notes/T-7600*.md`, the domestic design, the plan for holiday places, and the joint order. You build nothing. She talks to you directly.

## Read, in this order

1. `trainworld/CLAUDE.md`; her global CLAUDE.md on final messages; `docs/orchestrator/planning-session.md`.
2. This file.
3. `notes/T-7600-model.md`: the settled model on one page, the terms, the later steps. It wins over every other T-7600 file but the plan.
4. `notes/T-7600-joint.md`: one update for domestic, trips abroad, holiday places: what lands now, what is open, the switch days.
5. `notes/T-7600-plan.md`: the domestic build plan, checked four times.
6. The calls table at the top of `notes/T-7600.md`, the rows from 12-24. Later rows override earlier ones. The rest of that file is the record of measurements: use its headings.

## Where it stands

- **The design is settled**: "oh ok. yeah sure it's settled." (12-24 late). The model: a pot of trips sized by income and geography, then shared among places, bigger and closer first; domestic and abroad
  have separate pots. Nearby: a full pot x the share of the people around you who are in your country. Faraway: income x the share of the country far away, shared by people x density^0.75 x distance^-1.4 x
  today's resort boost. Income power 0.7. Nothing is set per country.
- **Released only together with trips abroad and holiday places** ("i want to have this, trips abroad, holiday places all integrated and released at once"), and updates and hotfixes go on meanwhile. No long branch.
- Handed to world data (orch 22), which filed the landings: T-7787 (A, being built since 12-24), T-7788 (0), T-7789 (B), T-7790 (C, **held** for the joint switch).
- Exact figures of the settled form: `s2/short/final2.json` and `final2.txt`, "split1.4" (today 1.96x off over 300 km, new 1.58x; 100-300 km 1.41x and 1.50x). They go stale when zone files change; the redo recipe is in final2.txt
  (changed since: Finland, Russia and Germany; new: Nepal and Bhutan).
- `T-7600-check.md` holds the five checks; the fifth (12-24 22:30) looked at landing B and the switch days, and its fixes are in the plan and the joint file. B can be briefed, at 85 minutes.
- T-6730 B and D are in the joint order but not filed as tasks: the trips abroad session or the trainworld orchestrator files them.

## Open, in the order to take it

1. **Holiday strength**: how many residents one overnight visitor is worth (visitors are added to a place's people, inside the sum). State at hand-over: `s2/tourists/strength.md` (a copy of the section in check.md, which `work/check.py` overwrites), scripts and outputs in
   `s2/tourists/work/beta*.py` and `.txt`. Candidate: one hotel room is worth about 100 residents for faraway trips (100 to 200 not settled), about 50 for nearby, and the density boost must not multiply visitors.
   **It clashes with a call of hers and has to go to her:** she agreed to "rooms without subtracting avg"; the test finds that adding every place's visitors only dilutes the big cities (New York - Chicago 32 to 18, New York - Miami 18 to 11
   thousand a day), and that only rooms ABOVE the country's usual number per resident move trips to holiday places without spoiling ordinary pairs. The zeros that put her off (Paris, Las Vegas) came from counting hotels; for Paris a zero means
   "no extra beyond its people and density", and Las Vegas gets plenty when rooms are counted. Show her holiday pairs both ways, in a small table.
   **No strength brings back Florida** (New York - Miami 17 to 16 of 58, Chicago - Orlando 1.1 to 1.3 of 9.5): its rooms are barely above average and trips fall steeply with distance. Hers to decide: one strength or two (nearby, faraway),
   whether "add" may mean only visitors above average, and whether holiday trips may fall more slowly with distance (against her wish for one shared curve). The map shows Brazil's missing half as zero; it should be striped as no data. New York - Miami is 58,000 a day counted, 14,000 in the settled model.
   **Both ways at one strength, 12-24 22:15** (`s3/both.py`, `both.txt`; 100 residents a room, faraway draw only, income by region in, thousand a day both ways; the old tables compared different strengths):
   none / every room / only rooms above the usual / counted: New York - Chicago 32.1 / 19.3 / 27.8 / 27.3; New York - Los Angeles 18.6 / 11.0 / 15.8 / 13.8; New York - Las Vegas 2.4 / 2.1 / 3.2 / 6.1;
   San Francisco - Las Vegas 6.3 / 8.1 / 9.8 / 13.3; New York - Orlando 6.1 / 5.2 / 7.2 / 28.0; New York - Miami 17.6 / 11.8 / 16.1 / 58.4; Tokyo - Okinawa 4.2 / 4.5 / 4.8 / 15.3. The scatter over all pairs is a little
   better with every room (US 2.02 against 2.07, Japan 1.93 against 1.97), holiday pairs against ordinary ones better with only the extra in the US (level 0.23 of 0.41, against 0.20 of 0.38), not in Japan (0.68 of 0.81, against 0.73 of 0.85).
   Extra people at that strength: Las Vegas 8.4M, Orlando 4.6M, Okinawa 3.0M, Paris 2.6M (not zero), Miami 2.5M, New York, Chicago, Los Angeles, Tokyo 0. **Answered 12-24 ~22:50: only the extra, plus a hand list of holiday places; "fine to build". The rule, the figures and what is left are in `T-7600-holidays.md`, which wins over this item.**
   Germany's `s2/short/final/DE.npz` is stale (74 places then, 73 now): `beta5`, `beta6` stop on it; `both.py` leaves its nearby part out.
2. **Holes in the hotel data**: Brazil outside the southeast (half the country), Syria, Jordan, Lebanon. A download: say the size and ask her.
3. **Country totals for visitors** that may be shipped: today's come from UN Tourism, whose terms may not allow it. Her idea: scale each country by a national figure; official hotel rooms x about 0.45 guests a room a day is the best lead (not China, India).
4. **Share of foreign visitors** for the top 50 or so holiday places: the trips abroad session drafts it once the rooms rule is final; she corrects it. Hurghada 95% is hers.
5. Then write the plan for holiday places (task T-6846, old section "L2" in `notes/T-6730-plan.md`), run the plan check, put its minutes in the joint file.
6. **Income by region** (after C, before release): tested, faraway makers only; about 25 Chinese cities need their own figure (Suzhou, Nanjing, Wuhan, Chengdu, Xi'an and others). `s2/income2/`.
7. Redraw `s2/all-trips.png` when figures change: `pic3.py`, `pic4.py`, `big.py` and `shot.sh` in `s2/` read final2.json.

## Said to her and not answered

- Check: the income map (`s2/income2/income.png`), any place that looks wrong. The tourist map (http://localhost:8800/tourists/) she has seen: "yeah it looks ok", with Brazil empty and St Louis too high.
- Nothing else waits on her here. The trips abroad session has its own questions open with her.

## Other sessions (this account; the new account's will have new ids)

- Trips abroad planning, T-6730: `notes/T-6730-state.md`. Settled with her 12-24: density, distance and income by region as domestic; one shared distance curve. Open there: the size of the faraway pot abroad, and whether a country draws as plain
  people or as people x income.
- World data orchestrator: `notes/handoff.md`, "World data" line. It owns the T-7787 to T-7790 tasks with the trainworld orchestrator.

## How to talk with her (learned here)

- Few words, plain ones. Things of the same sort in the same columns. A picture or a small table before prose. She redirected this session four times for too many words or tangled ideas.
- Her words for things are the terms table in `T-7600-model.md`: nearby, faraway, domestic, abroad, pot, density boost, attractions. Never "stay home", "knob", "per 1,000", "normalised".
- One worked example with a place she knows (Luxembourg, San Francisco, Hakone) does more than a rule.
- She finds real faults by asking simple questions ("does faraway domestic really not depend on distance at all?", "yeah i dont like how much these pairs drop"). Test them before defending the design.
- A lean is not a decision; "ok" to a question is not agreement to a plan. Write her words in the table.
- Fits are shown against real figures only. Nothing that is applied after the fits belongs in these plans, their figures or their questions (hers, 12-24; calls table in `T-7600.md`).
- In this kind of session, don't offer to hand over to a fresh one for length: "i'd rather keep all ur thoughts in one place tbh. pls dont bring it up again".

## Limits

Read anything. Write scripts and outputs only under `artifacts/trainworld/scratch/t7600/`. Edit and commit only `trainworld/notes/T-7600*.md`, by explicit path, never push. No code, no data, no TASKS.md, no handoff files, no freezes, no
solve runs. One core in all, helpers' scripts included: run them one at a time, at idle priority, and say so in a helper's brief. Over 2 cores: `python cores.py claim` first and size to what it grants (the orchestrator's ask, 12-24, after a check script slowed Rust builds). Web requests never carry her name, email or the project's name; a data file is downloaded only on her OK. OK so far: Finland's and Poland's tables, the regional GDP table, the World Bank income data with
its shapes, the US, British, Japanese and EU income tables: all fetched.

## Scratch map (`artifacts/trainworld/scratch/t7600/s2/`)

`short/` exact counts (report.md, final2.*, model runs); `share.py` the settled form at place level, `share_inc.py` with income, `share_pile.py` pile-ups; `powers.py`, `jpfit2.py`, `predict.py` the evidence for density and income; `research-a, -b, -c/`
real totals by country; `inventory/` what the build touches; `plancheck/report.md`; `tourists/`, `income2/`. `served.json` at the repo root has an uncommitted "tourists" entry from this session's helper: the map needs it.
