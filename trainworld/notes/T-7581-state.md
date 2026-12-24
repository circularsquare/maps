# T-7581 planning session: where it stands (12-24, plan checked twice and handed to the orchestrator)

For whoever picks this up. Her calls are the table at the top of notes/T-7581.md, with her words. The plan is
notes/T-7581-plan.md (third draft, 12-24): she agreed the design, and two read-only checks are in
artifacts/trainworld/scratch/t7581/check/ (the third, 12-24: simplest, PASS WITH FIXES, its fixes in the plan).
This file is only the state.
The sections below are a log, oldest first; "Next" is current.

## Done
- Read: the 11-27 design (notes/T-4334.md), the monorail plans and landings (T-4335, T-4483 to T-4485, T-7299), the
  decisions, goals, her list, the wiki pages and the code for every mode's numbers.
- Settled from the record: monorail crosses other track flat (her 12-20, built); monorail runs from ground up at any
  level, not only to +3; the sim side of monorail is in, no tool; the mode gear exists and is switched off.
- The first table, today's modes from the code and first guesses for metro, rubber-tyred metro and commuter rail:
  notes/T-7581.md "The table, first version". Shown to her 12-23.
- Her 12-23 direction after the session started (in the calls table): trains stay about as they are; metro and commuter
  rail get trade-offs that make them slightly better in some cases, taken from the good end of real; rubber-tyred metro
  is on the list; upkeep that grows with trains run and riders is to be discussed here.

## Waiting on her
- Her reaction to the table. Three questions were put to her: whether "train" stays as it is and counts as the commuter
  train (with metro below and maybe intercity above) or becomes the intercity train; how big the metro's edge should be;
  whether rubber-tyred metro is its own mode.
- Also from her 12-23: normal, metro and commuter run on the same track and a line switches between them easily, so
  train stats need not stay close to today's. An intercity guess row was added to the table after her question.

- Second round, 12-23: rubber-tyred metro is its own mode on its own track like monorail (decided); every train mode
  keeps one car length (decided). She asked whether train's room should come down a little; shown real 160 km/h trains
  (about 145 riders per 20 m in London against the game's 160) and asked: 160 kept, or about 145.

- Third round, 12-23: train drops to 150 rated and 225 crush; train is the commuter train with metro below and
  intercity above (both hers). Shown: the fastest mode at each stop spacing (metro to 3.1 km, train to 14.4 km,
  intercity beyond, on train track) and a proposal for one acceleration number per mode. Asked: is one number fine;
  are 3 km and 14 km the break-evens she wants; may intercity run 200 km/h on train track; does high speed keep 160
  riders a car.

- Fourth round, 12-23: one acceleration number agreed. Intercity at 160 km/h is her leaning; she asked what real
  intercity trains' advantage is. Answered: seats and fares, not speed; three options put to her (comfort 0.9, cheaper
  running, or no intercity mode). High speed dropping to 150 with the train is her leaning. The metro guess (3.1 km
  break-even) was not objected to: "people are mostly gonna be building metros then. which is fine."

- Fifth round, 12-23: high speed drops to 140 / 210 (hers). No comfort rule; no train but high speed over 160 (hers).
  She asked whether dropping the train to 140 km/h is bad. Answered: city lines lose nothing, long gaps up to 13%, and
  the high-speed train on train track (160 today) then is the intercity train with no new mode. Asked: train at 140,
  and intercity as the high-speed train.

- Sixth round, 12-23: intercity is an explicit mode (hers); train at 140 km/h (hers). She asked whether everything is
  being nerfed. Answered with the table "the change against today's train": close stops faster, the rest 2 to 6%
  slower and 6 to 12% less room. Asked: is that acceptable, or pay long lines back in running cost.

- Seventh round, 12-23: she wants high-speed stops to cost a lot more and realistic stop times. Shown: real stop times
  and a proposal (metro 30 s, train 40 s, intercity 90 s, high speed 120 s with acceleration 0.7), with the milder set
  beside it. Asked: which set, and high speed's acceleration.

- Eighth round, 12-23: her pick is metro 25 s, train 30 s, intercity 60 s, high speed 90 s, and high speed's
  acceleration 0.8. Shown what that gives (section "Her pick" in T-7581.md): a high-speed stop costs 254 s against 162
  today; high speed is ahead of the train from 11.65 km between stops. Next from me: upkeep by use.

- Ninth round, 12-23: upkeep by use put to her (section "Upkeep by use" in T-7581.md): track $15k a km + $50 a train,
  station $10k + $10 a rider, two made-up lines. My leaning: stations by riders yes, track as a number change. Asked:
  stations by riders or not, and whether track gets a rule or only lower numbers. She also asked how to keep this
  session from ending a turn with work left ("it looks like you ended again"); the rule below is the answer.

## Next
1. Handed to "trainworld orchestrator 23" on 12-24 (it filed landings 1 and 3 as T-7691 and T-7692, landing 2 is T-7595,
   and recorded her goals answer as a-2026-12-24-43): the final report, the Money tab's Vehicles list (hers: out of this
   session's scope), the rule for old games short of cars (hers: the orchestrator's), her answer for GOALS.md Track 4
   and Track 9 to record.
2. Answered 12-24: a bus station stays at $2M; the rider and train parts of upkeep follow a country's running-cost
   factor. Nothing waits for her.
3. This session's context is very long (over 500k tokens on 12-24): a new session picking this up reads this file,
   the plan and the calls table, not the transcript.
4. Still guesses she accepted as a set: metro's 100 km/h and 160 (240), intercity's 0.9 and 140 (210), the
   rubber-tyred row, maglev's acceleration, room and prices. Not worked out: upkeep by use for busways; a second pass
   on the icons (all new ones are placeholders).
5. The sheet: artifacts/trainworld/scratch/t7581/modes_sheet.py builds modes-sheet.html, .txt and both screenshots;
   maglev.py has the high-speed and maglev figures. Demand questions go to "world data orch 22".
6. If she comes back here: her calls go in the table at the top of T-7581.md in her words, then into the plan.

## Files
- artifacts/trainworld/scratch/t7581/stops.py and stops.txt: what a stop costs and average speeds, from the rules.

- Same turn, after upkeep: the second table with every mode (T-7581.md "The second table"), which showed the metro
  needs a 10-car cap and no new spacing rule, and that monorail's car holds more than the new train's; three sketches
  of picking a mode (artifacts/trainworld/scratch/t7581/mockup-modes.png; leaning B with C's table behind it); one
  pool of cars for metro, train and intercity so switching is free. Six questions are with her (Open item 1).
  WebSearch: 38 of 200 used (9 on maglev, 14 by the ferry helper, 12-24).
- 12-23: a read-only helper read what the new modes touch in the code (per-train numbers, saves, real networks, demand,
  drawing, pickers, translations): artifacts/trainworld/scratch/t7581/survey/findings.md. Six claims checked; summary,
  faults found and a suggested order of landings are in T-7581.md "What the new modes touch in the code". Seven
  questions are with her; everything left waits on them.
- 12-24: she is sick and has little attention to spare: keep messages short. She asked for one player-facing table of
  every value in the game's look, coloured by how good each value is: artifacts/trainworld/scratch/t7581/modes_sheet.py
  builds modes-sheet.html, .txt and the screenshots (T-7581.md "The modes sheet sketch"). On the three picker sketches
  she said: an icon button per enabled mode as today, never only the picked one, and she is hesitant to move the
  picker from the bar over the map into the side panel. So sketch B is out; the redrawn picker is under the sheet.
  New questions with her: where metro, train and intercity are picked; whether the sheet is what she wanted.

## When a turn ends (her 12-23)
Never end on "next from me is X": do X. After answering her, go on in the same turn to the first item under "Open, in
order" in T-7581.md that does not wait on her. Questions she can answer meanwhile go to her in a message as soon as
they are ready, and the closing message repeats them with everything else. A turn ends when what is left waits on her.

## Limits this session works under
Edits and commits only trainworld/notes/T-7581*.md, by explicit path; no push. Scripts on one core in the scratch
folder. No code, data, TASKS.md, handoff or .claude edits. Demand questions go to the session "world data orch 0", not
to her. WebSearch: 12 of 200 used.
