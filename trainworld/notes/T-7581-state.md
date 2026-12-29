# T-7581 planning session: where it stands (12-28: design agreed, most landings on master)

For a session picking this up without the chat. Read, in this order: this file; the table "Her calls" at the top of
notes/T-7581.md (every decision in her words, with dates); notes/T-7581-plan.md (the plan). The rest of
notes/T-7581.md is the working-out behind the numbers. The old chat is not needed.

## Now (12-28, rewritten about 11:30 by the session that took over after Anita's login switch at 11:09)
**Open with Anita** (each filed with `tools/asks.py`, by newmodes; close it there when she answers, with her words; never ask one again as new):
- (closed) a-2026-12-28-16, the money test on 8800: "money feels fine." The new prices, running costs and upkeep stay for 0.6.
- (closed) a-2026-12-28-20, the texts of the message an old game shows under 0.6 (T-7985): "yes all fine except, though i didnt realize metro lines cost more to run. is that really true? i thought the main tradeoff is like "Metro trains have faster acceleration but lower top speeds.""
- (closed) a-2026-12-28-39, Metro's running cost: "lets just mention the speed tradeoff. can keep metro running cost  as is". Metro stays $2.50 a car and rubber-tired metro $3.50; don't ask again. The offer's new text is in notes/T-7985-plan.md.
- (closed) a-2026-12-28-21 and -55, maglev: the gray between its tracks stays, and zoomed out its lines get a light gray middle (T-8180, notes/T-7581-maglev-line-plan.md). T-8181: cables straight between towers (notes/T-8181-plan.md).
- (closed) running costs go up $0.50 a car-km, all but maglev: notes/T-7581-running-costs.md, T-8182.
- Anita, 12-28: "we're nowhere near publishing... you dont have to worry about publishing." Leave publishing out of plans and messages to her.

**With the orchestrator** (its notes/handoff.md is the newer word on any of these)
- T-8002, the Modes window: built and reviewed, waits to land. She has seen the picture ("modes window looks fine"), and her "Scales with country's income" is in.
- T-7883 cable stage 4 (notes/T-7883-bar-plan.md), by Astra: T-7302, T-8106 and T-8115 are on master now; it still waits for t7249 (planned platforms) to be done with `protocolState.ts`. Starts with a picture of towers at clicks. Questions about the plan come here.
- After T-8002: T-8137 (monorail holds 130) and T-7985 (the message in old games; it also shares files with t3654). T-7985 is no longer held on her word: she answered on High speed lines 12-28 and the plan is rewritten and checked.
- T-8158 with T-8159, maglev's ramps (notes/T-8158-plan.md): coded, not reviewed. Its one failing test is settled in the plan, point 8 of "What changes": the test is right, `station_room` on master scales a ground length by the map's stretch. The fix is one line.
- T-8151, cable stage 5, is finished and in the 17:15 landing (12-28). Central Park: 35,570 rides a day as a bus, 37,217 as a cable car; the
  wait 120 to 19.6 s; about 920 riders an hour each way with 12 cabins; the middle stop turns some away in the evening.
- New from Anita's first cable cars (12-28), both need a task id and an outside check: notes/T-7581-cable-small-plan.md (default headways per mode, gauge, uneven
  riders, rings, raspberry; can start any time) and notes/T-7581-cable-end-plan.md (round station, wire loop; after T-8181).
- Order now: T-8180 (being built), T-8182 with T-8137 once T-8144 is on master, then T-8181. T-8152, the wiki (notes/T-7883-wiki-plan.md, file
  list ready), after T-8151 and T-8137, never beside T-8181 (both change CABLE_TRACK). T-8117, cable car texts, after T-8171.

**Changelog for 0.6** (12-28): the groups "new modes!" (c104) and "train, tram and ferry changes" (c095) are in changelog/next.json, by newmodes, 13 lines. T-7985 adds its own under c104. A number that changes before 0.6 changes its line too. Anita sees them with the whole changelog before the release.

**Next, in this order**
1. Answer what she or the orchestrator asks; judge cable pictures against the look in notes/T-7883-track-design.md before she sees them.
2. When T-8002 is on 8800, tell her the Modes window can be opened there. When T-7985 is built, look at its two screenshots.
3. When T-8158 is on 8800, tell her: maglev ramps use the room they have, and her piece by Fitler Square builds. Track already laid has to be drawn again for it.
4. Not planned yet, for later: a level at 6 m (landing 8, last before 0.6), real starts rebuilt (16), are the new modes ever worth building (18, after cable stage 5).
5. The orchestrator tells this session when T-8086 is in: domestic long trips rise by about a fifth. No measurement is run again for it (plan, "All six saves").

**Report to**: "trainworld orchestrator 11", local_0704de1e-5690-4050-9be8-4f618595b97e, or whoever has taken over (notes/handoff.md). An older "New modes planning (T-7581)" of 12-25 in the app's list is out of date.

## What this is
Anita's 12-23 ask: a long-term planning session for new modes (monorail, cable car, metro and commuter rail as
variants of the train, later rubber-tyred metro, intercity and maglev), a table of every mode's stats for us and for
players, and how a mode is picked. This session owns the design and the plan and builds nothing.

## Where it stands
- She agreed the design on 12-24 (plan, "Decided 12-24" A1 to A8, and "Hers, later on 12-24").
- The plan passed its check (three reads by a helper and one by the orchestrator: simplest, pass with fixes, all
  fixes folded in) and was handed to "trainworld orchestrator 23" on 12-24, which owns the landings from here.
- Filed so far: landing 1 = T-7691 (landed 12-24), landing 3 = T-7692, the rules switch (S) = T-7694, the rest in the
  table below. The income floor is T-7690 (the world data session's). The orchestrator files the rest in the plan's
  order.
- The rules switch is gone (T-7795, on master 12-28): the new rules are the only ones on master and 8800, and players get them with 0.6. "Hidden until 0.6" in the plan is history.
- 12-25: 0.6 also carries the long trips changes (notes/T-7600-joint.md), and upkeep by use is judged on trips after
  that switch: plan, "Judged on the new long trips", new landing 19. Rewritten 12-27 as T-8004; checked, fixes in.

## Open questions
1. Answered 12-27: with Modes and Advanced both gears in the track bar, hers: "good point. uh. maybe instead of a gear for new modes, lets use a gray plus."
   Modes becomes a gray plus, Advanced keeps its gear. With T-8001's builder.
2. Answered 12-27: "cable cars: ok", to both new track rules as asked (a-2026-12-27-13). T-7883 is free to be built.
3. Answered 12-28, "yes of course!": goal Track 4 gets two lines, "a cable car's cable would cross other track on the same level" and "a cable would branch, or join two cables that each have a line". The orchestrator puts them in GOALS.md.
4. (her idea, 12-27; "we can leave it as is for now i think": no task, don't ask again) Cars, and walking, slower on hills, so that cable cars get riders: notes/T-7581-hills.md.
5. Answered 12-28 (to the orchestrator): no. High speed lines are never converted or offered a change; old games get a notice for those whose stops are so close that an Intercity would be faster. Her words are in notes/T-7581.md and in T-7985's plan. Boarding 1 + 1 isn't needed.
6. Answered 12-28 (to the orchestrator): "new modes: yes upkeep seems fine." Every upkeep number stays, $10 a rider included.
7. Answered 12-28, "yes of course!": a cable costs US$10M a km, towers included.

One more thing she may still answer, asked 12-24 and not blocking: the tram curve is her 15 m; one
player wanted loops of about 14 m, which 15 does not quite allow (plan, under the ramp table).

Withdrawn by her on 12-24, for later thought: buses as fast as the car (`BUS_SHARE` 0.85 to 1.0). What it would
change is in the calls table.

Never finished: her sentence "also how are we gonna" (12-24) broke off; she was told to say if a question was in it.

## Weak spots a builder or a later session should know
- Guesses she accepted as a set, not measured: metro's 100 km/h and 160 (240) riders, intercity's 0.9 and 140 (210),
  the whole rubber-tyred row, maglev's acceleration, room and prices.
- Read by no check: the plan's edits after the third check (rubber-tyred running cost, tram stop prices by level,
  day-money display, boats, map looks, the BRT row, the tram curve paragraph) and the section "Hidden until 0.6".
  Each landing has its own plan and check, which is where these get read.
- Not worked out: upkeep by use for busways; turning time per mode (all stay as today).
- Every new icon and colour in the sheet is a placeholder except maglev's colour (hers: a slightly dark periwinkle).
- Nothing was run in the game by this session.

## Landings planned one by one (12-26, after 0.5.2 went out)
Anita on 0.6, through the orchestrator: "we can prob start on 0.6 stuff in full then". The orchestrator finishes T-7692 and T-7694 first; this session
brings each next landing with its plan, its check and its files.

| Task | What | State |
|---|---|---|
| T-7882, T-7887 | landing 9 run 1; one number for a level's height in the app | landed |
| T-7924 | monorail track drawn as a beam on pillars (landing 10, first part) | landed 12-26 (8f1d2e01f), pictures looked at and fine: artifacts/trainworld/review/monorail-beam.png |
| T-7883 | cable cars as track, 6 stages | stage 1 on master 12-27 (a2c502f43), the drawing 12-28 (a9364c9d2, notes/T-7883-draw-plan.md), which took stage 2 with it: towers are drawn, slow turns are dropped, the price waits for stage 4. Stage 4, the button, stations, prices and words: notes/T-7883-bar-plan.md (checked, ready); what it waits for is under "Now" |
| T-7930 | boats in the type table | on master 12-27 |
| T-7595 | landing 2, a tram's riders | landed 12-26 (a8bab86f3), under the next rules only |
| T-7929, T-7927, T-7928 | landing 4 in three parts, in that order: notes/T-7581-landing4-plan.md | all on master 12-27 |

T-7941 (pillars keep their place on the ground, notes/T-7941-plan.md) is being built.

### What waits on what (12-27)
Anita, 12-27: new modes work goes up a little in priority, "cuz it's the most sequential stuff we have". Every plan in the table is checked.

| Order | Task | Waits for | Builder can work beside |
|---|---|---|---|
| on master 12-27 | T-7979 monorail in the track bar, T-7980 its stations, T-7991 its cars, T-7983 upkeep by country, T-7981 the Modes window, T-7959 stored ramps, T-7982 shorter ramps, landing 4 whole (T-7929, T-7927, T-7928), T-7984 the picker in the line panel, T-7930 boats in the type table | | |
| measured 12-27 | T-7995 the new train numbers on two player saves (landing 6, notes/T-7995.md): against the next rules, typical save riders -2.2%, profit -2.7%; big save riders -3.9%, profit -9.0%, 9.6% over today. Anita, 12-27: "yeah just put them in", no yes needed for each balance number until all of it is in | | |
| on master 12-27 13:31 | T-8014 landing 7, the new Train and High speed numbers, those alone since its check (notes/T-8014-plan.md) | landed | T-7996, T-7985; not T-7998, T-7883 or T-7999 (`NEXT_TRAIN_TYPES`) |
| on master 12-27 | T-7996 station upkeep by riders (landing 14, second; notes/T-7996-plan.md) | landed (ec22f8201) | |
| on master 12-27 | T-8001 monorail as a mode of its own, with its box and the gray plus (landing 15 part 2, first half; notes/T-8001-plan.md) | | |
| on master 12-27 | T-7998 rubber-tyred metro (landing 11; notes/T-7998-plan.md) | landed (68319932f) | |
| on master 12-28 (a9364c9d2) | T-7883 cable cars drawn (notes/T-7883-draw-plan.md) | T-7302 landing 2 | T-7795; not T-7999 (same map files, cable first) |
| on master 12-27 | T-7997 track upkeep by trains (landing 14, last; notes/T-7997-plan.md), and since 12-27 the tram stop's price: $4M at ground, a fifth of a train station's above and below (that part not checked yet) | landed (d0cdb6ddb) | |
| on master 12-28 (7627d1571) | T-7795 the switch is gone: the new rules are the only ones, and ?channel=next means nothing any more (notes/T-7795-plan.md) | nothing (her "no" 12-27: no games at the "next" address to keep) | T-7883 drawing, T-8004; not T-7999, T-8002 |
| on master 12-28 (e62a8a77d) | T-7999 maglev (landing 12; notes/T-7999-plan.md). Look: a 35% gray fill between its two tracks, artifacts/trainworld/scratch/t7999/maglev3.png. On 8800 since 09:49 (6ef0f805b) | landed; she looks at it in the game | |
| built and reviewed 12-28, waits to land | T-8002 the figures in the Modes window (landing 15 part 2, second half; notes/T-8002-plan.md). Picture scratch/t8002/sheet-light.png, sent to Anita 12-28 with what differs from the sketch | nothing but its landing | |
| after T-8002 | T-8137 monorail holds 130 (195) riders a car, not a metro's 160 (240): plan A4 and its table, hers 12-24 ("monorail seems fine, should be higher than tram"). No landing had it; found 12-28 on T-8002's picture. `MONORAIL.riders_scale` 0.8125 in track/params.rs, the row in fleet_tests.rs, the generated table and wiki. notes/T-8137-plan.md | T-8002 | not T-7985 |
| dropped 12-27 | T-8005 free cars for old games. Hers: "it can just charge them money to be consistent", "they can go negative?" The rule is T-8016 | | |
| on master | T-8016 a game that opens short of cars buys them then, below zero if it must (notes/T-8016-plan.md) | landed | |
| closed 12-28, every number stays | T-8004 the balance for 0.6 (landing 19; the plan's "Judged on the new long trips"): runs B to E from one commit, D and E by an edit a line without T-7985. Its domestic long trips are a sixth low until T-8086: read counts against A as the plan says | nothing: all it waited for is on master, run A was made before the switch | |
| next for cable | stage 4: button, stations, prices, words (notes/T-7883-bar-plan.md, checked three times, ready; her yes 12-28 to goal Track 4's two lines and US$10M a km) | t7249 to be done with `protocolState.ts` | |
| later | cable stages 5 (T-8151) and 6 (T-8152), both planned, T-8117 cable car texts (the orchestrator's, after stage 4), real starts rebuilt (16), a level at 6 m (8, last before 0.6) | as in the plan's own table | |
| 6 | T-7985 an old game hears once what the train types mean for its lines: Train lines are offered Metro, High speed lines get a notice (landing 5's last part; notes/T-7985-plan.md, rewritten 12-28 on her answer) | T-8002 (stop-to-stop times) and t3654 (files); checked 12-28, fixes in; texts through Neon, sent to her 12-28 | not T-8137 (generated file) |

One builder at a time fits on the upkeep pair; the measurement runs beside it.
Then: landing 10's second part (monorail in the bar) from landing B of notes/T-4486-plan.md, with `nextRules()` (T-7979, T-7980), landing 15's first part (T-7981), landing 5 (T-7984), landing 14's first of three (T-7983); cable car stages 2 to 6 after T-7883. Landing 9 run 2 is almost empty: the Build tab already has bus and ferry icons, only an icon a size is left.
Dropped: "upkeep worked out in one place". The app already does that.

Anita, 12-26: "we should maybe run simplification passes for new modes plans to make sure we're not introducing big new schemes where we would be better off reusing existing ones."
Every plan's own check asks for the simplest model; the pass across all of them together started 12-26.

## Next step
What is left is under "Now" at the top. All seven questions above are answered (12-28). If she comes back with a change: put her words in the calls table at the top of notes/T-7581.md, then
change the plan, rebuild the sheet if a figure moved, commit by explicit path, and tell the trainworld orchestrator
when a landing changes. Landing 6 (the measurement on two player saves) brings figures back to her before landing 7's
numbers go in; that yes is hers and goes through the orchestrator.

## Files
- The sheet she looks at: artifacts/trainworld/scratch/t7581/modes-sheet.png (dark: modes-sheet-dark.png), built by
  modes_sheet.py beside it, which also writes modes-sheet.html and modes-sheet.txt (every figure in the plan is in the
  .txt). Screenshots are taken with headless Chrome on its own `--user-data-dir`, window 1200 x 2790.
- maglev.py (high speed and maglev figures), country_factor.py (country price factors), map-looks.html and .png (how
  the new track kinds look), vehicles-sketch.png (the Money tab's list, passed to the orchestrator), check/ (the three
  plan checks), survey/findings.md (the code survey), ferry/ferry-acceleration.md (boat research), all in the same
  folder. None of this is in git.
- The orchestrator's own check: notes/T-7581-check3.md.

## Working with her
12-28: no question cards; questions in plain text under "For you", each once. Track is "track", never "street". No em dashes to her. Pictures as a real file with its full path, and sent. Messages stand on their own.
She was sick on 12-24 with little attention to spare: short messages. Never end a turn on "next I'll do X": do it in
the same turn; a turn ends when what is left waits on her. Every number told to her is in the sheet; a guess is called
a guess; her leaning is not a decision; nothing is asked twice; rail facts are never put to her to confirm.

## Limits this session works under
Since 12-27 also: the plan notes of its own tasks (T-7883, T-7985, T-7999, T-8002 and the like; `-check.md` files are the orchestrator's), and asks through `tools/asks.py add` and `answer` with `--by newmodes`. A commit goes through `node trainworld/checks/agent-tree.mjs commit -m "..." -- <paths>` from the maps root. `asks.json` and its log are the orchestrator's to commit. Before a plan is handed over: one `## Production files` block, strings listed for her, tests, budget row, done when.
Edits and commits only trainworld/notes/T-7581*.md, by explicit path, one plain sentence a commit, no push. Scripts on
one core in the scratch folder. No code, data, TASKS.md, handoff or .claude edits, no messages to players, no heavy
runs. Demand questions go to the world data session ("world data orch 22" on 12-24), not to her. Web requests never
carry her name, email or the project. WebSearch: 38 of 200 used in this session (a new session starts its own count).

12-26, evening: the simplification pass is done (notes/T-7581-simplify.md). T-7595 and landing 4 passed their second check and start after T-7692 and T-7694, in the order T-7595, T-7929, T-7927, T-7928.
T-7694, the rules switch, landed 12-26 (3d783e9bc): the next rules are behind ?channel=next, with saves of their own, on 8800 since that evening.
