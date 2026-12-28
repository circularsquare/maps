# T-7581 planning session: where it stands (12-26: design agreed, landings being planned and built)

For a session picking this up without the chat. Read, in this order: this file; the table "Her calls" at the top of
notes/T-7581.md (every decision in her words, with dates); notes/T-7581-plan.md (the plan). The rest of
notes/T-7581.md is the working-out behind the numbers. The old chat is not needed.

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
- Everything that changes a number is behind a rules switch (plan, "Hidden until 0.6"). **The switch goes early**, hers 12-27 19:26: "also i think we maybe dont need to hold 0.6 stuff behind a flag. since we dont plan on publishing another minor update before 0.6 i think." Plan: notes/T-7795-plan.md, after T-7883 and before T-7999; then the new rules are the only ones on master and 8800.
- 12-25: 0.6 also carries the long trips changes (notes/T-7600-joint.md), and upkeep by use is judged on trips after
  that switch: plan, "Judged on the new long trips", new landing 19. Rewritten 12-27 as T-8004; checked, fixes in.

## Open questions
1. Answered 12-27: with Modes and Advanced both gears in the track bar, hers: "good point. uh. maybe instead of a gear for new modes, lets use a gray plus."
   Modes becomes a gray plus, Advanced keeps its gear. With T-8001's builder.
2. Answered 12-27: "cable cars: ok", to both new track rules as asked (a-2026-12-27-13). T-7883 is free to be built.
3. (asked 12-28) Goal Track 4, the list of when drawn track is refused, needs lines for a cable before stage 4 is built. My draft: "a cable car's cable would cross other track on the same level" and "a cable would branch, or join two cables that each have a line". The 1 km water line is gone: a cable takes the 30 km rule.
4. (her idea, 12-27; "we can leave it as is for now i think": no task, don't ask again) Cars, and walking, slower on hills, so that cable cars get riders: notes/T-7581-hills.md.
5. (asked 12-27, again 12-28 with T-8004's figures) High speed lines with close stops in the load question of T-7985: my pick is yes. Boarding 1 + 1 isn't needed.
6. (asked 12-28) The upkeep numbers stay as they are, $10 a rider included: my pick is yes. Plan, "All six saves, and the proposal".
7. (asked 12-28) A cable car's towers are part of its price a km (US$10M), so towers clicked closer together cost nothing more: my pick. She said 12-26 "yeah charging for towers would make sense". Needed before stage 4.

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
| T-7883 | cable cars as track, 6 stages | stage 1 on master 12-27 (a2c502f43), the drawing 12-28 (a9364c9d2, notes/T-7883-draw-plan.md), which took stage 2 with it: towers are drawn, slow turns are dropped, the price waits for stage 4. Stage 4, the button, stations, prices and words: notes/T-7883-bar-plan.md (12-28, checked twice, ready), waits for question 3 alone |
| T-7930 | boats in the type table | on master 12-27 |
| T-7595 | landing 2, a tram's riders | landed 12-26 (a8bab86f3), under the next rules only |
| T-7929, T-7927, T-7928 | landing 4 in three parts, in that order: notes/T-7581-landing4-plan.md | plan checked twice; T-7929 starts when the orchestrator has a free slot |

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
| written 12-28, last review | T-7999 maglev (landing 12; notes/T-7999-plan.md). Its look settled 12-28: a 35% fill between its two tracks, scratch/t7999/maglev3.png, shown to Anita | nothing | T-7995 |
| written 12-28, last review | T-8002 the figures in the Modes window (landing 15 part 2, second half; notes/T-8002-plan.md). Picture scratch/t8002/sheet-light.png, sent to Anita 12-28 with what differs from the sketch | T-7999 to land first | anything but T-7998 and T-7999 (generated file) |
| to build | Monorail holds 130 (195) riders a car, not a metro's 160 (240): plan A4 and its table, hers 12-24 ("monorail seems fine, should be higher than tram"). No landing had it; found 12-28 on T-8002's picture. `MONORAIL.riders_scale` 0.8125 in track/params.rs, the row in fleet_tests.rs, the generated table and wiki. Asked of the orchestrator 12-28 | nothing | - |
| dropped 12-27 | T-8005 free cars for old games. Hers: "it can just charge them money to be consistent", "they can go negative?" The rule is T-8016 | | |
| any time before 0.6 | T-8016 a game that opens short of cars buys them then, below zero if it must (notes/T-8016-plan.md, written 12-27) | T-7964 and T-7996, by the overlap tool; checked, fixes in | all but T-7985 |
| free to start 12-27 | T-8004 the balance for 0.6 (landing 19; the plan's "Judged on the new long trips"): runs B to E from one commit, D and E by an edit a line without T-7985. Its domestic long trips are a sixth low until T-8086: read counts against A as the plan says | nothing: all it waited for is on master, run A was made before the switch | |
| later | cable stages 2 to 6, real starts rebuilt (16) | as in the plan's own table | |
| 6 | T-7985 the offer to turn old lines into Metro (landing 5's last part; notes/T-7985-plan.md) | **held until Anita answers on High speed lines (question 5) and I tell the orchestrator the plan is settled**; T-7964 and T-7996, by the overlap tool's count (no line shared); checked, fixes in; seen only with 0.6 | T-8014, T-7998, T-8009 |

One builder at a time fits on the upkeep pair; the measurement runs beside it.
Then: landing 10's second part (monorail in the bar) from landing B of notes/T-4486-plan.md, with `nextRules()` (T-7979, T-7980), landing 15's first part (T-7981), landing 5 (T-7984), landing 14's first of three (T-7983); cable car stages 2 to 6 after T-7883. Landing 9 run 2 is almost empty: the Build tab already has bus and ferry icons, only an icon a size is left.
Dropped: "upkeep worked out in one place". The app already does that.

Anita, 12-26: "we should maybe run simplification passes for new modes plans to make sure we're not introducing big new schemes where we would be better off reusing existing ones."
Every plan's own check asks for the simplest model; the pass across all of them together started 12-26.

## Next step
Left to plan: cable stages 5 (trip model) and 6 (docs, wiki), and "cabins" for "trains" in the texts of a cable car line (T-8117, before 0.6). Waited for: question 3 before cable stage 4, question 5 before T-7985, question 7 for the price per km. If she comes back with a change: put her words in the calls table at the top of notes/T-7581.md, then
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
She was sick on 12-24 with little attention to spare: short messages. Never end a turn on "next I'll do X": do it in
the same turn; a turn ends when what is left waits on her. Every number told to her is in the sheet; a guess is called
a guess; her leaning is not a decision; nothing is asked twice; rail facts are never put to her to confirm.

## Limits this session works under
Edits and commits only trainworld/notes/T-7581*.md, by explicit path, one plain sentence a commit, no push. Scripts on
one core in the scratch folder. No code, data, TASKS.md, handoff or .claude edits, no messages to players, no heavy
runs. Demand questions go to the world data session ("world data orch 22" on 12-24), not to her. Web requests never
carry her name, email or the project. WebSearch: 38 of 200 used in this session (a new session starts its own count).

12-26, evening: the simplification pass is done (notes/T-7581-simplify.md). T-7595 and landing 4 passed their second check and start after T-7692 and T-7694, in the order T-7595, T-7929, T-7927, T-7928. Orchestrator since 12-26 15:43: "trainworld orchestrator 15", local_7b8b1e3c-1c3d-428d-a154-0422599c2cb3.
T-7694, the rules switch, landed 12-26 (3d783e9bc): the next rules are behind ?channel=next, with saves of their own, on 8800 since that evening.
