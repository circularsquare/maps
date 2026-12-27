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
- Everything that changes a number is behind a rules switch, hidden until 0.6 (plan, "Hidden until 0.6").
- 12-25: 0.6 also carries the long trips changes (notes/T-7600-joint.md), and upkeep by use is judged on trips after
  that switch: plan, "Judged on the new long trips", new landing 19. **Owed: a plan check of
  that section before 19 is used** (the orchestrator's ask, 12-25; no hurry).

## Open questions
1. (12-27, holds nothing up) With T-7981 the track bar has two gears: Modes, right after the mode icons, and today's
   Advanced at the bar's end. My pick: Advanced gets a sliders icon. Until she answers both stay gears.

2. (12-27, before T-7883 lands) Her OK for two new track rules, which go against her goal Track 8 (106 rules now, about 83
   wanted, 108 with these; no existing row can hold them, see the plan): a cable is always two tracks, one each way, and a cabin
   goes round onto the other at the end station; no other track crosses a cable on its own level or branches off one.
3. (before cable stage 4, not now) Goal Track 4, the list of when drawn track is refused, needs a line for each of: crossing
   a cable on its level, a branch off a cable, a cable over more than 1 km of water.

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
| T-7883 | cable cars as track, stage 1 of 6 | design in notes/T-7883-track-design.md (12-26: double track on real levels, after her question); planned 12-27 in notes/T-7883-plan.md, to be read again once T-7928 lands |
| T-7930 | boats in the type table | planned 12-27 (notes/T-7930-plan.md), its marked parts to be read again once T-7928 lands |
| T-7595 | landing 2, a tram's riders | landed 12-26 (a8bab86f3), under the next rules only |
| T-7929, T-7927, T-7928 | landing 4 in three parts, in that order: notes/T-7581-landing4-plan.md | plan checked twice; T-7929 starts when the orchestrator has a free slot |

T-7941 (pillars keep their place on the ground, notes/T-7941-plan.md) is being built.

### What waits on what (12-27)
Anita, 12-27: new modes work goes up a little in priority, "cuz it's the most sequential stuff we have". Every plan below is written unless marked. All checked 12-27, fixes in; T-7883 also waits for question 2. T-7984 and T-7930 get a second check against landing 4's code.

| Order | Task | Waits for | Builder can work beside |
|---|---|---|---|
| now | T-7979 monorail in the track bar | nothing | T-7929, T-7927, T-7928, T-7983 |
| now | T-7981 the gear opens the Modes window | not at the same time as T-7979 (same lines of the bar) | the same |
| now | T-7983 upkeep by country | nothing, but not during T-7927 (same money files) | T-7929, T-7928, T-7979 to T-7981 |
| after T-7979 | T-7980 monorail stations | T-7979 | T-7929, T-7928; with T-7927 it shares LineInspector.tsx, other items |
| after T-7959 | T-7929, then T-7927, then T-7928 (landing 4) | each other, in that order | the app tasks above |
| after T-7959 | T-7982 shorter ramps | T-7959 | anything; cheapest folded into another simulation landing |
| after T-7928 | T-7984 the picker in the line panel | T-7928, T-7981 for high speed's box | T-7930, T-7883 |
| after T-7928 | T-7930 boats in the type table (notes/T-7930-plan.md) | T-7928 | T-7984 |
| after T-7928 | T-7883 cable cars, stage 1 (notes/T-7883-plan.md) | T-7928; not at the same time as T-7930, both add rows in params.rs | T-7984 |
| after those | landing 6 (measuring on two player saves), then 7 (new numbers) | T-7928, then her yes on the figures | the cable stages |
| after 7 | upkeep: stations by riders, track by trains (landing 14, second and third) | T-7983, landing 7 for the release; no plans yet | the cable stages |
| later | rubber-tyred metro (11), maglev (12), cable stages 2 to 6, real starts rebuilt (16) | as in the plan's own table | |
| with 0.6 | T-7985 the offer to turn old lines into Metro | T-7984 | |

So two builders fit from now on: one on the simulation (landing 4), one in the app (T-7979, T-7980, T-7981, with T-7983 before or after T-7927). After landing 4 it is again two: T-7984 in the app and T-7930 then T-7883 in the simulation.
Then: landing 10's second part (monorail in the bar) from landing B of notes/T-4486-plan.md, with `nextRules()` (T-7979, T-7980), landing 15's first part (T-7981), landing 5 (T-7984), landing 14's first of three (T-7983); cable car stages 2 to 6 after T-7883. Landing 9 run 2 is almost empty: the Build tab already has bus and ferry icons, only an icon a size is left.
Dropped: "upkeep worked out in one place". The app already does that.

Anita, 12-26: "we should maybe run simplification passes for new modes plans to make sure we're not introducing big new schemes where we would be better off reusing existing ones."
Every plan's own check asks for the simplest model; the pass across all of them together started 12-26.

## Next step
The rows above that are not checked yet. If she comes back with a change: put her words in the calls table at the top of notes/T-7581.md, then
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
