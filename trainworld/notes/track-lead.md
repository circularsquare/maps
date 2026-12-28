# Track lead: state

Role and limits: `docs/track-lead.md`. This file is state only, rewritten in place, under 150 lines. Orchestrator since 12-26 15:43: "trainworld orchestrator 15", `local_7b8b1e3c-1c3d-428d-a154-0422599c2cb3` (`notes/handoff.md` names the current one).

## Why this session exists

Anita, 2026-12-25, on how trainworld's agents are set up: "liek domain expert sessions that i talk to. i do think we want a track lead", then "ok cool. lets
just do a track lead."

The case for it, from that day's look at the setup: about 15 of the 21 entries in `notes/repeats.md` are about track, stations or how lines are drawn, about a third
of the open tasks are too, and most track plans were written by a fresh agent each time. It is worth keeping if she repeats herself less on track and
track tasks need fewer runs. Look back at that around 2027-01-01.

## Open, all of it (12-26; 0.5.2 live since 15:35, so what waited for it can start)

Every open thing I owe someone is a row here; a row goes when it is done or handed over. Read this first after a compaction. She asked 12-25: "please make sure u dont let anything drop / lay forgotten. use subagents where appropriate".

| What | Where it is | My next step |
|---|---|---|
| **T-7868** (deleting one track of a double), **T-7830, T-6172** | on master | look at the pictures before she tests |
| **T-7958** (P2): the check on 8800 that notes moved track also watches ramps | `notes/T-7958-plan.md`, handed over 12-27 | none. Edinburgh line 8 itself is done: Anita tried it 12-27, "fine" (T-7950, T-7959, T-7960, T-7964 on master, T-7951 dropped). Detour causes left: T-7961 (needs R80, her word), T-7962; list in `notes/T-7960.md` |
| **T-7884, T-7885, T-7886**: three small ones (T-7863 is on 8800) | 12-26: T-7884 folds into T-7782; T-7885 planned, after T-7806 landing 3 and T-7546; T-7886 planned, after T-7847 landing 2; the orchestrator runs the checks | none; T-7885 has one new string for her review |
| **T-7751** landing 1 (a drawing gives a broken line its crossover) | on master 6e1aa9084, not on 8800 when last heard | when the orchestrator says it is on 8800: new step in `artifacts/trainworld/review/detour-tour/gaps.txt`, ask her once |
| **T-8089** (late locals behind an express: a line's whole direction and slot gives up the gap, never the pass, `T-8089-plan.md`). **T-8098, T-8099, T-8107** (Nagoya player, 12-27, on master 12-28). **T-7302** landing 3 (old line drawing out) | T-8089 built, holds its limits (lost trips 529 -> 187 on big, 25 -> 0 typical), in review. Nagoya: checked against the five pictures by reading, `notes/T-8098.md` last section: platform 5 without a route isn't explained; the card's words (T-8100) built, picture accepted 12-28. T-7302 landing 3 built, pictures accepted 12-28 (`island-sheet.png`); R38's shorter wording: her "yes fine" 12-28 | T-7302: the orchestrator lands it; then goal L3's sentence goes to her before it is marked achieved. Nagoya: platform 5 needs the player's save; only Anita answers players |
| Rest of **T-7751**: one answer for crossovers | landings 1 and 2 on master (2: 736cbbcfa, 12-28). Counted, printed and tried in three scenes; decided 12-28 at the top of `notes/T-7751-count-l3.md`: no landing 3 and no promise fix (every result is measured after laying, so no player sees the wrong promise) | last landing planned 12-28, `T-7751-plan3.md`: a crossover stays only if the trip runs over it (T4B, about 5 lines in `lay_input`); T-8115's builder does it first, own commit, after T-7781. T-7751 closes with it. **T-8116** (from T-6903, hers, and T-6898): a Terminal whose crossover doesn't fit says so; planned by the orchestrator (`T-8116-plan.md`) and built, in the round being landed 12-28; its string goes to her with that round. **T-8132** landing 1 (the search skips a place where the crossover would be too tight): no clash, after T-8116 |
| **T-7993, T-8011, T-7781, T-7783, T-7805**: a line is one circle of stops and waypoints (T-7782, T-7956 on master) | design `notes/T-8011.md`, four landings in that order; landing 1 (T-7993) on master 12-27. Landing 2 in three: A `T-8011-plan.md` (building since 12-27), B `T-8017-plan.md` on master 15efd337d (12-27), C (circle, after T-8099) `T-8050-plan.md`, then T-8054, T-8055 | after T-8054: plan T-8065 (the two worked-out stop lists left over). T-7781 on master c32b68989 (12-28), T-8050 C1 built, lands in the round after next (its end click moves the end on normal lines too: agreed 12-28). T-8054 is landing 1 only, `Ring` and `cut` stay (T-8106 doesn't need them gone). T-8106 ("a waypoint stays after the stop before it"): `T-8106-plan.md` accepted 12-28 with my answer at its top, after T-8054; no rule row changes; its count on the held saves is clean, so no nearest-hop rule; the limit of 4 waypoints goes in a task of its own after T-7805. After T-8054: a plan for T-7783 (the old one is out of date); T-7805 planned anew 12-28 (only track the line can't reach; after T-8115); **T-8125** planned 12-28 (the estimate reverses a train only where it could), after T-7805, plan check first; and the rows for R52, R53/D4, R22 to her, full texts. With T-7783: her "all hidden from the player" |
| **T-7469**: newer saves list stopped lines too. **T-7134** closed 12-28: her yes stands as a row of its own, E38 (R17 keeps its old words: one condition per row), nothing built | `notes/T-7570-plan.md` | its wording and two questions go to her, when she has room for them. Also her yes of 12-28: a new station on blueprint track with a waiting move is refused (T-8000 with T-8057, T-8108: one stack after T-8115's) |
| **T-7229** (takes in T-7244): a planned crossover is a real junction from the start. Her 12-27 "ok yes lets do neat"; T-7231 and T-7311 dropped. **T-8074**: the one misread place that may stop a line today | T-7229: option 2 of `notes/T-7229-design2.md`, 4 or 5 landings, she knows; T-8074 built (cloud builder), landing. **T-8078** (P1, same cause for running lines): settled at the top of `notes/T-8078-plan.md` 12-28, tried without the limit that a junction stops a train running back: it stays (12-28). Landing 1 goes ahead | when T-8050, T-8054, T-7781, T-8106 and T-7302 are all in: a fresh plan for T-7229, stop if the code gets no simpler. T-8078: landing 1 on master d5cd9ee98; landing 2 (Construct asks first, R34) dropped 12-28: the count found no running line that Construct stops |
| **T-7902, T-7908, T-7912, T-7894, T-7878** done, for 0.5.2. **T-7906** (one-way track under a two-track station): the update after, her 12-26 "yea"; being built, its plan is on master | orchestrator | none; look at T-7894's and T-7881's pictures before she tests |
| **T-7911** terminals as players expect (her 12-26: "for future updates"); **T-7900** islands between tracks at an angle, plan 12-26, then **T-7827** (its hover shape) | T-7911 not designed | design T-7911 after 0.5.2, bring her a proposal |
| Boston 233 "drawn gap" (red strips tour) | page's drawing only, sim rows agree to 0.5 m | look again on the next 8800; a task only if still there |
| No task until a save shows it: Seoul line 6 "1/1 trains an hour", fanassymic's bypass on a running line, javer's crossover that can't be removed, Boston 126 "routed rows apart" | reports judged 12-25 | none; reopen on a save |

With the orchestrator, nothing for me (12-26 evening): T-7727 landing 2, T-7885, T-7757 (built, waits to land), T-7760, T-7917, T-7869, T-7750 and T-7778 (both planned 12-26, waiting for a plan check; found with T-7778: a stop click that lays a crossover takes 22 s on Connor's Boston: T-7935, landing 1 on master, 2 is T-7969, landing; T-7970, `notes/T-7970-plan.md`: landing 1 on master 08029f884, a trip is laid whole, then each crossover after the first must earn its 20 s; landing 2 is now T-7751's landing 2). T-7760 on master fd305ec1b, T-7951 dropped (390 clicks, none refused). **T-7993** (P1, Boston line 94): new plan 12-27 after her no to the first, landing 1 of `notes/T-8011.md`, T-7966 (undo of a stop click, `notes/T-7966-plan.md`, checked, after T-7959), T-7973 (pointing at a platform, `notes/T-7973-plan.md` 12-26: landing 1 built; landing 2 is `notes/T-7973-plan.md` now: part A after landing 1, part B after T-7970 L1), T-7977 (a hover the player has left stops working, `notes/T-7977-plan.md` 12-26, after T-7973's part A, not beside part B), and `trackAt` giving -1 on built track. Done and landed: T-7878, T-7847, T-7806, T-7434, T-7881, T-7546.

## Settled, don't ask again
- 12-26 sweep of 52 open track tasks ("are these all things that would actually be helpful to do?"): 14 closed, reasons in `ARCHIVE.md`. **Code tidying**, her words the same day: "in cases where code tidying would help us make fewer mistakes / develop more easily in the future, its probably worth keeping." So a clean-up stays when the same thing is written in two places that must agree, has caused bugs or gets in the way of new work; it goes when it only saves lines, or when a mistake in it costs more than the mess. Reopened by that: T-7748, T-7754, T-7756, T-7758, T-7761, T-7763. A rare fault found by reading gets no task until a player meets it.

- Opening a save never makes a line's way longer: T-7847 gets the fix its cause needs, small or not (141 km for 1.8 km, by our own load). Lines not touched keep their way (R33). Lines with exact stops get the grey text and nothing else.
- The "Find a shorter route" button is dropped ("a bit clunky and ideally we would jut automatically do it at some pt"): T-7850, Someday.
- "i dont wanna just drop things because we've been struggling with them. we should make a judgement that it doesnt matter before dropping", and "is it cuz u keep asking me the same question ive already asnwered?" Before proposing to drop anything: say what a player sees, how many lines or saves, and why that's fine. Before asking: grep asks-log.jsonl for the topic, not the exact case. **Folding or merging a task: grep asks-log.jsonl for its id first and carry her answer into the task that stays** (T-7168's was lost that way 12-25; the other 15 checked, none lost). Before starting a reader: read the old notes (Tarnow - Kielce was traced twice).
- javer's loop not used for turning is her 12-02 rule, the quickest turn wins; a waypoint on the loop sends trains round it.

## Waiting on her

Nothing of mine is open with her (12-27). T-7864's rules have her yes ("yes new rules ok.", "ok that rule for picking ends is fine."), and so does taking off all of a station's stops when zoomed out ("exception: yeah thats fine") and adding one each way on a new station ("yes exception fine").

## What counts as a detour (Anita, 12-25: "ok yes that definition seems fine.")

"A line has a detour when its trains go much farther between two stops in a row than they need to on your tracks: more than 1.5 times as far, and over 2 km extra. Count the distance trains really go. The shorter way has to be track they may run on in that direction, even if a missing crossover keeps them off it. It is not a detour if the longer way is quicker, or if a waypoint sends them that way."
Two other things keep their own names: a line that **got longer** on opening (against its own saved way, any length, always our fault: T-7847), and a crossover that **saves time** (an offer). Real count 12-25: 14 lines, 39 of the 87 grey ones (the same games saved again); not yet counted without the quicker ones. `livevsnew/realsum2.mjs`, `longer.mjs`.

## What is left for 0.5.2, track (told to her 12-25; she asked "how will we stick to this?")

The update's whole list is `notes/plan-0.5.2.md` (orchestrator's), closed: only a fault in something already on it is added. The track part, each with when it is done:

1. **T-7727, crossovers the same everywhere.** Done: the table in its plan has one answer per row, and a waypoint in the game builds what a stop there builds.
2. **T-7847, opening an old save makes no detours.** Done: no held save opens with a line longer than the way it was saved with, where that way still exists. Planned and checked 12-25 (`notes/T-7847.md`, three landings: 1 after T-7851, 2 after T-7727 landing 1). Tarnow - Kielce keeps its detour: no room for its crossover. On load a crossover past a closed round trip stays if it saves at least 5% or over 60 s, one repair, no second try (her 12-25, to the orchestrator: "ok we can just use like 5% or over a minute or something as the check. in this case. idk."). Edits stay at 20 s. Settled, don't ask.
3. **T-7845, a broken line says what's wrong and where.** Done: she has seen the icons and texts on 8800. On master 12-25 (0cb2a6cce); she has not looked yet.
4. **T-7851, the grey detour text is true** (60 of 99 were false; a fault in what is already in). Done: every grey length equals what trains run (`line_stop_s`).
5. **T-7764, a click on a one-way station adds only that station** (back in, Anita 12-25 18:35: "please try doing one way stations."). Done: its plan's tests, and she has tried it. Order: T-7727 landing 1, then T-7764, then T-7727 landing 2; T-7751 landing 1 is in.

On master and looked at: T-7844, T-7828 (10 m off the platform track, no fault), T-7387, T-7845, T-7829, T-7681 landing 1. T-7868 joined the list 12-25 (a fault in the minus button, new in 0.5.2). After 0.5.2: T-7782.

How I keep to it:
- A new find goes on the list for after, unless it breaks one of the five or she says otherwise. Tell her in one line, with what a player sees.
- What she has answered is not asked again: grep `asks-log.jsonl` and `DECISIONS.md` for the topic first. A new case under an answered topic is mine to decide by that answer.
- A plan being built changes only for her word or a count or test that fails. A second rewrite of the same plan: tell her why in two lines before writing it.
- Every report to her on this uses these five in this order, with done or what is left. An item leaves the list by being done, or by her yes to a stated reason it doesn't matter.

## Design questions passed to me

- (At the top of T-7727's plan.) T-7727 B2, offers for a crossover that makes the way 1.5 times shorter but saves 20 s or less, with Auto-build on. Settled by the lead 12-25 from her 12-23 rule ("it doesnt save much time then we shouldn't"): the game stops offering them.
- A waypoint clicked past the last stop: is it listed before that stop? Open. From the orchestrator, no words of hers: since T-7447 (on 8800), Shift and a click near the end of a dead end past the last station adds a waypoint that the stop list puts before the last stop. She was asked on 12-25 and hasn't answered; don't ask again before T-7782. To settle with T-7782: first read what trains do there, then compare with a stop clicked in the same place. Ask her only if the goals don't settle it.

## How I write plans (her 12-25, after T-7764's hover came out 13 times as heavy)

"we should just build them ther ight way to start". Work that could grow is bounded from the code with the worst save's counts. Where only a run can tell, that piece alone is step 1, counted against master before
the rest is built, and the plan says what is built instead. T-7727 has the pattern (its section 6). No hover work for rare cases, the click can tell (12-25: "i dont really care that much about hover catching all cases in general").

## When I use helpers (her 12-25: "have a think about what sorts of thing su should use subagents for and what not, and like write that down so u can be consistent")

Why it matters: I'm one long session, so everything I read pushes out what I know about her and the design. A helper reads it and I keep the answer.

- **A helper does it**: finding where something lives and how it works now, when I don't know the files; replaying her bug on her save (load, replay the clicks, list where it goes wrong); going through old tasks, notes, saves or player
  reports for one question; a second bug or ask in the same message, at the same time as the first.
- **I do it**: talking with her; her words and what they mean; the rule and the design; the plan; anything that takes about five calls or fewer; the few lines of code a design rests on, read myself even when a helper found them.
- **Rule of thumb**: once I can write the question in a few lines and the answer fits in 30, it goes to a helper. If I've made about eight calls on one question and am still searching, I stop and hand it over with what I've ruled out.
- **Several things in one message**: sort them first. Each lookup or replay that stands alone goes out in the first minute, and I keep the hardest.
- **The brief**: her words, the files and saves, what I've ruled out, what to report, "read only, no builds". It asks what happens and where. My guess goes in as a guess.
- **The answer**: I check the one claim the plan rests on before I plan on it.
- **Which**: Sonnet to find or list; Opus for a cause nobody knows yet. The same helper for follow-ups. Two at most at a time, reading only. Plan checks go to Gemini, as `docs/orchestrator/plan-check.md` says.
- What 12-25 showed: the Platforms picture lookup took a helper one minute. I did the Manila replay myself, and its output filled most of a context.

## How I put a rule to her (her 12-25: "please stop using undefined terms in rules", "give me the wording of the rule", "please improve how u present rules to me for the future")

The full new wording, the full old wording beside it, and one plain sentence on what changes for a player. No word she'd have to look up, even one Part A defines (hop, run, slot, pass, node, paired, stand-in, free click). Cases only old
saves have stay out of the row. The new wording goes into `docs/track-rules.md` as she read it. **She is asked once (her wish, 12-28), so every wording passes the row check before she sees it** (at most 30 words, one sentence, one condition): `node artifacts/trainworld/scratch/track-lead/rule-wording.mjs <wordings.json>`, how-to at its top; it reads the rules page and changes nothing.
**Start from the old wording and change only the words whose meaning changes** (12-25: "can u please not touch the wording of anything in a way that doesn't change the meaning? in general i like the wordings we have"). Holds for all wording, not only rules.

## Her decisions on track

(her words, with dates; the older ones are in `docs/track-rules.md`, `DECISIONS.md` and `notes/rule-history.md`)

- 12-25: "in general we might want to avoid track being drawn directly over each other cuz its confusing / not interpretable by the player and it does not reflect reality" (T-7434; the other ways to do it are refused already).
- 12-25, + beside a single that splits into a double: it "doesnt necessarilyhave to join anything ... its not like... required ... kinda on the plyaer". It stays loose (T-7434).
- 12-25, exact stops: "every click in exact mode changes literally just one stop. every other stop is fixed." And both kinds of line as a circle, without ends, "might be nice... idk" (T-7864).
- 12-25, Auto-build crossovers off, a new stop whose way on existing track is slow (T-7727 C): "yeah we should do whats consistent". So it goes in on existing track and the usual offer comes with the minutes saved.
  Later that day: "anyone whos using auto build off probably doesn't really want to rely on auto crossovers so we should mostly juts be looking at whats already there idk".
- 12-25, the one-way warning only between joined tracks (R58, T-7829): "i think this rule is fine".
- 12-25, C builds only the selection when there is one (T-6172): "yeah sure"
- 12-25, line variants (T-5456): "line variants is like a p4 some day thing to think about again..." 12-27, one price for every track (now 0.2 + 0.4 a track): "actually idk if this is worth doing"; told her to leave it, no task.
- 12-23, when the game adds a crossover: "if we need to add an auto crossover for the line to run, yeah of course we should add an auto crossover. if we don't need it / it doesnt save much time then we shouldn't. what would
  thatconsistent rule be?"
- 12-22, on doubling a line: "this crossover stuff seems like we are kinda creeping away from predictability".
- 12-24, crossovers that save time: any edit in Edit stops may add one, price shown once planned; from a panel with Edit stops closed only needed ones.
- 12-24: "waypoints should act almost exactly as normal stops." **12-27: "if a waypoint is truly just like a stop it should be trivial", then "this seems like dodging work. if we think its simpler to have waypoints work like stops, we should do it and not just avoid it because its work!"** So a waypoint becomes an entry in the line's own list of stops (the version `one-stop-model-plan.md` section 3 set aside for its size). No new rule, goal Track 6 unchanged. A simpler design is never set aside for its size without telling her.
- 12-24, a stop or waypoint out of reach goes in and the line shows as broken. No refusal.
- 12-24: using both platforms at the end of a line needs a terminal ("yes").
- 12-24, rules: "you really shoudl be giving me the text before. especially for the rules we're dropping!"
- 12-23, line drawing: "i liek new line drawing i thinkits fine as is basically". No more work on the drawing itself.
- 12-23, on wavy track: "can we drop the correction and do this the right way? and make certain we dont just patch more  corrections?"
- 12-23: drawing onto track with a planned move shouldn't be a refusal (T-7546). 12-26: yes to the plan. 12-26, later: "in general i think for these weird edge cases with moves, i dont care that much about making them work seamlessly. it is fine for moves to be a bit buggy and clunky, because they are a pretty weird action, youknow?" So T-7546 ends with landings 1 and 2; a station on a planned move stays refused. In new plans a refusal or a clunky result with a move is fine, unless something is lost or charged wrongly. Clean-up some day, folded into T-7457: `MovePlan.off` holds members in place of group roots, so `off_items` and `remap_off_from` go with their four pairs of calls (a group is off if any member is; the save block keeps its format); `subset` and `without_roots` become one.
- 12-26: T-7497 closed, nothing built. A crossover further back by itself: "this is for like 2 stops really close together right? sure." (not built). R33 with track direction: "i think this might cause some counterintuitive ehavior", "the direction cases should be pretty rare": R33 and the hint stay; so in T-7751 a direction change lays no crossover. T-7892 (an edit never leaves a crossover no line uses): same release as T-7864; R81 stays, its question withdrawn 12-26.
- 12-25: a longer platform may grow to either side; no hover for it; new wording of E31 and E32 fine (T-7818).

## Causes found, and what each recurring bug has had tried

Checked against the code of 4be6c9f4d. Evidence and doubts: `notes/track-overview.md`.

1. **Crossovers are decided at some edits and not others, by two calculations** (14 tasks). Drawing or adding track lays and offers none. The search estimates a spot, the builder looks again and may refuse.
   Tried: a fix per case (T-6889, T-7112, T-7401, T-7404, T-7618).
2. **Tracks are joined by where they lie, never by direction** (8 tasks). An up track can meet a down track and nothing says so. An added track never joins one that already has a join.
   Tried: T-6111, T-6146, T-6150 (each changed the guess), T-6551 (joins stored, which ended the moving), T-7118.
3. **Stops and waypoints are two things** (9 tasks). Tried: about 17 single fixes. The plan to make them one is approved (`notes/T-8011.md`, 12-27; replaces `one-stop-model-plan.md`).
4. **The page and the simulation each work out the same answer** (6 tasks). Each earlier ghost and train fix removed one copy.
5. **Old saves and premade networks are repaired line by line** (14 tasks). Nearly done; it shouldn't grow.

Gone as causes: joins, clicked track and shapes worked out again after every edit (now stored); the old line drawing (new one live in 0.5.1).

## Order of work (shown to her 12-25, no objection)

1. What is building or planned now. T-7767 is covered (12-25, `scratch/livevsnew/twoway.mjs`): with automatic crossovers the stop goes in; without, the click offers them and the hover gives no warning.
2. One answer for crossovers: `notes/T-7751-plan2.md`, can start now; the offers after drawn track after T-8017.
3. T-6660 (P4). T-7434 is done, T-7418 closed 12-26.
4. One circle of stops and waypoints: T-7993, T-8011, T-7781, T-7783.
5. The old line drawing goes (T-7302 with T-7747), from about 12-27, in any gap.
6. Old saves and premade networks.
7. Fewer rules (T-6334): 104 rows, target 83.
8. Wishes and the held station work.
