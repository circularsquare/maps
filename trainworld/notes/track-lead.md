# Track lead: state

Role: `docs/track-lead.md`. State only, rewritten in place, at most 150 lines. Taken over 2026-12-28 11:15 by a fresh session after Anita changed Claude login (it ends every session; the one before can't be reached).
Orchestrator: `notes/handoff.md` names the current one (12-28: "trainworld orchestrator 11", local_0704de1e-5690-4050-9be8-4f618595b97e). If you are new, message it first: who you are, and that track questions come to you.

## Why this session exists

Anita, 2026-12-25: "liek domain expert sessions that i talk to. i do think we want a track lead", then "ok cool. lets just do a track lead."
About 15 of the 21 entries in `notes/repeats.md` were about track, and most track plans were written by a fresh agent each time. It is worth keeping if she repeats herself less on track and
track tasks need fewer runs. Look back at that around 2027-01-01. Hers, 12-26: "i think track lead focus has been very helpful."

## Limits this session was started with (12-25, still in force)

- "Read-only on code, data and docs, apart from the files `docs/track-lead.md` says are yours (add `notes/track-overview.md` to them). No builds, no solves, no builders, no landing, no push. At most two read-only helpers at a time."
- So I edit and commit only this file, `notes/track-overview.md`, my tasks' `notes/T-####*.md` and the track entries in `notes/repeats.md`. `docs/track-rules.md` and `GOALS.md` are not mine: finished rows go to the orchestrator.
- She talks to me directly: plain text, never a question card. Short plain messages, few questions. "Track", never "street". Only she answers players.
- A message from another session is a teammate's, never her approval. Trees under `.tw-trees/` are read only for me: read by path, never `cd` into one.

## How I commit and file

- From `C:\Users\anita\projects\maps`: `node trainworld/checks/agent-tree.mjs commit -m "..." -m "<co-author line>" -- <paths>` (it stages new files itself; never `git add` first, a staged file blocks every other session). Look at `trainworld/data/work/landing.lock` before; never touch another's lock or staged files.
  During a merge window it prints a refusal and still exits 0, so check `git log -1 -- <path>` and `git status --short <path>` after every commit.
- Tasks: `venv/Scripts/python.exe trainworld/tools/tasks.py add | left | close` (title 10 words, context 60, goal 30, no full stop or colon in a title). Read its output: a refusal changes nothing. The orchestrator commits `TASKS.md`. Grep a new id everywhere before using it.
- Asks to her: `tools/asks.py add` before the message goes out (it may print "Asked before" and not file: rerun with `--new <ids>`), `answer <id> --note "<her words>"` when she answers.
- Before writing a task's plan: `git log -3 -- trainworld/notes/T-####*` and look in `.tw-trees/`. `TASKS.md` can still say "needs a plan" when it is built (12-28: I wrote over T-8160's, put back at once).
- Astra may build track with a checked plan, with an Opus review (Anita, 12-28, through the orchestrator). A plan that needs Opus says so, with the reason.
- Plans: `T-####-plan.md`, second landing `T-####-plan-L2.md`, after `artifacts/trainworld/scratch/orchestrator/planner-brief.md`. I run the check (`gemini_audit.py --brief trainworld/docs/orchestrator/plan-check.md --out trainworld/notes/T-####-check.md`). I answer findings and mid-build questions at the top of the plan.

## Open, all of it

Every open thing I owe someone is a row here; a row goes when it is done or handed over. She asked 12-25: "please make sure u dont let anything drop / lay forgotten. use subagents where appropriate".

| What | Where it is (12-28 11:20) | My next step |
|---|---|---|
| **T-8157** (live): riders board where trains turn past the station | on 8800 since 12-28 17:41 | open `artifacts/trainworld/feedback/discord/bug-reports/1586993979713519668-1-trainsworld-game-day-9.save` when cores are free (play.mjs start with --port 8800 failed an assertion): line 1 at Xinzhuang has riders boarding; line 5 there stays closed, by its own settings |
| **T-8160** (P2): boarding only for one line changes the others | built, waits to land (`notes/T-8160-plan.md`). Dale X's save shows its harm: line 1's setting at Xinzhuang turned line 5's the wrong way round. Saves keep such settings | none |
| **T-7805** (waypoint on track not joined to the line), then **T-8142**. **T-8129** (no limit of 4 waypoints) is on master since 12-28 23:15 | T-7805 built and looked at in the game; left: rebase and edit-work, the orchestrator's. T-8125's plan has T-8143's count at its top. Never T-8125 and T-8142 at once | answer stops. T-8125 stops itself if the winner's estimate rises by less than half its gap: then a new design is mine |
| **T-8055** (a loop's first stop stored once), **T-8065** (a way back keeps no second stop list) | T-8055 on master since 12-28 23:15. T-8065: both landings' plans are complete and checked (pass with fixes, taken in): `T-8065-plan.md`, `T-8065-plan-L2.md`. After T-7783 landing A | look at the 28 refusals the builder prints in landing 1 (change 1). Landing 2's check runs again once landing 1 is on master. **T-8165** (P4, was T-7669: where a loop's laps stop) needs a plan by me after T-8065 |
| **T-7783** (one message adds, drops or moves a stop or waypoint), then **T-8147** (a stop added after a station goes right after it, waypoint or not) | plan decided 12-28 (its top); A's last wait, T-8055, is on master; then B. Her word for it: "all hidden from the player" | none unless it stops. I read its section 5: only quick clicks get better, fine. T-8147 makes D4 true as written, so no row changes |
| **T-7229** (takes in T-7244): one kind of junction. She chose "neat" 12-27 for fewer mistakes, not speed, and "stop if the plan doesn't leave the code simpler" | `notes/T-7229-plan3.md`, its count (landing 1) checked, pass, with the orchestrator. The simplest design is to cut the track at every click and delete planned junctions; it makes clicks on busy track slower | count is in 12-28: the neat design costs about 0.1 s on a drawn crossover (typical save), nothing on the big one. **Her yes 12-28 ("yup")**, knowing the 10 s turnback click on a big save stays; more than half of that is `overtake` `sweep_held` | its own plan, after T-7911 |
| **T-6334** (goal Track 8, fewer rules) | `notes/T-6334-candidates.md`, read 12-28. Counted the goal's way: 121 today, 119 after T-7911. 82 can't be reached without dropping features she wants; six good changes (A to E, and G if a test run allows) reach 110. F is out: it changes how track looks and is the most reworked code | **Goal is 110 (hers 12-28).** A is out: "i'd rather just break it tbh". So the rest reach 112, two to find. Tasks: T-8174 (C, a single keeps its direction), T-8176 (D, end loop order), T-8177 (E, switched-off move), T-8175 (G: R70 goes, her yes 12-28 "yeah lets drop it"; `notes/T-8175-plan2.md` checked and handed over); B goes with T-7783. I plan them after T-7229; rule text to her each time |
| **Goal Track 1** (placed track stays put). T-6606 closed 12-28, already covered by tests | no open task left. Leftover: a slope's end on a curve over 20 km can slide along the track when it is cut, 32 cm at most in the scans; the rails don't move | **Reached, hers 12-28 ("yeah thats fine. reached.")**, that leftover left as it is. Reopen only if a fault turns up |
| **T-7911** and **T-8169** (P2): terminals, and which platforms a line uses | She tried it and wrote back 12-28 afternoon. At a line's last station every lit platform is used, a click adds or takes off one, no A, no Pick platforms switch, a new stop takes two free platforms. More than one needs a Terminal (hers, 12-24); a click never buys one. `platforms-per-line-design.md`; players: `T-7911-what-players-want.md` | design, signs, hovers and rules yes 12-28 ("ok yeah i love it"), free platforms within 60 s. **Plan checked (pass with fixes, worked in), landings 1 and 2 handed over** (`notes/T-7911-plan.md`, six landings, T-8169's symbols after 4). Her yes to the rest 12-28 ("these changes are fine. yes new crossover rule"): a click without a Terminal moves the stop and buys nothing; D1 new, D2 gone; R93 and R67 in 30 words. **All six landings handed over 12-28**, second check passed and worked in (`notes/T-7911-check2.md`). 3, 4 and 5 aren't published without 6. "Good to build". Riskiest: the crossovers. They follow D1 for each platform (hers: consistent with existing rules, not "the fewest", nothing clunky). Her 7 track case: direction must not matter for turning back, one X before the widening. Second piece: < and > for running on past the last station. Later: passing tracks on the same model (what the line does there, and on which tracks) |
| **T-7961** (crossovers where trains must turn away from a stop) | causes in `T-7960.md`; Astra's diagnosis and my calls in `T-7961-plan.md` | after T-7229: trace two cases first, then a plan. R80 changes, so her word |
| **T-6195** (P3: Add passing tracks lays the crossovers locals need) | Astra's plan with my calls on top, `T-6195-plan.md` | held: hers 12-16, new track features wait for the track goals; and after T-7911's landing 3. Then R117's line to her |
| **T-7469** (newer saves also list lines that stopped while loading) | `notes/T-7570-plan.md` | its wording and two questions go to her when she has room |
| **T-8132** landing 1 (a crossover finds a place before or after a bend) | built, checked (798025629), in the next round | read its report for two things it leaves: `spot_between`, and a Terminal's second crossover beside the first in a bend |
| **T-8000 with T-8057, T-8108** (her yes 12-28: a new station on blueprint track with a waiting move is refused) | built, in the next round | none |
| **T-8163**: a waypoint clicked on a one-way loop's other rail | closed 12-28, hers: "waypoint: no.... it goes where you click..." A click on track is never moved to the track beside it, not even when trains take a long lap for it | nothing; the panic guard lands alone |
| **T-8133** (after T-7763): the delete tool's list also says station or track | three small extras in section 5 of `notes/T-7763-plan.md` wait for her | bring them to her when T-7763 has landed |
| **T-8179** (planned track shows twice) | landing 1 as built is dropped; `notes/T-8179-plan2.md` (second version: two layouts, today's and Construct's, each thing reads one by whether it is built) passed its check with fixes, handed over 12-28. My call on landing 1: Construct and the drawing lay stations one by one, then refresh the neighbours, these included; no estimate of a neighbour's push (its review found three jumps from the estimate). Anita 12-28: "the fact that this was a problem to begin with is an indication that osmethinng is not united ... totally fine to take the extra time to make this right the neat way" | look at the pictures of landing 2, then she can try it on 8800; then plan T-8183 (pending moves by the same rule: a move changes length, so its lines need their service worked out in the planned view); the two 3 m jumps go when the station is edited; joins apart past a station are **T-8235** (`T-8235-plan.md`, checked 12-29, after landing 1; likely source: a branch planned partway along track is left behind when a station there is constructed). Track tool on pushed track: **T-8183** landing 1 (`T-8183-plan.md`, checked, after landing 2 and T-8235) |
| **T-8186** (P1), **T-8190** (P2): crossing less than a level apart beside a junction (Tong Mi) | T-7617 let it through by accident, live since 0.5.2. Hers 12-28, after first taking the new rule because it is live: "this is dumb. we should refuse it", "we should never be stopping refusing by just like overriding all refusals. thats ridiculous". So refused again; built track stays, marked red; R84 unchanged. T-8190: every other exception to a refusal lets through only its own case | T-8186 handed over 12-28 (after T-8185); the count of built ones still comes. **T-8192** (P2, ramps by upgrade, move, bridge clear of crossings): the cloud's plan with my calls on top (fewest flat crossings first; one search for all four acts), checked twice, handed over; must land before the update with T-8186. **T-8190** handed over 12-28 (`T-8190-plan.md`): Construct refuses every fault drawing refuses, the rest looked at and closed with what reopens it. Track running along inside a platform stays allowed: no save has it, and a refusal would hit ordinary double track beside a station |
| **T-8200** landed; **T-8201** go given (`notes/T-8201-plan.md`, drawn text only), starts after t7985; **T-8202** (P2), **T-8198** (P3) | hers 12-28: loop lines not to look run twice, exact stops like the normal list; buses: shift click for a one way stop, again to flip. `notes/T-8200-plan.md`, `T-8198-plan.md` (calls made 12-28, to its check; return roads of their own stay a design for her, `T-8198.md`) | T-8202: check its part once T-7911 changes the list, pictures to her before it lands |
| **T-8188** (P2): a train drawn twice at the end of its line | measured `notes/T-8188.md`; `notes/T-8188-plan.md`: a trip is drawn until its train's next one leaves | plan's check, then hand over, after T-7911's landing 1 |
| **T-8221** (P2, after T-8192): a flyover goes once, to the level the branch ends on. Hers 12-28 (`T-8221.md`) | `T-8221-plan.md`, built 12-29 (`claude/t-8221`, on `claude/t-8192`), reviewed ; the climb between two doubles is mended in it (`ramped`, one span to the end already on the new level); my call 12-29 at its top: as many flat crossings as drawn are fine. Both legs meet a level toward the branch's end, the route's own ramp comes early; else as today. Also: a route between two lines gets its second flyover | on master 12-29 (7b168fa03) with T-8192; on 8800 since 12-29 06:28 (aa0defd63), asked her to try her two cases. Curved routes: **T-8237**, in the next build; my call: with one change of level drawn, a clicked bend keeps its place, not its level |
| **T-8211** (P2, with T-8129): waypoints on one stretch are listed in the order trains pass them | the cloud's plan; I agree with the behaviour. No new row: R25 already says it. R53 reworded without "except": hers 12-28, "yes waypoint rule" | none: on master since 12-28 23:15 |
| **T-8209** (P2): a stop or waypoint goes exactly where it was clicked, or is refused | hers 12-28: "there should be no exceptions to like exact mode clicking a waypoint or stop, it should go exactly where u click." Three places break it; `notes/T-8209-plan.md`. Row 4 added 12-29 (a stop on an exact loop lands on the wrong side of a waypoint), unchecked: check it before handing over. A station clicked zoomed out stays (hers 12-25) | checked; R25's new wording is hers, 12-28 ("yes"). Ready to build after T-8169. **T-8217** (far waypoint takes a minute): no refusal, the search stops 15 places after its first trip (`T-8217-plan-2.md`, checked 12-29, after T-8179) |
| **T-8125**: a waypoint on a planned way round is slow on a big save | both designs of a better estimate were counted and missed (`notes/T-8125.md`). What lands: no built-only try when the waypoint's track is unbuilt, about half of the click | the orchestrator lands it and closes. Lesson: count which SEARCH the states are in, not only which stretch, before planning a cure |
| **T-8208** (P2): track whose ramp starts at a station can't be deleted (Tong Mi's red piece) | the 4 m kept past a platform lands on the ramp; 57 such pieces in players' saves. `notes/T-8208-plan.md`: nothing kept past a joint 1 m from the platform, and the ramp goes with the deleted track | on master 12-29 (48f89aea6). Once on 8800, tell her she can delete the red piece. The draw there also says "No room for a flyover here": true (the junction at the station's mouth stays flat), so no task (12-29) |
| **T-8189** (P3): the first curve off a track is up to a third too tight | `notes/T-8189-plan.md`: exact length wherever the full curve fits, else as today; crossovers untouched. Making it exact everywhere made S curves without room up to 2.2 times tighter | on master since 12-28 23:15. The Boston banner of 12-29 was the check, not this (T-8230) |
| **T-8170** (P3): the pretend second track at old stations goes, and passing on it | settled 12-28 on the counts: one station in 41 saves (Rydultowy). `notes/T-8170-call.md`, top | **handed over 12-29** (`T-8170-plan.md`, checked). Stops if Rydultowy's line 19 loses over a quarter of its trains: then a call from me. Told Anita, no question |
| **T-7973** (pointing at a platform) | 12-28: "trains can't get there" was a false alarm of mine; the script read a paused hover as a no. Real figures on master: 93 to 116 G, the click 7 to 14 s, goal 2 s. Compare answers only once `pointer_paused()` is false | a fourth landing, which I plan after T-7911 (it rewrites the same code) |
| **T-7751** landing 1 (a drawing gives a broken line its crossover) | on 8800 (12-28 09:49 build) | new step in `artifacts/trainworld/review/detour-tour/gaps.txt`; ask her to try it once, only if nothing else covers it |
| Quick looks | T-6187 (building), T-7894, T-7881, T-7900 | look at a picture before asking her to test any of them |
| Goal Track 6 ("anything you pick stays") | not marked | one read-only look before anyone tells her it is met |
| Later, small | T-6660 (P4), T-8090, T-7811, T-7748, T-7758, T-7457 | none until a place is free |

**Reports with no task until a save shows more:** @LimgTW's platform 5 with no route (Nagoya, `notes/T-8098.md` last section; I suggested asking for the save once the update is out, she hasn't answered, don't repeat); a circle at track pointing away from the station still refused after T-8107;
Seoul line 6 "1/1 trains an hour"; fanassymic's bypass on a running line; javer's crossover that can't be removed; Boston 126 "routed rows apart"; Boston 233 "drawn gap" (page's drawing only).
**Don't close anything from `artifacts/trainworld/review/fix-study-2026-12-27/out-tasks-track.md`**: she hasn't seen it.

## Waiting on her

No ask of mine is open. Goal Track 1 is answered: reached. Goal Track 3 is answered yes. R38, R17 with E38, R22, T-8000's refusal and T-7864's rules are all answered yes. For her text list, through the orchestrator: T-8116's new string "No room to fit a crossover, so trains turn back on one platform.", and "There can be at most 4 waypoints between two stops." going away.

## Settled, don't ask again

- **Code tidying** (12-26): "in cases where code tidying would help us make fewer mistakes / develop more easily in the future, its probably worth keeping." A clean-up stays when the same thing is written in two places that must agree, has caused bugs or gets in the way of new work; it goes when it only saves lines, or when a mistake in it costs more than the mess. A rare fault found by reading gets no task until a player meets it. A running line stopped by a drawn crossover at Construct (T-8074's notes) was T-8078, closed: none of 396 running lines.
- Opening a save never makes a line's way longer (T-7847). Lines not touched keep their way (R33). On load a crossover past a closed round trip stays if it saves at least 5% or over 60 s; edits stay at 20 s.
- The "Find a shorter route" button is dropped ("a bit clunky and ideally we would jut automatically do it at some pt"): T-7850, Someday.
- "i dont wanna just drop things because we've been struggling with them. we should make a judgement that it doesnt matter before dropping", and "is it cuz u keep asking me the same question ive already asnwered?" Before proposing to drop anything: say what a player sees, how many lines or saves, and why that's fine.
  Before asking: grep `asks-log.jsonl` and `DECISIONS.md` for the topic, not the exact case. Folding a task: grep the log for its id and carry her answer over.
- javer's loop not used for turning is her 12-02 rule, the quickest turn wins; a waypoint on the loop sends trains round it.
- T-7751 has no landing 3 and no promise fix (`notes/T-7751-count-l3.md`). T-8078's landing 2 is dropped (no running line that Construct stops). T-8054 is one landing: `Ring` and `cut` stay.
- Offers for a crossover that makes the way 1.5 times shorter but saves 20 s or less: the game stops offering them (from her 12-23 rule).
- `LineData.stops` stays stored: it is the player's rows, and the only record of the order when a line has no route (T-8065's count, 12-28).
- A crossover search or an estimate must not copy the train search's rules a second time (T-7805's walk was dropped for that, 12-28).

**Open design question:** a waypoint clicked past the last stop (Shift and a click near the end of a dead end past the last station) is listed before that stop. She was asked 12-25 and hasn't answered. First read what trains do there now, then compare with a stop clicked in the same place. Ask only if the goals don't settle it.

## What counts as a detour (Anita, 12-25: "ok yes that definition seems fine.")

"A line has a detour when its trains go much farther between two stops in a row than they need to on your tracks: more than 1.5 times as far, and over 2 km extra. Count the distance trains really go. The shorter way has to be track they may run on in that direction, even if a missing crossover keeps them off it. It is not a detour if the longer way is quicker, or if a waypoint sends them that way."
Two other things keep their own names: a line that **got longer** on opening (always our fault), and a crossover that **saves time** (an offer).

## How I plan and report

- "we should just build them ther ight way to start" (12-25, after a hover came out 13 times as heavy). Work that could grow is bounded from the code with the worst save's counts. Where only a run can tell, that piece alone is step 1, counted against master first, and the plan says what is built instead.
- No hover work for rare cases, the click can tell ("i dont really care that much about hover catching all cases in general").
- A plan being built changes only for her word or a count or test that fails. A second rewrite of the same plan: tell her why in two lines.
- A new find goes on the list for after, unless it breaks something promised. Tell her in one line, with what a player sees.
- Before a design is built, say in plain words what the player will see. After it lands, compare the report and pictures with what she asked, and only then ask her to test.

## When I use helpers (her 12-25: "have a think about what sorts of thing su should use subagents for and what not, and like write that down so u can be consistent")

- **A helper does it**: finding where something lives when I don't know the files; replaying her bug on her save; going through old tasks, notes, saves or player reports for one question; a second bug or ask in the same message, at the same time as the first.
- **I do it**: talking with her; her words and what they mean; the rule and the design; the plan; anything of about five calls or fewer; the few lines of code a design rests on, read myself even when a helper found them.
- **Rule of thumb**: once I can write the question in a few lines and the answer fits in 30, it goes to a helper. After about eight calls on one question and still searching, I hand it over with what I've ruled out.
- **The brief**: her words, the files and saves, what I've ruled out, what to report, "read only, no builds". My guess goes in as a guess. I check the one claim the plan rests on.
- **Which**: Sonnet to find or list; Opus for a cause nobody knows yet. The same helper for follow-ups. Plan checks go to Gemini, as `docs/orchestrator/plan-check.md` says.

## How I put a rule to her (her 12-25: "please stop using undefined terms in rules", "give me the wording of the rule", "please improve how u present rules to me for the future")

- The full new wording, the full old wording beside it, and one plain sentence on what changes for a player. No word she'd have to look up, even one Part A defines (hop, run, slot, pass, node, paired, stand-in, free click). Cases only old saves have stay out of the row.
- **She is asked once (her wish, 12-28), so every wording passes the row check before she sees it** (at most 30 words, one sentence, one condition): `node artifacts/trainworld/scratch/track-lead/rule-wording.mjs <wordings.json>`, how-to at its top; it changes nothing. A second condition becomes a row of its own (E38).
- **Start from the old wording and change only the words whose meaning changes** ("can u please not touch the wording of anything in a way that doesn't change the meaning? in general i like the wordings we have"). Holds for all wording. Dropped rules too: "you really shoudl be giving me the text before. especially for the rules we're dropping!"

## Her decisions on track

(her words, with dates; the older ones are in `docs/track-rules.md`, `DECISIONS.md` and `notes/rule-history.md`)

- 12-22, on doubling a line: "this crossover stuff seems like we are kinda creeping away from predictability".
- 12-23, when the game adds a crossover: "if we need to add an auto crossover for the line to run, yeah of course we should add an auto crossover. if we don't need it / it doesnt save much time then we shouldn't. what would thatconsistent rule be?"
- 12-23, line drawing: "i liek new line drawing i thinkits fine as is basically". On wavy track: "can we drop the correction and do this the right way? and make certain we dont just patch more  corrections?"
- 12-24, crossovers that save time: any edit in Edit stops may add one, price shown once planned; from a panel with Edit stops closed only needed ones. A stop or waypoint out of reach goes in and the line shows as broken. Using both platforms at the end of a line needs a terminal ("yes").
- 12-24: "waypoints should act almost exactly as normal stops." "yes ok to take off waypoints that work in other direction" (a loop set to One way, by the button or by closing it; never where the game picks one way itself). 12-27: "if a waypoint is truly just like a stop it should be trivial", "this seems like dodging work. if we think its simpler to have waypoints work like stops, we should do it and not just avoid it because its work!" A simpler design is never set aside for its size without telling her.
- 12-25: "in general we might want to avoid track being drawn directly over each other cuz its confusing". Same ends but curving differently: "totally fine". A track beside a single that splits into a double "doesnt necessarilyhave to join anything ... kinda on the plyaer" (T-7434).
- 12-25, exact stops: "every click in exact mode changes literally just one stop. every other stop is fixed." Lines as a circle, without ends, "might be nice", "i feel like the concept of ends is quite bug generating" (T-7864, T-8011).
- 12-25, Auto-build crossovers off: "yeah we should do whats consistent": a new stop goes in on existing track and the usual offer comes. "anyone whos using auto build off probably doesn't really want to rely on auto crossovers".
- 12-25: a longer platform may grow to either side, no hover for it (T-7818). C builds only the selection when there is one: "yeah sure". Line variants: "like a p4 some day thing". 12-27, one price for every track: "actually idk if this is worth doing", left as is.
- 12-26, moves: "it is fine for moves to be a bit buggy and clunky, because they are a pretty weird action, youknow?" A refusal or a clunky result with a planned move is fine unless something is lost or charged wrongly. Some day, with T-7457: `MovePlan.off` holds members in place of group roots.
- 12-26: a crossover further back by itself for two stops close together: not built ("sure."). R33 with track direction stays, "the direction cases should be pretty rare": a direction change lays no crossover. New quads run ABAB, with the setting "Quad track default direction AABB".
- 12-26, on terminals: "i think terminal is quite a weird situation so yeah we dont need to like fix it immediately". 12-17: maybe an error like "no room to fit crossover" (T-8116, on master).
- 12-27: "rule about shared end stops can go." "would generally rather saves not be in the repo." On Construct stopping a line: "how would adding track take track away?"

## Causes found, and what each recurring bug has had tried

Evidence and doubts: `notes/track-overview.md`.

1. **Crossovers are decided at some edits and not others, by two calculations** (14 tasks). Tried: a fix per case (T-6889, T-7112, T-7401, T-7404, T-7618). Now one answer: T-7751, on master.
2. **Tracks are joined by where they lie, never by direction** (8 tasks). An up track can meet a down track and nothing says so. Tried: T-6111, T-6146, T-6150 (each changed the guess), T-6551 (joins stored, which ended the moving), T-7118.
3. **Stops and waypoints are two things** (9 tasks). Tried: about 17 single fixes. Now one circle (`notes/T-8011.md`): T-7993, T-8011, T-8017, T-7781, T-8050, T-8054, T-8106 and T-8055 on master; T-8065, T-7783 left.
4. **The page and the simulation each work out the same answer** (6 tasks). Each earlier ghost and train fix removed one copy.
5. **Old saves and premade networks are repaired line by line** (14 tasks). Nearly done; it shouldn't grow.

Gone as causes: joins, clicked track and shapes worked out again after every edit (now stored); the old line drawing.

## Order of work

1. T-8157 (live): handed over. 2. Clicking several platforms at a line's end: all handed over; answer mid-build questions, look at it on 8800 after landing 6. 3. T-6334, fewer rules (goal Track 8): tasks T-8174, T-8175, T-8176, T-8177 filed, plans to write. 4. T-7229's plan, after T-7911. T-7193 (slower lines on the passing tracks) waits for Anita (a-2026-12-29-11); on her yes a fresh plan. Stops and questions from what is building come before all of these. 5. T-7961 and the small ones. 6. Wishes.
