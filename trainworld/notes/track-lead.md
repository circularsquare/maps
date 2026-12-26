# Track lead: state

Role and limits: `docs/track-lead.md`. This file is state only, rewritten in place, under 150 lines.

## Why this session exists

Anita, 2026-12-25, on how trainworld's agents are set up: "liek domain expert sessions that i talk to. i do think we want a track lead", then "ok cool. lets
just do a track lead."

The case for it, from that day's look at the setup: about 15 of the 21 entries in `notes/repeats.md` are about track, stations or how lines are drawn, about a third
of the open tasks are too, and most track plans were written by a fresh agent each time. It is worth keeping if she repeats herself less on track and
track tasks need fewer runs. Look back at that around 2027-01-01.

## Now (2026-12-25)

She has the page on all track work (`notes/track-overview.md`) and answered: "ok can drop those 5 and fold those 16". Done the same day in `TASKS.md`. She didn't comment on the
order; no objection, so it holds. T-6172 (Construct on a selection, her 12-25 12:40) is planned and checked, handed to the orchestrator, after t7681.
Her three from 12-25 afternoon are planned: T-7828 (track drawn beside a curve gets one curve, so its ramp fits and it bends round platforms), T-7829 (one-way warning only between joined tracks), T-7830 (blueprint look in the
Platforms picture). When each lands, replay or look at her Pasig River Ferry case before asking her to test.
Next for the lead: the design for T-7751 (`notes/T-7751.md`), then T-7434 as a design with a picture.

Her 12-25 evening ask, planned: T-7387 (notes/T-7387-plan.md): arrows and plus stay with a station selected, clicking an arrow picks that track the whole way, a minus beside each plus with the platform moving inward, a tooltip on the mixed
levels icon. Two landings; I look at the screenshot of the bar before she tests.

Detours (when it is done: DECISIONS.md, top of Track). **T-7847, mine to plan** (cause and plan in `notes/T-7847.md`): opening a 0.4 save makes detours (the mend, `wasm/mend.rs`). Same in live: Rybnik - Katowice, polska line 54, game-day-324 line 76. New since live, all 41 saves by `line_stop_s`: only Tarnów - Kielce's way back (641.4 > 732.7 km; its
missing crossover has no room, T-7558-trace) and line 125 (+0.9 km). Reader `a15f1676cb3bd582f` looks for the cause.
Refresh of all 87 lines with a detour (her ask, told her): 24 have exact stops; of 63, 3 cured, 12 with automatic crossovers on. Routing saved lines with a detour again on opening (her yes: "ok that seems fine"; nothing built, never where the player picked) goes into T-7847 if it covers those 3, not by itself.
Lines with exact stops get the grey text and nothing else (her 12-25). T-7681 landing 2, the "Find a shorter route" button, is dropped ("a bit clunky and ideally we would jut automatically do it at some pt"): T-7850, Someday. **Her 12-25: "have we been moving at all our just circling?"** Partly circling: Tarnów - Kielce was
measured 12-23 and traced 12-24 (notes/T-7558-trace.md: no room for the crossover), then found again 12-25. So: read the old notes before starting a reader.
**Her 12-25, on my asking to leave those lines if the fix isn't small:** "i dont wanna just drop things because we've been struggling with them. we should make a judgement that it doesnt matter before dropping", and "is it cuz u keep asking me the same question ive already asnwered?" It was: saved lines with a detour were put to her at 10:08, 13:15, 16:05 and by me twice, each time for a slightly different cause.
Settled, don't ask again: opening a save never makes a line's way longer. It matters (141 km for 1.8 km, by our own load), so T-7847 gets the fix its cause needs, small or not. Before proposing to drop anything: say what a player sees, how many lines or saves, and why that's fine. Before asking: grep asks-log.jsonl for the topic, not the exact case.
Red strips from the orchestrator's detour tour (12-25), replayed in Node on the 14:16 build, scripts in `artifacts/trainworld/scratch/redstrips/`: Boston line 126 "routed rows apart" is real, one joint (node 8427), where two one-way
singles meet a two-way single that starts halfway between them, about 3 m from each on the ground (3.96 in map units, which that check doesn't convert). The line runs. 4 other saves have none (7 more ran out of time), so no task unless a newer save shows it.
Poland's "parted rails" and Boston line 233's "drawn gap" are checks on the page's drawing: the sim's rows for Poland agree with their strokes to 0.5 m. To be looked at again on the next 8800, a task only if they're still there.
`anchor_cut` in `wasm/stations.rs` breaks ties on distance alone when a new station lands level with another on the same piece: rare, no task.

T-7387 landing 1 (d09601be0) looked at 12-25: fine, tried in the game on a quad of 4 pieces with a station. Landing 2, the minus, is next. The T-7681 indent goes in with T-6172.
Gaps (her 12-25: "gap UI is a bit confusing"): T-7844 (crossing tracks marked where they cross, sim) and T-7845 (icons in the flat junction style: "oh yeah those look great, the icons", new texts, app, after it), both planned and approved for 0.5.2. A line broken until a stop is taken off and on: first
landing of T-7751: after a drawing the line gets its crossover, one undo with it (her idea; through `relay_broken`). Look at both pictures before she tests.

## Waiting on her

The new ends rule's words for partway reversals (T-7864, `notes/T-7864-plan.md`, plan check running 12-25 evening). The shorter R48 and the ends rule have her yes ("yes new rules ok."). R48's added words have her yes (12-25: "yeah that rule chagne is fine."): T-7863 (one landing, with the orchestrator) and T-7864, not held for after 0.5.2 (orchestrator: her rule, nothing is left out early). Then: six Discord track reports (`notes/player-bugs-2026-12-24.md`, sixth look), a helper is on them; file from T-7868. Her "all hidden from the player" is for T-7782. javer's loop not used for turning is her 12-02 rule, the quickest turn wins; a waypoint on the loop sends trains round it.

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

Still to look at before she tests: T-7830, T-6172. Looked at: T-7844 (marked where the tracks cross), T-7828 (new track is 10 m off the platform track at Pasig River Ferry, as at Comandante St, again in the tester's pictures 12-25, no fault; the outline is drawn wider than the platform, so it touches the track), T-7387 landing 2, T-7845's panel. In already: T-7844, T-7828, T-7387, T-6172, T-7830, T-7829, T-7681 landing 1. After 0.5.2: T-7782.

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
saves have stay out of the row. The new wording goes into `docs/track-rules.md` as she read it.
**Start from the old wording and change only the words whose meaning changes** (12-25: "can u please not touch the wording of anything in a way that doesn't change the meaning? in general i like the wordings we have"). Holds for all wording, not only rules.

## Her decisions on track

(her words, with dates; the older ones are in `docs/track-rules.md`, `DECISIONS.md` and `notes/rule-history.md`)

- 12-25, exact stops: "every click in exact mode changes literally just one stop. every other stop is fixed." And both kinds of line as a circle, without ends, "might be nice... idk" (T-7864).
- 12-25, Auto-build crossovers off, a new stop whose way on existing track is slow (T-7727 C): "yeah we should do whats consistent". So it goes in on existing track and the usual offer comes with the minutes saved.
  Later that day: "anyone whos using auto build off probably doesn't really want to rely on auto crossovers so we should mostly juts be looking at whats already there idk".
- 12-25, the one-way warning only between joined tracks (R58, T-7829): "i think this rule is fine".
- 12-25, C builds only the selection when there is one (T-6172): "yeah sure"
- 12-25, line variants (T-5456): "line variants is like a p4 some day thing to think about again..."
- 12-23, when the game adds a crossover: "if we need to add an auto crossover for the line to run, yeah of course we should add an auto crossover. if we don't need it / it doesnt save much time then we shouldn't. what would
  thatconsistent rule be?"
- 12-22, on doubling a line: "this crossover stuff seems like we are kinda creeping away from predictability".
- 12-24, crossovers that save time: any edit in Edit stops may add one, price shown once planned; from a panel with Edit stops closed only needed ones.
- 12-24: "waypoints should act almost exactly as normal stops."
- 12-24, a stop or waypoint out of reach goes in and the line shows as broken. No refusal.
- 12-24: using both platforms at the end of a line needs a terminal ("yes").
- 12-24, rules: "you really shoudl be giving me the text before. especially for the rules we're dropping!"
- 12-23, line drawing: "i liek new line drawing i thinkits fine as is basically". No more work on the drawing itself.
- 12-23, on wavy track: "can we drop the correction and do this the right way? and make certain we dont just patch more  corrections?"
- 12-23: drawing onto track with a planned move shouldn't be a refusal (T-7546).
- 12-22: no crossover before the second to last station "for now" (T-7497).
- 12-25: a longer platform may grow to either side; no hover for it; new wording of E31 and E32 fine (T-7818).

## Causes found, and what each recurring bug has had tried

Checked against the code of 4be6c9f4d. Evidence and doubts: `notes/track-overview.md`.

1. **Crossovers are decided at some edits and not others, by two calculations** (14 tasks). Drawing or adding track lays and offers none. The search estimates a spot, the builder looks again and may refuse.
   Tried: a fix per case (T-6889, T-7112, T-7401, T-7404, T-7618).
2. **Tracks are joined by where they lie, never by direction** (8 tasks). An up track can meet a down track and nothing says so. An added track never joins one that already has a join.
   Tried: T-6111, T-6146, T-6150 (each changed the guess), T-6551 (joins stored, which ended the moving), T-7118.
3. **Stops and waypoints are two things** (9 tasks). Tried: about 17 single fixes. The plan to make them one is approved (`notes/one-stop-model-plan.md`, corrected by `T-7782-plan.md`).
4. **The page and the simulation each work out the same answer** (6 tasks). Each earlier ghost and train fix removed one copy.
5. **Old saves and premade networks are repaired line by line** (14 tasks). Nearly done; it shouldn't grow.

Gone as causes: joins, clicked track and shapes worked out again after every edit (now stored); the old line drawing (new one live in 0.5.1).

## Order of work (shown to her 12-25, no objection)

1. What is building or planned now. T-7767 is covered (12-25, `scratch/livevsnew/twoway.mjs`): with automatic crossovers the stop goes in; without, the click offers them and the hover gives no warning.
2. One answer for crossovers: design now, build after T-7727 (same files). First step: what it costs on the Seoul save. T-7750 can go first.
3. Doubling a single joins at both ends (T-7434, needs her word), then T-6660 and T-7418.
4. Waypoints as stops, after 0.5.2: T-7782, T-7781, T-7783.
5. The old line drawing goes (T-7302 with T-7747), from about 12-27, in any gap.
6. T-7546, then the page's copies (T-7763, T-7748).
7. Old saves and premade networks.
8. Fewer rules (T-6334): 104 rows, target 83.
9. Wishes and the held station work.

## Handed over, and waiting

T-7751 landing 1 is on master (6e1aa9084); my gap replay runs as asked (gap drawn: the line runs; one of two gaps: nothing laid). The builder ran it in the game (pictures `scratch/t7751/gap-drawn.png`, `gap-constructed.png`: as asked). 8800 doesn't have it yet: the orchestrator says when, then ask her once, with the new step in `gaps.txt`. Handed over: `notes/T-7751-ways-plan.md`, no warning about a line a direction change fixes.
