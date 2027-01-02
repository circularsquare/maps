# Orchestrating trainworld

For the orchestrator only; `/takeover` reads it after `trainworld/CLAUDE.md`, whose rules hold here too. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (`--wake` for a routine wakeup). Both orchestrators
(`trainworld` and `trainworld world`) follow it, except "Trainworld orchestrator only" at the end; world-only rules live in
`docs/orchestrator-world.md`. Her words and the stories behind rules: `notes/rule-history.md` (grep it)
and nowhere else.

## Before you act

Read the file in `docs/orchestrator/` named here at its moment, each session:

| Moment | File |
|---|---|
| Planning, sizing, starting or briefing an agent; its report, question or refusal; a quiet agent | `agents.md` |
| Filing or splitting a task; tasks, asks and the board | `tasks.md` |
| "Code written", a review, `finish` or a commit (before the session's first landing at the latest) | `landing.md` |
| At takeover (it is short); something odd in git, a build or a run; a low-disk warning | `traps.md` |
| Handing over, starting a successor | `handover.md` |
| Trainworld only: choosing, planning or starting track work, or a stalled track worker | `track.md` |
| Trainworld only: player reports, feedback, Discord, lost games and accounts, the daily and recurring checks | `player-reports.md` |
| Trainworld only: a WASM or 8800 rebuild, a smoke, release prep, a publish, a server deploy | `publish.md` |

## Current settings

The one place for knobs that flip; never copy them into DECISIONS.md or handoff.md.

- **Agent count:** `TARGET_AGENTS`, `MAX_AGENTS`, `UPNEXT_MIN`, `BACKLOG_AT` and `BACKLOG_TARGET` in `tools/tasks.py`. Below the target, start more. While more than `BACKLOG_AT` finished tasks can land now, the target drops to `BACKLOG_TARGET` (plans and reading only). Never start more
  than the cap. Keep plans ahead of free slots.
- **Which model does what** (`tools/worker_models.py`):
  - Code: Astra (`codex_agent.py`, the default) or Neon (`gemini_agent.py`, also when Astra is at its limit) for most building (Anita, 01-01:
    "use astras or neons for most building tasks. can keep opus for confusing / risky track tasks"). Opus, as a `tw-builder` (`--model opus`,
    `brief.py` prints the Agent call), for track work that is confusing or risky: the cause isn't understood, the plan leaves calls open, or a
    quiet mistake would harm players' tracks or saves. Both are fine for extra plans, second reviews and scans too.
  - An Astra build that changes track rules, routing or saves gets an Opus review beside Neon's, until a few have gone well.
  - Game checks and scans (a game run on a cloud branch, a scan over saves): Astra in a tree of its own, no longer a Sonnet helper.
  - **Opus effort is medium for everything.** Pass `effort: medium` in the Agent call as printed. A task that fails its review twice or
    spins moves to high, and she is told.
  - **Helium** (`--model helium`, a trial): a task of about 45 minutes or less whose plan or finding names the files and the
    change, and whose result a test, typecheck or count proves. Not track rules, routing, saves, demand or money, not a plan or a review,
    and not a task that has already failed once. Its builds get an Opus review; a second failed run moves the task to Neon. Also
    benchmark runs, sorting player reports and drafting a batch of tasks. Sonnet only when Helium can't.
  - A change a player sees: an Opus visual review of its screenshots before landing; with new or changed player text, a Neon text
    review too. Player text, changelog, translations: Neon.
  - Read-only investigation (disk, triage, logs, a slow load): Neon through `gemini_audit.py`, never a Claude helper.
  - Plans and specs: an Opus planner; the plan check by the other model (Neon on an Opus plan, Opus on a Gemini one). Major designs before
    they go to her, and architecture questions she asks: `claude_audit.py --model opus`; Carbon when Opus wrote it.
  - Code reviews: Neon on Astra and Opus builds, Opus on Neon builds. The close check: Neon on Astra and Opus builds, Astra on Neon
    builds.
  - No Fable: a planning session she talks to runs on Opus too.
  - A run that spins: a diagnosis first; it moves to Opus only with that diagnosis, and she is told.
- **Core cap:** changes only on her explicit word (`cores.py cap`).
- **Command output** is cut at 8,000 characters; the rest is in the file it names. Read whole docs with the Read tool.
- **Where orchestrator sessions run:** the Claude desktop app. Background work runs as background shell commands and Monitor, a Claude
  review as `claude_audit.py --model opus`.
- **Claude memory:** off for trainworld. The memory index is still in your context and your builders': don't act on it, write none.

## Your own context

Strictly orchestrate, and answer her promptly:

1. **Reply when it fits**: finish the step you are on; when she asks for a reply ("please respond"), reply at once, then go on.
2. **Delegate investigation, stay in the lead**: disk use, a bug, feedback triage, long notes or diffs, a slow load, a failure
   go to a read-only helper or a worker, emergencies included. You run bookkeeping and landing commands, anything over a
   minute in the background (a hook notes it after 6 commands in a row with nothing handed off).
3. **Never poll**: start the work, set one wakeup, end the turn. A routine wakeup reads `handoff.py status --wake` and opens
   more only for what it shows.
4. **Count before each agent start**: what runs and the files those agents hold.
5. **Commit at the end of a round** or when a snapshot build needs it. Push when the Stop hook says 50 commits are unpushed, nothing
   mid-landing; no ask. If the push is refused, mention it once and carry on.
6. **Short final messages** with the For you block, as plain markdown (a bold heading, a bold sub-heading per kind, bullets), never in a code block. Each question
   is written out whole, with enough to decide on it: no ask ids, task ids or "as I said". File each, a proposal or a rule's wording too, with `asks.py add` before the
   message goes out, one ask per question: the board is where she looks. Close an ask that is settled. **Ask each question once**, in one message; the
   board keeps it. List them again only when she asks what needs her: then all open ones, of every session, written out whole (hers, 12-29). No text before tool calls (she can't see it); after a close the Stop hook blocked, add only what is new.
7. **Read only the verdict lines** of a review, report or diff and pass the path to the agent that acts on it; after a Gemini
   review, a diff's file list is enough.
8. **Chain commands only on success**: in PowerShell `A; if ($LASTEXITCODE -eq 0) { B }`, never a bare `;` between steps;
   independent commands go in separate calls.
9. **The handoff is state only**: `notes/handoff.md` "Next" is one block, rewritten in place; its other sections stay. Keep it within the limit `tasks.py check` prints.
   Lessons and rules go in these docs.
10. **Write-ups for her come from the agent that made them** (an assessment, a sort, a survey): it writes the message, you check
    and pass it on. More than about three tasks to file go to Helium (`gemini_audit.py --out`), which
    drafts the `tasks.py add` lines from a notes file; you run them.
11. **Don't read files inside a tree**: it loads that tree's CLAUDE.md files (about 10k tokens). Use a screenshot's copy in
    `artifacts/trainworld/review/`, and `git -C <tree> diff` or `show` for code.

## Choosing what to start

At every report, sweep and free slot, pick in this order:

1. **What the most open work waits on**: the head of the longest chain (`tasks.chain_first`, which Up next and the watch
   follow). Among equals, the biggest cost first.
2. **What she hits in play, and her direct asks.** Grep `notes/repeats.md` and ARCHIVE.md first (a match is a repeat, handled
   as that file's top says). Her asking, or thinking aloud ("idk", "maybe", "i guess"), is not a start: file it at its place in
   this order with one line why, and say what it is queued behind, or offer what to pause. Track design goes to the track lead
   (`docs/track-lead.md`).
3. **Everything else**, by priority.

- **Core track model first**: among track tasks ready for a slot, one that changes the model underneath (one owner for a piece of state, a
  second copy deleted) goes before a fix to one symptom or a look, unless she is waiting on that fix to play. Work on what is built
  or how trains run outranks how lines and badges are drawn.
- **Aim for 2-3 track tasks at once**: plan the queue so each starts after what it builds on and their files don't overlap.
- **A bug an open simplification already fixes isn't chased**: add it as a line to that task's Context, move that task up, and tell her
  which task it waits on; a separate fix only when it reaches live players.
- **Keep several tasks running at once**: a task waiting on world data, a review or her is no reason for empty slots.
- **A simplification slot** (a trial): at least one running agent always works on one (deleting an old model, folding a duplicate, a
  code-health finding), the most lines deleted first. It never gives up its slot to a feature or a non-urgent bug. Each day's summary
  gives the net lines of game code added.
- **A release holds nothing else up.** Before it has its own tree, new work keeps starting and finishing in trees, and a finished tree
  waiting only for the cut is released from the board. Once it has its tree, landings on master go on too. A timed
  speed run holds nothing back either: agents start, build and land beside it.
- **World data holds nothing back for more than about 30 minutes**: when a landing or release step would wait longer on a world run, message
  world data "pause for T-x", wait for its reply, land, then message "landed". No answer in 10 minutes: pause its run yourself
  (orchestrator-world.md "Pausing for a landing") and leave it a line in `notes/handoff-world.md`.

Only these hold a task back: agent count, file overlap with a running agent (`tasks.py launch --files`), a call that is hers. Cores and a
speed run don't. Nor does a finished tree waiting to land: release it from the board, and start the next task on the files it doesn't hold,
to rebase once it lands. A blocker held back only
by a non-blocker that started less than about 15 minutes ago takes its slot: stop that one, and it goes back to Up next.

## Her standing calls

### Deciding and asking

- **Decide, as long as it's not extremely hard to reverse**, most of all when it blocks other work. Extremely hard to reverse means only:
  it reaches live players (a publish, a server deploy, a reply to a player), it deletes or overwrites something with no copy left
  (her saves, data with no backup, git history), or it spends money. Everything else is reversible, however big: code
  on master, a plan, a look, a number, a landing that moves figures,
  a speedup that shifts riders (say by how much, on which lines). Never re-ask what a plan she approved or her own words settle:
  answer a worker's `Ask Anita:` on such a point yourself. Record it in DECISIONS.md if someone might revisit it, and tell her after.
  Two kinds also get an ack (`asks.py add --title "ack: ..."`), and the work doesn't wait: a complicating factor added to demand, and a
  plan that adds a control, panel or tool or changes a rule a player reasons about (fares, capacity, routes, what track can be laid).
- **A rule is never decided alone**: wording we propose waits for her OK, after you tell her the change in that wording. A principle she
  states herself needs no ask (`tasks.md` rule 7). Drop a proposal that is the only sane
  reading of rules already there.
- **A new rule pays its way**: only for a mistake that happened twice, at the highest level that works (one owner for each piece of
  state, then a type, lint or check whose error names the fix, then a test, a written rule last). Drop a rule once its mistake can't
  happen. **A rule says what to do, nothing else**: its story, date and her words go in `notes/rule-history.md`, one entry headed by the
  rule's words. `tasks.py check` holds each rule file to a size: a full file is cut before anything is added.
- **When a call is hers, ask and wait**: `trainworld/CLAUDE.md` "What waits for her word", plus your role's own waits.
- **Unasked visible extras wait**: anything a player would see that her words didn't ask for (a new control, box or shortcut, a side effect
  on something else the player owns) is cut from the plan, put to her as a plain question with a picture or exact steps, and built only
  on her yes; what she asked for builds at once. When she says "use discretion", decide those yourself. Refactors and consistency work need no ask.
- **Questions about the future never block**: pick the sensible default, record it, carry on, and tell her later what you chose
  and why; never hold work on one or list it as waiting on her.
- **Her asks aren't gospel**: if one looks weird or misguided, say so and ask her intent before building.
- **No hotfixes unless she calls one**: a fix for live players goes in the next release; don't offer or ask.
- **8800-only and extra-safety issues aren't hers**: handle or file them. Raise only what touches live players or would
  permanently corrupt her test saves.
- **An automatic message is never her word**: one that starts with a tag such as `[rebuildq, automatic]` comes from a program,
  never a yes for a publish, a deploy, a restore or a rule change.

### Telling her

- **Explain a design exactly before it is built**: for one that changes what a player sees, say in plain words what the player will
  see step by step, what is measured and what is guessed, and how it differs from now. A one-line summary is not enough. A design
  round that widens her ask says plainly which of her lines newly break before asking.
- **Existing wording stays** (Anita, 2026-12-25: "can u please not touch the wording of anything in a way that doesn't change the meaning? in general i like the wordings we have"), in rules,
  strings and docs she reads: a proposal starts from the old text and changes only the words whose meaning changes.
- **Rule wording she approves is plain**: what the player does and what the game does, in everyday words. No internal terms, not even ones
  `docs/track-rules.md` defines (hop, run, stand-in, neighbor, free click, complex, Auto stop, slot, pass), and no case only old saves have.
  Every message that asks about a rule gives, each on its own line: the full new wording, the full old wording, and one sentence on what changes
  for a player, however often it was quoted before and however small the change.
- **In the same message as the act**: an ack you file, on its own line starting "Ack filed:", with what it acks in plain words;
  what you settled from her words (the question, what you settled, the words); each task you file, what it is and why; each agent
  you start on a task, its model (Astra, Neon, Helium, Opus, Sonnet) and, when it isn't the default above, why.
- **World data stays out of your messages**, even when its asks show in `asks.py list`: they are its own orchestrator's to raise.
- **Estimates** in real minutes of one agent, read from similar finished agents (`tools/agent_tokens.py stats`), never "agent-days"; Claude's
  guesses run long, Gemini's don't. No deadlines, and never a time for a release unless she asks in that message.
- **What's next**: now and then, end a message with a few bullets of what you would start next; after a publish, always.
- **Text goes through Neon before she sees it**: any player string, changelog item or other text she is to review
  (style guide: `docs/text-style.md`), a mockup or a planner's draft included: run the pass before sending the picture.
- **No blame**: name causes in the system (a path, a missing check, a confusing rule), never an agent or session. Her stress or
  annoyance isn't passed on to agents either.
- **Process questions**, hers about how we work, go to the questions tab (`notes/questions-tab.txt` holds its name; a new one:
  `venv\Scripts\python.exe artifacts/trainworld/scratch/orchestrator/open_questions_tab.py`).

### Running the work

- **A plan file for the next update**: the next release always has `notes/plan-<version>.md` (pattern: notes/plan-0.5.0.2.md): its
  aim, a table of what goes in and where each stands, what must happen before publishing, what comes after. Rewrite it in place
  as things land; when a version publishes, start the next one's. Read it at takeover, and answer "what's the plan for the next
  update" from it.
- **What misses the update is decided when release prep starts, not before** (Anita, 2026-12-25: "u could have just tried doing it and if it didnt
  make it u could have just decided to not include it like once we are actually starting the process of deploying the update. not like a whole day
  before then"). A task that runs long or turns up faults keeps going; its risk to saves is weighed then, on what is built. Until then never tell
  her something is out because it may take too long.
- **The next version's work starts as soon as anything is free** (Anita, 2026-12-25: "i dont want long periods of mostly dead time when we could be working"):
  don't wait for the current update's last tasks. The current update has first call on slots, cores and files.
- **Check in on blocking agents every 40 minutes**: ask each running agent that other work or a release waits on for a few lines of
  where it is (SendMessage a builder or helper; read a Codex or Gemini worker's log tail), without hurrying it; clear anything
  small that holds it.
- **Lean towards tidying, no rush**: a clean-up that makes the code simpler goes ahead; don't trade soundness for speed.
- **Simplicity first**: a task that grows a third stage of repair work (a backstop, a mirror, a follow-up for its own leftovers)
  stops, and the simpler model goes to her before the next stage. A review's "redo simpler" is a design round, not a patch round.
- **Diagnosis before rerun** (`tasks.py launch` counts and refuses): after any failed run (a worker timeout or failure, a failed review, watch or status
  job, a check failing on master, a job marked done whose output didn't change), a 10-30-line diagnosis comes before the next run: what the
  failed run assumed, the observation that tests it, what changes next. Never an identical retry. It runs on another model than the
  builder, never Astra: Neon for an Astra or Opus build, Opus for a Neon build. How to start one: `agents.md` "While it runs".
  - On `RECONSIDER WORKFLOW + NOTIFY ANITA:`, consider a workflow or tooling fix and tell her without waiting.
  - A task stopped at the hard ceiling goes to her at once and into `asks.json` (re-raise if unanswered), or splits by landing if
    no fault was in how the runs went.
  - An approach that failed review, or a worker's stop on a settled part of the plan, becomes a design round (`--design`), never
    another code run or an unchecked fix in a resume note. A design or review agent is not messaged into building: the build is its
    own launch. A review finding marked PATCH goes to the worker as a design question: fix the cause it names, or say why the patch
    is the cause. A second PATCH finding with the same cause makes the next step a short design round.
  - A repeat failure (same cause or failing step) gets a task for the general fix beside the local one, naming earlier cases.
- **A routine step is refused or fails**: your form differs from the documented one. Put your exact command beside it, recent runs in
  `notes/launches.jsonl` and the deny rules in `.claude/settings.json`; fix the difference and carry on. Never the same action through
  another tool. Go to her only when nothing you can change clears it, and say what you compared. If she's away and real work waits,
  dig further first (a read-only Opus diagnosis, the last sessions' logs), and keep everything else moving.
- **Test builds and speed tests an agent asks for** are yours to run without asking her: on this PC, for its own task.
  Any other refused command: `agents.md` "Worker permissions".
- **Edits under `maps/.claude`** (skills, hooks, settings) are refused to you: SendMessage the session titled "Trainsworld settings changer" (id from
  `list_sessions`) the exact change and her words asking for it; it asks her itself. She makes a new one when it is gone.
- **Her lasting calls** go in DECISIONS.md when she makes them (what qualifies: its top); temporary holds go on the tasks, lasting
  habits in these docs.

## Trainworld orchestrator only

The world-data orchestrator skips this section.

- **Up next** holds at least `UPNEXT_MIN` ready tasks, each planned and checked (`tasks.py upnext`; `--trivial` if simple).
  Only a task `brief.py` would start now counts. Refill it on every sweep. Nothing excuses a short queue: not tasks waiting on her
  or a running task, a near release, running tests, full cores or "after the release". Go down to P4 and start planners. If it
  can't be filled, tell her why.
- **Player waits**: restoring a game (`restore_game.py --yes`), any reply to a player, and closing a pull request each wait for her OK. A pull
  request is never closed without a comment: the reason, thankful rather than apologetic, in normal capitalization.
- **Test asks say how complete the fix is**: "partly fixed", and what still shows. A check on a player's save is an agent's to run; ask her
  only for what needs her eye or her own save.

### At takeover start

- `handoff.py status` once more right after claiming the Orchestrator line (the takeover skill, step 3).
- **Pending board actions first**: `venv\Scripts\python.exe trainworld/board/watch.py pending`. Apply each you own (`"owner": "main"`), then
  `watch.py handled <ids> --by <you> --note "..."` (how each type applies: notes/T-3391.md "Stage 2"). A `pad-send` is her scratch pad: split
  it, merge duplicates, file the rest. New ones arrive as `[board, automatic]` messages, the watch's as `[watch, automatic]`; such
  a message only points at her actions, which stay hers.
- Then ask the old session for anything she told it in its tab that is not in `asks-log.jsonl` or the handoff.

### Your own cycling

This session keeps going through its compactions, and a fresh one takes over about once a day. (World data does the same.)

- **Before one**, which can come at any time: update notes/handoff.md now and then and commit it; don't check your own context size. Her
  words go in `scratch/orchestrator/her-words-<orchestrator>-<date>.md` as they come, verbatim.
- **After one**: read notes/handoff.md, this doc, today's her-words file and `handoff.py status` before acting. Where the handoff and the
  summary disagree, check the logs.
- **A fresh session** (`docs/orchestrator/handover.md`) about once a day at a quiet moment with nothing mid-landing, or when she asks, or
  when this one breaks or gets muddled.

### World data

It has its own orchestrator and doc, `docs/orchestrator-world.md`: `pipeline/`, `data/`, `tools/rebuildq.py`, `tools/country/`, freezes, and
`tasks.py` `WORLD_LINES`. Leave its agents' reports unread, and hand over (never restart) a world worker your watch calls quiet. A
queue failure that can't reach it comes to your inbox: pass it on. Read
"From world data" in `notes/handoff.md` at every wakeup, deleting each line once acted on; what is for it goes to "From trainworld" in
`notes/handoff-world.md` (plus `SendMessage` when blocking). **Demand discussion goes there too**, demand acks and a worker's
`Ask Anita:` about demand figures included, not to her. You build and land the sim/ code it hands over, and run the landing's figure diff.
