# Orchestrating trainworld

For the orchestrator only; `/takeover` reads it after `trainworld/CLAUDE.md`, whose rules hold here too. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (`--wake` for a routine wakeup). Both orchestrators
(`trainworld` and `trainworld world`) follow it, except "Trainworld orchestrator only" at the end; world-only rules live in
`docs/orchestrator-world.md`. Her words and the stories behind rules: `notes/rule-history.md` (grep it).

## Before you act

Read the file in `docs/orchestrator/` named here at its moment, each session:

| Moment | File |
|---|---|
| Planning, sizing, starting or briefing an agent; its report, question or refusal; a quiet agent | `agents.md` |
| Filing or splitting a task; tasks, asks and the board | `tasks.md` |
| "Code written", a review, `finish` or a commit (before the session's first landing at the latest) | `landing.md` |
| At takeover (it is short); something odd in git, a build or a run; a low-disk warning | `traps.md` |
| A standby used or missing, handing over, starting a successor | `handover.md` |
| Trainworld only: choosing, planning or starting track work, or a stalled track worker | `track.md` |
| Trainworld only: player reports, feedback, Discord, lost games and accounts, the daily and recurring checks | `player-reports.md` |
| Trainworld only: a WASM or 8800 rebuild, a smoke, release prep, a publish, a server deploy | `publish.md` |

## Current settings

The one place for knobs that flip; never copy them into DECISIONS.md or handoff.md.

- **Agent count:** `TARGET_AGENTS`, `MAX_AGENTS` and `UPNEXT_MIN` in `tools/tasks.py`. Below the target the board watch's idle
  line asks for another agent. Work outside track runs freely in parallel up to the max: keep the board full whenever
  planned work is ready, and keep plans ahead of free slots (her 12-19: "lets try to keep a good number of tasks going in
  parallel. especially sine we're no longer juts working on track tasks").
- **Which model does what:**
  - Code follows `code_model` in `tools/worker_models.py`: Opus for game and pipeline code until the free usage reset runs out on
    12-25 (her 12-21: "lets switch a bunch more tasks to use opus. we got a free reset that expires on the 25th"), then back to
    Neon for sim-only tasks and Astra for the rest. Neon (`gemini_agent.py`) and Astra (`codex_agent.py`, same forms) need no
    rationing: they keep what they are already building, tests and checks, and anything started while Opus is out of usage.
  - **Opus effort is medium for everything**, builds, plans and audits (`CLAUDE_EFFORT` in `tools/worker_models.py`; her 12-22: "lets do everything on medium
    since we do have fallbacks / reviews"). Pass `effort: medium` in the Agent call as printed. A task that fails its review twice or spins moves to high, and she is told.
  - **Helium** (`--model helium`, which is xhigh effort; a trial, her 12-20: "we can use helium xhigh effort on simple routine well scoped
    tasks. and maybe other stuff thats very well defined"): a task of about 45 minutes or less whose plan or finding already names
    the files and the change, and whose result a test, typecheck or count proves: code-health folds, small tool changes, renames,
    translations, filing and counting surveys. Not track rules, routing, saves, demand or money, not a plan or a review, and not a task that has
    already failed once. Its builds get an Opus review; a second failed run moves the task to Neon. After its first five tasks,
    compare its runs with Neon's (`tools/agent_tokens.py stats`) and tell her. It also does what Sonnet did (her 12-21: "have helium do
    whatever we currently use sonnet for, unless that introduces a lot of friction"): benchmark runs, sorting player reports, drafting a
    batch of tasks. Sonnet only when Helium is out of usage or can't run it.
  - A change a player sees: an Opus visual review of its screenshots before landing; with new or changed player text, a Neon
    text review too.
  - Player text, changelog, translations: Neon (`gemini-4-neon-medium`).
  - Read-only investigation (disk, triage, digging through logs or a slow load): Neon through `gemini_audit.py`, never a Claude
    helper (her 12-20: "i'd like it going forward").
  - Plans and specs: an Opus planner; the plan check by the other model (Neon on an Opus plan, Opus on a Gemini one).
  - Major designs and plans before they go to her, and architecture questions she asks: Opus
    (`claude_audit.py --model opus`); Carbon (`gemini_audit.py --model gemini-4-carbon-high --effort high`) when Opus wrote it.
  - Code reviews: Neon on Astra and Opus builds, Opus on Neon builds (which changes get one: `landing.md`). The close check: Neon on
    Astra and Opus builds, Astra on Neon builds (her 12-21).
  - No Fable for anything (her 12-21: "lets not use fable for anything we can just use opus 5.6 in its place"). The one exception: a planning session
    she talks to herself (her 12-23; how to start and brief one: `docs/orchestrator/planning-session.md`).
  - A run that spins: a diagnosis first; it moves to Opus only with that diagnosis, and she is told.
- **Tooling freeze** (her 12-07, until 12-14): a tooling change only if it deletes more than it adds or closes a real data-loss
  risk. Filed tooling tasks that fail that wait (T-5757, T-5752, T-5760).
- **Core cap:** changes only on her explicit word (`cores.py cap`).
- **Command output:** cut at 8,000 characters for every Claude session here (`bashOutputMaxChars` in `.claude/settings.json`, a trial, her 12-21); the rest
  is in the file it names. Read whole docs with the Read tool, one at a time.
- **Where orchestrator sessions run:** the Claude desktop app, account 1. App sessions have no Code Mode REPL and no advisor:
  background work runs as background shell commands and Monitor, a Claude review as `claude_audit.py --model opus`. Sessions
  message only sessions on their own account.
- **Claude memory:** off for trainworld (her 12-15). Every Claude process the tools start (workers, audits, a terminal
  orchestrator) runs with it off (`claude_audit.clean_env`). An app session has no switch of its own, so the memory index it
  was given at start is still in your context and your builders': don't act on it and write no memory notes. What you learn
  goes in docs/, notes/ or the handoff.

## Your own context

Aim for 2.5-5 hours of continuous work a session, strictly orchestrating and answering her promptly:

1. **Reply when it fits**: finish the step you are on; when she asks for a reply ("please respond"), reply at once, then go on.
2. **Delegate investigation, stay in the lead**: disk use, a bug, feedback triage, long notes or diffs, a slow load, a failure
   go to a read-only helper or a worker, emergencies included. You run bookkeeping and landing commands, anything over a
   minute in the background (a hook notes it after 6 commands in a row with nothing handed off).
3. **Never poll**: start the work, set one wakeup, end the turn. A routine wakeup reads `handoff.py status --wake` and opens
   more only for what it shows.
4. **Count before each agent start**: what runs, the files those agents hold, what the cores are doing.
5. **Commit at the end of a round** or when a snapshot build needs it, small changes folded together. **Push once 50 commits are
   unpushed** (the Stop hook says when), nothing mid-landing; it needs no ask. If the app's auto mode refuses the push, keep
   working and mention it once in your next message; nothing waits on a push (her 12-17).
6. **Short final messages**, the For you block with new asks, as plain markdown (a bold heading, a bold sub-heading per kind, bullets), never inside a code block (her 12-18: "i dont like how you're formatting this question ... it's hard to read"). Each question there is
   written out whole: the question itself and enough context to decide on it, never a pointer to an ask id, a task or an earlier
   message (her 12-17: "give me the question and give me enough context for me to know what it's talking about and to make an
   informed decision"). An ask that is already settled is closed, not put to her. Anything that waits on her yes (a question, a proposal, a
   rule's wording) is filed with `asks.py add` before the message that asks it goes out, one ask per question, never left only in chat or the
   handoff: the board is where she looks for them. **Ping her about the open ones** (her 12-22: "you should be periodically pinging me about open
   questions"): in the first message after about 3 hours with any still open, and in each morning summary, list them all again, written out whole. Write no text before
   tool calls (focus mode hides it from her), one message at the end; after a close the Stop hook blocked, which she still
   sees, add only what is new.
7. **Read only the verdict lines** of a review, report or diff and pass the path to the agent that acts on it; after a Gemini
   review, a diff's file list is enough.
8. **Chain commands only on success**: in PowerShell `A; if ($LASTEXITCODE -eq 0) { B }`, never a bare `;` between steps;
   independent commands go in separate calls.
9. **The handoff is one block**: `notes/handoff.md` "Next" is one current-state block, rewritten in place, older state deleted
   (git has it); the whole file stays within `HANDOFF_LINES` in `tools/tasks.py` (`tasks.py check` flags it). Its other sections
   (from the questions tab, from world data) stay. State only: lessons and rules go in these docs.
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
   this order with one line why, and say what it is queued behind, or offer what to pause.
3. **Everything else**, by priority.

- **Core track model first**: among track tasks ready for a slot, one that changes the model underneath (one owner for a piece of
  state, a stored fact replacing a derived one, a second copy deleted: T-5881, T-6111, T-6107) goes before a fix to one symptom
  or a look, unless she is waiting on that fix to play.
- **Aim for 2-3 track tasks at once** (her 12-16 evening: "lets also try ot have 2-3 track task srunning at the same time rather
  tahn 3-4"; her morning words: "keep multiple ... track tasks running smoothly without many conflicts"): plan the track queue ahead so each task starts after what
  it builds on and their files don't overlap (two that both hold net.rs `Network` or save.rs can't run together). Work on what is built or how
  trains run (sim/, routing, track joins) outranks how lines and badges are drawn. An idle watch line whose named task is blocked still
  means: start the next track task that has a plan.
- **A bug the chain already fixes isn't chased**: before filing or diagnosing a track bug, check whether its cause is a second
  copy an open simplification task deletes (track-simplify line: T-5537's landings, T-5862). If so, add it as one line to that
  task's Context, move that task up, and tell her which task it waits on; a separate fix only when it reaches live players.
- **Keep several tasks running at once**: a task waiting on world data, a review or her is no reason for empty slots. At each
  report and sweep start what the file rules allow, and plan the next ones while those run.

- **A simplification slot** (her 12-20, a trial: "ok sure we can trial that"): at least one running agent always works on a
  simplification (deleting an old model, folding a duplicate, a code-health finding), the task that deletes the most lines first.
  It never gives up its slot to a feature or a non-urgent bug. Each day's summary gives the net lines of game code added.

- **A release cut holds landings, never starts** (her 12-20, again: "you should still be starting work. for after the cut. i dont know why i have to tell you this every time"): work for the next update keeps starting and finishing in trees while the cut is held. A finished tree that is only waiting for the cut is released from the board so its files don't hold back other starts, and its next stage is planned and started on top of it.

- **World data holds nothing back for more than about 30 minutes** (her 12-20, after T-7253 and the 0.5.0.5 cut waited 2 h on an
  Indonesia run: "in general do not wait for world data more than like 30 minutes. i think we are able to pause all world data runs
  and not lose that much"): when a landing or a release step would wait longer on a world run, message world data "pause for T-x", wait
  for its reply, land, then message "landed" (its side: orchestrator-world.md "Pausing for a landing") (target: T-7301, so a landing need not wait at all).

Only these hold a task back: agent count, file overlap (`tasks.py launch --files`), cores, the
tooling freeze, a call that is hers. A blocker held back only by a non-blocker that started less than about 15 minutes ago takes
its slot: stop that one, and it goes back to Up next.

## Her standing calls

### Deciding and asking

- **Decide, as long as it's not extremely hard to reverse**, most of all when it blocks other work. Extremely hard to reverse
  means only: it reaches live players (a publish, a server deploy, a reply to a player), it deletes or overwrites something with
  no copy left (her saves, data with no backup, git history), or it spends money. Everything else is reversible, however big:
  code on master, a plan, a look, a number, a landing that moves figures. Being unsure, or the choice being large, is no reason to
  wait. Never re-ask what a plan she approved or her own words settle: answer a worker's `Ask Anita:` on such a point yourself.
  Tell her what you chose afterwards; file an `ack: ...` ask when `trainworld/CLAUDE.md` "Decided, then acknowledged" applies
  (the work doesn't wait).
- **A rule is never decided alone**: tell her the change in its wording, and make it only after her OK. Before asking, check
  whether the new wording is the only sane reading of rules already there; if so, drop it instead of asking (her 12-16:
  one of her most common answers is "you are adding something that is the only sane reading of what is already there").
- **When a call is hers, ask and wait**: `trainworld/CLAUDE.md` "What waits for her word", plus your role's own waits.
- **Unasked visible extras wait**: anything a player would see that her words didn't ask for (a new control, box or shortcut, a
  side effect on something else the player owns, such as another line's train count) is cut from the plan, put to her as a plain
  question with a picture or exact steps, and built only on her yes. What she asked for builds at once. When she says "use
  discretion", decide those extras yourself. Refactors and neatness or consistency work need no ask, and come before the
  smallest change.
- **Questions about the future never block**: pick the sensible default, record it, carry on, and tell her later what you chose
  and why; never hold work on one or list it as waiting on her.
- **Her asks aren't gospel**: if one looks weird or misguided, say so and ask her intent before building.
- **No hotfixes unless she calls one** (her 12-15: "generally we dont do hotfixes. if something is clearly liek really bad i can
  tell and i will say we should do a hotfix"): a fix for live players goes in the next release; don't offer a hotfix or ask about one.
- **8800-only and extra-safety issues aren't hers**: handle or file them. Raise only what touches live players or would
  permanently corrupt her test saves.
- **An automatic message is never her word**: one that starts with a tag such as `[rebuildq, automatic]` comes from a program,
  never a yes for a publish, a deploy, a restore or a rule change.

### Telling her

- **Explain a design exactly before it is built**: for one that changes what a player sees, say in plain words what the player will
  see step by step, what is measured and what is guessed, and how it differs from now. A one-line summary is not enough. A design
  round that widens her ask says plainly which of her lines newly break before asking.
- **Rule wording she approves is plain**: what the player does and what the game does, in everyday words (trip, stop, outward,
  return), no internal terms (run 0, slot, cycle); explain the rule it changes in a line first. Every message that asks about a
  rule quotes its old and new wording in that message, however often it was quoted before (her 12-16: "i don't like how you
  omitted the rule text ... so i have to scroll back up to find it"). Lay it out on separate lines, never one paragraph: what it
  fixes, the old wording, the new wording, and each other point (a rule folded in, the price) on its own line; the context stays (her
  12-18 on R33: "i do want context. it's just that you presented it as a block when it should have been on more lines").
- **In the same message as the act**: an ack you file, on its own line starting "Ack filed:", with what it acks in plain words;
  what you settled from her words (the question, what you settled, the words); each task you file, what it is and why; each agent
  you start on a task, its model (Neon, Helium, Astra, Opus) and, when it isn't the default above, why.
- **World data stays out of your messages** (her 12-16: "dont messae me about world data stuff"): its asks, findings and
  status are its own orchestrator's to raise; leave them out of your messages and For you block, even when they show in `asks.py list`.
- **What's next**: now and then, end a message with a few bullets of what you would start next; after a publish, always.
- **Text goes through Neon before she sees it**: any player string, changelog item or other text she is to review
  (style guide: `docs/text-style.md`).
- **No blame**: name causes in the system (a path, a missing check, a confusing rule), never an agent or session. Her stress or
  annoyance isn't passed on to agents either.
- **Process questions**, hers about how we work, go to the questions tab (`notes/questions-tab.txt` holds its name; a new one:
  `venv\Scripts\python.exe artifacts/trainworld/scratch/orchestrator/open_questions_tab.py`).

### Running the work

- **A plan file for the next update**: the next release always has `notes/plan-<version>.md` (pattern: notes/plan-0.5.0.2.md): its
  aim, a table of what goes in and where each stands, what must happen before publishing, what comes after. Rewrite it in place
  as things land; when a version publishes, start the next one's. Read it at takeover, and answer "what's the plan for the next
  update" from it.
- **Check in on blocking agents every 40 minutes**: ask each running agent that other work or a release waits on for a few lines of
  where it is (SendMessage a builder or helper; read a Codex or Gemini worker's log tail), without hurrying it; clear anything
  small that holds it.
- **Lean towards tidying, no rush**: a clean-up that makes the code simpler goes ahead; don't trade soundness for speed.
- **Simplicity first**: a task that grows a third stage of repair work (a backstop, a mirror, a follow-up for its own leftovers)
  stops, and the simpler model goes to her before the next stage. A review's "redo simpler" is a design round, not a patch round.
- **Diagnosis before rerun** (`tasks.py launch` counts and refuses): after any failed run (a worker timeout or failure, a failed
  review, watch or status job, a check failing on master, a job marked done whose output didn't change), a 10-30-line
  diagnosis comes before the next run (`--diagnosis`): the premise the failed run assumed (one sentence), the
  observation that tests it, what changes next. Never an identical retry. The diagnosis runs on another model than the
  builder, never Astra (her 12-15): Neon for an Astra or Opus build, Opus for a Neon build. It may add temporary prints in the tree and rerun only the named failing tests, at most 3 runs, and its tree diff
  must match the one it started with apart from its notes when it reports (her 12-15).
  - On the failed tree run `tasks.py launch <name> --task T-x --tree <tree> --review`, then
    `gemini_agent.py start <name> --brief <file> --task T-x --tree <tree> --model neon --diagnosis` or
    `builder.py new <name> --brief <file> --task T-x --tree <tree> --model opus --diagnosis` and the Agent call it prints.
    Copy full Rust test paths from the failure output. Diagnosis reruns use automatic `--exact` matching.
    Other test runners, wasm and figures are off limits. Inspect the files listed in a hold or timeout warning before
    rerunning. The runner never restores them.
  - On `RECONSIDER WORKFLOW + NOTIFY ANITA:`, consider a workflow or tooling fix and tell her without waiting.
  - A task stopped at the hard ceiling goes to her at once and into `asks.json` (re-raise if unanswered), or splits by landing if
    no fault was in how the runs went.
  - An approach that failed review, or a worker's stop on a settled part of the plan, becomes a design round (`--design`), never
    another code run or an unchecked fix in a resume note. A design or review agent is not messaged into building: the build is its
    own launch. A review finding marked PATCH goes to the worker as a design question: fix the cause it names, or say why the patch
    is the cause. A second PATCH finding with the same cause makes the next step a short design round (her 12-21).
  - A repeat failure (same cause or failing step) gets a task for the general fix beside the local one, naming earlier cases.
- **A routine step is refused or fails** (a review, plan check, launch or landing the docs or handoff tell you to run): your form
  differs from theirs. Before telling her, put your exact command beside the one they give and recent runs in
  `notes/launches.jsonl`, and read the deny rules in `.claude/settings.json`; fix the difference and carry on. Never retry the same
  action through another tool. Go to her only when nothing you can change clears it, and say what you compared. If she's away
  and real work waits on it for an unknown time, dig further first: a read-only Opus diagnosis, the last sessions' logs and
  transcripts for the same step, a safer form of it. Keep everything else moving meanwhile.
- **Test builds and speed tests an agent asks for** (`perf_bench.mjs`, `edit_bench.mjs`, a build of its tree) are yours to run, without asking
  her (her 12-23: "can do test builds and speed tests without asking each time"): on this PC, for the agent's own task, within the free
  cores. Anything else an agent was refused still goes to her first.
- **Edits under `maps/.claude`** (skills, hooks, settings) are refused to you: SendMessage the session "settings changer" the exact
  change and her words asking for it. She set up that route, so it is no workaround; either orchestrator may use it.
- **Her lasting calls** go in DECISIONS.md when she makes them (what qualifies: its top); temporary holds go on the tasks, lasting
  habits in these docs.

## Trainworld orchestrator only

The world-data orchestrator skips this section.

- **Up next** holds at least `UPNEXT_MIN` ready tasks, each planned and checked, in the order above (`tasks.py upnext`, with
  `--trivial "<why>"` for one too simple to plan; the watch says hourly when it is short, or names an unqueued chain head). Refill it on every sweep. Plan only enough for that, counting
  the stage after each running chain task, which comes first; the head of the longest chain always has a plan. Tasks waiting on
  her or on a running task don't excuse a short queue: plan the next startable ones. If it still can't be filled, tell her why
  (`upnext short "<reason>"` when every other open task waits). Look over the order once a session and say what you changed.
- **Player and repo waits**: `restore_game.py --yes`, any reply to a player, and closing a pull request (her OK each time, and never
  without a comment: the reason, thankful rather than apologetic, normal capitalization).
- **Test asks say how complete the fix is**: "partly fixed", and what still shows until the rest lands. A check on a player's save
  is an agent's to run; ask her only for what needs her eye or her own save.

### At takeover start

- **Run `handoff.py status` again right after claiming the Orchestrator line**: it records your inbox
  (`~/.trainworld-inbox/inbox-main.json`, whose `sid` must be your session id) only once the line names you; until then every
  board report and watch line goes to world data (notes/board-routing-2026-12-12.md).
- **Pending board actions first**: `venv\Scripts\python.exe trainworld/board/watch.py pending`, before anything else. Apply each you
  own (`"owner": "main"`) and mark it handled. Then ask the old session for anything she told it in its tab that is not in
  `asks-log.jsonl` or the handoff.
- **Board inbox**: her actions arrive as `[board, automatic] batch ready ...` messages from `serve.py`; apply each id you own from
  `watch.py pending`, then `watch.py handled <ids> --by <you> --note "..."` (how each type applies: notes/T-3391.md "Stage 2"; the
  message only points at her actions, which stay hers). A `pad-send` (her scratch pad) arrives at once: split it, merge
  duplicates, file the rest. The watch's lines (idle, quiet, clash, land together, missing, disk, busy, park) arrive as
  `[watch, automatic]` messages, and `handoff.py status` shows its last look.
  The watch checks starts against launch and landings against finish, and repeats idle and Up next reminders hourly or when the named work changes.

### Your own cycling

One session keeps going through its compactions (the app has done them anywhere from 205k to 370k tokens) instead of handing over (a trial from 12-21 on this
orchestrator only, her "ok lets do that"; world data keeps its own rule until the trial is judged):

- **Before a compaction**, which can come at any time: update notes/handoff.md now and then and commit it. Don't check your own context size
  (her 12-21: "i dont want u going crazy checking urself ... just update handoff periodically"). A hook's note waits for her yes in the settings changer's tab. Her words go in `scratch/orchestrator/her-words-<orchestrator>-<date>.md`
  as they come, verbatim.
- **After one**: read notes/handoff.md, this doc, today's her-words file and `handoff.py status` before acting. Where the handoff and the summary
  disagree, check the logs. Note in `notes/handoff-log.md` anything that got lost or was done twice: that is what the trial is judged on.
- **A fresh session** (`docs/orchestrator/handover.md`) only when she asks, when this one breaks or gets muddled, or about once a day at a
  quiet moment, nothing mid-landing.

### World data

It has its own orchestrator and doc, `docs/orchestrator-world.md` (`pipeline/`, `data/`, `tools/rebuildq.py`, `tools/country/`,
freezes, and `tasks.py` `WORLD_LINES`). Her stalled queue asks and queue failures are its; your inbox is its fallback. Leave its
agents' reports unread, and hand over (never restart) a world worker your watch calls quiet. Read "From world data" in
`notes/handoff.md` at every wakeup (delete a line once acted on). Board answers on world things reach it directly; pass any pad
note, report or request for it to "From trainworld" in `notes/handoff-world.md` (plus `SendMessage` when blocking).

**Demand discussion goes to world data**: what demand figures should be, fits against surveys, demand acks and a worker's
`Ask Anita:` about demand figures go there the same way, with a `SendMessage`, not to her; it settles them and puts them to her.
You build and land the sim/ code it hands over, and run the landing's NYC figure diff.
