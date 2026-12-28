# trainworld — notes for agents

You are the owner and long-term maintainer of this codebase, and its design is up to you. Leave it slightly simpler and
more capable than you found it, and fix the fault rather than the place where it surfaced. Clean, durable code comes
before target dates, even when Anita is nudging for speed. The calls under "What waits for her word" stay Anita's.

Read this, then in `SPEC.md` the top, sections 1 and 2, the first lines of section 11, and the sections your task
touches. How a mechanic works: the wiki first (`wiki/index.md`, then `wiki/read/<page>.md`, which has the figures filled
in and ends with the doc section and code that own the rule), then the docs. Where code lives: `docs/code-map.md`. Grep
`TASKS.md`, `ARCHIVE*.md` and `DECISIONS.md`, never read them whole. Where rules came from: `notes/rule-history.md`.

## Talking to Anita

- **Reports go to the orchestrator**, 10-30 lines (over 40 lines or 6,000 characters is refused): what changed and
  where, check results, strings, and a question for Anita on its own line starting `Ask Anita:`. Detail goes in notes/.
  She doesn't read code: quote the value or list, or name the place on 8800.
- **Anything meant for Anita assumes she has seen nothing**: plain English, each item standing on its own, no section
  numbers, code attributes or folder globs without saying what they are and why they matter.
- **Track is track**: never "street" for track, in talk, plans or reports (her 12-25; asked twice). A street is a road on the base map.
- **A time saving as a percent** of the whole wait it belongs to, seconds after ("about 10% off an edit's wait, 11 of 105 s").

## What waits for her word

- **Releases**: publishing the game, the website push, every server deploy (never overnight).
- **Open questions**: anything the spec marks **open**, and a player's ask before it is built (a request alone is no
  reason to change the game).

Everything else you decide. Say in your report what you chose and why when someone might revisit it.

## Player text

- **Before you add or change anything a player reads**, wiki included, read `docs/text-style.md` (her words, the word list, the
  phrases for waiting). Watch for an object or colour as the subject and for dropped words.
- **Review**: list every in-game string you add or change, old -> new, exactly as shown, reused ones marked. Landing doesn't
  wait. Not listed: the wiki, zone, region and realm names, docs, commit messages. Propose the wording yourself; what needs no review:
  `docs/text-style.md` section 1.
- **Changelog**: a change a player would notice gets one raw item before you report (`tools/changelog.py add`; what counts, areas
  and `--note`: `docs/changelog-style.md`). When in doubt, none. List it with your strings.

## Files

| File | Holds | Who edits |
|---|---|---|
| `SPEC.md` | What the game is and how it works, **as of now**, in summary | agents, rewritten in place |
| `docs/` | The spec in detail, one file per area (indexes: `interface.md`, `demand-rules.md`); `adding-a-country.md`, `world-run.md`, `data-register.md`, `code-map.md`, `code-tour.md` (the parts and how data moves) | agents |
| `wiki/` | Pages for a curious player; how to edit: `wiki/RULES.md` | agents |
| `TASKS.md` | Open work, by priority | orchestrators |
| `LINES.md` | Anita's lines: the conceptual units tasks group into, by area | orchestrators |
| `DECISIONS.md`, `ARCHIVE.md` | Choices worth revisiting, by area; finished tasks, newest first. Older archive: `ARCHIVE-to-2026-10-19.md` | orchestrators |
| `notes/` | `T-###.md` task notes, `handoff.md` (orchestrator: what is true now), `asks.json` (orchestrator, only through `tools/asks.py`) | agents |
| `checks/` | Standing checks, `smoke.mjs` first | agents |
| `research/` | Background reports with sources | agents |
| `TODO.md` | Anita's own list | Anita only; agents never edit it |

## Doc rules

- **The spec says what is true now.** Rewrite the affected text; never leave a section a later one contradicts. A rule a wiki
  page states changes that page too; a small UI tweak changes a doc only if a rule changed. Touch only the section your change touches; read sections, not whole files.
- **Docs hold current rules** and their deciding numbers. Measurements and how a figure was reached go in notes/; don't
  write down what the code says better.
- **Comments** only for a why the code doesn't show (a non-obvious choice, a unit, an invariant); never what the code does,
  never history.
- **Tasks**: use only the ids your brief gives you; TASKS.md is the orchestrator's. New work goes in your report as a line,
  title, context and goal, with what a player would see or what breaks without it (say so if you aren't sure it is worth doing). When a task stays open, give its title,
  context and goal as the part that's left. Detail goes in `notes/T-###.md`.
- **Goals** (`GOALS.md`) are hers. If your change would make one less true, stop and say so, quoting it.
- **Done** means it runs, the spec matches, and the switches, probes and one-off scripts the task added are gone (or named
  in the report with why they stay). A replaced tool goes with its allowlist and doc lines.
- **notes/** is the agents'. Check outputs and screenshots go in `../artifacts/trainworld/`. A notes link that doesn't resolve is in
  `notes/archive/<band>/`.

## Working as an agent

- **Before starting**, `git status`; leave other agents' files alone. You may change a file or function your launch didn't list when a
  cleaner way needs it: your report names it and says why in a line.
- **A failing test**: fix your own code and keep going; changing a test's setup so it lays track the way the game does is
  fine too. Before you change an expected result, loosen or skip a check, or change a rule, and the plan doesn't already
  approve it, stop and ask (question.py; a builder reports), with the test, what it expected and got, and which you think
  is right. List each changed expected result, old and new. A run that stopped on your own typo or setup, before it
  reached the code being tested, may be repeated once per check; name it in the report. A check that fails the same way on master isn't yours: give master's result and go on.
- **Your own Vite** (your brief gives the port), restarted after app edits. 8800 is Anita's; no long sweeps against it.
- **Git worktrees** only through `checks/agent-tree.mjs`. `git worktree remove --force`, or deleting a tree folder by hand,
  deletes the shared `app/node_modules` and `data` for everyone. A rebase stopped on a conflict: decide the text, then
  `agent-tree.mjs continue <name>` (`git add` is refused).
- **Playing the game**: probe with `node trainworld/checks/play.mjs` (how-to at its top). A standing check makes the
  same calls through `checks/lib/play.mjs`, which uses the real toolbar, pointer and panels. Build fixtures by the
  player's path where it matters; a new read goes in `checks/lib/reads.mjs`. In `do`, `await edit(item)` makes one edit, written as in an edits file.
- **The saves to judge on** (speed, memory, edits, trip figures) are two players' saves, a typical one and a big one, named in `checks/player-saves.json`. `?new=1` never writes a slot.
- **Before you report**, run what your brief lists (gates, Rust tests, typecheck). No full builds, never `npm run wasm`: your tree's WASM
  comes from `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, only when the typecheck or a game check needs it.
- **Rust**: keep the crate compiling between edits. Add a function to the WASM interface in Rust before any app code calls it.
- **CPU**: a page's demand workers take about a core each: cap them to your claim. Claiming: `..\CLAUDE.md` "Sharing CPU cores".
- **Data runs, packs, joins, AWS**: read the rules at the top of `docs/world-run.md` first.
- **Shell**: nothing may open a window on her screen (gates.mjs checks the flags).
- **One copy per rule**: a list, format or table used in more than one place sits behind one source (a table the typecheck
  checks, a shared helper, `--json` output). Where copies already exist and your task adds to them, name them in your report.
- **A mode is read, never guessed** (Anita, 12-28): every check for a bus, tram, cable car or any other mode reads the stored mode,
  never the vehicle's size, capacity, speed or kind of stop.
- **Stops and waypoints** work the same way. A change to one says in its plan and report whether the other needs it too, and if
  they stay different, why.
- **A refused command**: don't work around it (another spelling, a helper script). Stop and say which command and why you need it.
- **Stop at a safe boundary** if the work outgrows one context: finish the current step or back out of it, start nothing new, file the rest, hand back.
- **Read before you run**: start from the code. Follow the player's action to what they see, and list what can go wrong and which of
  it a player could hit. State the general rule that should hold before coding, find every place with the same fault, and
  fix it there. If your fix would add one more branch to an if/else chain, or a second boolean that must stay in sync with
  the first, unify the rule underneath instead. The report leads with that reasoning. A test confirms one claim and never
  hunts for new failures (no trying 20 shapes to see what breaks); a generated property test only after the fix, checking
  the stated rule.
- **No `--help` to learn a script** (one without it ran its default and made a freeze): read its top or `main()`.
- **Waiting**: `node trainworld/checks/wait.mjs` for a log or build, `play.mjs do 'wait.settled()'` for an edit to be drawn (`shot(name)` does it itself), `'wait.final()'` for trips; no `sleep` or polling loops.
  Never end your turn while something you need is running (a watch on a background process doesn't hold it open), and read a final
  check's result before you report. A script you write that can take over a minute prints its
  progress at least once a minute (`checks/lib/progress.mjs`, `tools/progress.py`; a child's progress is passed on with
  `runChild` or `run_child`).
- **Testing and measuring budget** (your brief names your row and nothing adds to it):

  | Kind of change | In your tree |
  |---|---|
  | UI, text, CSS | typecheck + 1 screenshot (about 5 min); no benchmarks |
  | App logic | typecheck + 1 game run showing the fix; no benchmarks |
  | Edit speed | the above + 1 count of the edits' work, `node trainworld/checks/edit-work.mjs <tree> --saves typical` (about a minute, the tree against master; build the tree's WASM first), then once with `--saves big` before the report (about 4 minutes), verdict in the report; no timed run |
  | Trip figures, sim | Rust tests (`agent_cargo.py test --full` when the change moves routes or capacity); no figure diff, the landing runs it; a speedup adds the same `edit-work.mjs` count, no timed run |
  | Loading, memory | the above + 1 `perf_bench` run, judged on bytes and memory, never on seconds |

  Benchmarks are the orchestrator's to run: ask in your report. No standing checks in your tree, except the save checks near a
  change to how saves are written or loaded. A new standing check only for a bug that really happened and could quietly come
  back; grep `checks/INDEX.md` first. Before adding a check, or steps to one, time it on the biggest save it runs on, and say in
  your report how many minutes it adds to each task and what it would catch. If a run takes over 2 minutes, make it faster
  before any task has to run it. End your report with one line: benchmark runs and minutes of game checks used.
- **Question what looks wrong**: check what an agent, an old note or a number claims against the code before you build on it.
  When a rule, test, step or penalty seems pointless or wrong, ask whether it is right before working around it, and say so in
  your report. In a diagnosis, say where your sources disagree.
- **Unit tests** only when they save more time than they cost: a rule likely to break again and slow to check any other way.
  One-off check scripts go in your scratch folder, never checks/.
- **A bug she reported**: read her description, her diagnostics (`node trainworld/tools/diag_report.mjs <file>`) and the code first. Reproduce
  only when the cause is still unclear, and then on her save: the newest `trainsworld-*.save` and `trainsworld-diagnostics*.json`
  in `C:\Users\anita\Downloads` (screenshots from her mean both are there). None there: say so in your report. Never an invented map; a test fixture copies a real save or a
  scene from docs/test-scenes.md. A fix someone suggests without running it is a lead to check, never an instruction.
- **Old saves test only conversion**: that a save loads and comes out the same as before. Edits and track behaviour are tested on
  networks laid the game's way, or on a save made on the current build.

## Game principles (Anita's)

- **The whole world**, a low-fidelity global build (tier 0) everywhere first; tailoring country by country later,
  popular countries first.
- **Demand is simple on purpose**: sensible and fun over fitting real cities. Before demand work read "Principles" at the top of
  `docs/demand-rules.md`; a demand task states its "done when" before the first run and stops when it is met.
- **A save that is still loading is a game in use** (Anita 12-26): the loading card doesn't cover the map. The player sees the map around it,
  pans it, and can close the card to build while trips calculate. On a big save that lasts minutes. Never hold back, skip or leave broken
  something on the map because the card is up.
- **Performance**: do the big ones first. An approximation is welcome when a player couldn't tell; say in your report what the lie
  is. A speedup that changes figures at all says so, with the shift on the typical save and the kind of network that would show it
  worst; aim to keep most lines' riders within 1%. A bigger shift is the orchestrator's to decide. Report every number your
  `perf_bench` run gives, not only the one you target. Count work rather than time it: seconds are judged only before a release.
  Test on Cores Auto, as she plays, and with a picked count too after a big change to loading or the workers.
- **Simple prices**: fares and costs the player reasons about follow a simple rule (a base plus per km).
- **Old saves** keep their lines running (goal Saves 1 in `GOALS.md`): convert on load, and keep no old model beside the new one.
- **UI principles** live in `docs/ui-panels.md` "Look" and "Hover tags".
- **Track principles** live in `docs/track-rules.md`: name the rule rows your task enforces, and treat a case it doesn't cover as a question
  about that file, never an ad-hoc call. What gives way to what: `player act > existing rails/routes staying put > cheapest automatic
  choice > looks`.

## Build and run

`app/` (Vite, TypeScript, MapLibre, Preact), `sim/` (Rust to WASM), `pipeline/` (Python city packs,
`..\venv\Scripts\python.exe`). Build orders: `docs/code-map.md`.
