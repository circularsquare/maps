# T-6035 plan: her two cores stay free without a 30-second loop

Written 12-10 against master e775d6426; revised the same day with Neon's three fixes (notes/T-6035-check.md item 5).
Read-only: nothing was run but one process listing (Get-CimInstance). Paths are under `trainworld/` unless they start
with `.claude/` or `.agents/`.

## Simplest model and invariant
- **Invariant: every process an agent starts descends from a process that was pinned off the reserved cores when it
  started.** Windows copies affinity (and BelowNormal/Idle priority, and IO priority, T-5179's live check) to each child
  at creation, so nothing has to look again later. There are exactly three such roots:
  1. **The session's own claude.exe**, pinned once by the SessionStart hook it already runs (`.claude/hooks/orchestrator.py
     session-start`): affinity off the reserved cores, and Normal raised to AboveNormal. Its tool calls, subagents,
     background shells, serve.py restarts and headless browsers inherit the mask.
  2. **A detached run's cmd.exe** (`tools/country/start_hidden.ps1`, WMI, so its parent is WmiPrvSE and it inherits
     nothing): its first command pins it (BelowNormal, VeryLow IO), then it runs the .cmd. Covers `rebuildq.py run`, every
     world job, country runs, and the load-invariants/walk launches.
  3. **Tools that already pin themselves** (T-5179, unchanged): gemini_agent, claude_agent, agent_cargo, snap8800,
     snap_wasm, snaptrack (`win_pin.pin_self`), agent-tree, play, Playwright checks (`cores.mjs pinSelf`).
- Read live (12-10): in the app each session is its own claude-code `claude.exe` (under AppData\...\claude-code\2.1.337),
  a child of an Electron utility `claude.exe`. Her typing is in the Electron renderer, not in the session process, so
  pinning the session process does not touch her typing path. In a terminal the session process does draw the TUI:
  AboveNormal is what the loop gave it, and it outranks every agent process on cores 2-15 (T-4623's lag was a narrow
  mask during a hold, with no priority edge).
- **Why nothing simpler works:**
  - WMI process-start events: `Win32_ProcessStartTrace` needs admin; `__InstanceCreationEvent WITHIN n` is WMI polling
    every n s inside WmiPrvSE (itself on cores 0-1); a permanent subscription needs admin and runs as SYSTEM.
  - One standing process (a logon task like the watchdog's): still a poll, still a race (a process runs unpinned until
    the next pass), and one more process to keep alive and check.
  - A job object or pinning the Claude app: children join the parent's job, so the app itself would be limited; we can't
    change how the app starts sessions.
  - Pin at claim time in cores.py: misses unclaimed work, and would lower bench_hold's own run (it claims with its pid).

## What the loop did, and where each part goes
| reserve_cores.ps1 -All -Loop 30 | After T-6035 |
|---|---|
| Invoke-Session: every descendant of every claude.exe off cores, BelowNormal (Idle for compilers), VeryLow IO for cargo/git | root 1 by inheritance; heavy work still self-lowers (root 3). Light children of an interactive session (tsc, git, plain node) run Normal on cores 2-15 |
| claude.exe on all cores at AboveNormal | session claude.exe off cores 0-1; Normal raised to AboveNormal. A claude_agent worker's claude.exe, started BelowNormal by its launcher, stays BelowNormal (its children too) |
| Invoke-Runners: Gemini runners, cores.json claim pids, tw-play browsers, headless Chrome, trainworld builds by command line | roots 2-3: all of these start under a pinned session, a self-pinning tool, or start_hidden |
| Invoke-Terminals: WindowsTerminal/OpenConsole/claude.exe back to all cores each pass | only a bench hold narrows them; bench_hold already restores saved masks at its start and end (bench_hold.ps1:58-71, :97, :161) |
| Invoke-HealUserApps: user apps left narrow by a killed hold | bench_hold's Restore-State replays dead holds' state files at every hold start and on -Restore |
| Reserved follows cores.json cap each pass | the session mask takes the cap at session start (and resume, compact); win_pin re-reads it at every tool start |

## Changes (the worker's tree)
- **tools/win_pin.py**
  - Import `cores` from the tree root (`Path(__file__).resolve().parents[2]` on sys.path), not `twpaths.maps()`, which
    points at the temp folder under `testroot`.
  - `nearest_ancestor(name)`: walks `cores.ancestors()` (cores.py:148, which already drops reused pids) from this process
    and returns the first pid whose image basename equals `name` (case-insensitive), else None. Image name from
    `QueryFullProcessImageNameW`. It never looks past the first match, so the Electron `claude.exe` above a session is
    never reached.
  - `pin_process`: `_PRIORITY_MAP` gains `above_normal`, set only when the current class is Normal. The never-raise rule
    stays: a process at BelowNormal or Idle keeps its class. So a claude_agent worker (claude_agent.py:424 pins its
    launcher BelowNormal before starting claude.exe) is not raised, and its children stay BelowNormal.
  - `pin_session()`: `pin_process(nearest_ancestor("claude.exe"), priority="above_normal", io_priority=None)`; does
    nothing when no claude.exe is above. Fails open like `pin_process` and prints nothing.
  - CLI: `--session` (pin_session), `--ancestor NAME` (pin_process of nearest_ancestor(NAME) with the defaults:
    BelowNormal, VeryLow IO). Docstring line 83 and top docstring: the session pin and start_hidden are the roots.
- **tools/country/start_hidden.ps1**: the WMI CommandLine becomes `cmd.exe /c` of: python `win_pin.py --ancestor
  cmd.exe`, then `&` (not `&&`: a failed pin still runs the job), then the .cmd; the whole wrapped in one more pair of
  quotes (cmd /c's rule for more than two quotes). win_pin.py is this tree's (`$PSScriptRoot\..\win_pin.py`). Python:
  `<root>\venv\Scripts\python.exe` if it exists, else the main maps root's (two levels above a `.tw-trees\<name>` root),
  else `python`, the same order as checks/cores.mjs `pythonExe` (:29-33). Output and the pid it prints are unchanged.
  Header comment: one line.
- **tools/ops/bench_hold.ps1 `Reset-Terminals`**: `claude` leaves its name list (it would put session processes back on
  cores 0-1); claude.exe masks come back through Restore-State like every other process. Comment at :46 rewritten.
- **.agents/hooks/orchestrator_agy.py** `_ORCH_ALLOW` (:74-76): `reserve_cores` leaves the description and the regex.
- **Docs**: docs/orchestrator.md "At takeover start" loses the "Cores 0-1 are hers" bullet (:135-136);
  docs/orchestrator-world.md:30 drops `reserve_cores.ps1`; docs/code-map.md:543 lists bench_hold only and :523 says
  win_pin pins sessions and detached runs; checks/cores.mjs:48 and tools/edit_bench.mjs:101 comments name win_pin
  (edit_bench's: an interactive session's light children run at normal priority on cores 2-15).
- **DECISIONS.md** (checks/workflow area): the loop went for pin-at-start; the lie: light children of an interactive
  session run Normal, not BelowNormal; a cap change reaches a session at its next start, resume or compact;
  Antigravity's own light commands are not pinned (its trainworld tools pin themselves).
- The worker never edits `.claude/*` (below) and never stops the running loop.

## For the settings changer (.claude/*, exact text)
The hook call fails open, so these edits may land before or after the tree: until win_pin has `pin_session`, the import
or the call raises inside the try and nothing happens.

1. **.claude/hooks/orchestrator.py**, docstring line 3. Replace
   `    session-start  prints this session's id and where each project's handoff stands`
   with
   `    session-start  prints this session's id and where each project's handoff stands, and pins this session's`
   `                   claude.exe off Anita's reserved cores (trainworld/tools/win_pin.py pin_session, T-6035)`
2. **.claude/hooks/orchestrator.py**, a new function just above `def session_start(data):`:
   ```
   def pin_session():
       """Pin this session's claude.exe off Anita's reserved cores once; its children inherit it (T-6035). Silent."""
       try:
           sys.path.insert(0, str(MAPS / "trainworld" / "tools"))
           import win_pin
           win_pin.pin_session()
       except Exception:
           pass
   ```
   and `session_start`'s first line becomes `    pin_session()` (before `sid = data.get("session_id", "")`).
3. **.claude/skills/takeover/SKILL.md** :17-18. Replace
   ``read and claim that file wherever the steps say `notes/handoff.md`; skip the board's orchestrator name, the board``
   ``watch, `reserve_cores.ps1` and "At takeover start" (the main orchestrator's); steps 4-6 concern only a previous``
   with
   ``read and claim that file wherever the steps say `notes/handoff.md`; skip the board's orchestrator name, the board``
   ``watch and "At takeover start" (the main orchestrator's); steps 4-6 concern only a previous``

## Landing order
1. The worker's tree lands. The running `reserve_cores.ps1 -All -Loop 30` keeps running: PowerShell has the script in
   memory, so deleting the file does not stop it. Nobody stops it yet.
2. The settings changer lands the three `.claude/*` edits above (they can also go first: see above).
3. Only after both: the orchestrator stops that one loop PID (matched on its command line and name powershell.exe,
   never broad), since its Invoke-Terminals would put new session pins back on every core each 30 s; runs
   `venv\Scripts\python.exe trainworld/tools/win_pin.py --session` once from its own shell (`--query --pid <its
   claude.exe>` should read 0xfffc AboveNormal with cap 14); removes the reserve_cores lines from notes/handoff.md
   (:7, :156) and notes/handoff-world.md (:67). Other open sessions pin at their next start, resume or compact.
- A handover between 1 and 3 ends the loop with the old session and it can't be restarted (file gone): the new
  orchestrator runs `win_pin.py --session` itself and lands step 2 first thing.

## Deletes
- `tools/ops/reserve_cores.ps1` (328 lines), its takeover step, its Antigravity allowlist entry, and its doc lines above.
- `claude` in bench_hold's Reset-Terminals.
- Copies of the reserved-core rule drop from three to two (`win_pin.compute_reserved`, `cores.mjs readReserved`); the
  ps1's `Update-Mask` goes.

## Readers, from a search
- **reserve_cores.ps1** (owner: none after; deleted): docs/orchestrator.md:135-136; .claude/skills/takeover/SKILL.md:18;
  docs/orchestrator-world.md:30; docs/code-map.md:543; checks/cores.mjs:48; tools/win_pin.py:83; tools/edit_bench.mjs:101;
  tools/ops/bench_hold.ps1:46; .agents/hooks/orchestrator_agy.py:74-76; tools/test_worker_allowlist.py:415 (a refused
  command spelled with the name; still refused, no edit); notes/handoff.md:7, :156 and notes/handoff-world.md:67
  (orchestrators' files: the orchestrator edits them at landing); older notes are history, untouched.
- **win_pin.pin_process** (owner win_pin.py): pin_self :321, main :470; callers pass below_normal or idle, unchanged.
- **start_hidden.ps1** (owner tools/country): checks/load-invariants.mjs:73, checks/walk.mjs:62 (both -NoChildren, read
  the pid line); docs/adding-a-country.md:26, :242; docs/orchestrator-world.md:72; docs/code-map.md:551. Contract unchanged.
- **orchestrator.py session_start** (owner .claude/hooks): .claude/settings.json SessionStart; .agents/hooks/orchestrator_agy.py
  loads the module but its own `session_start` (:34) never calls this one, so Antigravity sessions are not pinned by it.
- **cores.ancestors** (owner cores.py:148): cores.py `cmd_claim`, `enclosing`; win_pin is a new reader.

## What the player will see
Nothing: no game code changes. For Anita: no window, no new step, and cores 0-1 stay free across handovers because each
new session pins itself. One change she might notice: after a fresh app start, the Claude app and Windows Terminal run at
normal priority instead of above normal (they keep every core, and cores 0-1 stay free for them).

## Edit time and derived state
- **Edit time ok**: no game code. Session start gains one ancestor walk (a few process opens) inside a Python hook
  already running; a detached run gains one Python start (about 0.2 s) before its job.
- **Derived state: none.** The pin lives on the process and Windows copies it to children; nothing is stored or re-checked.

## Done command and tests
- **New tools/test_win_pin.py** (Windows-only parts skip elsewhere; every child started with CREATE_NO_WINDOW):
  - `nearest_ancestor` with `cores.ancestors` and the image-name lookup patched: returns the nearest pid with the name
    when two match, and None when none does.
  - `pin_process(pid, priority="above_normal", io_priority=None)` on a spawned idle child at Normal: its mask has bits
    0-1 clear, its class is AboveNormal, and a grandchild it starts afterwards has the same mask. The same call on a
    child started BelowNormal leaves it BelowNormal (the claude_agent case).
  - start_hidden end to end, from the worker's tree: run `start_hidden.ps1 <scratch .cmd> -NoChildren` (powershell,
    windowsHide), where the .cmd writes `win_pin.py --query --json` to a temp file; wait on the printed pid
    (WaitForSingleObject, no sleep loop); the query shows bits 0-1 clear, BelowNormal, IO very low. WMI gives the job the
    default user environment, not testroot's, so it reads the real cores.json: assert bits 0-1 clear, never a mask from
    the test's cap.
  - Fixtures: copy tools/test_cores.py (:14-37, Nesting :40-62): `testroot.make(self)` gives the test its own ledger, so
    `cores.py cap` sets a known cap and the expected mask in the in-process tests follows from `compute_allowed_mask`;
    children run with CREATE_NO_WINDOW and real parent links.
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_win_pin.py trainworld/tools/test_cores.py trainworld/tools/test_worker_allowlist.py`
- `powershell -NoProfile -Command` parse check of bench_hold.ps1 and start_hidden.ps1 (`[ScriptBlock]::Create`).
- `node trainworld/checks/gates.mjs --change tooling`
- Budget: Tooling, no game runs, no benchmarks.

## Production files
- Worker: tools/win_pin.py, tools/test_win_pin.py (new), tools/country/start_hidden.ps1, tools/ops/bench_hold.ps1,
  tools/ops/reserve_cores.ps1 (deleted), .agents/hooks/orchestrator_agy.py, docs/orchestrator.md,
  docs/orchestrator-world.md, docs/code-map.md, checks/cores.mjs (comment), tools/edit_bench.mjs (comment), DECISIONS.md.
- Settings changer: .claude/hooks/orchestrator.py, .claude/skills/takeover/SKILL.md.
- Orchestrator: notes/handoff.md, notes/handoff-world.md.
- Overlap: T-6032 (open, tree t6032) touches the worker runners, not win_pin or these files; T-6034/T-6036/T-6038 touch
  board/watch.py and serve.py only.

## Estimate
- About 115 lines added, about 350 removed (328 of them the ps1). Closest finished tooling landings: T-5955 (+145/-53, two
  ops scripts, Neon) and T-6032 (+193/-97, planned at 45 min, Neon). **About 50 min, Gemini Neon**, plus a few minutes for
  the settings changer.

## Gaps, with owners
- Sessions outside maps (shonei, celia, transituniversalis) are no longer kept off cores 0-1: today's loop walks every
  claude.exe on the machine. Covering them needs the same `win_pin.py --session` line as a SessionStart hook in her user
  settings, for both accounts (~/.claude and ~/.claude-2). That is her config. Ask Anita: sessions in her other projects
  lose the loop's cover; add the one-line session-start pin to her user settings for both Claude accounts so they stay
  off cores 0-1 too?
- Antigravity's own light commands (not its trainworld tools) run unpinned; its hook tree is unknown until one runs.
  A follow-up only if she runs an Antigravity orchestrator again and it shows up.

edit time ok
derived state: none
visible: nothing in the game; she never starts the loop again, and nothing opens a window
VERDICT: simplest
