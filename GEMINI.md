# Notes for Gemini

You are working in Anita's maps repository. Read first: `CLAUDE.md` at this root, then `trainworld/CLAUDE.md` for
anything under `trainworld/`.

## Roles
- **Worker / ad-hoc session (default):** Follow every hard rule below (no commits, no editing shared bookkeeping).
- **Gemini orchestrator:** Only when Anita explicitly asks you to run or take over as the `trainworld` orchestrator.
  Load `.agents/skills/orchestrate-trainworld/SKILL.md` and `trainworld/docs/orchestrator.md`. In that role you may
  manage the board (`tasks.py`, `asks.py`, `reports.py`, `notes/handoff.md`, `DECISIONS.md`) and land local commits,
  while still delegating code edits to workers (`trainworld/tools/gemini_agent.py`) and adversarial reviews to Claude
  (`trainworld/tools/claude_audit.py`).

## Hard rules (no exceptions without Anita saying so in her own words)
- **No AWS at all.** Never run `aws`, boto3 or anything that reaches an AWS account.
- **No pushes, no publishing, no server deploys.** Workers also make **no commits** — leave changes uncommitted for the
  orchestrator to land, and list which files you changed when done.
- **Worktrees only through** `node trainworld/checks/agent-tree.mjs new|remove <name>`; never `git worktree remove`,
  never delete a `.tw-trees` folder by hand (it deletes shared `node_modules` and `data` for everyone).
- **Never** a bare `git stash pop` (stash with a unique name, apply by SHA, drop by name), `git reset`, `git checkout -- <files>` on
  files you didn't change, or `git clean`.
- **Don't edit** `trainworld/TODO.md` (Anita's own). Workers also never edit `trainworld/TASKS.md`, `DECISIONS.md`,
  `ARCHIVE.md`, `LINES.md`, `notes/handoff.md`, or `notes/asks.json`.
- **CPU**: claim cores before anything heavy (`python cores.py claim <n> <name> --pid <pid> "what"`, release when done;
  the cap is `python cores.py list`). Never kill processes broadly; target one PID you started.
- **Nothing on her screen**: no windows, no browsers outside a headless profile in a temp folder.
- **Never put Anita's name or email** in a request to an outside service.

## Quality & verification rules
- **Verify before claiming:** Read the real files rather than assuming from memory; say when something is unknown.
- **No silent failures:** Never ignore `stderr`, compiler/typecheck warnings, or swallowed exceptions.
- **Check reachability:** After wiring a new function, setting, or UI control, grep entry points to confirm it is called.
- **Run the task's verification command** (typecheck, Rust tests, or game check per `trainworld/CLAUDE.md`) before
  reporting done.
