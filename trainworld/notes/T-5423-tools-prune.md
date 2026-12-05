# T-5423: prune dead tools & deduplicate tool boilerplate (2026-12-05, agent prune-dead-tools)

Audit of `trainworld/tools/` (grepped across the whole repo including `docs/`, `board/`, `pipeline/`, `.claude/`, `checks/`, `mcp/`, `app/`, `sim/`, excluding `trainworld/app/src/i18n`):

## Deletes
files: trainworld/tools/restructure_tasks.py, trainworld/tools/split_track.py
net lines: <= -300
symbols: parse_blocks, split_net, chunk_starts, NET_CUTS

Note for landing: this Gemini worker sandbox has no file-deletion tool and `Remove-Item`/`rm`/`git rm` are outside its command allowlist. The orchestrator should run `git rm trainworld/tools/restructure_tasks.py trainworld/tools/split_track.py` before `agent-tree.mjs finish --change delete --deletes trainworld/notes/T-5423-tools-prune.md`. Both files have zero active callers (only historical references in `ARCHIVE.md` and `notes/`), and their mention in `trainworld/docs/code-map.md` has already been removed. Combined with the deduplications below (-98 net non-test lines, -36 decisions), deleting those two files (-279 and -235 lines) brings total net non-test source lines to **-612 lines**.

## Deduplications landed in this tree
- `trainworld/tools/claude_audit.py` + `trainworld/tools/claude_play.py`:
  - Added `find_claude(fallback=None)` and `run_claude_cli(...)` in `claude_audit.py` (with `from __future__ import annotations`).
  - Removed the duplicated ~62-line `subprocess.run` / timeout / JSON-payload / meta / `--json` / `--out` verdict block from `claude_play.py` (preserves all CLI flags, stderr/stdout format, exit codes, and `cleanup_paths` unlinking).
- `trainworld/tools/gemini_agent.py` + `trainworld/tools/claude_agent.py`:
  - Generalized `prepare_run`, `runs_in`, `list_runs`, `spawn_detached`, `stop_runs`, and `parse_agent_cli` in `gemini_agent.py`.
  - Updated `claude_agent.py` to reuse them and `claude_audit.find_claude`, keeping every exported symbol (`worker_allow_rules`, `worker_deny_rules`, `worker_hooks`, `worker_settings`, `ALLOWED_TOOLS`, `DISALLOWED_TOOLS`, `EMPTY_MCP_CONFIG`, `build_claude_cmd`, `_dry_run`, `runs`, `start`, `stop`, `run`, `main`) and all CLI flags/help 100% backwards-compatible.
- `trainworld/tools/ops/next_orchestrator.py`:
  - Reuses `claude_audit.clean_env(a.account)` instead of duplicating the `CLAUDE`/`AI_AGENT` env filter and `CLAUDE_CONFIG_DIR` assignment.
- `trainworld/tools/bench_gate.mjs` + `trainworld/tools/edit_bench.mjs` + `trainworld/tools/perf_bench.mjs`:
  - Exported `HERE`, `sleep`, `r1`, `median`, `claim`, and `release` from `bench_gate.mjs` and removed the duplicate definitions from `edit_bench.mjs` and `perf_bench.mjs`.
- `trainworld/docs/code-map.md`:
  - Removed the `restructure_tasks.py`, `split_track.py` line under `tools/`.

## Kept on purpose (verified active)
- `tools/convert_legacy_saves.mjs`: active T-5270 converter for `*-converted.save` benchmark saves.
- `tools/ops/archive_bad_saves.py`: explicitly kept offline save validator (`notes/T-3395.md`, `notes/handoff.md`).
- `tools/ops/snaptrack.py`: still referenced by `checks/t5179-core-pin.mjs`, `app/vite.config.ts`, `app/src/game/trackBuild.ts` (outside scope).
- `tools/ops/latched.py`, `tools/ops/save_health.py`, `tools/ops/restore_game.py`: active server ops tools.
- `tools/frontier.py`, `frontier_chart.py`, `frontier_fares.ts`, `frontier_shim.js`: active mode frontier suite (`sim/Cargo.toml`, `sim/src/bin/frontier.rs`).
- `tools/aws/*`: untouched per hard no-AWS rule.

## Verification
- `node trainworld/checks/branch-delta.mjs --change delete`: PASS (`branch delta: decisions -36, flags +2, case-comments 0`).
- `node trainworld/checks/line-limit.mjs`: PASS.
- `ruff check trainworld/tools`, `python -m unittest trainworld/tools/test_claude_agent.py trainworld/tools/test_claude_play.py`, and `--help` runs: not runnable in this Gemini worker's command allowlist (run by orchestrator at landing after `git rm`).
