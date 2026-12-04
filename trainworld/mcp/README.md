# trainsworld Local MCP Server (`trainworld-mcp-play`)

A local Model Context Protocol (MCP) server (JSON-RPC 2.0 over stdio, zero extra npm dependencies) that lets an outside AI agent play **trainsworld** through real pointer and UI actions in a headless Chrome instance.

## Requirements

- Node.js 20+
- Google Chrome (or Chromium via `TW_CHROME` on Linux)
- Playwright (resolved via `PLAYWRIGHT_MODULE`, installed `playwright`, or the `npx` cache — same as `trainworld/checks/lib.mjs`)

## Quick Start

### Claude Desktop / Claude Code / Cursor

Add an entry to your MCP client configuration:

```json
{
  "mcpServers": {
    "trainsworld-play": {
      "command": "node",
      "args": [
        "C:/Users/anita/projects/maps/trainworld/mcp/server.mjs",
        "--url", "https://trainsworld.com/",
        "--max-session-min", "30",
        "--max-rpm", "60",
        "--cores", "2"
      ]
    }
  }
}
```

When running against a local dev Vite (e.g. `http://localhost:6111/`):

```bash
node trainworld/mcp/server.mjs --url http://localhost:6111/
```

When running outside Anita's `maps` repo (no `cores.py` ledger), set `TW_NOPIN=1` in the environment.

## CLI Options & Environment Variables

| Flag | Env var | Default | Meaning |
|---|---|---|---|
| `--url <url>` | `TW_MCP_URL` | `https://trainsworld.com/` | Game URL to open |
| `--max-session-min <n>` | `TW_MCP_MAX_SESSION_MIN` | `30` | Maximum session lifetime in minutes (cap 240) |
| `--idle-min <n>` | `TW_MCP_IDLE_MIN` | `15` | Auto-close idle game and release cores after N minutes |
| `--max-rpm <n>` | `TW_MCP_MAX_RPM` | `60` | Maximum tool calls per rolling 60-second window |
| `--cores <n>` | `TW_CORES_WANT` | `3` | CPU cores to claim lazily from `cores.py` while working |
| `--allow-save <path>` | `TW_MCP_ALLOW_SAVE` | *(none)* | Explicit `.save` file(s) allowed for `new_game({ save })` |

## Safety & Sandbox Guarantees

- **Player-path only**: Every action uses real pointer moves/clicks/drags and visible UI controls over `checks/lib/actions.mjs` and `checks/lib/reads.mjs`.
- **No internal state or arbitrary JS**: `g.state`, `window.tw` internals, `/src` dev imports, and arbitrary `page.evaluate` are never exposed. All tool outputs are sanitized to player-visible text, numbers, and PNG screenshots.
- **Fresh throwaway profile & `?new=1&acct=off`**: Never touches or overwrites browser save slots.
- **Browser-level network blocking**: `BrowserContext.route` aborts all non-`GET`/`HEAD` requests, all sign-in/account hosts (`market.anita.garden`, `accounts.google.com`, `127.0.0.1:8083`), and all server API paths (`/noritetsu/*`, `/trainworld/feedback`, `/trainworld/games`, `/trainworld/board`, `/trainworld/community`, `/trainworld/ping`, `/trainworld/crash`, etc.).
- **Guarded UI controls**: `open_tab` blocks `saves`; `click`/`type_text` reject account, sign-in, cloud save, share, leaderboard, and feedback controls and restrict `within` to allowlisted UI containers.
- **Save-file allowlist**: `new_game({ save })` refuses any file not explicitly allowlisted by the operator with `--allow-save`.
- **Kept outputs only in one folder**: `screenshot` also keeps each PNG as `artifacts/trainworld/claude-play/shots/<name>.png`, and `export_save({ name })` keeps the game's own Download as `artifacts/trainworld/claude-play/saves/<name>.save`. `name` must match `^[a-zA-Z0-9_-]{1,64}$` (no paths, dots, or Windows device names), an existing file is never overwritten, and a folder linked elsewhere is refused.
- **Resource caps**: Enforces per-minute rate limits, session lifetime and idle auto-close, single-flight tool execution, and lazy CPU core-ledger claims (dropped when idle, released on exit).

## Available Tools

- **Session & cities**: `list_cities`, `new_game`, `close_game`
- **Camera & tabs**: `camera`, `open_tab`
- **Track & station building (including 0.5 track rework)**: `pick_tool`, `draw_track`, `draw_crossover`, `place_station`, `construct`, `pick_track`, `pick_slot`, `add_track`, `set_direction`, `set_only_for`, `make_tracks`, `split_track`, `move_node`, `platform_edge`, `station_upgrade`
- **Lines & service**: `new_line`, `open_line`, `set_trains`, `edit_stops`, `add_waypoint`, `remove_waypoint`, `add_exact_stop`
- **Direct input (guarded)**: `select_at`, `hover`, `press`, `click`, `type_text`, `key`
- **Clock & waiting**: `clock`, `wait_days`, `wait_demand`
- **Player-visible reads & screenshots**: `read_panel`, `read_line`, `read_money`, `read_status`, `read_toolbar`, `read_selection_bar`, `read_station_details`, `read_exact_stops`, `screenshot`
- **Kept files**: `export_save`
