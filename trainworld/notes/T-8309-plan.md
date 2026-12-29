# T-8309: a builder's hosted game keeps its place and can be started afresh

Four builders on 12-29 lost their hosted game: three when its core claim timed out behind a long queue (t8227, t8261, t8269), one when its Vite served old modules after edits (t8323). Each stopped to ask and could do nothing itself.

1. The hosted game's claim waits in the queue as long as the run lasts; it never gives up its place on a timeout. While it waits, `status` says "waiting for cores, place n", not failed (checks/cores.mjs around 88, open_game in tools/gemini_agent.py 345).
2. A builder can start its game afresh itself: `node trainworld/checks/play.mjs reload --fresh` (or the closest existing word there) restarts the hosted Vite and the page of its own tree, through the runner, and keeps its core claim. It touches no other tree's game and never 8800.
3. The prompt lines about the hosted game (codex_agent.py, gemini_agent.py, claude_agent.py share them) name that one command and say that a failed game is no reason to stop.
4. One unit test per rule in the tool's test file (a claim that waits longer than today's limit; a fresh start keeps the claim). Tooling: no game run, no strings, no changelog. Budget row: tooling as in the brief. Say in the report if a simpler way covers both.

## Production files

- `trainworld/tools/gemini_agent.py`
- `trainworld/tools/codex_agent.py`
- `trainworld/tools/claude_agent.py`
- `trainworld/checks/cores.mjs`
- `trainworld/checks/play.mjs`
