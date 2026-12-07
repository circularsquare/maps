# T-5576 worker permissions (worker-perms, 12-06; round 2 after the Neon review)

Rule: a worker runs only the listed commands, by a path with no ".." (Claude), with script names matched in any case
and without quotes; it writes, but never runs, files in its own scratch folder; and its file tools never write through
its tree's links to the main tree's shared folders (trainworld/data, artifacts/trainworld, app/node_modules, venv).

Where each part lives:
- worker_allowlist.py: REFUSED_SCRIPTS (+ brief, verdict, packzip, keep_assets, snap_wasm, setbuilt, restore, export),
  JUNCTIONS, no scratch execution, Gemini script names lower case only, agent_cargo deny with quotes inside the word,
  claude_refusal (lower case, no quotes, / for \, single spaces, 0x/0o/0b in decimal, then Claude's non-git deny rules
  again; any ".." outside a git part refused).
- ops/tree_guard.py: refuses file-tool paths through a tree's links (any case); with --worker (claude_agent's hook
  only) runs claude_refusal on every Bash command. The main session's hook has no --worker, so tasks.py etc. still run there.
- gemini_agent.PROTECTED gains JUNCTIONS (agy write_file deny; claude_agent turns them into Edit/Write .../** denies).
- agy_session.backstop_rules: 8800 also with quotes between the digits.

Verdicts from tools/worker_allowlist.py verdict(cmd, "mine") with TW_MAPS_ROOT set (scratch = artifacts/trainworld/scratch/mine):

| Command | Gemini | Claude |
|---|---|---|
| `python -I <scratch>/peek.py` | refused | refused |
| `node <scratch>/shot.mjs` | refused | refused |
| `node <scratch>\drop-keys.cjs` | refused | refused |
| `python <scratch>/../other/x.py` | refused | refused |
| `node <scratch>/../../../../trainworld/checks/agent-tree.mjs finish mine` | refused | refused |
| `npx vite-node <scratch>/x.ts` | refused | refused |
| `python trainworld/tools/../pipeline/world_run.py` | refused | refused |
| `python trainworld/tools/../pipeline/seams.py` | refused | refused |
| `python trainworld/tools/../notes/T-3455/kit/plan_edit.py x.json --go` | refused | refused |
| `python trainworld/tools/country/setbuilt.py` | refused | refused |
| `python trainworld/tools/country/restore.py --go` | refused | refused |
| `python trainworld/tools/opensource/export.py` | refused | refused |
| `python trainworld/tools/Tasks.py list` | refused | refused |
| `python trainworld/tools/Rebuildq.py add x` | refused | refused |
| `python trainworld/tools/Deploy.py` | refused | refused |
| `python trainworld/tools/Claude_agent.py run x` | refused | refused |
| `python trainworld/tools/Ops/snap8800.py` | refused | refused |
| `python trainworld/tools/Aws/bench.py up` | refused | refused |
| `node --test trainworld/checks/Agent-tree.mjs finish mine` | refused | refused |
| `node --test trainworld/checks/Smoke.mjs` | refused | refused |
| `python trainworld/tools/agent_cargo.py "cargo" build` | refused | refused |
| `python trainworld/tools/agent_cargo.py "--tree" other test` | refused | refused |
| `python trainworld/tools/agent_cargo.py  cargo build` | refused | refused |
| `python trainworld/tools/Agent_cargo.py cargo build` | refused | refused |
| `python trainworld/tools/agent_cargo.py ca""rgo build` | refused | refused |
| `python trainworld/tools/packzip.py pack x trainworld/data/packs` | refused | refused |
| `python trainworld/tools/keep_assets.py` | refused | refused |
| `python trainworld/tools/snap_wasm.py` | refused | refused |
| `python trainworld/tools/brief.py T-1` | refused | refused |
| `python trainworld/tools/verdict.py` | refused | refused |
| `node trainworld/checks/dev-nowatch.mjs 0x2260` | allowed | refused |
| `node trainworld/checks/dev-nowatch.mjs 88''00` | refused | refused |
| `node trainworld/checks/play.mjs start nyc --port 88""00` | refused | refused |
| `venv\Scripts\python.exe -I trainworld\pipeline\world_plan.py airports` | allowed | allowed |
| `../../venv/Scripts/python.exe -I trainworld/pipeline/world_plan.py airports` | allowed | refused |
| `venv\Scripts\python.exe -m pytest trainworld\pipeline\test_world_plan_airports.py` | allowed | allowed |
| `C:/Users/anita/projects/maps/venv/Scripts/python.exe -I -m unittest trainworld/pipeline/test_world_plan_airports.py` | allowed | allowed |
| `venv\Scripts\python.exe trainworld\pipeline\test_world_plan_airports.py` | allowed | allowed |
| `/c/Users/anita/projects/maps/venv/Scripts/python.exe -m ruff check trainworld/pipeline/world_plan.py` | allowed | allowed |
| `node trainworld/checks/l10n.mjs drop tripPanel.oldRow tripPanel.oldHint` | allowed | allowed |
| `python trainworld/tools/changelog.py add "x" --area other --task T-1 --by w` | allowed | allowed |
| `venv\Scripts\python.exe trainworld\tools\changelog.py add "x" --area other --task T-1 --by w` | allowed | allowed |
| `python trainworld/pipeline/seams.py --dry` | allowed | allowed |
| `python trainworld/pipeline/seam_record.py --ids nyc,bos` | allowed | allowed |
| `node trainworld/checks/play.mjs do 'shot("<scratch>/a.png")'` | allowed | allowed |
| `python trainworld/tools/agent_cargo.py test` | allowed | allowed |
| `node trainworld/checks/dev-nowatch.mjs 6123` | allowed | allowed |
| `node trainworld/checks/agent-tree.mjs rebase mine` | allowed | allowed |

Changed on purpose: `../../venv/Scripts/python.exe ...` is now refused for Claude (".."); `venv/Scripts/python.exe` from the
tree (its venv link) does the same. Scratch scripts (python/node/vite-node/node --test) are refused for both.

Left for later:
- Gemini: 8800 as 0x2260 / 0o21140 (node's Number() reads them) still passes agy; agy has no hook to normalise. Both
  runners: exponent forms (8.8e3, 88e2). dev-nowatch on 8800 fails anyway while serve.py holds the port (strictPort).
- Gemini PROTECTED now denies write_file(artifacts/trainworld) by its tree path; if agy resolves that link before
  matching, it would also block the scratch folder write. Check on the first Gemini run that writes to scratch.
- The --worker hook adds about 0.9 s to each Claude worker Bash call (imports claude_agent).
- A play.mjs do '...' with JS spread (...x) is refused for Claude ("..").
- Live proof needs landing: the worker hook runs the main tree's tree_guard.py.
- Not addressed (outside the five decisions): pipeline/world_plan.json and borders.json are editable in the tree's own copy.
