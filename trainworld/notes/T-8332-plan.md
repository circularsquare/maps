# T-8332: queued data jobs take their place in line

(Second version, 01-01: the first had the job wait inside its exec, which needed a new state in rebuildq, the board, handoff.py and stalled.py. Here the runner waits and the job stays "ready".)

**What goes wrong.** `rebuildq.why_not` refuses to start a job while any claim waits in cores.py, and again when there is no room this second. The job stands in no line itself, so every newer check goes ahead of it: on 12-29 the
US run stood back for over 45 minutes. cores.py already has a fair line: oldest waiting claim first.

**The rule.** While the top ready job lacks only cores, the runner holds its place in cores.py's line under the job's claim name (`rq-<id>`). A job marked `"gives_way": true` keeps today's manners: no place in line, and it
starts only when nobody waits and there is room.

**Changes**, `tools/rebuildq.py` only; `cores.py` is used as it is
1. `why_not` asks everything but cores first (pause, landing, disk, overlap, a run that owns data/packs, 8800 building, world pool full), then cores. For an ordinary job the core question is `ledger.refusal` with what
   `ledger.ahead` says must be left for older waiting claims, in place of "a claim is waiting". For `gives_way`: today's two questions, unchanged. `why_not` stays a question and writes nothing (status calls it too); its answer for a
   job in line reads "in line for 4 cores: ..." so status, the board and handoff.py show it with no change of theirs.
2. `tick` marks: when only cores are missing, `ledger.set_waiting("rq-<id>", need, True, pool="world")` under `ledger.Locked()`, `need` being the job's `min` as in exec. For any other refusal, another top job, or no ready job, the
   mark goes, so a job that couldn't start holds no cores idle.
3. Its place survives a landing or an 8800 build: the runner remembers the first time the job stood in line and passes it again (`t=`, which `set_waiting`'s tags already carry). In memory only; a restarted runner starts anew.
4. At its turn the runner calls `ledger.give_up("rq-<id>")` just before it starts the exec: cores.py keeps a name's waiting time for 2 minutes, so the exec's own claim stands where the runner stood. If that claim finds no room
   after all, the exec ends as today ("no cores", job ready again) and the next tick marks it again.
5. The mark belongs to the runner's pid, so it falls away when the runner ends. Pausing takes it out at the next tick.
6. `gives_way` joins `FIELDS`, true or absent. The header's rules for a start say the new rule.

**Tests** (`test_rebuildq.py`, its own root and ledger; heading: `docs/world-run.md` "Rules for any data run"): with a younger claim waiting and room for one of them, the job starts; with an older one waiting, it doesn't and is marked
behind it; a `gives_way` job is never marked and doesn't start while anyone waits; a pause, and a landing, take the mark away, and after the landing it has its old place; the exec's claim inherits the runner's time.
`test_cap_full_waits` keeps its expectation (no room, no start). An expectation that an ordinary job waits because a younger claim waits may change: list it.
No live queue: never run `rebuildq.py run` or touch `notes/rebuildq.json`.

**What the player will see:** nothing.

## Production files
- `trainworld/tools/rebuildq.py`
