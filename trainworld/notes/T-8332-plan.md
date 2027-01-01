# T-8332: queued data jobs take their place in line

(Second version, 01-01: the first had the job wait inside its exec, which needed a new state in rebuildq, the board, handoff.py and stalled.py. Here the runner waits and the job stays "ready".)

**What goes wrong.** `rebuildq.why_not` refuses to start a job while any claim waits in cores.py, and again when there is no room this second. The job stands in no line itself, so every newer check goes ahead of it: on 12-29 the
US run stood back for over 45 minutes. cores.py already has a fair line: oldest waiting claim first.

**The rule.** While the top ready job lacks only cores, the runner holds its place in cores.py's line under the job's claim name (`rq-<id>`). A job marked `"gives_way": true` keeps today's manners: no place in line, and it
starts only when nobody waits and there is room.

**Changes**, `tools/rebuildq.py`, and one line of `cores.py` (see "From the plan check")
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

**From the plan check** (T-8332-check.md), settled; this wins over the text above
- `cores.py` `ahead`: a name's own place is the waiting row with that name, whoever's pid wrote it (today: only this process's). Then status, handoff.py and a hand tick see the same line as the runner, and the exec's claim
  stands where the runner stands by name alone. So item 4's `give_up` call goes: after the grant the runner's row asks for nothing more (`ahead` counts only what a claim with that name still adds) and the next tick removes it.
  `cmd_claim` for everyone else must come out the same; say in the report what changes when two processes wait under one name.
- `tick`, in this order: the questions that aren't about cores; then mark, with the remembered first time; then the core question. So the first tick after a landing already has the old place.
- `tick` removes any row of its own pid that isn't the job it is marking now: another top job, none ready, a refusal, or a failed queue check.
- The remembered time is dropped when the job starts.
- While a mark stands, the runner looks again every 10 seconds, else every `TICK_S`.
- The core question leaves what older claims on the world pool need (`ahead`'s second result), as `cmd_claim` does.
- It says "in line for" only when the row is really there; `test_cap_full_waits` keeps its text.
- `problems()` refuses a `gives_way` that isn't `true`.

**Tests** (`test_rebuildq.py`, its own root and ledger; heading: `docs/world-run.md` "Rules for any data run"): with a younger claim waiting and room for one of them, the job starts; with an older one waiting, it doesn't and is marked
behind it; a `gives_way` job is never marked and doesn't start while anyone waits; a pause, and a landing, take the mark away, and after the landing it has its old place; the exec's claim inherits the runner's time.
`test_cap_full_waits` keeps its expectation (no room, no start). An expectation that an ordinary job waits because a younger claim waits may change: list it.
No live queue: never run `rebuildq.py run` or touch `notes/rebuildq.json`.

**What the player will see:** nothing.

**One file outside trainworld/** (the list below takes only paths under it): one line of the root file cores.py, function ahead. Change it in your tree's own root, touch nothing else there, and name it in your report; the landing is told.

## Production files
- `trainworld/tools/rebuildq.py`
