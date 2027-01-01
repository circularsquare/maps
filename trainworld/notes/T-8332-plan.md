# T-8332: queued data jobs take their place in line

**What goes wrong.** `rebuildq.why_not` refuses to start a job while any claim waits in cores.py, and again when there is no room this second. The job files no claim itself, so every newer check goes ahead of it: on 12-29 the
US run stood back for over 45 minutes. cores.py already has a fair line (oldest waiting claim first), and `exec_job` already claims through it; only the runner's own look beforehand keeps the job out of it.

**The rule.** A ready job waits for cores in cores.py's line, like everyone else. A job marked `"gives_way": true` keeps today's manners: it starts only when nobody waits and there is room.

**Changes**, `tools/rebuildq.py`
1. `why_not`: the two core questions (a claim is waiting; no room now) are asked only for a job with `gives_way`. Every other refusal stays for all: pause, landing, disk, overlap, a run that owns data/packs, 8800 building, the
   world pool full.
2. `exec_job` may now wait a long time for its claim. After the cores are granted it asks `why_not` again (without the core questions, and not counting itself as the running job); on a refusal it releases, puts the job back to
   ready and says why. `begin` stays before the claim, so a second exec can't start.
3. A job that waits for its claim isn't running yet: `status`, the board line and `handoff.py status` say "waiting for cores", and its run time starts at the grant. One record: a field on the running record, no new status
   unless the readers of "running" need one (list them first).
4. While one job waits in line, `tick` starts no other job: the queue's own order holds.
5. Pausing the queue or stopping a job that only waits takes it out of the line within seconds and leaves it ready.
6. `gives_way` joins `FIELDS` with a check that it is true or absent. The header's rules for a start, and the line in `docs/world-run.md` if it has one, say the new rule.

**Look at first:** the `--timeout 0` of the exec's claim (does it wait or give up at once?), and that a waiting world claim holds newer claims back only for the cores it needs (`cores.py` header, "Room goes to whoever has waited longest").

**Tests** (`test_rebuildq.py`, its own root and ledger): an ordinary job starts its exec while another claim waits and its claim stands behind it; a `gives_way` job doesn't start; after the grant a landing or a pause that came
meanwhile sends the job back to ready with its cores released; a waiting job is shown as waiting. Existing expectations that a waiting claim stops a job change for ordinary jobs: approved, list them.
No live queue: never run `rebuildq.py run` or touch `notes/rebuildq.json`.

**What the player will see:** nothing.

## Production files
- `trainworld/tools/rebuildq.py`
- `trainworld/docs/world-run.md`
