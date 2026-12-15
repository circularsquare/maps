# T-6600 plan: every wait names something that can end

Written 12-15 against master 95c17db60, read only. Two parts: the tool change (Astra, in a tree) and the rewrite of the
99 open tasks that carry a phrase in `{after:}` (the orchestrator, on master, from the table below). Do the rewrite first:
under today's code an ask id or version still reads as "not a task id", so nothing gets worse in between, and the new
`check` would otherwise list all 99.

## Simplest model and invariant
- **Invariant: every item in an `{after:}` tag is a task id (`T-123`), an ask id (`a-2026-12-15-3`) or a published-later
  release (`v0.5.0.3`), and it is over when the thing it names says so:** the task is archived, the ask is gone from
  notes/asks.json (answered), or changelog/ holds that version's file or a later one. Nothing else may be written.
- Each item's state is stored once, where it already lives (TASKS.md, asks.json, changelog/v*.json). `blocker` reads
  them; no tool repairs tags when an ask is answered or a release ships. A stale but ended item blocks nothing and
  `check` asks for it to be taken out, as it already does for archived task ids.
- **One rule beyond the brief's three kinds, with no tag:** a task with an unfinished job of its own in
  notes/rebuildq.json (status not in `rebuildq.FINISHED`) is blocked by that job. The job's `task` field already stores
  the link once. Without it the 30-odd "the rebuild queue" tasks either show as ready while the queue runs their
  rebuild, or need a phrase again; a job id as a fourth tag kind would be a second copy of `job.task`.
- **Why nothing simpler works:** dropping every phrase without a rule brings them back with the next `add --after`;
  allowing phrases with an expiry date still lets a wait name nothing real. A "her answer" wait with no ask id is the
  fault itself: nobody asked, so nobody answers.

## Changes (tool, Astra)
- **tools/tasks.py**
  - New `wait_items(rest, ends)`: the one reader of a head line's waits. Each `{after:}` item and the task's own
    unfinished jobs come back with kind (task, ask, release, job, phrase) and whether it is still pending. Every
    other function below reads it.
  - New `ends_of(r, queue_rows=None)`: open task ids (`open_heads`), open ask ids and every known ask id
    (asks.py `Store.asks` and `Store.logged`), published versions (changelog/v*.json names, compared as number tuples),
    and task id -> unfinished job ids (a lazy `import rebuildq`, `snapshot()`; rebuildq imports tasks at its top, so
    the import stays inside the function). A queue that can't be read gives no jobs and one stderr line.
  - `blocker(rest, ends)`: `{waits:Anita}` unchanged; otherwise the first pending item from `wait_items`, worded by
    kind ("waits for T-1, still open", "waits for her answer to a-... (<ask title>)", "waits for v0.5.0.3",
    "its rebuild job t2107-kh is in the queue: <job why>"). A phrase reads "names no task, ask or release; rewrite the
    tag". Callers `start_candidates`, `cmd_upnext` (list, add) build `ends` once and pass it.
  - `build_task` (add): every `--after` item must be an open task, an open ask or an unpublished version, else
    refused naming the item and the three forms. One `{after:}` tag per task.
  - `cmd_left`: refused while the task's head line has a phrase item or a second `{after:}` tag; the message names
    the item and the three forms (left is when a task gets touched anyway).
  - `cmd_launch`: refused for a task with a phrase item (same message). A blocked task's launch is unchanged.
  - `done_after_ids` -> ended items of every kind; `cmd_check` lists ended asks and releases beside archived ids, every
    phrase item, and a second `{after:}` tag on one line.
  - Module docstring: the add, left, launch and check lines say the three forms.
- **board/build.py**
  - `task_status(t, busy, ends)`: "you" for `{waits:}` or a pending open ask; "after" for any other pending item or
    job; "ready" when every item has ended. `_is_waiting` uses the same result. `main` builds `ends` once from
    `task_tool.ends_of`, passing the rows it already has from `rebuild_queue()`.
- **board/board.js** `waitingOn`, `taskRow`: an ask id shows as the ask's title from DATA.asks, or "(answered)" when
  it is no longer there; a version shows as itself. Task ids unchanged.
- **docs/orchestrator/tasks.md** rules 4 and 10: a wait names a task, ask or release (`{after:v0.6}` for post-release
  ideas); a data task queues its own job instead of waiting on "a rebuild".
- **tools/test_task_waits.py** (new), fixtures from `testroot` as tools/test_upnext_short.py does:
  1. add refuses a phrase, an archived task, an answered ask and a published version; accepts each live form.
  2. blocker: open ask blocks, answered ask doesn't; `v0.5.0.3` blocks until v0.5.0.3.json or v0.6.json exists.
  3. A task with a queued job in a fixture rebuildq.json is blocked; done or failed, it isn't.
  4. left and launch refuse a head line with a phrase; check lists a phrase, an ended ask and a doubled tag.
  5. build.py `task_status`: open ask -> "you", job -> "after", all ended -> "ready".

## Readers, from a search (one owner: `tasks.wait_items`)
- tasks.py:220 `blocker` (callers :322, :484, :502); :236-266 `AFTER_TAG`, `after_items`, `drop_after_ids`,
  `done_after_ids`; :269 `waiting_counts` (task ids only, unchanged); :874-904 `build_task`; :955 `cmd_left`;
  :627 `cmd_launch`; :1066 and :1092 `finish` (strips the tag, drops its own id: unchanged); :1387 `cmd_check`.
- board/build.py:98-119 `parse_tasks`, :183 `task_status`, :272 `_is_waiting`, :219 `rebuild_queue`.
- board/board.js:1230 `taskRow`, :1307 `waitingOn`; board/board-track.js:11-18 (shows items without a task id
  as text: unchanged).
- board/watch.py:156-159 `after_running`; tools/brief.py:224-232, :266; tools/task_tree.py:138-145: task ids only,
  unchanged (task_tree shows an ask or version as a milestone, which is right).
- rebuildq.py:333 `job_status`, :354 `snapshot` (read); asks.py:37 `asks`, :54 `logged` (read).
- Tests using `{after:}` with task ids only, unchanged: board/test_running_now.py:49-50, board/test_watch.py:126-130,
  tools/test_upnext_short.py:69-70, tools/test_brief.py:50, :169-172.

## Deletes
- `blocker`'s "for good when it names a phrase" branch and docstring.
- `--after` help text "task ids or a phrase".
- docs/orchestrator/tasks.md rule 10's `{after:0.5}`.

## What the player will see
Nothing. On her board about 80 tasks move from Waiting to Ready, a task waiting on her names the question, and a
data task shows its queued rebuild as its wait. Her goals D1-D5 get startable tasks again (T-3764, T-3077, T-3247,
T-4918, T-3501).

## Not asked for
- Fold `{waits:Anita}` and `add --need` into an ask-id wait, so there is one way to wait on her? Only T-6411 uses it
  now (her 12-13 answer already given). The board's answer box on such a task would move to the ask.
- Rebuild queue `hold` texts are phrases too ("waits for trainworld orchestrator 16 to say the hotfixes have
  landed"). Same rule for holds: name a task, ask or release?
- asks.py answer and changelog.py publish could print the tasks they free.

## Rewrite (orchestrator, on master)
"nothing" = take the tag out. Checked 12-15 against ARCHIVE.md, asks.json (open: a-2026-12-14-77, -80 only),
asks-log.jsonl, changelog/ (newest v0.5.0.2; next is v0.5.0.3) and `rebuildq.py status --json`.

| Tasks | Phrase | Becomes | Why |
|---|---|---|---|
| T-5644, T-4248, T-3692, T-5951, T-3850, T-3744, T-4335, T-5218, T-5489 (P4) | 0.5 / v0.5 / 0.5 publish | nothing | v0.5 published |
| T-5211 | 0.5 track rework | nothing | 0.5 out; its triggers T-5357, T-5407, T-5409 archived: close? |
| T-5217 | her OK to launch the beta | nothing | beta launched, v0.4.7.2 published: close? |
| T-3738 | her OK for a server deploy | nothing | her yes a-2026-11-28-13, deployed 11-29; left was a publish, v0.5 since: close? |
| T-4044, T-3346 | next week / next week's usage | nothing | both from 11-22 |
| T-3568 | tonight's night run | nothing | long past; queue its 9 jobs |
| T-6259, T-6312 | the tooling freeze (12-14) | nothing | freeze ended 12-14 (DECISIONS 12-07) |
| T-4328 | players still blocked after 0.4.6.1 | nothing | 0.4.6.1 out 11-25; a new report is a new task: close? |
| T-3821 | games store passes about 10 GB | nothing | on 11-20 the cap was to fill Dec 5-10; measure first |
| T-5520 | her answer | nothing | a-2026-12-06-8 answered ("read lge4343 server save") |
| T-3659 | her OK, the sync | nothing | a-2026-11-28-4 "ok to send yes"; syncs ride each publish |
| T-2093 | her answer | nothing | no ask on file; 11-03 figures predate later demand changes: rerun or close |
| T-4242 | loads are faster | T-6269 | her a-2026-11-25-3 "get loads down more"; T-6269 serves goal P2 |
| T-3215 | Canada rebuild | T-1375 | Canada replan retires the rows it builds on |
| T-2969 | Egypt replan | T-2714 | the order its Context names |
| T-5053 | the rebuild queue | T-4562 | one Turkey run with T-4562 (its Context) |
| T-3988 | the standalone build | T-3729 | T-3729's Goal ends with the downloadable build |
| T-3729 | her screenshots in .../steam/screenshots | new ask | folder still empty since 11-19 |
| T-4332 | her OK for a server deploy | new ask | work landed; the deploy yes is due now |
| T-5059 | her 5 calls and the rebuild queue | new ask | the 5 calls in notes/T-5059.md; its jobs hold it too |
| T-2292 (P4), T-2498, T-2511, T-3453, T-5382, T-3523, T-3325, T-2872 | schematic freeze / core cleanup, her hold / post-0.5 bug fixing / real-network batch / Anita asks | one holds ask | her holds with no end the tools can see |
| T-3070, T-3854, T-3855, T-2201, T-3852, T-3418, T-5266, T-3377, T-3836, T-3654, T-3853 | her OK on the design | nothing | no design written; a design round writes it and files the ask |
| T-4562, T-2106, T-2107, T-3754, T-1765, T-1375, T-3434, T-3375 | the rebuild queue | nothing | own job unfinished: the job rule holds it |
| T-3747 | the rebuild queue | nothing | t3747-br failed: look at it |
| T-4647, T-5056 | the rebuild queue | nothing | jobs done: close check |
| T-3764, T-1376, T-1503, T-3550, T-3530, T-1633, T-3843, T-3514, T-1876, T-4853, T-3993, T-203, T-4918, T-5563, T-5276, T-4405 | the rebuild queue | nothing | no job queued; T-4405's t4405-tyo is not in the queue |
| T-5275 | the rebuild queue | nothing | duplicate of T-6053: close |
| T-4442, T-5504, T-4153 | the rebuild queue (for its benches, to free cores) | nothing | benches run under bench_hold.ps1, not a quiet machine |
| T-3247, T-4020, T-3501, T-3270 | next world rebuild | nothing | no such rebuild now; t3501-air done (T-3501, T-4020: check it) |
| T-3077, T-2422, T-3519, T-2510, T-926, T-315 | next data batch / pack rebuild | nothing | no batch now; each queues its own job |
| T-3942, T-2966, T-3838, T-3701, T-1258, T-791, T-932, T-771 (P4), T-853 (P4) | a country's or region's next rebuild | nothing | each queues its own replan or job |

Holds ask, drafted: "These tasks wait on a hold of yours with no end the tools can see: the schematic freeze of 12-06
(T-2498, T-2511, T-3453, T-2292), after core cleanup (T-5382), after post-0.5 bug fixing (T-3523), Sendai parked
11-12 (T-3325), and build only when you ask (T-2872). For each, name the release or task that ends it, or make it P4."
T-4451 is replaced by T-6567 (sweep finding), outside this table.

## Edit time and derived state
- Tooling only. `ends_of` reads asks.json, the asks log, the changelog folder and one rebuildq snapshot once per
  command, not per task.
- Derived state: none. Tags are not repaired when an ask is answered or a release ships; `blocker` reads the stores.

## Production files
- trainworld/tools/tasks.py#wait_items#ends_of#blocker#done_after_ids#build_task#cmd_left#cmd_launch#start_candidates#cmd_upnext#cmd_check
- trainworld/board/build.py#task_status#_is_waiting#main
- trainworld/board/board.js#waitingOn#taskRow
- trainworld/tools/test_task_waits.py#*
- trainworld/docs/orchestrator/tasks.md

## Done command
- `venv\Scripts\python.exe -m unittest trainworld/tools/test_task_waits.py trainworld/tools/test_upnext_short.py trainworld/tools/test_brief.py trainworld/board/test_running_now.py trainworld/board/test_watch.py`
- `venv\Scripts\python.exe trainworld/tools/tasks.py check` on master after the rewrite: no phrase item listed.
- `node trainworld/checks/gates.mjs --change tooling`
- Budget row: none of the game rows; no game run.

## Estimate and builder
About 200 changed lines. T-6602 (tooling, +230/-34) landed 14 min after launch, T-5839 (+146/-32) 8 min, both Astra:
**30-45 min, Astra**. The rewrite: about 20 min of the orchestrator's edits plus four asks.

VERDICT: simplest
