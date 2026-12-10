# T-6103 plan: asks and acks always get filed

**Neon check folded (notes/T-6103-check.md, PASS WITH FIXES):** all of its section 5 is part of this plan: the `tasks.py ... check` and `reports.py ... list` smoke runs are the orchestrator's at landing (workers are refused both); the new-entry check matches `^- (\d{4}-\d{2}-\d{2})\b` so undated bullets aren't flagged; `file_asks` strips a leading `>` and backtick from titles; `hook` doesn't announce a helper report it leaves unread.

**Orchestrator 18, 12-10 (the planner's question):** an Ask Anita line an orchestrator settles itself (from her recorded words, or world data on a demand figure, her 12-09 routing) is filed and answered at once with `asks.py answer <id> --note "<who settled it, from what>"`, so it is on record but never on her open list. Only lines that need her stay open. No routing change.

Her 12-10 yes to a-2026-12-10-12 ("yeah sure file asks and acks"). Written against master b3d7da5f6. Tooling; her ask lifts
the freeze. Paths are under `trainworld/`. Nothing here was run except two read-only counts (scratch:
`artifacts/trainworld/scratch/plan6103/`).

## Simplest model and invariant
- **The asks log is the one record of "filed".** `notes/asks-log.jsonl` already holds every `add` event, answered or not
  (asks.py `cmd_add`), and `reports.py show --file-asks` already writes each line's text verbatim into the ask
  (`file_asks`: `"{body} (from r-... T-..., report)"`). So "filed" is worked out from the log on each call; no flag is
  stored on the report, and nothing has to be kept in sync.
- **Invariant A:** no agent report is marked read while one of its own `Ask Anita:` lines has no `add` event (or open ask)
  whose text contains that line. Three places mark reports read; all three check the same helper first.
- **Invariant B:** every DECISIONS.md entry dated on or after the landing day names its source in the parenthesis right
  after the date: an ask or ack id (`a-YYYY-MM-DD-N`; acks are filed through asks.py, so they have one too), or her
  words ("her", "Anita"). Older entries are never checked.
- **Why nothing simpler works:** a stored "asks filed" flag on the report would be a second copy of the log. Checking only
  `reports.py read` would leave the main path open: most worker reports are marked read by `tasks.py done` (`finish` ->
  `Box.read_task`), and helper reports by the hook. For DECISIONS, the orchestrator edits the file directly in the main
  tree and there is no pre-commit hook, so gates.mjs (tree landings only) would miss half the entries; `tasks.py check`
  is the one place that already reads every entry and already tells new from old by date (`DECISIONS_LEGACY_BEFORE`).

## What counts as an ask line
One predicate, `ask_line(l)` in reports.py, used for printing, filing and the check (replacing the `\bask anita\b`
search, which also caught "No `Ask Anita:` items.", headings like "### Ask Anita (from Opus review)" and prose):
- the line, after leading list, quote, bold and backtick marks (`- * > \``, not `#`), starts with "Ask Anita" (any case),
  an optional colon after it;
- what follows is not empty and not just "none", "nothing" or "no" (measured: "Ask Anita: none." and "Ask Anita:
  nothing." both occur).
- The three existing lines in test_reports_asks.py ("Ask Anita: keep the old fare table...", "- Ask Anita whether the
  ferry tool stays.", "ask anita: colour of the new button") all still match, so its tests keep their counts.

## Changes
- **tools/reports.py**
  - `ask_line` (new, above): replaces the `ASK_ANITA` search in `anita_asks`; `file_asks`' title still strips the words.
  - `filed_texts(root)` (new): the texts of every `add` event in asks-log.jsonl plus every open ask in asks.json.
  - `unfiled(root, rec)` (new): the report's own ask lines (`where == "report"`) whose body (as `file_asks` cuts it) is
    in none of `filed_texts`. Notes lines are left out on purpose: notes/T-*.md keep old lines she already answered, and
    the check must look only at what is new. They are still printed loud by `list` and `show`.
  - `unfiled_refusal(root, recs)` (new): '' or one message naming each report id, its unfiled lines, and the fix:
    `reports.py show <id> --file-asks --by <you>`; one she already answered in chat: file it, then
    `asks.py answer <id> --note "<her words>"`. One message, so reports.py and tasks.py say the same thing.
  - `file_asks`: files only `unfiled(root, rec)` (report lines), and dedupes against `filed_texts`, not only open asks, so
    an ask she already answered is never filed again (today it would be).
  - `main`, `read`: before marking anything, if `unfiled_refusal` of the matched reports is not '', print it, mark none,
    exit 1. Covers `read <keys>` and `read --session`.
  - `main`, `hook`: a non-builder helper report is marked read by the hook only when `unfiled` is empty; otherwise it
    stays unread (not announced: its session already has it), so `reports.py list` keeps it loud until filed and read.
  - Docstring lines 7-10: list, show and read as they now behave.
- **tools/tasks.py**
  - `finish`: first thing, for both done and close, `reports.unfiled_refusal` over the task's unread reports
    (`Box.unread()` with that task, the set `read_task` would mark); refuse, changing nothing. It runs before the
    `--dry-run` return, so agent-tree.mjs finish (which dry-runs `done` per task before landing) stops before merging.
  - `DECISIONS_SOURCE_FROM` (new const, set to the day it lands) and, in `cmd_check`'s DECISIONS loop, entries dated on
    or after it whose first parenthesis after the date holds no `a-YYYY-MM-DD-N`, "her" or "Anita" are a problem:
    `DECISIONS.md:N: names no source; put the ask or ack id in the parenthesis after the date, "(T-1, ack a-2026-12-11-3)"
    (file the ack first: asks.py add --title "ack: ..."), or her words, "(her 12-11: "...")"`.
  - Docstring (done/close and check paragraphs): one clause each.
- **tools/test_reports_asks.py:** `read` refuses a report with an unfiled line and marks nothing; passes after
  `show --file-asks`; a line filed then answered still counts as filed and `--file-asks` does not file it again;
  "Ask Anita: none." and "No `Ask Anita:` items." are not ask lines; a helper report with an ask line stays unread
  through the hook. `test_file_asks_once` expects 1 filed (report lines only), not 3: a deliberate rule change.
- **tools/test_done_guard.py:** `done` (and `--dry-run`) refuses while the task's unread report has an unfiled line,
  changing nothing; `close` the same; passes once filed.
- **tools/test_decisions_check.py:** an entry dated `DECISIONS_SOURCE_FROM` with "(T-9)" fails; with "(T-9, ack
  a-2026-12-11-1)", "(her 12-11, T-9)" or "(Anita, T-9)" passes; an older entry with "(T-1)" passes.
- **Docs**
  - CLAUDE.md "Decided, then acknowledged": one sentence: every new DECISIONS.md entry names the ask or ack it came from
    (an agent's own call gets an ack) or her words, in the parenthesis after the date (`tasks.py check`).
  - DECISIONS.md top, "An entry is the date, ...": the parenthesis after the date names its source (ask or ack id, or her
    words), then the task id.
  - docs/orchestrator-ref.md:58 (Reports): `read`, `tasks.py done` and `close` refuse until its Ask Anita lines are
    filed; one she answered in chat is filed, then answered; a demand one is filed too and handed to world data, which
    answers or closes it (`asks.py answer` takes "why it closed").

## Deletes
- The `\bask anita\b` search (`ASK_ANITA` in `anita_asks`): replaced by `ask_line`.
- `file_asks`' open-asks-only dedupe set: replaced by `filed_texts`.
- `--file-asks` filing notes/T-*.md lines: they are printed, not filed.

## Readers, from a search
- `ASK_ANITA`, `anita_asks`, `file_asks`, `print_asks`: reports.py:267, :271-284, :287-304, :307-312, :588, :606-612;
  test_reports_asks.py:51, :68. Owner: reports.py.
- `Box.mark_read` callers: reports.py:200 (`read_task`), :557 (hook), :618 (`read`); tasks.py:1105 (`finish` ->
  `read_task`). Owner of the check: `reports.unfiled_refusal`.
- asks-log.jsonl writers: asks.py:114 (`cmd_add`), :130 (`cmd_answer`); readers: asks.py:53 (`logged`), :87
  (`asked_before`), :70 (`next_id`). Owner: asks.py; reports.py only reads it.
- DECISIONS.md checks: tasks.py:77, :81, :1362-1374 (`cmd_check`); checks/doc_lint.py:34, :150-157 (`long-entry`, only
  with `--long`); test_decisions_check.py. A second copy already exists (word limit 50 in tasks.py, 80 in doc_lint);
  this task adds only to tasks.py and names that pair for the code health review.

## What the orchestrator and workers see
Nothing changes in the game. The orchestrator sees `reports.py read`, `tasks.py done` and `close`, and agent-tree.mjs
finish refuse with a message listing the unfiled Ask Anita lines and the `--file-asks` command; a helper's report with an
Ask Anita line now stays in `reports.py list` until filed and read. `tasks.py check` lists a new DECISIONS entry with no
ask, ack or her words in its parenthesis. Workers see nothing new, except that their DECISIONS entries need a source the
orchestrator fills in at landing (an ack id) if they had none. Measured: of 108 reports since 12-08 with ask lines, 91
had a line not filed verbatim (most were put to her in chat or filed reworded), so the check will bite at first; about
3-4 DECISIONS entries a day (18 since 12-06) are agents' own calls with no source, and each will now get an ack on her
list. No player text, no changelog item.

## Edit time and derived state
- Edit time ok: tooling only. Each command reads asks-log.jsonl (864 lines) once.
- Derived state: none. "Filed" is read from the asks log each time.

## Production files
- tools/reports.py#ask_line#anita_asks#filed_texts#unfiled#unfiled_refusal#file_asks#main
- tools/tasks.py#finish#cmd_check#DECISIONS_SOURCE_FROM
- tools/test_reports_asks.py, tools/test_done_guard.py, tools/test_decisions_check.py
- CLAUDE.md, DECISIONS.md (top paragraph only), docs/orchestrator-ref.md
- Read only: tools/asks.py, checks/agent-tree.mjs, checks/doc_lint.py.

## Done command and tests
- `venv\Scripts\python.exe -m unittest trainworld/tools/test_reports_asks.py trainworld/tools/test_done_guard.py trainworld/tools/test_decisions_check.py`
- `venv\Scripts\python.exe trainworld/tools/tasks.py --root <tree>/trainworld check`: no DECISIONS source finding on
  today's file (the cutoff is the landing day).
- `venv\Scripts\python.exe trainworld/tools/reports.py --root <tree>/trainworld list` (read only): "Ask Anita: none."
  lines and headings no longer print.
- `node trainworld/checks/gates.mjs --change tooling`
- Fixtures: the temp roots the three test files already build (`Box.add`, `_make_root`, test_done_guard's `write`).
- Budget: tooling, no game runs, no benchmarks.

## Estimate
- Similar tooling landings: T-6093 (reports hook, +12/-4, launch to landing 8 min), T-6087 (gates nudge, +97/-11,
  11 min), T-5839 (done guard, +146/-32). This is about 130 added lines across two tools, three tests and three docs.
- **30-40 min, Gemini Neon.** `python -m unittest` is on its allowlist (worker_allowlist.py:62).

VERDICT: simplest
edit time ok
derived state: none
visible: tooling only; read, done, close and finish refuse until Ask Anita lines are filed; tasks.py check flags new
DECISIONS entries with no source
gaps: an entry backdated before the cutoff is not checked; a reworded ask filed by hand does not count (`--file-asks` is
the one way); a demand Ask Anita line now reaches her list too (world data answers or closes it), which bends her 12-09
routing; the orchestrator asks her
