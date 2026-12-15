# Why the Indonesia job re-solved Mexico (12-15 10:07) — evidence

Read-only investigation. Line numbers are trainworld/pipeline/world_run.py and trainworld/tools/rebuildq.py on master, 12-15.

## 1. The exact path

- Job `t6263-id-nocut`, first try: `world_run.py join --reseam --countries ID --merged-solve --jobs 6 --port 6393`
  (artifacts/trainworld/rebuildq/t6263-id-nocut-20261215-100747.log, line 3). Its "what" said "every Indonesian group's joint solve".
- `parse()` (world_run.py:2024-2043) is one flat table of every flag for every mode. `--countries` is a known flag, so it is
  accepted in any mode; no mode refuses a flag it does not read.
- `join_only()` (849-852): `--market-only` and `--reseam` return before line 854, the only place `join` reads `--countries`.
- `reseam_only()` (1753-1796) reads only `--ids` and `--dry`. With no `--ids`, `reseam_ids()` (1553-1565) takes
  (packs of every seamless pair seams.py just moved) UNION (every registered pack worldwide whose last solve read an older
  seamless factor, seam_record.stale_ids). No country filter anywhere.
- What it actually did (batch 20261215-100754):
  - seams step: 15 pairs moved, all Indonesian (join.seams.log 370-386). The run printed these as "moved: ..." lines, which looked right.
  - @groups on 85 ids (the 15 pairs' packs plus the worldwide stale backlog), 396 s. 11 solve units, in this order:
    gud-mx (MX, 105 members), par-fr (FR, 55), shn-cn-guangdong, shi-cn-jingjinji, hon-hk, sur-id-java, med-id-sumatra,
    ank-tr, mcu-mo, hul-id-borneo, waj. 7 of 11 outside Indonesia. (The handoff says 20; the groups log has 11.)
  - gud-mx solved 10:15-10:40 (intercity 1509 s), re-gate passed, "214 files live". par-fr started; the job was stopped 10:52 (exit -1).
  - Nothing printed the id list, or said that most of it came from an older stale backlog, or that --countries was not used.
- It was ALSO incomplete for Indonesia: the redo with `--ids` (batch 20261215-105303) has 7 Indonesian units; the bare
  reseam had only 4 of them (missing mat-id-east, nax-id-sumatra, pua). The change being shipped was ID's commute reach
  (borders.json commute_reach_km ID 10), which seam_record does not record at all: no automatic "what is stale" can see it.
  So even "--countries honoured as a filter on the moved/stale set" would have silently left 3 Indonesian units on the old reach.

Checks it passed on the way in, and why none caught it:
- `rebuildq.py check`: `check_command` (948-966) only checks the script exists and is not refusing a flag by an
  `if "<flag>" in sys.argv: raise SystemExit` pattern (refused_flag, 915-922). `job_rows` (969-1012) parses only
  `world_run.py run` commands; a `join` job has no row set, so the overlap and fold checks never see join jobs.
- The queue runner: starts the command as written; `writes: ["packs","registry"]` is a scheduling tag (overlaps(), 293-296), not a write limit.
- `world_run.py plan` covers `run` only. `join --reseam --dry` exists (1759-1768) and prints the units, but was not run
  first (no dry batch before 10:07; the 10:53 batch is the redo's dry). Even run, it relies on someone reading 11 unit names.
- The per-unit re-gate checks a unit's solve wrote no pack outside the unit. It has no notion of the job's scope, so a
  whole unit outside the job passes it.

## 2. When and why reseam selects worldwide

- 20705df57 (2026-11-29, T-2112): `join --reseam` = seams.py, then the units of the moved pairs; `--ids` to name packs.
  notes/T-2112.md: at the time 71 pairs, 2 moved, the dry gave one unit (tas-uz). A repair tool after seams.py runs.
- f4e136d39 (same day, T-4692): bare reseam also takes every pack with a stale seam record (notes/T-4692.md "Where it meets
  seams2112", item 2), to clear T-1193's backlog (about 20 units) once.
- Reasonable for that use: a one-off world sweep to make seam records consistent, run on purpose, with a dry first.
  What changed: reseam became the region re-solve command (jp-join 12-09, eu-rest, eu-chlu, t1933-us, t6263-id-nocut all
  use `join --reseam --ids ...`) because there is no other "solve these units again" mode, while the bare form kept
  its world meaning. And every join's seams step (join() 1577, reseam_only 1779) rewrites borders.json for the whole
  world, so stale debt keeps piling up in countries no job is about, ready for the next bare reseam to sweep.

## 3. The general fault: no one place owns "what this job may write"

Nothing states or enforces "a run writes only the units its job names". Scope is re-derived separately in each mode,
from whichever flags that mode happens to read. Silently ignored or widening options today:

| Command | What happens | Where |
|---|---|---|
| `join --reseam --countries X` (or `--rows`) | ignored; bare reseam = world | 851-852, 1553-1565 |
| `join --reseam` with no ids | every moved pair plus every stale pack in the world | 1562-1565 |
| `join --rows a,b` / `join --ids a,b` | ignored; joins every gated row in the world | 853-856 |
| `join --dry` (no --reseam) | ignored; a real join runs | dry read only at 460, 527, 1759 |
| `join --market-only --dry` | ignored; market packs rewritten | 1713-1751 |
| `join --market-only --reseam` | reseam silently dropped | 849-852 |
| `run --dry` | ignored; a real run (the dry mode is `plan`) | as above |
| `--dry-run` on run/join | ignored (only sweep-osm reads it); `join --reseam --dry-run` solves for real | 2028, 2074 |
| `run --rows a --countries X` | countries ignored | named_rows 144-148 |
| `run --countries X` | silently only the first 10 rows (default --limit), a narrowing | 625 |
| any join's seams step | rewrites borders.json pairs worldwide, outside the job | 1540, 1577, 1779 |
| STOP file | read once at start; does not stop a join | handoff-world.md:58 |
| rebuildq check | reads row scope of `run` jobs only; join jobs unscoped | rebuildq.py 982-999 |

Same shape before:
- 12-07 test wipe (T-5725): a test cleared the real data/work, not its own scratch: write set not bounded.
- T-6629, twice on 12-15: a parked row's group is still solved and frozen (the unit list not re-derived after a park).
- T-4673: a queued script refused --go and five jobs ran it (flag mismatch; this is what refused_flag was added for).
- The fix so far is a written rule (docs/orchestrator-world.md:96-98, "no flag its mode ignores ... until T-6646") and a
  handoff warning (handoff-world.md:59-62): the weakest level by the project's own rule.

## 4. Proposed fix (structural, no new check to run)

1. One scope, resolved once. Run.__init__ turns `--ids` / `--rows` / `--countries` into one set of pack ids
   (countries -> every registered pack of those countries). Every mode reads that set and nothing else. reseam with a
   scope solves every unit holding a pack in it (not "moved or stale AND in scope", which would have missed 3 of
   Indonesia's 7 units).
2. The worldwide sweep needs its own word. Bare `join --reseam` refuses ("name --ids or --countries, or --world").
   `--world` keeps today's moved-or-stale sweep for when it is really wanted.
3. One write site refuses. resolve()/join() refuse to solve a unit with no member in the scope. Fixed neighbours'
   market packs stay allowed (their commutes into the members come from this solve). This is an assert at the single
   place units are solved, not a new check pass.
4. The parser knows modes. parse() gets a per-mode list of the flags it reads; any other flag is refused with the mode's
   usage. `--dry` is either honoured or refused in every mode; `--dry-run` folds into `--dry`. rebuildq check already
   calls world_run.parse for run jobs; it calls it for join jobs too, so a bad queue job is refused when queued at no extra cost.
5. Optional, second: a job's seams step writes only pairs with a pack in scope and names the rest, so no job leaves stale
   debt in countries it is not about.

Cost: one landing in world_run.py and rebuildq.py, tested on the dry path and the parser alone (no data run). It folds
the written rule at orchestrator-world.md:96-98 (item 1 of the checklist's flag clause) and the handoff warning.

T-6646 as filed ("honours --countries, or refuses it; any option a mode doesn't use is refused") covers item 4 and part
of item 1. Widen it to items 1-3: --countries on reseam must mean every unit of the country, a bare reseam must be
spelled --world, and the solve site refuses units outside the scope. Item 5 can be its own P3.
