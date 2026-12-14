**Orchestrator calls 12-14 (world data orch 23), from the landing 1 review (artifacts/trainworld/gemini/t6385/review.md):** (1) a failed `mark_uploaded` after the upload prints the error and the manual `freeze.py uploaded` command and the publish goes on. (2) prefixes may carry a same-day letter (2026-12-13b). (3) every read-modify-write of a manifest takes one lock. (4) when no published page can be read at all, rotation removes no freeze that has `uploaded`: not known is not the same as not served.

# T-6385 plan: each freeze lists the zones that moved against the last publish

Planner t6385-plan, 2026-12-13, read from master at 11098d8e5. Her 12-12 yes (gap 1): the pack gate only checks that a
pack's figures sit in wide ranges (checks/pack_gate.py THRESHOLDS), so a zone can move 30% unseen. At each freeze, each
zone's people, jobs and trips a day against the last published freeze; moves over 20% flagged, in the freeze line and
in publish prep. After the tooling freeze ends 12-14. Scratch (read-only scripts and their output):
`artifacts/trainworld/scratch/t6385-plan/` (measure_moves.py, git_moves.py, check_fields.py, out1-4.txt).

## How the published freeze is known today (it isn't, reliably)

- `freeze.py keep` (T-6255) holds a release's freeze from build to `--verify`; the publish skill then clears it, so the
  published freeze rotates out within three freezes. The beta's 20261211-152850 is already gone; so is the live one.
- The website gets a copy of the dist's `frozen.json` (copy_site copies every dist file but packs). It is not a record:
  live's still names 20261113-013559 although live's data moved from 2026-11-19 to 2026-11-25 since (builds on live
  data/packs had no frozen.json, and copy_site never removes the old one), and a `--skip-data` publish would copy a
  freeze its data did not come from. It also puts local paths (`C:\Users\...`) on the public site.
- What is always true: each channel's page names the data it loads (the `tw-data` meta of `trainsworld/index.html` and
  `trainsworld/beta/index.html` in the website clone; new_zones_map.py already parses it), and deploy.py knows, at the
  moment it uploads a data prefix, which freeze the dist was built on (`frozen.json`).

## The simplest model

**Invariant: the published freeze of a channel is the freeze whose manifest `uploaded` holds the data prefix that
channel's committed page serves. It stays on disk exactly as long as a page serves it, and every freeze compares its
zones with the newest published freeze from the two freezes' own files.** Nothing derived is stored: the figures are
read on demand (pack header totals, registry, market rows), and the comparison is worked out at freeze time.

Two stored facts, each once: the page's `tw-data` (already there, written by deploy.py's copy_site) and the freeze's
`uploaded` list (new, written by deploy.py when it uploads a prefix from a frozen dist, the one moment both are known).

Why nothing simpler:
- A hand mark ("published") is the keep mark again: cleared or forgotten by hand, and nothing tells when it is stale.
- The site's `frozen.json` is stale today (above) and would need deploy rules for live builds and `--skip-data` to
  make it true; `uploaded` is true by construction (only an upload writes it, and a `--skip-data` publish keeps
  serving the prefix it already serves).
- Storing each freeze's per-zone figures would be a second copy of the header totals, registry and market rows, which
  every freeze already holds (hard links, no space).

## Settled

1. **Which published freeze.** `freeze.published()` lists, per channel (live, beta), the prefix its page serves at the
   website clone's HEAD (`git show HEAD:trainsworld/index.html`, `HEAD:trainsworld/beta/index.html`: the committed page,
   so a deploy copied but not yet committed still counts the old one) and the freeze holding that prefix in `uploaded`,
   or none. Channels are ordered by their served prefix, newest first (R2 prefixes are dates, `YYYY-MM-DD`, so they
   sort as strings; r2_purge.py already relies on that; a prefix that is not a date sorts last). The compare uses the
   newest channel's freeze. When that channel's prefix has no freeze on disk (rotated out, or published from live
   data/packs before deploy recorded uploads), it never falls back quietly: `published()` returns a `warning`, the
   compare goes on against the next channel that has one, and the line, manifest `moved` (`warning`) and moved.md all
   start with it: "beta's 2026-12-13 has no freeze on disk; compared with live's 2026-11-25 (freeze <stamp>)". With
   none at all: "moved: no published freeze to compare with" plus why (no page read, or no freeze uploaded either
   prefix, named). A missing or unreadable website clone gives no channels, never an error.
2. **Kept on disk.** `freeze.rotated` also skips any freeze whose `uploaded` holds a prefix a page serves. The live
   and beta channels can hold two freezes at once. Cost: such a freeze keeps the old copies of every pack file
   replaced since its publish (hard links); a Europe re-solve's packs are a few GB at most, against the 6.3 GB of a
   whole freeze. A prefix no page serves any more frees its freeze at the next rotation.
3. **Written by deploy.** `tools/deploy.py` main, after the data upload finished (not `--dry-run`, not `--stage`, not
   `--skip-data`) and the dist has `frozen.json`: `freeze.mark_uploaded(<frozen freeze path>, data_v)` (appends the
   prefix to manifest `uploaded`, `shared_lock.write_atomic` as `keep` does). A publish built on live data/packs marks
   nothing and prints "no freeze recorded for <prefix>: the next freezes compare with the previous publish". A publish
   abandoned after its upload needs nothing undone: its prefix is served by no page, so it protects nothing.
4. **Bootstrap.** `freeze.py uploaded <stamp> <prefix>` does the same by hand. v0.5.0.1 shipped to beta on freeze
   20261212-230124, R2 prefix 2026-12-13; the freeze stays kept "v0.5.0.1" until landing 1 is in. Landing 1's done
   step records it (`freeze.py uploaded 20261212-230124 2026-12-13`), checks `freeze.py list` names it published, and
   only then clears the keep (`freeze.py keep 20261212-230124 --off`). Live serves 2026-11-25, whose freeze is long
   gone, so live has no freeze until its next publish (the warning in settled 1 does not fire, since beta's prefix
   is newer).
5. **The site's frozen.json goes.** copy_site skips `frozen.json` and deletes one already in the destination folder,
   so the next website commit removes live's stale copy and beta's. Nothing reads it (grep: only deploy's preflight,
   which reads the dist's own).
6. **The figures** (measured on the shipped freezes: all 4,905 zones have each one; out4.txt):
   - **people**, **jobs**: the pack header's `totals.pop`, `totals.jobs`, at `packs/<id>.json` or else
     `carried/<id>.json`, in each freeze (the manifest key is `packs/<id>.json` or `carried/<id>.json`; look up both). A
     carried zone recorded with `files: false` (no files in any freeze) has no header: its people and jobs are "-".
     The skip: only for a 1-to-1 group (the same id in both freezes, no other old id joining it, settled 8) whose
     header's manifest entry ([size, mtime_ns]) is the same in both freezes: that is the same file (hard link), so its
     people and jobs are "same" and never flag. Every other group reads all its members' headers, both sides (a merge
     sums old headers even when the surviving id's own header did not change).
   - **trips within the zone**: the registry's `localTrips` (the zone's local trip legs a day, every purpose, before
     mode choice; what sizes its far bubble).
   - **trips to other zones**: from the zone's market row: the sum of `near` with every other place, plus `commute` to
     every other place, plus every other row's `commute` into this zone's place (commuters coming in). Units are as
     stored; both freezes are summed the same way, so the ratio is meaningful. Europe's no-cut re-solve moves exactly
     this split (commutes kept in the pack fall, those to other zones rise), so it is its own figure.
   - Registry and market rows come from `freeze.game_entries(path)` (carried entries included), places from the row's
     own `place` within each freeze.
7. **Moved.** A figure moves when |new / old - 1| > 0.2 (`MOVED_BAR = 0.2`, freeze.py, its one copy, her 20%), or old
   is 0 and new is not. A figure missing on either side shows "-" and never flags. No floor for small figures (her
   bar; the real cycle since 11-23 flagged 12 of 150 "trips to other zones" moves with a side under 1,000, out3.txt).
8. **Zones added and retired.** Grouped by succession, with the NEW freeze's `game/zone-successors.json`:
   each old id not in the new registry follows `freeze.chain_end(id, new ids, table)`. Ending at a new id, it joins
   that id's group (old figures summed: a merge or a rename compares like with like). Ending at none: **retired**
   (listed with its old people and "no successor"). Ending at an id this freeze lacks: retired, "successor <id> not
   in this freeze". A new id with no old id in its group is **added** (listed with its figures). A split shows as one
   piece compared with the whole and the other pieces added; the md says so under the table (the successor table
   names one piece per old id, as saves follow it).
9. **When.** Inside `freeze._freeze`, on the `.part` folder after `publishable()` and before manifest.json is written:
   `moved()` reads only frozen copies (immutable) and needs no lock of its own, though `_freeze` already runs under
   the packs and registry locks, so it lengthens their hold by its time. Measured on the real folders (out1, out2):
   both freezes' game json 1.4 s; the headers of the 18 zones that changed between 20261212-140543 and -230124, 0.0 s;
   every one of the 4,905 headers of both freezes, 5.2 s (255 MB, warm). So about 2 s a freeze, about 8 s warm when
   every header changed (more from a cold disk, still small beside a whole-world rebuild). Any
   exception inside it is caught: manifest `moved` {"error": "..."} and the line "moved: not worked out (<error>)";
   the freeze goes on (this is a report, not a gate).
10. **Shown.**
    - Manifest `moved`: {against, channel, prefix, moved, added, retired} or {error} or {against: null, why}; a
      record of what this freeze was compared with when made, like `carried`.
    - `<freeze>/moved.md` (written into the `.part` folder, so it rotates with its freeze; not in manifest `files`,
      like manifest.json). Only when something moved, was added or retired.
    - The freeze line gets "; moved: 73 zones over 20% since beta 2026-12-13 (freeze 20261212-230124), 17 added, 22
      retired: <path>\moved.md", or "; moved: nothing over 20% since beta 2026-12-13", from `moved_line(man)`, the
      one formatter. RESULT json adds `"moved": <line>`.
    - `Run.freeze` (world_run.py) adds a note `frozen, moved: ...` when moved + added + retired > 0.
    - `rebuildq.finish_data` says the line in the job log after a freeze it made.
    - `freeze.py list` adds ", moved N" when N > 0.
    - `freeze.py moved [stamp]` works it out again for that freeze (default newest) against the published freeze as
      of now (a publish since may have changed it), rewrites moved.md and manifest `moved`, prints the line. Publish
      prep runs this.
11. **Publish prep** (.claude/skills/publish/SKILL.md "Before asking for the yes", a new item after "New zones image"):
    "Zones that moved: `venv\Scripts\python.exe -I trainworld/pipeline/freeze.py moved <stamp>` (seconds) on the freeze
    being built; give her its line (with any warning) and the full path of moved.md, or one line saying nothing moved."
    The "New zones image" item says it compares with the channel's published freeze (below).
12. **new_zones_map.py folded onto it.** It gains `--channel live|beta`, default `live` (its baseline today is the live
    game; a live release post after a beta must still diff against live). Its `--before` default becomes that
    channel's published freeze's `packs/outlines.json` (`freeze.published`), no download; when that channel has no
    freeze on disk it exits naming the channel, its prefix and `--before` (it never takes another channel's). Its own
    page parse and download cache go. The publish skill's item passes `--channel beta` for a beta publish.

## Landings

Estimates from finished Astra tooling landings, launch to landing (launches.jsonl, landings.jsonl): T-6255 freeze keep
7 min (33 lines), T-6292 the fit board 74 min (262 lines), T-6328 87 min (119 lines). Both after T-6326 (it changes
`freeze.freeze`, `freeze.publishable`, `Run.freeze` and `rebuildq` now).

1. **The published freeze** (Astra, ~45 min). T-6386 needs this one too.
   - `pipeline/freeze.py#served#published#mark_uploaded#rotated#changed_zones#main` (`WEBSITE` and `SITE_DIR`
     constants move here from deploy.py, which reads them from freeze; `served(website=None)` parses `tw-data` with the
     regex new_zones_map.py has now; `changed_zones(old, new)`: ids in either registry whose five ZONE_FILES manifest
     entries are not all the same, the rule T-6386 picks saves by; `list` shows "published (beta 2026-12-13)";
     commands `uploaded <stamp> <prefix>`), docstring lines for both.
   - `tools/deploy.py#main` (mark after the upload, the line when nothing is marked), `tools/deploy.py#copy_site`
     (skip and delete frozen.json).
   - `tools/release/new_zones_map.py#main` (`--channel`, default live; `--before` from that channel's
     `freeze.published` entry), its docstring.
   - Tests: `pipeline/test_freeze_keep.py`, which first gets `sys.path.insert(0, str(Path(__file__).parent))` before
     `import freeze` as test_freeze_carry.py has (without it the `-m unittest` done command fails on `import freeze`):
     a freeze whose `uploaded` prefix a page serves survives rotation past KEEP, and rotates once no page serves it;
     `published` orders channels by prefix, and when the newest channel's prefix has no freeze it returns the next
     channel's freeze with a warning naming the first; `served` on a page string and on a missing clone;
     `mark_uploaded` appends once. `pipeline/test_freeze_carry.py`
     (`Root` points `freeze.WEBSITE` at a missing folder in its temp dir, so no test reads the real site; copy_site
     leaves no frozen.json).
   - Docs: docs/world-run.md "Freeze, run commit and clean up" (the published freeze rule, the newest three plus the
     published ones), .claude/skills/publish/SKILL.md item 7 wording.
   - Done: `venv\Scripts\python.exe -m unittest pipeline.test_freeze_keep pipeline.test_freeze_carry` (from
     trainworld); then the bootstrap in settled 4 (`freeze.py uploaded 20261212-230124 2026-12-13`), then `freeze.py
     list` on the real tree names 20261212-230124 as published (beta 2026-12-13), then `keep --off` on it; gates
     `--change tooling`.
2. **The comparison** (Astra, ~75 min, after landing 1 and T-6326).
   - `pipeline/freeze.py#zone_figures#moved#moved_md#moved_line#_freeze#main` (`MOVED_BAR`; `moved` command; RESULT
     `moved`), `pipeline/world_run.py#Run.freeze`, `tools/rebuildq.py#finish_data`.
   - Tests: new `pipeline/test_freeze_moved.py` (with the same `sys.path.insert` before `import freeze`) on
     `test_freeze_carry.Root` with headers that carry `totals` and rows with `near` and `commute`: a 21% people move
     flags and 19% does not, both ways; old 0 to new flags; an unchanged header of a 1-to-1 zone shows "same" and never
     flags; a merge (old b into old c, c's own header unchanged) still reads both and compares b + c; an entry of
     none is retired; a new id is added; a carried zone compares with its `carried/` header, and one with `files: false`
     shows "-"; the published-freeze warning reaches the line and the md; no published freeze gives the why line and
     no md; an exception inside `moved` still makes the freeze, with the error in the manifest.
   - Docs: docs/world-run.md (the moved line, `freeze.py moved`), the publish skill's new item, docs/code-map.md if
     it lists freeze.py's commands.
   - Done: `venv\Scripts\python.exe -m unittest pipeline.test_freeze_moved pipeline.test_freeze_keep
     pipeline.test_freeze_carry pipeline.test_run_done tools.test_rebuildq`; `freeze.py moved` on the newest real freeze
     prints a line against the published one (no write to data/packs; it writes only that freeze's moved.md and
     manifest); gates `--change tooling`.

Total about 120 min.

## Deletes and folds

- new_zones_map.py: `live_data_url`, `cached_before`, the URL branch of `read_bytes`, `PAGE`, `DATA_ROOT`,
  `SITE_INDEX`, `WORK`, and its download cache files `data/work/outlines-*.json`.
- deploy.py: its `WEBSITE` and `SITE_DIR` constants (now freeze's); the site's `frozen.json` copies.
- Left alone: tools/r2_purge.py and tools/opensource/export.py also read `tw-data`, from the working tree and as live
  URLs, for other needs; folding them onto `served()` is not this task's.
- Nothing else does this job: the pack gate's ranges and the fit board's 40% hold stay as they are (one checks a pack
  alone, the other a country against surveys).

## Edit time and derived state

Offline tooling only; nothing in app/ or sim/, no edit or preview path. Derived state: moved.md and manifest `moved`
are a report of one comparison, named by the stamp they compared with, never read back to decide anything; the
published freeze is worked out from the page and `uploaded` each time.

## What the player will see

Nothing in the game. For her: each freeze's report line says how many zones moved more than 20% since the last
publish, with a file listing them, and publish prep gives her that line and file. The website loses the stray
frozen.json at the next publish.

## Text for her (moved.md, not player text)

Title "Zones that moved since <channel> <prefix>"; first line the freeze line; table "Moved more than 20%" by country,
columns "zone", "people", "jobs", "trips within the zone", "trips to other zones", each cell "old -> new (+31%)" or
"same"; tables "Added" (zone, country, people, jobs, trips) and "Retired" (zone, country, people, "merged into X" or
"no successor"); one note under the first table: "A zone split in two shows here as one piece against the whole, and
the other piece under Added."
