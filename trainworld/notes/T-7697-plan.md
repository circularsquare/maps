# T-7697 plan: the reference docs a third shorter

**Call made mid-build, 12-28 22:00 (orchestrator, to t7697):** Neon checked every correction in your note against the code and found them right, which is the part that mattered most. Three small things (artifacts/trainworld/review/t7697-architecture-neon.md): (1) put back in one sentence that a pack that starts opening while a solve runs leaves that solve's figures shown but its network waiting, so the next solve's final is the final (demandClientPublish.ts and demandClientSolve.ts still do it, and no other doc says it). (2) Put back that a damaged-save report has one exception, an account game whose current rev has no check because it was stored before the server's check, or name the doc that holds it. (3) 'get one solving worker on Settings' reads wrong: small devices get one solving worker whatever Settings picks, and ?demandWorkers=N still overrides it. Gates, then report. For Fate write 'done' for this landing: what is left of T-7697 stays in the task's text, which I keep.

**Call made mid-build, 12-28 22:32 (orchestrator, to t7697m):** Neon found every correction in your note right. Small points left (artifacts/trainworld/review/t7697-uimap-neon.md, sections 2 to 5): put back the one sentence on a bare track's parted width (still live in rendererDraw.ts, stated nowhere else); finalWorld is defined in demand.ts; say plainly that below zoom 13 a complex has one label, its complex name, at the station with the most lines; say that the tag on bare track has a row that no trains run and the daily upkeep; 'station complex' in track-and-service.md is prose, so name its section instead; and where the tag's words follow the mode since T-8117 (cabins on cable track), say vehicles or name the rule once. Gates, then report, Fate: done.

**Call made mid-build, 12-28 23:03 (orchestrator, to t7697c):** A good, shorter map, with the evidence written down. Opus checked it against the old one and the scripts: artifacts/trainworld/review/t7697c-opus.md. Mend each numbered fault with its right text after checking it against the code yourself (where you think the reviewer is wrong, say so with the line), and bring back the old lines it quotes that a grep wouldn't give, in as few words as they need. Gates, then five lines, Fate: done.

**Call made mid-build, 12-28 23:32 (orchestrator, to t7697d):** Opus checked the new demand-runtime.md against the old one and the code: artifacts/trainworld/review/t7697d-opus.md. Check each numbered fault against the code yourself, then mend it with its right text (where the reviewer is wrong, say so with the line), and bring back the old lines it quotes that a grep wouldn't give, in as few words as they need. Gates, then five lines, Fate: done.

**Call made mid-build, 12-29 01:54 (orchestrator, to t7697):** Neon compared old and new ui-building.md rule by rule (artifacts/trainworld/review/t7697-ui-building-neon2.md, in the main folder). The new sentences of points 5 to 13 are true: add one line for each to your record in notes/T-7697.md. Points 1 to 4: put back the rules and numbers of drawing cable (near 20 m, station or loose end, keeping or changing the picked level), the station tool over cable, and the tie-breaking of stop markers over cable (short, in the old words where they fit), and correct 'Any level steps by 0.2': a plain click steps by 1, Shift by 0.2. Check each against the code. Also read master's ui-building.md changes since your base and take them in: T-8219 and T-7783 A landed at 01:26. Then gates and report, Fate: done for this round.

**Call made mid-build, 12-29 02:25 (orchestrator, to t7697e):** Neon found no lost rule: very good. Two pointers left (artifacts/trainworld/review/t7697e-neon.md in the main folder): docs/adding-a-city-by-hand.md section 10 should name docs/country-data.md for a country's rules, and docs/demand-rules.md Part D should say what each of the two docs holds now; SPEC.md's link for 'tier 0's equivalents' to country-data.md. Also mend data-register.md line 43 (Korea has a census hook), which you noticed. Then gates and report, Fate: done.

The cut plans are in notes/docs-review/ (12-24). Each row there is one agent and one sitting; this file says which go now and how.

**Rule:** no rule, number that decides something, or reason a reader needs is lost. What goes: history, measurements, second copies, quoted
game texts, what the code says better. A statement the code no longer follows is corrected, never carried over. Before cutting a
reason, grep DECISIONS.md and notes/: if it's nowhere else and someone might revisit it, one line of it goes to notes/T-7697.md.

**A rule that stands only in the doc being cut stays there whole**; "name and link" is for rules another doc already states. In
demand-worldwide.md that keeps at least: the trams' slot cap, Airport staff, Big airports reach farther, Medical, Driving to school, Bus
connections without a passage, Bus stop connections.

**Not touched:** a track rule's wording (docs/track-rules.md), text-style.md's rules and CLAUDE.md (Anita's OK first: propose in the
report), docs another tree is changing, and the wording of what stays (Anita: she likes the wordings we have).

## Order

1. **Now:** demand-worldwide.md, row B of docs-review/demand.md. Row C (a new pipeline doc, with links in
   data-register.md, world-run.md, orchestrator-world.md and SPEC.md to change) is a later step of its own.
2. **Now:** ui-inspectors.md, rows 5 to 7 of docs-review/ui-2.md, as a task of its own under this plan's rules (T-8063). The trip
   explorer moves to ui-trip-explorer.md; its heading stays in ui-inspectors.md with a one-line link, so the code comments, SPEC.md and docs
   that cite it still resolve.
3. After T-7997, T-7916 and T-8006 land: ui-panels (ui-1 rows 4 to 9), ui-map (ui-2 rows 1, 2, 8, 9), demand-runtime (row D), architecture.
4. After T-8006 and T-8022: ui-building (ui-1 rows 10 to 12), code-map.
5. After the waypoint work (T-8017, T-8050, T-8054): track-and-service.md, which splits into seven files.

## Production files

The last part: `trainworld/notes/T-7697-track-plan.md`, sittings 1 to 3 in this run (cuts in place, all headings kept). The earlier parts are on master.

- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/ui-map.md`
- `trainworld/notes/T-7697-track-check.md` (new)
- `trainworld/notes/T-7697.md`

## Checks

- Every heading that code comments, docs, notes or tools cite still resolves: `git grep "<file>"` before and
  after (the bare name: many links leave out docs/). The list for demand-worldwide.md is at the end of notes/T-7697-check.md.
- `node trainworld/checks/gates.mjs`. No builds, tests or game runs.
- The report gives characters before and after, each corrected statement (old, new, the code that shows it), and what was cut that someone
  might miss.
