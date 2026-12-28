# T-7697 plan: the reference docs a third shorter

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

- `trainworld/docs/demand-worldwide.md`
- `trainworld/notes/T-7697.md`

## Checks

- Every heading that code comments, docs, notes or tools cite still resolves: `git grep "<file>"` before and
  after (the bare name: many links leave out docs/). The list for demand-worldwide.md is at the end of notes/T-7697-check.md.
- `node trainworld/checks/gates.mjs`. No builds, tests or game runs.
- The report gives characters before and after, each corrected statement (old, new, the code that shows it), and what was cut that someone
  might miss.
