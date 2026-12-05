# v0.4.7.2 changelog review (2026-12-05)

3-pass review (`docs/changelog-style.md`) run on `.tw-trees/hotfix-0472/trainworld/changelog/next.json` (Pass 1 Neon prune/merge/group, Pass 2 blind railfan `--no-tools`, Pass 3 targeted rewrite). Preserved Anita's start-menu `line`, unstarred highlights, and `edited != null` items (`c001`, `c027`).

## Hidden (4 items)
- `c002` (`T-4337`): minor edge case (new game inheriting closed line groups from prior slot).
- `c019` (`T-4724`): minor edge-case recovery after failed static JSON fetch (`regions.json`/`lines.json`); avoids a 1-item schematic section.
- `c022` (`T-5327`, `T-4211`): redundant with v0.4.7's load time estimate line and fiddly progress-card timing.
- `c031` (`T-3882`): folded into `c006` so loading-bar fixes read as one bullet.

## Merged & grouped
- `c006` (`T-4359`) + `c031` (`T-3882`) merged under `performance` (`c033`).
- `c032` (`scheduling bug fixes`): `c016`, `c017`, `c018`.
- `c033` (`performance bug fixes`): `c024`, `c025`, `c026`, `c006` (with Tier-1 crash/OOM fixes `c007`, `c008` placed above the group).

## Pass 2 → Pass 3 railfan rewrites
- Dropped dev-speak (`redraw` → `update`, `stale` → `old`, `memory leaks` → `memory growing over long sessions`).
- Clarified `rates by time of day` → `time-of-day schedule`, restored `demand bubbles`, quoted `"Let others open a copy"`, and tightened `c014`, `c020`, `c021`, `c006`.
- Left `c001` and `c027` untouched (`edited != null`).
