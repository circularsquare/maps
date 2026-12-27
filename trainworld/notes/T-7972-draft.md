### 1. Track panel headings, grey lines and labels

Sources: [TrackInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrackInspector.tsx#L36-L154), [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2854-L2897), [widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L508-L510).

| Selection | Now (heading / grey line) | Proposed (heading / grey line) |
|---|---|---|
| Normal single | `Single track` / `0.56 km, single track, Level +1` | `Single train track` / `0.56 km, single train track, Level +1` |
| Normal double | `Double track` / `0.56 km, double track, Level +1` | `Double train track` / `0.56 km, double train track, Level +1` |
| High speed (1 or 2) | `High-speed track` / `0.56 km, high-speed track, Level +1` | Keep |
| Tram (off streets) | `Tram track` / `0.56 km, tram track, Level +1` | Keep |
| Tram on streets | `Tram track on streets` / `0.56 km, tram track on streets, Level +1` | Keep |
| Busway | `Busway` / `0.56 km, busway, Level +1` | Keep |
| Crossover | Shows as single track (`e.crossover` unused in `TrackInspector.tsx:49,55`) | Keep as single of its kind, or wire `e.crossover` to existing `Crossover` / `crossover` |
| Normal bundle (3+ or paired) | `4 tracks` / `0.56 km, Level +1` (`four && kind === "double"` hides kind) | `4 tracks` / `0.56 km, train track, Level +1` (drop omission for normal rail) |
| HSR / tram / busway bundle | `4 tracks` / `0.56 km, high-speed track, Level +1` | Keep |
| One track picked (2+ tracks) | `Track 1, Westbound` / `Part of double track, 0.56 km, Level +1` | Keep heading (`stopMarkers.platformTrack`); grey line `Part of double train track` or `Part of a bundle of 4 train tracks` for normal rail, keep others |
| One track picked (single) | `Westbound track` or `Two way track` (`trackInspector.oneTrack`) | Keep (shared with `TrackPicture` and `PlatformPicture`) |
| Several pieces picked | `PickedTracksInspector`: `Lines here` only (no heading or grey line) | Keep |
| Planned / built / disabled | `Blueprint` tag when `!e.built`; `Disabled` when `!e.built && e.off` | Keep |
| Row labels | `Top speed`, `Speed limit`, `Slowest limit`, `Cost to construct`, `Upkeep`, `Lines here` | Keep all except `Slowest limit` (see section 2) |

### 2. What `vminKmh` is limited by and proposed labels

In [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L703-L707), `vminKmh` is the minimum of `n.edge_limits(e, n.v_kind_cap(e))` ([store.rs:22-24](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L22-L24), [geom.rs:613-638](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L613-L638)):
* **Curve**: `p.v_curve()` (`geom.rs:617`, `ramp: false`) and a drawn crossover's S-curve (`s_cap`, [edit.rs:204-230](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L204-L230)).
* **Ramp / grade**: `ramp_speed(l, old)` ([geom.rs:584,629](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L584), `ramp: true`).
* **Track kind**: `edge_kind.v_cap_on(vert)` ([edit.rs:203](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L203)), when no curve or ramp is slower.
* **Not included**: player speed limit (`edge_limit`, excluded at `snapshot.rs:703`, shown in `PieceLimit.tsx:80`) and station S-curves (`cap_limits`, `geom.rs:642`).

Can the app know which cause is slowest today? Only partly. `TrackEdge` ([types.ts:155](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/types.ts#L155)) receives only the scalar `vminKmh`. If `vminKmh >= kindTop(e)`, track kind caps it; if `vminKmh < kindTop(e)` and `levelMin === levelMax`, it must be a curve. If `levelMin !== levelMax`, the app cannot tell curve from ramp without exporting a 1-bit ramp flag from `l.ramp` at `snapshot.rs:704`.

Proposed labels (no full stops):
* Curve: `Curve speed limit`
* Ramp: `Ramp speed limit`
* Track kind (unrestricted): `Track speed limit` (or hide when `Top speed` is already shown right above)
* Plain fallback (when cause is unknown or mixed across pieces): `Curve or ramp limit`

### 3. Rewritten upkeep hover

Use short lines like `format.upkeepLines` ([format.ts:296-299](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/format.ts#L296-L299)), showing only what applies to the selected track, with multipliers written as `1.5x` and `0.6x` ([format.ts:289](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/format.ts#L289), [trackPrice.ts:22](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/trackPrice.ts#L22)). Rates come from [params.rs:250-253](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L250-L253) (`ECONOMY = 100`), [trackSpecs.ts:4-18](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trackSpecs.ts#L4-L18) (`highSpeed: 1.5`, `streetTram: 0.6`, `tram: 1`), and [regionRules.ts:170-172](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L170-L172) (`single: 0.6`, 3 tracks `1.4`, 4 tracks `1.8`).
* Base line per structure level present in the selection: `Ground: {amount} per {unit} per day` (`$35k`/km, `$56k`/mile), `Viaduct: {amount} per {unit} per day` (`$50k`/km, `$80k`/mile), `Cut and cover: {amount} per {unit} per day` (`$100k`/km, `$161k`/mile), `Bored tunnel: {amount} per {unit} per day` (`$130k`/km, `$209k`/mile). A single edge spanning levels pays its dearest level (`regionRules.ts:171`); a multi-edge selection spanning levels shows one line per billed structure level present.
* Multiplier lines only when applicable: `High-speed track: 1.5x`, `Tram track on streets: 0.6x`, `Single track: 0.6x`, `{count} tracks: {mult}` (when one edge has 3+ tracks). Blueprint pieces prepend `Once constructed`. Nothing on stations.
* Sharing sentence: keep as a short last sentence (`The lines here share it by their trains per day.` or `by their buses per day.` on busways) so players know how track upkeep enters line profit.

Worked examples (metric / US miles):
* **Double track on a viaduct**:
  `Viaduct: $50k per km per day` (`Viaduct: $80k per mile per day`)
  `The lines here share it by their trains per day.`
* **Single track in a bored tunnel**:
  `Bored tunnel: $130k per km per day` (`Bored tunnel: $209k per mile per day`)
  `Single track: 0.6x`
  `The lines here share it by their trains per day.`
* **High-speed double on the ground**:
  `Ground: $35k per km per day` (`Ground: $56k per mile per day`)
  `High-speed track: 1.5x`
  `The lines here share it by their trains per day.`
* **Tram double on the ground (off streets / on streets)**:
  Off streets: `Ground: $35k per km per day` (`$56k per mile per day`) then `The lines here share it by their trains per day.`
  On streets: `Ground: $35k per km per day` (`$56k per mile per day`), `Tram track on streets: 0.6x`, then `The lines here share it by their trains per day.`

### 4. Blueprint panel hover

Yes. [Blueprint.tsx:189](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L189) is the only other caller of `upkeepText`, and its total sums planned track, stations and bus routes (`Blueprint.tsx:166-174`). Switch it to the same short-line format starting with `Once constructed`, showing only the track levels, multipliers, and station lines (`{station} per station per day`, `{under} underground`) present in the blueprint. That lets `format.upkeepText` and `format.upkeepRule` be removed cleanly.

### 5. Other languages

There are 15 non-English locales in `trainworld/app/src/i18n/messages/` (`ar`, `ca`, `de`, `es`, `fr`, `id`, `it`, `ja`, `ko`, `pl`, `pt`, `ru`, `tr`, `zh-Hans`, `zh-TW`). Per [text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L34-L37), settle English and `context.json` first, then re-translate through `checks/l10n.mjs batch` and `merge` (never by hand) and verify with `node trainworld/checks/i18n.mjs`:
* Changed keys: `trackInspector.name`, `trackInspector.kind`, `trackInspector.partOf`, `trackInspector.slowest` (or new cause keys).
* New keys: short-line upkeep keys (base rate by structure, multipliers, `Once constructed`), plus `Curve speed limit`, `Ramp speed limit`, `Curve or ramp limit`.
* Removed keys (once Blueprint switches): `format.upkeepText`, `format.upkeepRule`, `trackInspector.upkeepLead`, `trackInspector.upkeepLeadPlanned`, `blueprint.upkeepLead`.

## Production files
* `trainworld/app/src/ui/inspector/TrackInspector.tsx`
* `trainworld/app/src/ui/Blueprint.tsx`
* `trainworld/app/src/game/format.ts`
* `trainworld/app/src/i18n/messages/en.json`
* `trainworld/app/src/i18n/context.json`
* `trainworld/app/src/i18n/messages/*.json` and `trainworld/app/src/i18n/sources/*.json` (15 non-English locales via `checks/l10n.mjs`)
* Optional for exact curve vs ramp on sloped pieces: `trainworld/sim/src/track/wasm/snapshot.rs`, `trainworld/app/src/workers/infoRows.ts`, `trainworld/app/src/workers/stateRowsParts.ts`, `trainworld/app/src/workers/protocolState.ts`, `trainworld/app/src/game/types.ts`
