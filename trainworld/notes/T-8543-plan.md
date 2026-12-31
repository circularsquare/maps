# T-8543 plan: the trip snapshot carries only what is read

Trivial (20 minutes, Sonnet, logic). From notes/code-health-2026-12-31-workers.md, finding 3; check it against the code first.

1. `NetworkSnapshot` (`workers/protocolDemand.ts`) loses `city`, `SnapshotStation.name`, `SnapshotStation.platform`, `SnapshotLine.name` and `SnapshotLine.turnaroundS`; `workers/clockDemand.ts` stops working them out. For each, grep app,
   checks and tools for a reader first, by field and by destructuring, diagnostics and the stored demand cache (`CacheAhead`) included. A field with a reader stays, and the report says who reads it.
2. **The stored cache:** find out whether a snapshot is compared, hashed or used in a key anywhere ("is this the same network as the stored one"). If a name is part of that, renaming a station today throws the stored trips away; without it that
   stops, which is right. An old stored entry with the extra fields must still be used, or be thrown away once and quietly; say which.
3. Nothing takes the fields' place. No version number raised unless 2 needs it.

**Check:** typecheck, `demandKept.test.ts`, `cityBubbles.test.ts` and any other test that builds a snapshot, gates. One game run on the typical save: trips come out, the page is reloaded, and the stored figures are used again (the figures the
same as before the reload). No strings, no changelog.

## Production files
- `trainworld/app/src/workers/protocolDemand.ts`
- `trainworld/app/src/workers/clockDemand.ts`
- `trainworld/app/src/game/cityBubbles.test.ts`
- `trainworld/app/src/workers/demandKept.test.ts`

VERDICT: simplest
