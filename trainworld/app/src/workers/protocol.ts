// Messages between the main thread and the workers (SPEC 6.5, 7).
//
// Rules: workers own their data. The main thread sends edits and settings, never waits, and
// swaps in the newest snapshot (a version number on every result). Big arrays travel as
// transferred buffers.
//
// Coordinates in edits are world metres (the loaded game's frame, game/frame.ts: the track
// model's frame); what the renderer draws comes back in local units (map/geo.ts). Money in
// messages is US$M, as in the track model.

export * from "./protocolEdits";
export type * from "./protocolState";
export type * from "./protocolDemand";
