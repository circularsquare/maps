// T-7981: which modes the game in hand has some of (game/modes.ts `modesHeld`). Counted whenever track, stations or
// lines can come back without the player building them (a game, a paste, an undo or redo) and when the Modes window
// opens; never after an ordinary edit, since a mode that is off can't be built.
import { effect } from "@preact/signals";
import { gameStamp } from "../workers/clockSaves";
import { edgeMode, MODE_BIT } from "../map/visibility";
import { ownStationMode } from "./lineVisibility";
import { MODES, modesHeld } from "./modes";
import { modeOf } from "./vehicle";
import { broughtBack, world } from "./world";

export function noteModesHeld(): void {
  const w = world.peek();
  let bits = 0;
  if (w) {
    for (const e of w.edges) bits |= edgeMode(e);
    for (const s of w.save.stations) bits |= ownStationMode(s);
    for (const l of w.save.lines) { const st = w.lineStats[l.id]; if (st) bits |= MODE_BIT[modeOf(st)]; }
  }
  modesHeld.value = new Set(MODES.filter((m) => bits & MODE_BIT[m.id]).map((m) => m.id));
}

effect(() => { if (broughtBack.value) noteModesHeld(); });

// `gameStamp` moves before the new game's world is on the page, so count at the first other world after it
let before: unknown = null, waiting = false;
effect(() => { void gameStamp.value; before = world.peek(); waiting = true; });
effect(() => {
  const w = world.value;
  if (!waiting || !w || w === before) return;
  waiting = false;
  noteModesHeld();
});
