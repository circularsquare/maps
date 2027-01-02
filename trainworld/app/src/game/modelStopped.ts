// T-4109, T-8732: why the track model stopped for good (workers/clockPanic.ts), empty while it runs; the notice at the
// top centre (ui/ModelStopped.tsx) says to reload. Set once by the clock client; an edit after it is refused with
// nothing more said. `modelRebuilt` holds the newest panic the worker recovered from.

import { signal } from "@preact/signals";

/** Sent when the first refusal arrives before any "recovered" message (the model stopped while a game opened). */
export const STOPPED_WHILE_OPENING = "while a game opened";

export const modelStopped = signal("");
export const modelRebuilt = signal("");
