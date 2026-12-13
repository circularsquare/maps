import { effect, signal } from "@preact/signals";
import { gameStamp } from "../workers/clockSaves";
import { gameReady, startup } from "./loading";
import { edit } from "./world";

export const legacyRetryGame = signal<{ game: number; lines: number[] } | null>(null);

export function startLegacyRetry() {
  effect(() => {
    const pending = legacyRetryGame.value;
    // Startup stays ready when another save opens in the same page.
    if (!pending || startup.value !== "ready" || !gameReady.value) return;
    legacyRetryGame.value = null;
    requestAnimationFrame(() => void retryLines(pending.game, pending.lines));
  });
}

async function retryLines(game: number, lines: number[]) {
  for (const line of lines) {
    if (gameStamp.peek() !== game) return;
    await edit({ op: "retryLegacy", line }, true, true, false, game);
  }
}
