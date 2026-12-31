// T-8524: a shared game updates itself once a day (docs/ui-windows.md "Community"). An automatic update only ever
// replaces the share it was turned on for, as the server lists it just before sending; it never makes a share.
import type { ShareRow } from "./community";

/** `share`: the share's id, so one taken down and shared again elsewhere turns the tick off; `edit`: the game's latest
 * player change when the last share's drawing began, 0 when what was sent is unknown */
export interface DailyEntry { share: string; edit: number }

/** this browser's ticks, by game id: an entry is a tick that is on */
const KEY = "tw.community.daily";
const DAY_MS = 86_400_000, RETRY_MS = 3_600_000;

// read fresh before each write: two tabs can hold two games
function entries(): Record<string, DailyEntry> {
  try { return JSON.parse(localStorage.getItem(KEY) ?? "{}") ?? {}; } catch { return {}; }
}
function write(all: Record<string, DailyEntry>) {
  try { localStorage.setItem(KEY, JSON.stringify(all)); } catch { /* storage disabled: no daily updates */ }
}

export const dailyOn = (game: string, share: string) => entries()[game]?.share === share;

export function setDaily(game: string, entry: DailyEntry | null) {
  const all = entries();
  if (entry) all[game] = entry;
  else delete all[game];
  write(all);
}

/** the share was taken down */
export function dropShare(share: string) {
  write(Object.fromEntries(Object.entries(entries()).filter(([, e]) => e.share !== share)));
}

/** the player's own shares as the server has them now, and the shares left today (null: unknown) */
export interface Mine { rows: ShareRow[]; left: number | null }

/** The row an update may replace, or null. One share of the day is always left for the player. */
function target(mine: Mine | null, share: string): ShareRow | null {
  const row = mine?.rows.find((r) => r.id === share);
  return row && !row.hidden && mine!.left !== null && mine!.left >= 2 ? row : null;
}

export interface DailyDeps {
  /** the player is still away, on the same account and game, with no share of their own under way */
  wanted: () => boolean;
  /** the game's latest player change; null when it can't be read */
  editedAt: () => Promise<number | null>;
  /** the server's list; null when the read failed */
  read: () => Promise<Mine | null>;
  /** the share of the game as it is, under the row's title and copy tick, asking `wanted` after each step; the answer
   * sends it and gives the share's id, and null gives up */
  make: (row: ShareRow, wanted: () => boolean) => Promise<(() => Promise<string>) | null>;
  remove: (share: string) => Promise<void>;
  /** reads the player's list again, part of the upload: an answer after a stop would list the stopped share again */
  refresh: () => Promise<unknown>;
  /** runs the upload, which the player's own share or stop waits for */
  hold: (upload: () => Promise<void>) => Promise<void>;
}

/** One look at the playing game. Returns when to look again, ms (0: at the next chance). */
export async function runDaily(game: string, d: DailyDeps): Promise<number> {
  const entry = entries()[game];
  if (!entry || !d.wanted()) return 0;
  const later = Date.now() + RETRY_MS;
  try {
    const edit = await d.editedAt();
    // (0: a game with no edit time is left alone)
    if (!edit || edit === entry.edit) return 0;
    const wanted = () => d.wanted() && dailyOn(game, entry.share);
    const row = target(await d.read(), entry.share);
    if (!row) return later;
    const due = row.at * 1000 + DAY_MS;
    if (Date.now() < due) return due;
    if (!wanted()) return later;
    const send = await d.make(row, wanted);
    if (!send) return later;
    const now = target(await d.read(), entry.share);
    if (!now || now.rev !== row.rev || now.title !== row.title || !!now.copy !== !!row.copy || !wanted()) return later;
    await d.hold(async () => {
      const id = await send();
      // another id: the owner took the share down during the upload, and the server made a new one
      if (id !== entry.share) {
        setDaily(game, null);
        await d.remove(id);
      } else if (dailyOn(game, id)) setDaily(game, { share: id, edit });
      await d.refresh();
    });
    return 0;
  } catch { return later; }
}
