# Starting a game with a mod

The **Load a mod** button is off in 0.6 (`MODS_SHOWN` in `app/src/ui/NewGame.tsx`). Games that already carry a mod still open.

Copy one example into a text file such as `night-buses.json`. In **New game**, choose **Load a mod**, select the file and check the name and settings. Start as usual. You can replace the file, choose **Remove mod** or go **Back** before starting. If another file fails to load, you keep the previous selection.

You can change the defaults and fares as you play. You never need the file again. The active game in Saved games shows the mod name, even in a sandbox. This game and its copies stay marked permanently. Modded scores are kept off the leaderboards. Other new games start as usual.

## The settings file

Save one UTF-8 JSON object of at most 4 KB (4,096 bytes). Use `version` 1 and a plain single-line `name` of 1 to 40 characters after trimming spaces. Include at least one entry in `minutes` or `fares`. Omit either table or individual kinds to keep the usual defaults. Use only the keys below, with the spelling and capitalization shown. Version 1 files will remain readable. Only local data files are supported. No scripts or links run.

**minutes** sets the interval between departures on new lines. Existing lines, including those in a real network, keep their schedules. Use all three periods for each kind. Enter whole minutes from 1 to 240, or 0 for no service.

| Key | Initial hours |
| --- | --- |
| day | 06:00-20:00 |
| evening | 20:00-00:00 |
| night | 00:00-06:00 |

On four or five rows, day applies to both peaks and midday. Use `rail` for regular trains, `fast` for high-speed trains, or `tram`, `bus`, `ferry`, `monorail`, `rubberTyred`, `maglev` or `cable`. A ferry setting includes crossings over 40 km. Without one, long crossings keep their own timetable.

**fares** multiplies the part of the distance fare above the base on existing and new lines. Use numbers from 0 to 5 with at most two decimal places. Use `hsr` for high-speed trains, `maglev`, `ferrySmall`, `ferry` (medium boats), `ferryLarge`, `bus` or `brt` for BRT lines.

## Examples

**Night buses** run every 10 minutes at night. The distance fare above the base is 70% of the usual curve.

```json
{"version":1,"name":"Night buses","minutes":{"bus":{"day":8,"evening":15,"night":10}},"fares":{"bus":0.7}}
```

**Frequent trams** run every 4 minutes by day, every 8 in the evening and stop at night.

```json
{"version":1,"name":"Frequent trams","minutes":{"tram":{"day":4,"evening":8,"night":0}}}
```

**Island ferries** run hourly at night. Small and medium boats charge the same distance fare.

```json
{"version":1,"name":"Island ferries","minutes":{"ferry":{"day":15,"evening":30,"night":60}},"fares":{"ferrySmall":1,"ferry":1}}
```

## Mods that are a web page

On a computer with Trusted Types, add `?mods=1` to the game's address for **Settings > Mods**. Choose **Open a mod** and pick an HTML or text file. Read what the mod can do and switch it on. The file and switch stay in this browser across games. Opening another file with the same name asks before replacing it and leaves the replacement switched off.

A mod is one HTML page of at most 200 KB, with its style and script inside it. Its name is the page's `<title>` or the file name, up to 80 characters. A page in an AI's answer is taken from between the ``` lines.

The panel opens over the map while a game is open. Closing the panel switches the mod off. F2 hides it with the rest of the interface. A fixed **Mod** tag identifies the panel and its errors. A syntax error prevents opening the file. For a running mod, the latest error shows at most once a second with **Copy error**. If the game closes in a mod's first ten seconds, the game switches that mod off at the next start and shows why in Settings.

All mods can read the network. Each call that changes it must appear by name in the file, even if another rename call is there. A name in a comment counts.

The page runs in a locked frame. It can't use the internet, so everything it needs is in the page: pictures, fonts and sounds as `data:` or `blob:` addresses. It can't make frames, open windows, show alerts, go to another page, keep anything between visits or see the rest of the game. A mod has no links (`<a>`, `<area>`, `<link>` and MathML are taken out), so use a button for anything to click. A browser without Trusted Types runs no mods. Nothing a mod does marks the game, and only its renames and colors are in the save.

**Calls.** `await game.listStations({ limit: 10 })` asks the game. The calls are `capabilities`, `status`, `listStations`, `listLines`, `getCrowding`, `getTimetable`, `renameStations`, `renameLines` (name, letter and `colour`) and `renameGroups`. Each takes at most one object of plain data (it is sent as JSON, up to 1 MB), and `app/src/game/bridge.ts` has its fields. A call that can't be answered throws an error with the reason.

`game.on("day", (day) => { ... })` runs at the start of each day of the game's clock, which is in UTC.

**Limits**

- Calls are answered one at a time, each at least 100 ms after the last. Past 100 waiting calls, more are refused.
- Renames stop when the mod is turned off or another game is opened.
- A mod is closed while the account panel is open and starts again after it, without what it held in memory.
- Names are cut at 80 characters and line letters at 12, on one line. A list that renames the same thing twice uses the last.
- A loop that holds the page for 2 seconds is stopped with an error. Loops that `await` a timer or a call can run forever. The check goes into script blocks with no type, `module`, or a JavaScript type. It misses loops in attributes such as `onclick="..."`.

- A mod has no drag and drop, so move things with pointer events (`pointerdown`, `pointermove`, `pointerup`).
- Nothing can be pasted or dropped into a `contenteditable` block. Text fields take both.

**Colors.** `var(--bg)`, `var(--text)`, `var(--accent)` and `var(--font)` are the game's. A page without a style of its own uses them.
