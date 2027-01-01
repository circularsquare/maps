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