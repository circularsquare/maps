# T-8101 A route's tagged interval isn't run once per pattern

Read 2026-12-27 on master and in `.tw-trees/t8094`. Real, but in few routes: **state Frankston's and Belgrave's trains by hand, and make no rule.** Start after T-8094 lands (same files). Python only.

## Present state
`realnet.py#load_osm` shares a default rate between a route's patterns (`split_tph`), but runs a tagged `interval` whole on every relation. Trains an hour on the busiest hop of each route with several
lines, in the three trial cities and the nine rebuilds of T-7569 (Berlin, Madrid, Osaka, Moscow, Saint Petersburg, Toronto, Hong Kong, Fukuoka, New York): only four are over 20.

| Route | Built, peak / midday | Real | OSM's tags |
|---|---|---|---|
| Melbourne Frankston | 52 / 29 | midday 6; peak every 5 to 10 min | 10 of 16 relations say 10 min: the whole line and its short runs alike |
| Melbourne Belgrave | 22 / 13 | midday 2; peak every 15 to 30 min | 10 and 30 min on two full runs, 20 on a shuttle, 6 untagged |
| Berlin M2 | 21.5 / 15.5 | 12 / 12, of which 3 go on to Heinersdorf | the trunk's tag is the whole line's; Heinersdorf's default comes on top |
| Osaka KK | 24 / 12 | not looked up | |
| Berlin M4 | 20 / 14.6 | 17 to 18 / 12 | each branch its own 10 min: right |
| Madrid C-5 | 10.8 / 6 | about 15 / 10 | each pattern its own: right, a bit low |

Real figures: BVG's timetables of 13 December 2026 (read); danielbowen.com 30 April 2026 for Melbourne's midday; Wikipedia for its peaks, so those are rough; C-5 from a news report of a plan during works, so
that is rough too.

**Why no rule.** The same tags mean opposite things. Sharing every equal tag halves M4 and C-5, which are right. Sharing only where one pattern lies inside another fixes Frankston, but Berlin's S2 and
S3 look just the same (a short run inside a long one, both 20 min) and there I believe the two add up to the real 10 (not looked up). A wrong rule would change shipped cities unseen.

## Rule
A route with its trains stated by hand runs those on its longest pattern each way, and nothing else; its tags are not read. Every other route stays as it is.
(Shared over all patterns, as defaults are, only 3 of Frankston's 10 trains would reach Frankston.)

## Change
1. **`realauto.json`:** a new key `"tph"`, by city: `{"mel": {"FKN": [10, 6, 3], "BEG": [6, 2, 1]}}`: the route's `ref` and its trains an hour each way at peak, midday and
   in the first hour. One sentence in `"what"`: only for a route whose tags come to far more trains than its timetable, with the source in this note.
2. **`realauto.py#cut`** (where it writes `lines` for the light rail on main-line track): puts the city's rows first, as `[r"\| <ref> \|", {"tph": [..]}]`, the ref through `re.escape`. `load_osm` takes such rows already (Sendai's
   are written so). A row whose `ref` no relation has stops the extract, as a `realnet_ends.json` row does, and so does one that also matches a light-rail row
   (the first match wins, and that route would lose its train length; Melbourne has none). The row matches each relation's own `ref`, not its route master's. Checked in Melbourne's extract: all 16
   FKN and all 12 BEG relations carry it, and no relation outside those two masters does. So no matching on the master.
3. **`realnet.py#load_osm`:** under `split_tph`, a stated `tph` means `osm_interval_tph` gets no tags at all (`{}`), so `interval:conditional` isn't read either. It is not shared, and of that route only the relation with most stops each way (`dr`) makes trips. Today a stated `tph` is only the default
   for an untagged relation. Sendai has no `split_tph`, so it stays the same.
4. Same function and `osm_interval_tph`: an `interval` that isn't a time above 0 (Melbourne's Pakenham has two "0") counts as untagged, so its default is shared too. Today it gets the default whole.

Goes: nothing. **Not done: Berlin's M2.** One stated rate can't give the trunk 12 and Heinersdorf 3, and Berlin's shipped network doesn't change until someone rebuilds it.

## Checks
Tools row: unit tests, ruff, `gates.mjs`. One test in `test_realauto_places.py` or beside it: a made-up route with four tagged relations and a stated rate runs that rate on its longest pattern only; the
same without a row runs as today; "0" is shared.

The orchestrator then runs `realauto.py extract` and `realnet.py net` for Melbourne and Berlin into a scratch folder (no track, no build). Peak trains an hour on the busiest hop:
- Frankston about 10 and Belgrave about 6, from 52 and 22, all the way to Frankston and Belgrave. Every station of both routes still served.
- Every other route of Melbourne the same as before, but Pakenham. All of Berlin the same, unless a "0" tag turns up there.
Frankston's own track is no longer full at Melbourne's next build.

**The two peak rates are rough.** Transport Victoria's site refuses automatic reading (403), Metro Trains' pages name no figure, and no Victorian timetable data is on disk. Frankston's 10 lies
in Wikipedia's 5 to 10 minutes; Belgrave's 6 is OSM's own tag for its full run, above Wikipedia's 15 to 30 minutes. Midday's 6 and 2 are looked up. The builder writes "rough" beside the two peaks in `"what"`.
Anyone who opens https://transport.vic.gov.au in a browser can count one weekday hour from 7:30 and change the row.

## Stop and report if
- the row's `ref` also matches another route of that city;
- any route without a row changes, but for a "0" tag;
- a station of Frankston's or Belgrave's isn't on its longest pattern.

## Production files

- `trainworld/pipeline/realauto.json`
- `trainworld/pipeline/realauto.py#cut`
- `trainworld/pipeline/realnet.py#load_osm#osm_interval_tph`
- `trainworld/pipeline/test_realauto_places.py`
- `trainworld/docs/architecture.md`

Size: about 20 lines and the test. Sonnet.
