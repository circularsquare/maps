[Back to the spec](../SPEC.md) · Interface: [panels](ui-panels.md) · [windows](ui-windows.md) · [inspectors](ui-inspectors.md) ·
[the network on the map](ui-map.md) · **demand views** · [building](ui-building.md)

# 8. Interface: demand on the map

[T-084, T-097; notes/T-084.md, notes/T-097.md; `map/demandViews.ts`, `map/demandLayers.ts`,
`map/commuterView.ts`, `map/bubbles.ts`, `map/intercityView.ts`, `map/demandOverlay.ts`,
`map/demandHover.ts`]

**Two kinds of figure.** Line widths, station circles and bubbles are demand's whole-day forecast
from the latest solve, for the day shown: the average day unless the Day choice in Settings says a
weekday, a Saturday or a Sunday ([ui-panels.md](ui-panels.md) "Demand shown for"); every hover says which. Train
fill and platform crowds are the boarding account ([track-and-service.md](track-and-service.md)
6.6): made from that forecast but counted train by train as the trains run, so they follow the
hour and the clock's own day ([ui-map.md](ui-map.md)).

**Data is asked for, not pushed** ([demand-views.md](demand-views.md)): each view asks again when the demand
result changes and keeps its last answer meanwhile. After an edit only the final round is shown
[T-232], so views rebuild once; at startup or a game load each estimate shows, and a zone no shown solve covers (just opened, or reached since and showing its bare copy's figures) shows its own estimates in its view while the lines keep their final figures [T-2793, T-4614].

**Scope.** Bubbles and selections cover the focused zone's modelled local trips and its regional
trips with other places, each at the end that is in the zone ("Local trip bubbles" below); a station
inspector's commuters are its commuters. Line widths, station totals and train fill include every open zone
and the regional layer. Changing zone clears cell-indexed selections and cached layers.

## Colours

**Mode colours** (Anita) [T-097, T-099; `game/palette.ts`]: driving red #e61e1e,
train blue #1e3ce6, walking green #1eaa3c, near-pure so a mix reads as RGB (all car red, all train
blue, half and half magenta). A bubble's mix is pulled towards a grey (190, 190, 190 in the dark theme,
160, 160, 160 in the light one, T-1694) as its smallest
mode share rises to a third (`modeMix`; fully grey at a third each, unchanged when a mode has none), so an
even three-way mix is not white [T-653, T-1450]. Bars and swatches by mode follow the bubble colours chosen
(the Colours setting, "Local trip bubbles"; `modeColours()` in `game/palette.ts`, the CSS
variables `--mode-*`): under 3-color (the default, T-1724) they are the colours above, under 2-color
car is #ff4d4d and train #4d4dff (the default ramp's ends, lighter than the mode colours,
T-1138), walking the same green #1eaa3c as under 3-color [T-833, T-1724]. Planes are orange #f07a14 under every
colour setting [T-8564].
The local layers' modes are train, walk and car; "car" stands for every way of getting about but
those two (T-854, [demand-rules.md](demand-rules.md) M55).

**Not traveling** [T-2215, notes/T-2207.md 4]: trips people don't make, since no road joins the two land parts and no line of the player's
carries them (it may serve them and cost too much, T-5906; [demand-rules.md](demand-rules.md) M71–M73) are in no mode. Every bubble (local,
nearby zones', a selection's own, the zone bubbles zoomed out) is pulled towards the Not traveling grey by their share
of its trips, under either colouring (`towardNone` in `game/palette.ts`: 214 in the dark theme, 182 in the light,
lighter and flatter than the mix grey; a bubble of only such trips is that grey). Bars and swatches give them a
fourth part after car, "Not traveling", in the same grey (`--none-grey`, `modeColours().none`), shown only where there
are any: the hover bars, the top bar's and the Cities tab's transit share bars (the Cities tab's hover adds "Not traveling 0.8%
(86k)", the top bar's a Not traveling column where it shows as 0.1% or more), the city view's Trips within bar and trip
length graph, a selection's rows and the trip explorer. No legend entry.

**Purpose colours** [T-142, T-143, T-192]: work blue, school and university blue-green,
social/leisure purple, shopping/errands red, airport olive, medical pink, attractions orange, Holidays yellow, Long trips dark green [T-7841] (CIEDE2000 16 apart at the
closest pair, airport and Holidays), the same in the pie, bars, filter swatch and purpose split.

## Isochrone map

With trips enabled, the clock beside the network diagram button in the Cities
tab hides demand bubbles and their picks. It picks the Select tool, and from the
diagram it goes back to the map. Hover the map to see travel
times to a point. A dot moves with each new picture. Click or tap to pin
or move the destination. With a pin, hovering shows the time to it and
marks that time on the bottom-left scale. Escape, the cross or another
click on the clock restores the previous view. Nothing is saved.

Over water, outside every city or where no cell is available, the key
says Nothing modeled here. So does a hover in an unopened country before
there is a pin. In a deactivated city it names the city and
explains how to activate it on hover. Keep the last picture when hovering
there or leaving the map. Clicking a blocked spot clears the pin and picture.
A click in an unopened country opens it and puts the pin there.

**The world behind a pin** [T-8615, `map/travelWorld.ts`]. Once a pinned picture is complete, every
other place with people gets the quickest trip to the pin by car or plane,
in countries not opened too, filling outward from the pin. A place the network or a
walk reaches keeps that time and its full color, even where driving is
quicker. The others are at 60% of the color over the land's gray, and their hover says
"by car or plane". Blank: deactivated cities, land with nobody or no city in
the game, and land with neither a road nor a flight to the pin. Minutes are
those of the trip explorer's long trips (`game/marketRule.ts`): the drive with
its crossings, or the plane with the drives to and from the airport that the market's rows give each city.
At both ends a city with a flight uses only its own airports, so between two city middles the time is the trip explorer's. A city without one
(no airports, or under 250 km away) drives to or from the middle of a city that has one, and that city's own airport drive
counts on top. For a pin in such a city, planes land at the 6 cities quickest to drive from. Within a city, the drive from its
middle is added.

No drive crosses water without a road. Within the pin's own city the drive is the trip explorer's (`travel_drives` in `travel_time.rs`), with
any parking at home and without the pin's, and a place on other land is blank. Small cells without homes or jobs take after their merged cell. From another
city the pin's 6 km square has its own detour and land, as in the long trips (`squareAt`, [Routed drives](demand-market.md#routed-drives)). The detours of
the other city's squares and its islands are not in the map: those are taken to be on its middle's land and roads. A square is on the
land of its largest part. From outside its city only planes to the city's own airports reach an island.

The pin's market pack is downloaded ahead of the queue. The world waits for it and for the drives, and asks again at the next
picture or pan for what didn't come.

The cells are `game/world-cells.bin` (H3 resolution 5, `pipeline/world_cells.py`),
merged or split to the finest 5 pixels or more across, at most resolution 9. Cities sharing a merged cell
show its quicker time. The work is done in slices of 4 ms, for the view alone. A pan or zoom keeps the old picture until
the new one is whole. Edits start none of it.

**The darker line** [T-8615, `drawEdge` in `map/travelContours.ts`] goes round the places the network or a walk reaches quicker than a car or plane does.
Here the car's time counts parking and the colors' and the hover's don't: within the pin's city it is the trip explorer's drive
and Parking, elsewhere the long trip's drive with half the parking at the pin, since two share the car (`CAR_SHARED_BY`), or the plane as it is. So a place just inside
the line can have a quicker drive. Land the network doesn't reach counts as the car's, which closes the line at the network's
edge; it stops at the sea, by the world's coarse water mask. It follows ln(car or plane / network), held to 0.4 either way and softened by 1.5 cells. Stretches
and rings shorter than 6 cells are left out, unless the picture's edge cuts them. Black at 54%, 2 pixels wide, drawn when the world is whole, and again after an edit. A pin that
is quicker to drive to from everywhere has no line.

Finish the helper's part of one picture before asking for the latest hover. Skip moves within
the same displayed area, except clicks. Wait 250 ms before downloading a
missing city on hover. A click asks at once. Leaving a city releases the
wait for its download.

Use the newest network sent to the workers for this game, even while trips are calculating.
When loading a game, wait for its own snapshot. If the service matches, reuse the sent version.
An edit waiting to be sent leaves that network available under Updating travel times
or Trips recalculate when you unpause. A refresh of the same network keeps the picture.
Changing a fare changes the service even if the map stays the same. Ask for the pin's
station times again as soon as the new service goes to the workers.
The helper answers for the destination and applies those station times to the walks
in the visible cities it has open. Draw those first. Other loaded cities follow as
their solving workers answer, with one question in flight per city and only the latest
picture updated. On a phone one worker does both jobs. Panning reuses those answers.
Show walks alone without lines or in a city outside the sent network.
A transit city waiting for its new level of detail still has transit, even
if recalculation is paused. Open a missing destination pack on demand and
keep it through network edits. Moving or removing the pin releases that
pack unless something else needs it. Keep the pin while the helper retries a failed
copy of a loaded pack. Reject the pin if the pack is broken
or the worker finds no cell there.

Keep the marker on the destination its colors describe. Show Updating travel
times immediately for edits or pin changes and after 250 ms for hover.
Explain a paused recalculation, or show Calculating trips if waiting on the
network before the first picture. A question waits only for work that will
wake it when it ends, even on failure. Otherwise answer with what is available.
Keep the pin and draw the other cities' answers. Choose the resolution from
fresh answers alone, coarsening the whole picture if a late answer puts it over the limit.
Reuse a busy city's times only for the same destination at that resolution,
otherwise leave its area blank until it answers. Before the first picture
the key says Calculating travel times.

Start with individual cells regardless of the bubble detail setting. Group
them only as needed to keep areas about four screen pixels across or larger
and fit at most 300,000 per picture. Show the fastest time in each area
without smoothing its color, at full opacity. Fill the H3 outline of each cell or, when
grouped, its parent at the chosen resolution. Where outlines overlap,
including when two zones share one parent, the nearer weighted center wins.

A merged cell can keep just one child's index. At the finest level, fill
remaining gaps inside each occupied resolution 8 parent with the time of
its nearest stored cell, measured from weighted centers. This also colors
empty children of that parent. Leave pixels outside both sets of outlines
clear and without a time.

Keep every loaded city's outlines for the view and resolution even while its
times are pending. A new destination only repaints the existing areas. Rebuild
ownership when the view, resolution, loaded cities or their cell geometry changes.
A worker makes these pictures and the darker line (`workers/travelDraw.worker.ts`), or the page if the worker can't run.
The page decides what to draw and shows it only if it is still wanted: a pan, an edit, another pin or closing the map
drops the one being made, and hovering doesn't. Colors, hover and key change together when it arrives.
Keep the chosen resolution for the same view and cities, including any coarsening
needed for a late answer.

The key marks 0 and 30 minutes and 1, 2, 4, 8 and 24 hours. The fraction
along the scale is ln(1 + hours) / ln(25), capped at one. Light yellow
turns green, then blue at about an hour, violet at about two, pink at about
three and red at 4. A second round in deeper tones follows: orange at 5
hours, yellow at 6.5, green at 8, blue at 12, dark blue at 17 and dark purple
at 24. Longer trips stay dark purple. The hover still shows the full time in
hours and minutes. Light lines run at 15 and 30 minutes and 1, 2, 4, 8 and 16
hours, 1 pixel wide, white at 30% where the network or a walk reaches and
18% on the world behind a pin. They follow the times softened by about a cell (`map/travelContours.ts`), each part on its own, and stop
where there is no time. Unreachable land, gaps and pending areas share a darker
gray, and no shade covers unopened countries or the land outside the focused city. Water is deep teal. Water and gaps have no time. In both themes the
view dims roads and hides satellite imagery and relief until it closes.

The simulation measures journeys **toward** the pin on the whole connected network
using midday service (10:00–16:00). For each pair of distinct stations, use the
passenger route's expected real minutes, including ordinary waits, rides, changes
and platform walks. The pin city's fares, including its transfer fare, and
perceived penalties influence which departures to take. They add no minutes
to the result. Ignore crowding and waits for room. Use the latest sent service
even when intercity trips are off or a regional refresh is pending.

Use each cell's own station walks at both ends, including bus access. Take the
shortest total over station pairs and walking the whole way. A direct walk
can serve a cell without stations. It must stay on connected land and within
the walking model's 10 km reach, including detours around water within a pack.
Across packs use straight distance. The places must share a road landmass.
None of these journeys includes driving. A cell with neither option is unreachable
without a pin, and with one shows the trip by car or plane.

## The demand selector and purpose filter

- **None / Homes / Destinations / Total** [T-132, T-1903, `ui/DemandSelector.tsx`], always at the map's upper left,
  remembered per browser, None by default [T-1101]; starting a new game turns Homes on with the tutorial, else Destinations, a start on the world map included [T-801, T-1441, T-2685], and opening a saved game leaves the setting as it is. Destinations is every activity end (work, shopping, social, school and
  university, airport, medical, attractions); Total is both ends summed per bubble, trips to and from
  the place (`commuterEnd` "both"). The D key steps through the four in turn; the hovers name it ("Hide demand
  bubbles (D)", "Show homes (D)", "Show destinations (D)", "Show homes and destinations (D)") [T-2338]. While the
  figures on show are final (not a solve's estimate), the bubbles of the two choices not on show are
  built too, for the zone in view and the nearby zones, and kept while those figures stand; a switch
  shows them at once, also while a newer result's bubbles are on their way, which then replace them
  (T-1904, `buildRest` in map/commuterView.ts). Before the buttons, joined to them, the row's icon [T-1137]: a selected
  demand bubble, filled with the default 2-color ramp's middle purple mixed 38% toward white
  (`.hint-cell .bubble`), no outline [T-1835]; a click folds the row (Folding, below).
- **Track display** [T-703, `ui/DemandSelector.tsx`]: right below None / Homes / Destinations, in the
  same style, six buttons (Line, Traffic, Level, Speed, Profit, Direction; [ui-map.md](ui-map.md) "Track display")
  after the track icon. Level, Speed and Direction use hovers instead of a colour key. In Direction the
  hover on a built bus or ferry route includes an arrow in the route's heading colour.
- **Station ridership** [T-1448, T-1477, `ui/DemandSelector.tsx`]: below the track display, in the same style, None, Origins, Transfers and Total ("Station ridership circles" below; hovers "Show riders starting a trip at each station", "Show transfers at each station",
  "Show riders at each station"), after the interchange icon (two station boxes crossing, one outline) with a big blue station
  circle centred on the boxes' crossing [T-1851, T-1865]. The track display's hovers read "Show line colors", "Show line colors, thickness by traffic",
  "Show track level colors", "Show track speed", "Show track profit colors", "Show track direction colors", and its icon has a short yellow line along its lower right.
- **Folding** [T-1448]: each row's icon is a button that folds the row down to the icon and opens it
  again (its hover "Hide demand bubble choices" or "Show ...", likewise "station ridership" and
  "track colour"); folded rows are remembered per browser (`foldedRows`) and the choices in them
  stay in force. While the tutorial's first card is up the station ridership and track
  colour rows show folded (ui-panels.md "Tutorial card") [T-2123, T-2263].
- **Day** [T-464, T-703]: a Settings choice under the bubbles' Opacity, not on the map; see "Demand
  shown for" in [ui-panels.md](ui-panels.md).
- **Readiness** [T-143, T-7914]: the choices work once the opened game is on the map (`mapBlank`), its trips calculated or not
  (the bubbles are gray until then). Before that, and over dead space, Homes, Destinations and Total fade (their text
  only), keeping the stored choice; over dead space the hover says "Nothing modelled here" [T-318].
- **Purpose filter** [T-158, T-192, T-305; `game/purposes.ts`]: a dropdown at the end of the bar (not shown on a phone, which has the settings tab's Purpose choice only [T-2548]):
  All purposes (default), Work, School, Errands, Leisure, Medical, Airports, Attractions, Holidays, Long trips
  [T-7841, T-7842]. School and university are one shown purpose everywhere, "School", though the model keeps
  them apart (`membersOf`). With one chosen, a swatch in its colour sits before the name, the
  control takes the accent border, and every demand drawing counts that purpose only: line widths,
  the bubbles and their hovers ("12,400 school trips per day at
  homes here"), a selection's own and far-end bubbles, the track tag. Scales stay as they are, so
  purposes stay comparable. Work includes commutes between zones. Holidays and Long trips together count the
  regional market's long trips there and back, including in the trip explorer: Holidays the holidays among them,
  Long trips the rest ([demand-market.md](demand-market.md) "The holiday share"). The everyday purposes
  include outings across a zone line [T-1229]. Station circles, train fill and crowding always
  count everyone.
  A selection's counts and far-end places follow the filter; its pie and timing charts keep every
  purpose. Switching purpose clears the bubbles until that purpose's are ready. Not remembered.

## Line width by riders

[T-227, T-267, T-274] In the Traffic track display, each stretch between two stops is as wide as
its riders over the whole day shown, both directions together, linear: 0.5 times the normal width
with no riders up to 6.6 times for the network's busiest stretch-day (the purpose
shown, the larger of the days, so a weekend's or the average's lines are thinner), all of it drawn
at 65% of the normal width (`TRAFFIC_WIDTH` = 0.85 / `LINE_VIEW_WIDTH`, T-1799, T-1821; a line
without figures is that wide). The
width does not change as the periods pass. At zoom 15 the widest line is about 37 px. Lines sharing
track sit side by side, each band its own width, so a trunk is their sum (ui-map.md "Lines sharing
track side by side"). Stations keep their own width [T-239, T-1821], also where a ribbon runs through one.

The widths drawn, of rail lines, buses and ferries alike, are always the ones the places on screen were
laid out for (`map/trafficHold.ts`). A rail line has its riders' width while its bundle is closed; as bundles open it thins to Line
view's width, its riders' width staying as a pale band behind it (ui-map.md "Close in, trains keep to their side").
Once the game's network is in, Traffic uses the first available figures, including a kept result. An estimate
changes the widths again only if it covers more lines than the estimate shown. Final widths stay until the next
calculation finishes. Changing the purpose or day also recalculates widths. They are kept with the stops they are
of (`heldWidths` in `map/demandViews.ts`; not in the save). An edit leaves them: until new trips are final each line's last
widths are read onto the stops it has now (`widthsOn` in `map/trafficHold.ts`, by the map and by the layout alike). A stretch
between two stops the line had takes the widest it covered there, any other its nearest neighbor's. A line the final trips
have nothing for keeps its last widths too, except a stopped bus or ferry. A line is that plain width when it shares no
stretch with the widths held under its number, and every line is after a load or a repair that numbers lines again
(`numberedAt`; a side switch doesn't). After a switch of purpose or day, only lines with figures for that choice have widths. They are sent to be laid out when Traffic is opened or they change, and the map
keeps the old widths and places until the new layout is in. Until the first layout after a load the map stays in Line view. A layout that fails changes nothing, and is tried again at the next change. Through a station's box the lines take
Line view's places, narrowed to fit.

## Station ridership circles

[T-144, T-146, T-209, T-213, T-482, T-1448; `game/stationUse.ts`, `map/stationCircles.ts`] The
station ridership row on the map ("The demand selector" above): None (default), Origins, Transfers or
Total, remembered per browser (a choice stored before settings version 11 is dropped once, so every
browser starts on None [T-1585]). One circle per station complex, at the mean position of its
constructed stations, grouped exactly as the complexes are, the player's links included [T-1449: no
longer a setting]. Area proportional to riders per day with no cap (the radius is the zoom's circle
radius, times the Settings size [T-1565], times the square root of riders over 140,000, and a circle
with any riders is never under a tenth of that radius) [T-722]. The zoom's circle radius is 40 px at
zoom 12 and follows the zoom at the square root of the map's scale, 2^(0.5 x (zoom - 12)), so two
levels out halves it, held between 14 and 72 px; worked out in each map frame, so it keeps up with
a zoom [T-1566]: **origins** are riders starting their rail trip at the
station, **transfers** riders changing lines there, **total** every boarding there (origins plus
transfers). From the demand solve shown, for the day shown, every purpose whatever the purpose
filter: boardings are the solve's per station, transfers the riders boarding there after changing
lines, origins the rest. The transfers come with the figures [T-1530]: each period's result carries
them per route node and kind of day (the sims' `transfers_in`, each population's scaled by the
factor the query scales its pairs by), so every round, estimate, new line's first figures and
cached result shows its split at once. For a solve's final the transfer pairs over every station (`complexTransfers`, counted at
the station the rider boards) are then asked of the workers and replace them, so the final split is
the query's; the last split stays while a newer one is asked for.

Drawn on a canvas of their own over the demand bubbles and under the station names, biggest first,
redrawn with each map frame. Entries are blue and transfers green (light #2456e0 and #169a50, dark
#8aa6ff and #52d68e): a circle is one disc whose colour runs from the blue to the green, evened in
OKLab, by the transfers' share of its riders [T-1531]. Origins draws blue discs, Transfers green
ones, Total each at its own share. Each disc is translucent (20% light, 26% dark) with a 1 px edge
in its colour at half strength over a 2.5 px casing of the land colour at 30%, so it holds against
the bubbles without outlining them (DECISIONS 2026-10-26). Under a build tool they go beneath
the network with the bubbles; while stops are edited they are not drawn. Below zoom 9, where
stations hide, the circles and their hover hide too [T-1274].

The hover (the circle's and the station's, the game's own tag) never gives the number of stations in
a complex: under Total "1,133,500 riders per weekday" after a dot in the circle's own colour, then a
row per part, each after a dot in its end colour: "186,100 entries", "947,400 transfers"; under Origins or Transfers one row with its dot,
"12,400 entries per day" or "464,000 transfers per day". The circles take the hover and clicks
before the demand bubbles; the network under them (stations, trains, marks, lines) keeps its own
hover and clicks. They do not enlarge the station's click target.

## Local trip bubbles

[T-066, T-097, T-099, T-101, T-795, T-804]

- **What**: every modelled trip leg at the chosen end (`cellModes`, [demand-views.md](demand-views.md)), the
  zone's res-9 cells summed into their H3 parent by zoom, each bubble at its trips' weighted
  centre. With the local legs come the regional layer's legs with other places [T-3503]: at the
  homes the longer trips, commutes and everyday outings across a zone line of the people living
  there; at the destinations other zones' people's longer trips there, the commutes of the people
  working there and the outings coming there (airports' at their terminals, "Airports" below), all
  in legs there and back. Of a pair of 6 km zones' longer trips, each zone's residents make the part
  the trip rule gives from their side (`Market::residents`) [T-5624], so no longer trip is at both
  the homes and the destinations of one zone. The market's trips between two parts of one zone (its
  longer trips and long commutes, T-3509) count the same way (under Homes where the traveller lives,
  under Destinations where they go). Each 600 m square takes its 6 km zone's
  share as a selection counts it, by people at the homes, attraction at the destinations, jobs at a
  commute's work end (`IntercityApi::zone_legs_day`), and its cells their share of it by their own
  commuters at that end, so a selected bubble's count is its far end's, local and regional.
  Under the purpose filter each purpose counts its own: Work the market's commutes, the
  everyday purposes their outings across a zone line, Long trips the longer journeys in both directions.
  Rail is rail, walking walking, the car and the plane driving; the legs between zones on two
  landmasses with no plane (T-2216; the place's own and near places' zones, commutes and outings)
  that rail does not carry are Not traveling, as the city's figures count them. The all-mode legs need no
  network and are kept in each worker per market and day; the rail comes with each round, and until
  a round's is in the bubbles keep the last. With no regional market (a game with no line yet) the
  bubbles are the local legs alone. The **Detail** setting (Settings, 4 steps, default the third) starts resolution 9 at zoom
  15.4, 13.6, 11.8 (default) or 10, and each coarser level (8, 7, 6) 1.8 zoom levels further out
  (`bubbleLevel`). Resolution 9 is the finest at any step. All levels are built at
  once, so the setting costs no rebuild.
- **Area is trip legs**, outward and return, at a fixed density: 88,900 legs/km² for homes
  (50,000 with the radius then cut by a quarter, T-1294) and 160,000 for destinations and for Total
  (T-1903: so a job centre looks as under Destinations and a home area about 0.75 times its Homes radius), so a home
  bubble is 1.34 times the radius of a destination bubble of the same legs; times 0.75
  (`BUBBLE_BASE`, T-1852: the old 0.75x is the new 1x) times the Bubble size
  setting (0.25-2x width, T-2271). No minimum size, but **no bubble under 1 trip a day** [T-3505,
  `foldSmall` in `map/bubbles.ts`]: at each level such a bubble's trips go into the nearest bubble
  of at least 1, which keeps its place (into the busiest where the zone has none; dropped only if
  the whole set is still under 1), so every level adds up to the zone's legs. The bubble that took
  them counts them in its hover and selects their cells with its own; a selection's own bubbles
  fold the same way among themselves; the purpose colouring takes the same fold. Display only.
- **Colour** by the **Colors** setting: **2-color** (a stored 3-color
  from before settings version 6 is reset to it once) colours by the transit share of the bubble's legs along a ramp from a start colour
  at 0% (default #ff4d4d) to an end colour at 100% (default #4d4dff; Anita, T-1138, lighter than
  the mode colours so the middling purples are not dark; a stored end still at the old default
  #e61e1e or #1e3ce6 is dropped once, settings version 9, and any other stays), blended in OKLab and
  skewed towards the end colour (position = share^0.576, so 30% train is halfway and 70% is 81% of
  the way; Anita, T-812), with two colour pickers shown while it is chosen (`game/palette.ts` `bubbleColour`). **3-color** (the default)
  blends the mode colours by share. **Color blind** (T-3005) is 2-color with fixed ends, a deeper Okabe-Ito yellow #f2c200 at 0% train and blue #0072b2 at 100%, no pickers; the player's own 2-color ends are kept for when they switch back, and the mode bars and swatches follow (train blue, car yellow). **Purpose** (T-2886) colours by what the trips are for, the same three colours blended by
  share with no grey pull: work and school blue, errands and leisure red, everything else green (medical, airports, attractions, longer trips);
  the purposes' legs are asked for only while it is on (`commuterView.ts` `attachPurp`). Homes, Destinations and Total
  each keep their own last purpose colours and hover figures. Until an end has a split, its local bubbles are gray.
  A selection's own and far-end bubbles are coloured the same way (T-2892). The hover on a bubble so coloured has its bar and a row per group by purpose, not by mode; a share that rounds to 0% has no row (T-2908, T-2911). Any of the three colours the local
  bubbles, the zone bubbles zoomed out and the zone inspector's mark; bars, swatches by mode and
  the hovers use the mode colours of the scheme (Colours, above) and state the shares. Drawn at 80% opacity times the Opacity
  setting (90% by default, T-470), biggest bubbles under smaller ones. While a bubble (local or
  zone) is selected every bubble is drawn at the Opacity slider's 100% and 0.5 CSS px larger in
  radius (so none is under 0.5 px, and a 10-trip bubble stays small beside a 5,000-trip one, T-2343), with the connecting lines starting at the larger edge, so a small bubble reads over the
  network; hover and click use the larger radius too [T-936, T-1102, `DemandOverlay.setSelecting`]. Bubbles have no outline; only a selected
  one has its dark outline [T-549].
- **The colour is smoothed** [T-900, `smooth` in `workers/commuters.worker.ts`]: the model gives
  every cell of a station's subzone one rail share and every cell of a zone one walk share, so
  for the colour alone each res-9 cell takes its neighbours' legs by mode within 1,250 m, weighted
  by a Gaussian of the distance (sigma 500 m); a bubble is coloured by its cells' smoothed legs. The Purpose
  scheme is not smoothed: a bubble's colour is its own split, the one its hover gives (T-2911).
  Size, hover and clicks, and a selection's own outlined bubbles, keep the real figures. Worked
  out in the bubble worker with each result, not per frame. Nearby zones' bubbles smooth within
  their own zone only.
  Drawn over the network and capacity tags, under station names.
- **Hover** [T-323, T-494]: "422 trips per day from here" (Homes; "to here" for
  Destinations, "to and from here" for Total and a Total selection's far end [T-1903], a purpose's name before "trips" under a filter), then a thin **mode bar**
  (`map/modeBar.ts`): train blue, walking green, driving red, planes orange (trips between places), Not traveling grey (T-2215), widths by share, no numbers; the count is all of them together.
  While trips are calculated, bubbles keep the last colours and hover figures drawn for that city and purpose filter
  in this game. The day in the hover is the day of those figures.
  With no previous figures available and transit share unknown, they are gray, with "Transit share still calculating" in the bar's place
  ([demand-runtime.md](demand-runtime.md) "The first drawing"). These
  bubbles' bars (a selection's ends too) are as wide as its count on a log scale, a quarter of the tag at 10 trips or
  fewer to the whole tag at 100,000 (`BAR_*` in `map/commuterView.ts`) [T-2271]. A far-end
  bubble adds "Click to explore this trip". Every demand hover with a mode split uses the bar (the
  airport badges too). Only Purpose shows the split by trip purpose.
- **Airports** [T-448, T-674, `map/airportMarks.ts`]: a small black plane (14 px, a thin white
  halo) on each airport's busiest terminal cell, found from the terminals' own legs (a terminal is a
  Homes bubble too, as the airport's visitors are counted: below); no bubble of its own. Shown while
  Settings > Show's "Attractions and airports" is on (default on) [T-7063], with Destinations or
  Total under All purposes or Airport, for the focused zone and the nearby zones, hidden while a
  bubble is selected and in the city overview. Airports are the cells
  that receive the airport purpose's legs (500 a day or more), terminal cells within 2.5 km sharing
  one plane. Planes take no clicks (a click reaches the bubble under); the hover, within 8 px of
  the plane (the plane itself, so the job bubbles beside a terminal keep their own hover, T-681),
  says "228k trips per day to and from this airport" with the mode split, the whole airport's
  legs, read again with each demand result. The bubbles, and so the plane, count the airport trips
  from across the zone line too (an airport in a zone apart from its city, T-2896): each 6 km zone's
  share of them at the airport end spread over its terminal cells by the cells' own airport legs
  [T-3500], and at the home end over its homes as the other regional trips [T-3503].
  Under Homes and Destinations the airport trips' visitor ends (the jobs and leisure jobs half of
  the mix, `airport_visitor` in `everyday/opening.rs`) count the other way round [T-4658]: the terminal is
  the home end and the hotel's cell the destination, so hotels show under Destinations. The trip
  explorer counts them the same way. Trips, rides and totals do not move. Across the zone line
  the visitor share is a flat half of each airport leg (`AIRPORT_RESIDENTS` in `everyday.rs`, read through `airport_visitors()`);
  a selection's airport legs across the zone line keep the terminal as destination.
- **Attractions** [T-263, T-7063, T-7064, `map/attractionMarks.ts`]: a small picture of its kind —
  church, mosque, museum, castle, park and so on — (12 px, map ink with a land-coloured halo) on
  each attraction of the world file, with or without bubbles, while
  Settings > Show's "Attractions and airports" is on (default on). From zoom 12, or 10 with the
  purpose filter on Attractions (each mark follows its attraction every frame while the camera
  moves, T-1657); about the 15 biggest within a screen around each show, more as the map zooms in,
  and panning never changes which. Hidden in the city
  overview. Single clicks reach what is under the mark. With no tool open a mouse double click
  within 8 px opens the attraction's Wikipedia article in a new tab if available. Following a
  train and tracing track come first. A double tap still zooms. The article uses the game's
  language, then English, then the place's country edition or another available edition [T-7822].
  The hover, within 8 px: the name, "About
  17,700 visits per weekday" (the year's visitors on the day shown, the weekend's at social's
  factors), and with a result "34% by train" with the mode bar, from the attractions purpose's legs
  at the attraction's own cell, read again with each demand result. Where zones share an attraction (M37a), the visits and the bar add up
  the zones on show and the open ones, and "Transit share still calculating" stays while one of them lacks its figures. With none of them, the visits are all the
  attraction's. An attraction too far from
  every home and job (M36) has no visits, so its hover has neither line. When the mouse double click is
  available, the last line reads "Double click to open Wikipedia" [T-7834].

**The bubbles show a new result as soon as it lands** [T-906]: the local bubbles, nearby zones'
and the zoomed-out overview, like the inspectors, selections and the top bar. Money and the
riders counters keep their own smoothing (Live feel).

## The focused zone and nearby zones

[T-276, T-318; [zones.md](zones.md) 6; `map/zoneFocus.ts`, `game/zones.ts`]

- After a pan the **focused zone** (the top bar's name, the shaded outside, the bubbles that can be
  selected) is the registered zone, city or not, whose boundary holds the view's centre or lies
  within 40 km of it; before boundaries load, the nearest registry centre within 120 km. Farther is
  dead space: no name, the split "–", nothing loads, and the focus stays on the last zone
  (`placeAt`, `viewedZone`). A bubble, station or trip selection keeps the focus where it is.
  Search picks the zone by the nearest boundary.
- **Nearby zones**: up to three more zones whose boundaries touch the visible map, nearest first,
  show their own bubbles with the same look, end, purpose and day, under the focused zone's, while
  a demand view is on and above zoom 8.5. Each has its own bubble worker; their hovers
  read as the focused zone's. A click on one focuses
  its zone, which takes over that zone's worker and bubbles, and selects the bubble. Selections,
  far ends and the inspector are the focused zone's only. Nearby bubbles can show while a save loads
  ([The first drawing](demand-runtime.md#the-first-drawing)). Only after startup and outside a clock hold
  does the demand pool open a pack solely for proximity, with no top bar progress (only the bar over the zone,
  below). A solve never waits for it.
  A zone no station reaches (the usual nearby zone) opens bare in the auxiliary worker and starts
  no solve; one a station reaches opens in every worker and joins the next solve [T-325,
  [demand-runtime.md](demand-runtime.md) "Bare zones"].
- **A zone still loading is grey** [T-343, `map/zoneLoading.ts`, `zoneLoads` in `game/loading.ts`]:
  every zone fetched whose figures have not arrived (downloading, opening, bare or solved, or
  waiting for its first estimate), a nearby zone not opened yet, and (T-421) a loaded game's zone
  still without its final after the card went at the zone in view's (its figures, if any, estimates
  or the cache's), is grey inside its boundary.
  It is the one grey of "not the zone in view" [T-350]: the shade outside the focused zone
  (`map/shadeLayer.ts`; #182536 at 7.5% in the light theme, black at 35% in the dark one, T-543) covers the zone
  in view and its sea too until it has loaded, whether or not a demand view is on, so a loading zone looks
  like an unselected one. Every other loading zone lies under that shade already. A thin bar sits a little under the zone's centre, kept inside the zone's on-screen part,
  at most half the zone's width on screen, 24 to 96 px [T-2694],
  filling as it loads (the top bar's load for the zones in it, a
  loaded game's zone still solving its solve's rounds and time against its expected final, else
  the zone's own download and opening, then for a zone a solve covers that solve's rounds, to its final with the
  barrier and to its first round without [T-2552]; those are guesses, to half the bar at most, and past half only
  the solve's share by its workers' units once they bound it, the zone open (T-4264, ui-panels.md "Every bar passes
  half only on a time left it can bound"); a bar keeps its place as the card's does, and starts from its own
  share when the card goes). Its hover [T-2524] is "Loading Toronto, 40%", then the
  stage it waits on ("Loading city data", or "Calculating demand" once its pack is open and the solve
  covering it runs), then the time left as the loading card words it ("About 2 min left", counted
  down each second; the top bar's load's for its zones, the running whole solve's for a zone it holds
  up, none for a zone's own download). When no step of any load has come for 90 s (a pack's bytes or
  opening, a demand worker's result or report, never a query's answer; `game/loading.ts` `STALL_MS`), "No progress for 1 min" in whole minutes takes the time left's place. At most 3 bars show at once: the zone in view, then the
  loading zones whose centres are nearest the map's centre, chosen again when the map stops moving [T-939]. A loading zone has no bubble in the zoomed-out overview, and the city inspector says "Calculating
  demand." for it [T-421]. The grey and bar go in one step when the figures arrive. A
  zone re-solving after an edit keeps its figures and is not grey. The bars hide while the startup
  card is up.

## Bubble selections

- **Selecting**: a click selects a bubble, Shift+click adds one, and pressing on a bubble and
  holding within 6 px for 0.3 s arms a box (a 16 px ring at the pointer), then dragging draws a box
  selecting every bubble whose centre is in it [T-908]. While the press waits the map does not pan
  (its small moves are kept from MapLibre); moving past 6 px first makes it an ordinary pan, the map
  catching up the whole distance. Shift+drag draws the box
  at once [T-865] (MapLibre's own Shift-drag zoom is off while the bubbles are on): started on a
  city bubble or a selected one, or with nothing selected, it adds the bubbles in it to the
  selection; with a selection and started anywhere else, it takes the inter-city bubbles whose
  centres are in it (T-881), else the far-end bubbles, and opens the trip explorer between the two
  groups. Escape while drawing drops
  the box. A rail or bus line, station or train within its own pick reach comes before a bubble
  for clicks, the hover tag and the cursor [T-1515], except while the zone bubbles are drawn (zoom 8.5 and
  below, `OVERVIEW_ZOOM`), where a bubble comes first [T-1550]; elsewhere a bubble takes them, with its wider
  reach past a small disc, and comes before bare track and junctions. Visible bubbles take priority
  for starting a box, but not over dragging a selected point [T-474]. Escape or an empty click
  clears the selection.
- **On the map**: the other bubbles hide; the selected ones are outlined, and their far end
  (destinations for Homes, homes for Destinations, both for Total: the two `flows` answers merged
  cell by cell [T-1903], a local trip with both ends selected once, `map/selectionTotal.ts` [T-5624]) is drawn as bubbles sized among themselves (the
  biggest about its hexagon's area) and coloured by their own mix (`flows`) [T-098]. A click on a
  far-end bubble opens the trip explorer for the pair [T-208]; the explorer counts one way, so from
  a Total selection it opens as homes or destinations, whichever way has more of the pair's trips
  (for a far zone or place, likewise by the longer trips; for a selected city's trips, by the
  selection's bigger end) [T-1903].
- **Loading mark** [T-1216, `DemandOverlay.setLoading`]: from the click until the selection's far
  end is drawn, the selected bubbles' outline is the panels' spinner drawn by the overlay: a quarter
  of it in full map ink, the rest at 30%, turning clockwise once every 1.2 s. None while demand or
  the zone has failed to load. The longer trips, which wait seconds for the zone's market pack on
  the first selection in a zone (notes/T-1216.md), have the inspector's own spinner.
- **The far end is grouped** [T-909, `game/farChunks.ts`]: far cells under `FAR_CHUNK` (10) trips
  a day, as the hover counts them, are walked along a Hilbert curve over the city's cells and dealt
  their total in draws of total / floor(total / 10), systematic from a fixed start; a drawn cell
  carries the trips (by mode and purpose) since the draw before it, so every far bubble at every
  level holds at least 10 and every total is exact. The draws follow the far end under the purpose
  filter, and every purpose's far end moves the same way. Display only: demand is untouched. The
  trip explorer opened from far bubbles counts the grouped trips, so it agrees with the hover.
- **Lines to the selection** [T-520, `linesToward` in `map/commuterView.ts`]: from each far-end bubble's edge a 1.5 px line of constant width in that bubble's
  own colour, 80% opaque at the bubble's edge and fading linearly to nothing at the tip [T-858], points at the selection's centre (its bubbles' centres weighted by area),
  6% of the map's longer side long and cut square (no taper) [T-739], stopping at the
  selected bubble's edge when there is one.
  Opacity scales with the source bubble's drawn radius: full at 8 CSS px or more, in proportion
  below, so a bubble too small to see has no visible line [T-524]. A selected zone's lines to the
  other zone bubbles are the same but twice as long, 12% of the map's longer side [T-739] (in each
  zone bubble's colour, running from that bubble toward the selected one). Under every bubble, no hover (`setLines` in
  `map/demandOverlay.ts`).
- **The inspector** (`ui/inspector/CommutersInspector.tsx`): titled "Trips from homes here",
  "Trips to destinations here" or "Trips to and from here" (Total [T-1903]: both ends' legs, less the local legs
  with both ends in the selection, which both have (`Flows.inside`) [T-5624]; the regional market's trips between
  two selected zones still count twice; a bubble itself, selected or not, still adds its two ends; Total's figures
  are worked out with its far end, from cell legs asked for alongside it, never from the bubbles' own, which may be of
  an earlier result); the selection's
  trip legs, local
  and with other places as its bubbles count them [T-3503] ("Trip legs per day"), and
  split (Train, Walking, Driving, and Not traveling where it has any, its hover "No road joins their two ends", T-2215; the
  far-end bubbles show Not traveling the same way, T-2256); no list of far-end places and no inter-city trips by place (the far end is on the map only) [T-1668]; for a single area the closest stations from its trip-weighted centre
  [T-312, [ui-inspectors.md](ui-inspectors.md)]; purpose counts and shares for Work, School,
  Errands, Leisure, Airports, Medical, Attractions, Holidays and Long trips [T-142, T-192, T-263, T-1253,
  T-3510] that add up to the selection's trip legs under All purposes: each purpose with its
  trips with other places (Work the commutes across a zone line, the everyday purposes their
  outings across one), Holidays and Long trips the same legs as the filtered bubbles (`map/purposeRows.ts`).
  Not traveling counts with driving. The purpose pie and legend follow All modes / Train only (hover: "Work: 12,400 trip legs per day,
  48%"; a zero-trip scope shows an empty neutral disc); hovers state the scope (matched public
  schools and degree-granting colleges, commercial airports with connecting passengers and staff
  left out, OSM hospitals, clinics, doctors and dentists, Wikidata attractions sized by visitor figures or by page views; private schools are not modelled).
- **Timing** [T-193]: per purpose one compact chart, a bar per period, labelled as the clock writes
  hours ("06:00-10:00", ..., "00:00-06:00", T-2271), departures toward the destination drawn up from a baseline and departures home down, as
  departures an hour on one scale; each bar's hover gives count, hourly rate and share of that
  direction's day. Weekdays only. A purpose's trips with other places take the periods of its local
  trips (the model times both by the same tables); Holidays and Long trips depart at the longer trips'
  shares (`longerShare`), all toward the destination.

## A selected station

[T-519] Selecting a station leaves the demand views as they were: the bubbles, the zoomed-out
overview and the airport badges stay, and the bubbles are cut away around the station (T-189). Its
inspector lists no commuters or inter-city riders [T-1812].

## Inter-city trips

[T-118, T-120, T-135, T-136, T-139, T-222; the market in [Selections](demand-views.md#selections)]

- Neither a station's inspector [T-1812] nor a local bubble's [T-1668] has an "Inter-city trips"
  section.
- On the map a bubble selection's far end shows only the holidays under Holidays and only the other long trips
  under Long trips. Under a local purpose
  filter it shows only that purpose's outings across a zone line [T-1229] (none under Work,
  Airport and Attractions): the far end of its own end (Homes: where the trips go; Destinations:
  where they come from; Total: both summed by place and zone, hover "to and from" [T-1903]). Every kind
  is counted in legs, there and back, a long trip twice (`selectionFlows`, `LONG_LEGS`) [T-5594]: Homes has the trips
  of the selection's residents, Destinations those of other places' people to it, and Total adds the two
  [T-5624]. The focused zone's own far 6 km zones
  are drawn only from 50 km of the selection's busiest cell (`OWN_FAR_M`), past where its local everyday outings
  end, so they don't sit among its local far end (T-139); zoomed out, the focused zone is never one of the
  labelled bubbles [T-4140].
- Above zoom 9.5 every far 6 km zone with trips is a disc at its position. At 9.5 and below they
  become one labelled bubble per other zone at its registry centre, names and
  daily totals as labels placed to avoid each other and fit on screen, at most eight at once, the biggest
  first (T-493), no two labelled bubbles closer than 130 px and no two labels closer than 28 px
  sideways or 16 px up and down (T-1050). Both are drawn as the selection's far end in its own
  zone is [T-1246, `farAreaPerTrip` in `map/intercityView.ts`]: on its area per trip at twice the
  radius (`FAR_RADIUS`; Anita: at the same size a far zone's few hundred trips are a pixel beside
  the selection's own tens of thousands), with no floor; before that far end is
  drawn, or when it has none, the busiest far zone takes the size of its hexagon at the level on
  screen. One colour by the bubble colouring (train against the rest), no outline. A count under
  half a trip, which its label would show as 0, has no bubble. They lie under the local discs;
  hover names the place and the direction, with a mode bar (train blue, walking green, planes
  orange, the rest red).
- A selection survives a pan to another zone.

## Zoomed far out: one bubble per zone

[T-186, T-276; `OVERVIEW_ZOOM` 8.5 in `map/intercityView.ts`] At zoom 8.5 and below (below zoom 2.5, the whole world, nothing is drawn and the local bubbles stay off: `CITY_MARKS_MIN_ZOOM` [T-1046]; a selected city still draws), with Homes,
Destinations or Total on and no bubble selection, every zone in the regional market, the focused
one included, is one bubble at its registry centre in place of the focused zone's own bubbles:
all its trips a day (its local trips, from the open zone's view or the registry's no-rail count
`localTrips`, plus its trips with other places: the longer trips and commutes from the market's corridors, and the
everyday outings across its lines, at both ends [T-3503]; the registry's `interTrips` stand in for what no result
has yet, as on a start on the world map or for a zone not opened, zones.md 6 [T-3077]), drawn as a red dot (all its trips; car, plane and walking all
red) with a concentric blue dot inside whose area is the transit share, so its radius is the square
root of the share times the red one's [T-901], with no minimum size, so the dot says what the
hover's bars say: no train draws no blue and a share of a few in a thousand a speck (Anita
2026-10-24, T-1217). The share is kept to 1/100,000 (`SPLIT_SHARE` in `map/demandOverlay.ts`); a
blue dot under half a pixel tints its pixel by its size. Both at the bubble opacity; the selected zone keeps its dark outline at
the edge. A bubble nobody travels in is a plain grey disc. With `SPLIT_BUBBLES` off in
`map/intercityView.ts` the bubble is a solid disc coloured by `modeMix` of train, walking and the
rest [T-576: an open zone's walking is green, from its split; a zone not loaded in this session
has no walk split, so its walking counts in the red; of the regional trips only the everyday outings walk]. Labelled
"Philadelphia · 187k trips" (plain text on the map with a halo, no box [T-824]; at most eight labels on screen, the biggest first [T-493], spaced as above [T-1050]). The hover
has two lines, each with a mode bar [T-494]: "1.6m trips per day within Yamanashi" (bar from
the zone's modelled split with its Not traveling part [T-2215], none for a zone not loaded) and "120k trips per day between Yamanashi
and other places" (every kind: long trips, commutes and everyday trips across its edge; T-4720) (train blue, walking green, planes orange, the rest red; no bar before the market's first result). One scale that depends on the zoom
alone, never on what is on screen [T-525, T-530]: 60,000 trips a day per px² of bubble area at
zoom 6.5 (`TRIPS_PER_PX2`, `SCALE_ZOOM`), before the size slider, the radius times
2^(0.35 x (zoom - 6.5)) (`ZOOM_GROWTH`), so bubbles shrink somewhat as the map zooms out.
While panning, names move with their bubbles and may slide off screen. They settle again after
a quarter of the view, at each rounded tenth of zoom and when movement stops [T-7817].

Inactive cities have no bubble hover, including with another city selected. Their bubbles keep
their size and opacity but are plain grey, as are their lines to the selection and their city
inspector title marks. An unopened inactive city keeps its white overview dot [T-7817].

A zone the game has not opened (not the start zone, not reached by a station and not crossed by built track: `openedZones`, game/openedZones.ts, T-1047) is not a bubble but a dot, half the radius it would have, floored to whole CSS px and at least 2 px, then 1.25 times that (`UNBUILT_GROW`, T-1886), filled white, opaque, with a 1 px medium grey outline, #8c8c8c in both themes (`UNBUILT_RIM`; hover unchanged) [T-976, T-1120, T-2391]; it turns into a bubble when the zone opens. Until the game has a line set up (running, with a train or bus at some level: `lineSetUp`, game/startDifficulty.ts) the dot is filled by its start tier instead of white, green easy, yellow medium, red hard (`START_TIER_FILL`: #62ad61, the crowding ramp's #d8b425 and #e95f5a, the green and red lighter than the ramp's so they sit nearer the yellow [T-2748]), and its hover ends "Easy start", "Medium start" or "Hard start" (zones.md "Start tiers") [T-2690]. A dot within 20 px (centre to centre) of a bigger zone's dot or bubble is left out (`DOT_GAP`) [T-1133], so a dense realm zoomed out shows its biggest cities and more appear closer in; opened zones' bubbles are never left out. With a zone selected the bubbles are the trips to and from it as before, none for a zone of under half a trip with it [T-1246].
Homes and Destinations look the same, and both work zoomed out even over dead space, where
the buttons are otherwise off; a start on the world map turns the bubbles on [T-801], as does every new game: on Homes in a new game with the tutorial, else on Destinations [T-1441, T-2685]. Under a local purpose the focused zone's own
bubbles stay instead. Toronto (`market: -1`) has none.

A click on one selects the zone (a `city` selection, kept at any zoom; zoomed in past
`OVERVIEW_ZOOM` the local bubbles show again under it, and a click or Shift box on bubbles in
another place opens the trip explorer between them and the selected zone [T-885]; a click on
another zone's bubble, or a Shift box over several, opens it between the zones): it is outlined, with one
bubble per other zone for the regional trips between the two, on a scale of its own that changes
with the zoom the same way [T-525, T-530]: 1,400 trips a day per px² at zoom 6.5
(`SELECTED_TRIPS_PER_PX2`), the selected zone's own bubble its inter-city trips on that scale
(the selected zone's hover: the inter-city line and its bar first, the local figure in brackets under it; the
others: "N trips a day between A and B", a bar and the split "465k intercity, 309k commutes, 170k everyday"
(zero kinds left out), all three kinds counted as the trip explorer counts them, asked from the workers when the
hover first lands on the pair [T-4606], and where they have no answer the bubble's own figures, split the same way [T-5580]; the bubble's size and label count the same three kinds, the everyday trips from the workers by partner [T-4610]), a fading line from each other bubble toward
it (Lines to the selection, above), under the bubbles with no hover, so the
selection shows from afar [T-520, T-858], and the city
inspector (`ui/inspector/CityInspector.tsx`, T-600) has, under its title, an icon button (hover "Go to Philadelphia"; T-1439)
that moves the camera to its centre and clears the selection [T-220, T-1134], then the city view's
own rows ([ui-inspectors.md](ui-inspectors.md#the-city-view), T-1438), then two figures, each with a thin mode bar
under it (the game's mode colours; every segment and number has a hover with its count and share):
"Trips within Philadelphia" [T-2365] (the zone's local trips and the market's trips between its own far-apart parts, T-3509: train, walking, car and, where there are any, Not traveling, the
last part's hover adding "No road joins their two ends" [T-2215]; the count alone for a zone not loaded) and "To other places" (the inter-city trips, both directions, with the everyday outings across its
lines [T-3503], train blue, walking green, car red and planes orange), then both by trip length as a graph ([ui-inspectors.md](ui-inspectors.md#the-city-view)), then the three places with the most trips, name and trips a day. No table of every place.
For a zone with stations the city view goes on with its boardings by purpose and its top lines and stations.
