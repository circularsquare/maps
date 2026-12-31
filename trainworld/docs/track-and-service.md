[Back to the spec](../SPEC.md)

## 6. Building and running

### 6.1 Track and stations

Track, station, turnback and line-routing rules: `docs/track-rules.md` wins where this file disagrees.

#### Geometry and drawing

- **One track type**, anywhere: over roads at normal cost, over water and rough ground dearer
  (6.4). No buildings to demolish, no yards, no depots. Ground is flat in shape: levels are heights
  above or below the local ground, and the terrain only prices track (6.4, T-1270).
- **Geometry: straights and circular arcs**, tangent-continuous, no transition curves or splines
  (exact lengths, one speed per curve, parallel tracks stay arcs). **Track is stored as points of
  intersection (PIs)**: it runs straight between them and cuts the corner at each with a circular
  curve (Anita, 2026-10-09; T-092). A PI's radius is auto unless set: the largest that fits half of
  each adjacent leg (the whole leg next to an end), capped at what the top speed needs (1,796 m). A
  set radius is the widest that corner may take (T-1895): where its legs have no room for it, it
  takes the room they have (all of a leg it shares with an end, what an auto corner leaves, or a
  share in proportion to their own between two set corners), never a refusal. A curve under the
  minimum radius is refused ("The curve is too tight"). A route starting or ending
  on existing track gets a lead-in PI on that track's heading, so it leaves like a turnout and its
  first curve starts at the node (it never runs on top of the main line); with no corner between the
  ends, each aims at the other end's lead-in, so an end almost in line with the other still leaves along its
  heading (T-4152). A split needs 5 m of
  track each side (`SPLIT_ROOM`), so a route end on track within 5 m of a junction, planned or built, or of a piece's
  end goes where a click could put it (T-3690, `split_room`): on a plain joint (it becomes the junction), on a
  bare end the route carries on past, else about 5 m along from the node on the clicked side (`Network::cut_spot`;
  further where the cut would snap back to a curve's end), or on the junction itself where the track to the next one
  has no such spot. The same applies to a crossover where the tracks continue through the joint.
- **Drawing through points** (T-418, T-422; the only way to draw, Anita 2026-10-15): click
  where the track starts (open ground, a track end, a node, or track: a new junction, built flat),
  then where it goes, at the level selected. The second click places the segment at once and later
  clicks never change it; Shift held chains the next segment from its end, Backspace takes the last
  segment of a chain back (one undo step each), Escape or Enter stops. While drawing, the ghost
  shows the segment with its curve's radius and speed limit, the curve's whole circle faintly, and
  the cursor the segment's length, average cost multiplier (level, water and terrain over its length),
  price and tightest curve, the level placed and the lowest speed limit (T-085, T-411), the
  roughest terrain class it crosses where it is charged (T-1270, T-1394) and water's +2.5 where it
  crosses water (T-1887), or why it
  cannot be built; a click on a refused segment does nothing.
- **The segment's shape**: from a track end, a node or track to open ground it is **one circular
  arc through the click, leaving along the track's heading** (a tangent arc; from a node or track,
  in the direction nearer the click). For a click d away at an angle a off the heading the radius
  is d / (2 sin a), the largest any single curve through the click can have, and the track arrives
  on heading 2a. Up to a quarter turn the edge has one auto-radius PI on the heading d / (2 cos a)
  from the start, so both legs are equal end legs. **A wider turn, up to 350 degrees** (a loop or
  hairpin past a half turn, T-442), is split into equal corners of at most 90 degrees, each PI
  r tan(turn / 2n) from the arc's tangent points, so every leg between two corners is shared
  exactly and the auto radius is the arc's at each; a level change ramps on the middle leg. **Where
  that arc would be wider than the design radius** (T-471), the segment is the capped curve from the
  start, turning until it faces the click, then a straight to the click: one round curve of any
  turn, still through the click but arriving on its own heading rather than 2a. At r = the design
  radius the straight is nil, so the shape grows out of the arc without a jump. **The design
  radius** (T-817) follows the Build tab's target max speed: the smallest whole-metre radius for it at
  a_lat (below), 1,796 m at 160 km/h (the default and the auto cap), 2,806 at 200, 4,385 at 250,
  7,183 at 320; any speed from 20 km/h up (T-3121, T-8009; `DESIGN_GUARD_KMH` only guards the
  numbers), so 253 m at 60 and 29 m at 20, never under the track kind's smallest radius
  (`design_radius`, `TrackApi::set_design_speed`, `DESIGN_MIN_KMH`), and never wider than the track
  on both sides of a corner leaves room for. **A cable's corners are always laid on 3 m**, whatever the target speed
  (`TrackKind::lay_radius`), so it turns at a tower or a station's end and runs straight between them. When one of its ends or the
  corner there is dragged, the pieces that meet there turn at it again (`turn_at_ends`, `move_node`'s `fresh_leads`).
  The lead-in curve of a drawn segment or a moved end has the design radius too, wherever that curve fits, has its corner
  no further out than 1.5 times the way to the point it turns to, and leaves the next corner a curve no tighter (`end_leads`, `full_leg`); elsewhere, and on a crossover between two single tracks,
  its corner is placed by the angle seen from the track's end (`lead_in_capped`), which gives a tighter curve. Above 160, a corner the
  tool makes or the player clicks whose curve comes out wider than 1,796 m gets that radius set (T-3421), since an auto radius is
  always capped at 1,796 m; under 160, every auto corner of the route, clicked ones too, gets the
  design radius set where its curve would come out wider (T-3121: a low target lays tight curves),
  and so do the corners a reshape or node drag makes. So drawn track keeps its shape and existing
  track is untouched. A real line's snapped route is
  fitted with its auto radii capped at the design radius too, and its corners wider than 1,796 m
  get theirs set the same way (T-1290). Trains still run at most their top speed. A segment from a free point is straight. A segment ending on track or a node joins
  it like a turnout, so it has the lead-in shape (a lead-in PI at each end). Refused: a curve under
  the track kind's smallest radius (the ghost and circle red), a click within 5 degrees of straight behind the start ("turn
  back on itself": the circle grows without bound), and anything the edit refuses (water, crossing
  other track at its level, a ramp shorter than the floor, "Levels" below). The preview gives the arc's
  circle (centre and radius, `TrackApi::route_arc`) and an edit the segment's end node (`route_end`)
  to chain from. Segment ends are plain joints. **Multi-track drawn through points** (`docs/track-rules.md` R1-R2):
  a quad or wider piece is drawn as one piece of parallel single tracks about its centre line (legacy pre-bundle
  two-pair quads in older saves keep their separate edges when loaded).

#### Pieces, reshaping and moving

- **One piece per segment** (T-244, Anita: deleting one stretch should not delete the whole
  path): each segment drawn is one edge, joined to the next at a
  plain node (two edge ends, no station). A route edit given clicked corners (`pis`, as the
  real-network snap sends them, T-727; the drawing tool sends none) makes one piece per corner, cut
  in the middle of the leg between two corners, the shape unchanged. The delete tool, Construct for a clicked
  piece (in the selection bar) and the track inspector act on one piece, and removing a piece leaves its
  neighbours with track ends where it was. The joints are not drawn and cost nothing; trains pass
  them with no speed limit or delay (a track section runs on through a plain node, 6.2). A station
  inside a piece normally stays where clicked. Its platform follows its tracks across joints
  when each continues one-to-one in the same family, onto the same piece or not (R1). Track count, type, spacing and
  construction status can change along the platform. The station takes its kind from the piece under
  its middle. Lengthening follows the same tracks. A refusal names the obstruction (a track end,
  junction, flat crossing, ramp, another station or tram track meeting train track). A red dot marks the node.
  If no nearby spot fits, the tag gives the longest platform that fits there (R42, T-6067). A click closer to a loose end than half the platform plus 1 m puts the
  station against that end, even across a joint the platform can cross (E14). The platform normally
  stops 3 m short.
  A longer platform takes the place nearest to today's that fits while still covering all of today's, growing toward the side with room; a shorter platform ending less than 4 m short of a loose end keeps that end (E31).
  With automatic crossovers on, lengthening removes every crossover in the way when the platform fits nowhere else, including
  ones the player drew and Terminal scissors (E32); a station on a passing loop still grows both ways. For a blueprint station inside a piece,
  built crossovers stay in place until Construct, which removes them and lays their
  replacements; blueprint crossovers still move at the click. Each affected line can reuse a reachable
  crossover or get a new one beyond the platform, shortened if needed. Replacing a built
  crossover costs full price. Unused crossovers come out without a refund.
  A running line left with nowhere to turn back is broken (R33).
  A platform may not reach a
  crossing with track on the same level (a flat crossing, 6.2), within 1 m of its ends, nor lie on
  a ramp.
- **Reshaping blueprint track** (T-064, T-092, T-071): a selected stretch of blueprint track shows its PIs
  as squares on the map; dragging one previews the new shape with each curve's radius and speed
  (or why it cannot be built), letting go applies it as one undoable edit, Escape puts it back. A set
  radius that a drag leaves no room for stays set and the fit narrows it (T-1898; splitting track for a station or a
  branch sets the radii next to the split so its shape does not change; every curve keeps its radius, and
  the corner beside the split gives way by a millimetre or two, or goes where it hardly turns, T-7549;
  a split within 2 m of a curve's end goes to that end). A joint between two
  pieces of a route (T-244: a plain node on the straight between the corners either side of it)
  moves with a corner dragged next to it, to the same fraction of the way between the corners, and
  the preview shows the neighbouring piece too, so a corner drags as on a route of one edge.
  Constructed track is reshaped the same way into a planned move, held until Construct; its level and track type change in place (**Rebuilding**, 6.4). A station on reshaped blueprint track goes to the point of the new track nearest where it stood, its platform kept clear of the ends that stop it (T-8251); a built one stays where it is when the new track still runs through its platform at the same level, or the drag stages a planned move charged at Construct. notes/T-064.md.
- **Moving blueprint nodes** (T-093): with the select tool, a track end, junction or station that is
  selected (ui-building.md "Reshaping blueprint") can be dragged; the
  blueprint track there follows, previewed like a reshape (each curve's radius and speed, or why
  not), one undoable edit when let go, Escape cancels. The edges' PIs stay where they are, except
  that a node where two or more edge ends meet keeps its heading (6.2): each edge's first PI, which
  holds that heading, moves with the node, and an edge with no PI of its own to move gets a
  lead-in PI as in drawing. A track end's heading follows its edge. Lines over it keep their stops
  and paths; their times change. A selected constructed node, or one where constructed track meets,
  drags into a move plan (T-4864); any unselected node leaves the drag to the map. notes/T-093.md.
  A branch planned off constructed track has two places while that track has a planned move (T-7546,
  `MovePlan::anchors`): trains keep to the old one, and the branch is drawn from its place on the planned
  track, following each further move and turning with it. Rail lines that wait for Construct, and their stops, are
  drawn as Construct would leave them with every waiting move and what those lines need built
  (`wasm/move_plan.rs` `in_move_layout`, `net/paths.rs` `rail_line_waits`). The preview of a stop or waypoint uses that
  layout too. Dragged itself, the branch's joint slides along the track.
  Track drawn onto such track joins it at the planned place, where the track tool snaps, and is stored in both places.
  So does track drawn onto track a planned station pushes: the track tool picks and previews the rails where Construct
  lays them (`map/movePlan.ts` `plannedRails`, `held.rs` `in_layout_with_new`), while the line is fitted to today's. An
  edit's own word brings the pushes it changed (`MapPatch.heldPatch`). With Show blueprints off the tool picks the rails as
  drawn, but a pending move's track still at its planned place, since the sim fits new track there. The
  preview solves no station, so where the push runs on into the new track, its first 30 m can move up to 25 cm on the click.
  A blueprint's elevation or type changes at the planned place too, by the rules there, and is kept in both.
  Constructing it brings the move, switched off or not; Construct all leaves it with a move that is off. Until then
  its old place, which the map doesn't show, is in no other edit's way. Split, each part keeps its share of the move.
  Discarding the move, or deleting the moved
  constructed track, bends it back to the old place, and is refused where it doesn't fit there.
  **Several nodes together** (T-475, `move_nodes`, the Select tool's pick): each moves by the same
  offset; an edge between two of them shifts whole, PIs included; an edge to a node that stays
  follows the one-node rule above. All must be movable, or nothing moves.
  **Drags keep the design speed** (T-1898): in any reshape or node drag a set radius stays set,
  the most its corner may take (above), so a 320 km/h curve bent a little keeps nearly 320 and
  slows only as far as its legs make it, and is wide again once they have room. A corner the edit
  adds (a new PI or lead-in) with an auto radius is laid out for the Build tab's target max speed,
  as a drawn corner is (`design_radii`; each of these edits, and the drag's preview, carries
  `design` and `track`), when the Build tab lays that kind of track (both tram kinds count as one); otherwise for the edited
  track's own top speed (T-4701, `edit_cap`: high-speed track edited with ordinary track picked
  keeps its 320). A moved auto corner (a dragged PI, or the PI moving with a node) is never laid
  narrower than the radius it had before the edit, even when the Build tab speed is lower; it
  still widens when the Build tab speed asks for more. At 160 nothing is set and corners stay auto.
  Committing a reshape or node move whose quantised corners or nodes match the current ones is a
  no-op (returns 0, runs no op, and stages no move plan).
  **Adding a point** (T-6533, `add_point`) splits blueprint or built track at the clicked spot,
  preserving the shape and curve radius. A platform may span the new joint. The split is free and
  lines keep running. With a move pending the point goes into the planned alignment and the laid
  piece stays intact. Crossovers are refused. Within 5 m of an end or planned junction the click
  picks the piece without an edit. A new cut on a ramp is refused. Either end of a blueprint platform
  drags the station node by the pointer's move (T-1869).

#### Placing stations, curve speed and levels

- **Placing stations**: click on track, which stays one piece; a spot whose platform would reach a loose end, or up to
  30 m past it, puts an end station there (E14; ui-building.md "Room along the track"); or on open
  ground, where the station brings its own track [T-794, T-3999, `TrackApi::add_free_station`; ui-building.md "On open
  ground"]: a straight blueprint piece at the selected level, double or quad as the track bar is set, tram track for a tram stop, high-speed
  track for a train station with high speed picked, the platform plus 10 m past each end
  long, with the station at its middle (on quad one piece of 4 tracks with a platform on each, T-4776), one undoable edit
  priced as the track and station together. Its ends are ordinary loose ends, so later track joins
  them by the drawing rules. The edit's own checks refuse it as any track or station (water, a
  crossing between levels, track on top of track), and so does any flat crossing on the piece
  (`PlatformCrossing`): a crossing that close would sit at the platform's end. A station's name
  suggestions (T-534, `map/stationNames.ts`, worked out when asked and never stored) are:
  - **the real station** [T-3571]: the real station (noritetsu's, `map/realStations.ts`) nearest the spot
    within 300 m for trains and metros (including monorail, rubber-tired metro, maglev and cable cars),
    150 m for trams and bus stations. The name is in Latin letters as the game writes place names: its own name where that is in them,
    else its English one, else Cyrillic transliterated (in Japanese, Chinese or Korean, its own name
    first: below). Skip a missing name or one already in use. A new station within 150 m of the real station
    can reuse its name if another station of that name lies within 500 m of the new one and has the same
    nearest real station. Ferry ports never take a real station name automatically. Bus stops and bus
    stations wait for the region's stations even when the real station is a fallback. Train and tram
    tools use the names already loaded at the click;
  - **the cross street**: the nearest named street on the basemap within 400 m ("W 42nd St"), when
    the map is at zoom 13 or closer (further out the tiles hold only the bigger roads), skipping
    any street whose direction where it comes nearest is within 30° of the track's there (the
    street the line runs along, or one nearly parallel) and names in use;
  - **the neighbourhood**: the nearest OSM neighbourhood, quarter or suburb on the city's place
    list (T-065, `game/placeList.ts`) that is small: another place of its kind lies within 3.5 km
    of its label, and its OSM population, if given, is at most 200,000 (so never "Manhattan" or
    "Brooklyn"). It reaches 1.5 times as far from its label as that nearest fellow, at least 800 m;
  - **the city or town**: the OSM city, town, village or hamlet whose label is nearest relative to
    its reach (hamlet 3 km, village 4, town 5, city 6 km or 4.5 km times the square root of its
    population in millions, at most 20; New York's is 13 km).

  No street, neighbourhood or tile label ending in "station" ("Station", "Sta.", "Stn", any case:
  a stop's own label in OSM) is suggested; the next candidate takes its place. A city, town,
  village or hamlet keeps its name even then (Huntington Station is a place) [T-568].

  **In the player's script and English/local setting** [T-3631, T-2586]: Settings > Defaults > **New station names** > Language
  (`display.stationNameLang`, default **Auto**) picks **Auto**, **English** or **Local**. Under **Auto**, with the
  game in Japanese, Chinese (either) or Korean, each suggestion takes the local name (the real station's own, the
  tile's `name:<lang>` / `name`, the place list's OSM name) where every letter of it is in a script the language reads:
  kanji and kana for Japanese, Han for Chinese (as written, Simplified or Traditional), Hangul or Han for Korean; else
  a Latin name (a Japanese player in Seoul gets "Gangnam"). Under **Auto** in English, or under **English** in any
  language, suggestions prefer English (`name:en` / `name_en` / real station `e`) then Latin, and skip CJK/non-Latin-only
  streets and places so an English player gets a nearby Latin name rather than an unreadable script. Under **Local**,
  suggestions prefer the local name in the local script (applying the country's station-form suffix rules for CJK/Korean).
  A place's name drops one administrative suffix where its
  OSM kind is that unit and two characters stay (`i18n/nativeNames.ts`: 世田谷区 to 世田谷, 九亭镇 to 九亭,
  陆家嘴街道 and 陆家嘴社区 to 陆家嘴, 강남구 to 강남, 역삼1동 to 역삼; a block number at any length, 桜三丁目 to 桜;
  never 大手町, 종로3가 or 仙乐小区), or takes a shorter other name it starts with. A name in use gives way to
  東世田谷 / 上海南 / 동대구, else 世田谷2. A station's own footbridge, passage or exit on the basemap
  (保土ヶ谷駅東口歩道橋) is suggested in no language; 駅前通り still is. Stations already named keep their names.

  In Settings > Defaults > **New station names**, choose **Real station**, **Cross street** or **Neighborhood**
  separately for train and metro stations (starts on Real station), tram stops and **Bus stops** (both start on Cross street).
  The 300 m kinds above all follow the train setting. Try that source first, then the remaining sources in
  the order listed. Bus stations and ferry ports follow Bus stops. On Cross street a bus station first
  tries a real station within 150 m. Both then try a street on screen within 400 m, then a neighbourhood.
  For a street bus stop, look up to 150 m along the route each way on the zoom 14 road tiles at any map zoom.
  Skip the bus's own road (any name within 15 m running within 30 degrees of the route at the stop).
  Try the nearest free name coming within 10 m of the route at more than 30 degrees. A real station must be
  within 150 m. After the neighbourhood, try the nearest
  place of any kind on the place list (neighbourhoods within 2.5 km of their label point, towns 5 km),
  then the city or town, else a place
  on the loaded tiles, else "Station N". For a street bus stop, stop after the town and leave it unnamed
  if nothing fits. A place name in use gives way to another place at most
  800 m further, else the way the station lies from it ("North Williamsburg"), else a number
  ("Williamsburg 2"). The player can rename it or cycle through the suggestions
  ([ui-inspectors.md](ui-inspectors.md) "Renaming"). Before the click, the placement ghost
  ([ui-building.md](ui-building.md)) shows whether it would work: the clock worker tries the same `addStation`
  and rolls it back (`TrackApi.preview_station`, T-311), so the ghost and the click cannot
  disagree, cash included.
- **Curve speed** `v = sqrt(a_lat * R)`, **a_lat = 1.1 m/s²** (LGV design: 7,000 m for 320 km/h).
  25 m: 19 km/h, 50 m: 27, 100 m: 38, 300 m: 65, 1,000 m: 119, 1,800 m: 160, 7,183 m: 320. **Minimum radius
  25 m** on rail (`MIN_RADIUS`, T-3082; the Chicago Loop's corners are about 27 m) and **50 m** on high-speed
  track (`HSR_MIN_RADIUS`; a real line takes nothing near 25 m); a route snapped to a real line keeps its curves
  at 100 m or wider (`TRACE_MIN_RADIUS`). A track more than 2 m inside its piece's centre line keeps that radius
  itself; one nearer is measured at the centre line, so a standard double's inside track runs at 23 m. A curve turning less than **0.017°** (`MIN_TURN`, T-3883) limits
  nothing: it is a vertex a tool laid on a straight (a ramp's end at a bridge or a crossing), a hair off it on the
  millimetre grid.
  Each piece of track runs at the **lowest of its curve speed, its track's cap and the line's
  trains' top speed** (T-817): track caps at **160 km/h**, high-speed track at **320**, a drawn crossover's S at its curves' speed (T-3974); ordinary trains top out at 140, high-speed trains at 320 (6.3). **A ramp is a limit too**
  (T-3027, Anita 2026-11-20): **0.8 km/h per metre of ramp per level** (`RAMP_KMH_PER_M`), so 200 m
  a level is 160, 250 m 200, 400 m 320, over the whole ramp (`geom::limits`). The ground's own
  slope plays no part (T-3871). Ramps on track from before T-3027 (`EdgeData::ramp` 0) are 200 m
  a level with no limit, so no line got slower; such a ramp squeezed shorter by a reshape takes
  the rule.
- **Levels** -30 to +30, **8 m apart** (+1 viaduct, -1 cut and cover, -2 bored, -3 and below deep; T-3691, T-4711), a height in
  **fifths of a level** (1.6 m, T-4754: `Lv`, `track/lv.rs`; `whole()` rounds, for every rule by level). Shift-click an arrow
  of Any level moves 0.2 (the buttons stay whole); the height saves as fifths (save level 54, TWT7 body level 10; older
  saves read whole levels). Track at 0.4 prices as 0.6 of level 0's and 0.4 of level 1's (`Lv::blend`: track with its
  terrain surcharge, stations, junctions, crossovers, flat crossings, upgrades, upkeep), whole levels as the table, so
  no existing price moves; the quote's rows group by whole level. Flat track at a fraction under a whole level is
  refused over water beyond the ground track limit (below). Roads and crossings read metres: 0.4 pays for roads and 0.6 clears them, and two
  tracks cross only a full level (8 m) apart. The game's tools step by whole levels from where they start.
  Settings' Track levels picks what the level buttons offer: -3 to +3 (the default), -5 to +5, or Any level, one level
  between a down and an up arrow, to -30 and +30 (`DisplaySettings.trackLevels`); the game's own tools (a ramp over
  track, a flyover) go no further than the buttons do (`TrackApi::set_level_reach`), and track already further up or
  down draws, prices and runs the same whichever is picked. Prices past -5 and +5 carry on the tables' outermost step
  (`at_level`: track 0.5x a level up and 0.4x down, a 200 m station US$15M and 25M). Colours (`levelColour`), +5
  down: light violet, light purple, periwinkle, blue, blue-green, green at 0, yellow, orange, red-orange, maroon, dark
  magenta; past +5 and -5 theirs, and their Show levels toggles hide the levels past them too. Shift+1 to Shift+7
  stay on +3 to -3. **Ramp
  length per level** is the piece's (`EdgeData::ramp`, saved in `LRA1`): the drawing tool's is the
  target max speed's (`ramp_for`: 200 m at 160, 400 m at 320 on high-speed track; ordinary track at
  most its 160's 200 m, tram and busway track 100 m, monorail 135 m,
  rubber-tired metro track 100 m), stored as 0 for 200 m only on track capped at 160 km/h or less.
  Automatic flyovers follow the same rule (`ramp_for` at each aimed speed, capped at the track's
  speed cap, down to the 160 m / 5% aimed floor; only if nothing fits at any aimed speed do they
  retry at the 120 m / 6.7% floor); other tools keep the piece's own (a rebuild's, a split's,
  a bridge laid again). A drawing has a level per PI, the one selected when it was clicked, and its ramps are centred
  between vertices of different levels. With the ramp switch on, a single change of one level can move along
  the route, even past a bend, to clear track and water. Where a ramp there would cross other track less than a full level apart, each ramp
  goes where the piece has the fewest flat crossings first (a junction's own doesn't count), then where it is longest, then
  the nearest such place (`heights::clear_of`). A level or type change, a moved junction and a bridge over water do the same, only
  where they would be refused otherwise (`clear_ramps`): ramps that were there before stay, none goes onto a platform, a planned
  junction or, at ground level, water and its shore, a type change switches no crossing between flat and a level apart, and at
  least 1 m of a piece put on a level stays on it. Laid track stores where its ramps are (`EdgeData::ramps`, `track/heights.rs`, R114):
  a cut or join carries them as they are, a reshape keeps each over the same ground, moved over or shortened only where
  the piece leaves it too little room, and a new level, kind or target speed lays them again. A drawn ramp longer than its leg spreads into the legs either
  side at its two levels, as near its centre as they allow, so it starts sooner and a corner
  inside it is part way up (T-1895). Where those legs together are too short it takes all they
  have, steeper and slower, down to the **floor: 120 m a level on rail (6.7%, 96 km/h), 75 m on
  tram and busway track (10.7%, 60), 86 m on monorail (9.3%, 69)**
  (`RAMP_FLOOR`, `TRAM_RAMP_FLOOR`, `MONORAIL_RAMP_FLOOR`; rubber-tired metro
  track 60 m, a cable 20 m). Shorter ramps are refused ("Not enough room to
  change level. Each level up or down needs at least 120 m of ramp."). A route with a level change
  that its ramps' length gets refused for what a ramp crosses (a platform or crossing on a long ramp) is laid again with 200 m ramps, then the aimed floor (160 m / 100 m / 135 m), then
  the floor (120 m / 75 m / 86 m), before it is refused or a ramp over track gives way to a flat crossing
  (`route.rs` `route_op`, `ramp_tries`). The preview
  colours the ramp by its speed and labels, as a curve is, each stretch of 10 m or more where a ramp
  is the lowest limit (`geom::ramp_stretches`; none under a tighter curve); a curve's label takes a
  slower ramp's limit at its middle (T-4349). A piece is never cut where a ramp is. Nodes and platforms sit at any fifth of a level (T-4754), so a climb can pass junctions in 0.2 steps. Tracks cross freely
  where their heights differ by a level or more; at the same level they make a flat crossing; in
  between is invalid.

#### Track settings

- **A cable** (T-7883) is a kind of track, always double, one track each way (R115, R116,
  `TrackSpec::ring`). It runs at +1 or higher at 21.6 km/h, cannot cross track at its own level and joins
  only cable, never branches and carries one line, however many pieces it is drawn in. It costs US$10M a km including towers.
  Its tracks end straight in a station; that the wire goes round there is drawn only (`ui-map.md` "Cable cars").
  A station costs US$10M at any level, even over water. It has two 20 m side platforms and takes neither Terminal nor Passing tracks.
  At a middle station you can start or end another cable on the nearest free level. Place a separate station
  on it and give it its own line. The new end station stands 13 m along its cable from the old station's middle.
  Riders can change between them under the usual 100 m rule.
  Each vehicle has one cabin. The line uses Simple schedules and automatic stops only.
- **What the player builds**: a **route** drawn as one stroke, **double track by default** (4 m
  apart, trains keeping right everywhere, T-319). (Anita, 2026-10-08; not individually
  drawn tracks.) **Single track** is the track bar's other count (except busways and cables, T-3352; high-speed track costs 0.9x double and upkeep 0.9x, single tram 0.6x its price): cheaper, one
  track for both directions unless it runs one way (below). A new station with a platform each way
  gets a passing loop of real double track ("Station templates", T-3971). At a station with just one track,
  trains cannot pass, however many platforms it has. Built or blueprint single track can be rebuilt as double ("Rebuilding constructed track", 6.4).
- **Single track meeting double track** (T-3137, notes/T-3137.md "C2 as built"; T-5172; T-7286; T-7360): where a single-track
  piece's end meets one track at a junction, it **joins that track alone** (`Join::Link` plus a track-to-track
  `Op::Conns` pair; older saves' legacy left/right join codes load as `Join::Auto`, keeping stored pairs and player-set
  ways, while saves whose singles still carry a left or right join store each split single's one-way direction once on load and pair
  opposite-way split singles 1-to-1 onto their own tracks of the double). A join counts only at a node of three or more ends, or the loose end of the double track itself (two ends,
  T-3190), with double track on the end's other side (`Join::Link` pairs); one left at a node that stops qualifying is
  kept and ignored.
  The drawing tool sets it: `set_route_pick` names the picked track identity `(piece, slot, chainage[, slot2])` at each end (the track
  nearer the pointer while double track is drawn as two, ui-building.md "Drawing track"). At a joint, a pick on the
  outgoing side follows its straightest actual connection across. Without a pick, drawing fewer tracks on from a wider
  loose end lays the new stretch at the wider count (R105): all of the end's tracks carry on one to one, and the extra
  tracks ease onto their neighbours at the open-ground far end (using `fan_pairs` and `end_eases`, mirroring more tracks
  drawn off fewer). The stretch is priced at the wider count and uses the player's chosen track kind. An end's width is
  how many distinct places its tracks end at (`Network::end_places`), so drawing on from a narrowed end uses the
  narrower count and links each new track to every track sharing its place.
  At other nodes the route can take the track on
  its side of the double or beside the other single there to avoid a crossing. The sim supplies the drawn positions
  ("Where tracks are drawn", below). **On the track's line** (T-7617): a route is one curve from the
  middle of the rails it takes at one end (the picked rail for a single) to the middle of those at the other, through the
  clicked corners, along each end's heading (`fit_stroke`). A piece's line is that curve, so it may end beside its node:
  each end stores how far (`EdgeData::shift`, 0.1 mm left looking a to b, save block `LES1`), and speed labels, the
  smallest radius and train times are all read off the track as laid. An end on open ground is where it was clicked. The
  tracks lie evenly about the line, and leave it only where an end's spacing differs (`end_eases`). A single-track
  route that makes a junction of a plain joint between double and single track also gives that single
  end the track beside it. Splits keep each outer end's join on its half, joined pieces keep their
  outer ends', and a piece that stops being single loses its joins.
- **No track purpose** (T-5501, retiring T-3973): every track is open to every line. Saves from TWT7 body level 9 may
  hold line sets and a track's purpose 1 with its set after the track's varint; a load reads past them and drops them,
  and a save writes no sets and purpose 0.
- **Where tracks are drawn** (T-3955, `track/drawn.rs`, `TrackApi::track_rows`): each track by its own offset, its
  stored end profile and the station spreads (`docs/track-rules.md` R4, R5), so the map works out nothing at nodes. A
  two-way single drawn onto one track that the compile also connects to the double's other
  track has that move listed as a lead (`TrackApi::track_rows`), drawn as a turnout lead, only where the double ends
  there (a passing loop's end); where it carries on, the single meets one track. Two single tracks with a move between ends
  that don't meet get a lead too, along the one more tracks reach [T-8019]; a line and its trains run on the lead. Ends are drawn at the node's point: a track end's place across the node (rank spacing included) is for
  crossing tests only. New track's stored end bends (`ends.rs#end_eases`, `end_room`, R89) are capped to the room
  before the first platform on the piece (platforms running on from adjacent pieces and stations on either end node
  included) down to `lateral.rs#min_ramp_len` for the track kind's smallest radius, never blending whole-piece across a
  platform; where both ends at a joint are new, the end with more room bends (single track still first).
- **The way single track runs** (T-3094, T-3137): every single-track piece runs both ways or one way
  (`Network::edge_way`: 0, 1 a to b, 2 b to a). The player's `EdgeData.oneway` decides where set (1 a to
  b, 2 b to a, 3 both ways; saves hold it in edge flag bits 11-12, older saves read 0 = not set; never
  set on double track, a crossover, and cleared when the piece stops being
  single). Otherwise the piece takes the way of its **run** (`ways.rs` `derive_ways`, again on every
  edit for each run it touches, and on load): the single-track pieces through 2-end nodes and past any
  branch or single crossover (`branch_through`: at an all-single 3+-end node where every other end is a
  stored branch mark or `crossover_across`, the two unmarked ends across from each other carry on). Each
  run end votes: a join gives the way trains keep to on that track (the right track looking out along the
  piece carries trains away from the node with right-hand running), a branch end votes the way of the
  through end across from it (its set way if set, else its run's `base_way`, which ignores branch votes so
  no cycle can form), a bare track end says nothing, and anything else says both ways (a station at a bare
  end, double track or a crossover end to end, a junction end with no join). A station inside the run, or at
  a join that counts, says nothing (T-3386), but a run with a bare end and a station anywhere on it runs
  both ways, a terminus branch with a tail past its platform included (T-3647). A game saved before 0.4
  (save level 18 or lower), when any station on a run made it two-way, loads with each such run that now
  takes a way pinned both ways (oneway 3, `Network::pin_station_runs`), so its lines run as they did. The
  run runs one way where its votes agree (at least one) and nothing says both; otherwise both ways, so
  laying or deleting a siding, branch, bypass or crossover off a single changes no other track's way, a
  bypass takes the single's way at both ends, a branch to a terminus runs both ways without flipping the
  single it leaves, and a hand-laid flyover's legs each run one way. For **two singles merged manually**
  (T-3956, `merged_leg`): where two runs come into an all-single 3+-end node on one side and their other
  ends are joined at one node to tracks running opposite ways (each carried on one track of a double),
  `branch_through` gives no through pair there and that junction end says nothing, so each keeps its
  track's way and trains leave on one and come back on the other. A line of a loaded save whose path runs
  against a way its track now takes is moved through its
  same stops on load (`reroute_against_ways`), as an edit changing a way moves it. The player sets a way on the selection bar's track picture: right-click flips a one-way track or turns a two-way one one way (R65), Shift-click switches one way and two way, Alt-click goes back to automatic ( ui-building.md "One piece in the selection bar"; `TrackApi::set_edges_oneway`, free, one undo step, 0 to 3; `edge_oneway` gives the set value,
  `edge_infer` the run's own way, `edge_way` and `oneway_edges` the way, `join_edges` the joins that count).
  A track's joins and pairs stay as laid. Where the joined track can't feed the set way, the junction shows the
  no-train badge and lines reroute or show broken. **A set way spreads** (T-3957, the T-3662 fix,
  `spread_ways` in wasm/oneway.rs): every piece of the run, out to the nearest branch points (`Network::track_trace`:
  through nodes where just two pieces with as many tracks meet, stations included, and past a
  crossover's end or a scissors', never into a crossover; a ring
  with none is set all round), takes it too, turned for a piece walked the other way; pieces asked for in the same
  call keep their own. So a one-way leg never ends up one way part of the way. **One track of a double** (T-4038, `TrackApi::set_tracks_way`, the track
  picture's direction actions with one track picked) takes a way the same way: reversed (A A, or with the other one too the
  double mirrored), two-way, or back to automatic (0), spread along that track by its slot to the branch
  points. Automatic takes the running side of the picked piece before the edit (world.md "Running side").
  If the piece has only one track, a player-set direction or no clear side, a second track, passing tracks
  and Automatic on a bundle use the nearest side along the track through plain joints and stations
  (up to 64 pieces, end b first at a tie), else the game's default. The piece's records then hold every track's way (`Tracks::set_slot_way`; all back to 0 where they match the
  game's default) and re-pair by 01's bracket rule. Changing direction leaves track value unchanged and costs nothing for construction. Its lines are moved, or shown broken, as above. A
  station at an end of a piece that gets ways of its own keeps its platforms on the tracks of its home piece, whatever
  track counts meet there, and they serve the ways those run now (T-5861). A one-track station keeps its platform on its track, its way (`StationData::one`) turned where the track
  now runs only the other way. A station whose every track runs the same one way is a station on one-way track
  (`leg_heading`), served once a round trip. A single track joined to such a double reads the joined track's real way
  (`link_vote`), with the edit's own line pass (T-5417) checking lines on affected singles in the same
  edit (T-4039). Removing one track names it by slot and keeps the other's way; a station on a piece made single keeps both platforms on the surviving track (`anchor_followed`, T-5041). T-4797, T-5041: on a piece of 3 or more (or taking 2 out at once) the others keep their keys, ways and joins (`Tracks::without`); a station on its home piece keeps every surviving platform by key (one left with none re-lays onto the surviving tracks).
  **Stored ways and lay-time copying on 2+ tracks** (R55, T-6080, T-6082, T-6108, T-6827, `net/conns.rs` `carried_ways`,
  `world/reroute.rs` `lay_joins`): every track on a piece of 2 or more stores its laid way once in
  `TrackRec::way` (`0` = the count's default) and is either set by the player (`TrackRec::set`: placing arrow, the
  switch, or Reverse; way `0` resets to default and clears `set`) or automatic. A direction copied from a track
  the player set counts as set by the player. A single track holds
  no `set` flag; its stored `way != 0` is its mark, and automatic singles still work their direction
  out after edits (`ways.rs`). On a new quad or a reset to automatic, use A B A B unless **Quad track default direction AABB** is checked in Settings under Game. Stored zero still means A A B B, so changing the setting leaves existing tracks alone. When a 2+ stroke is laid,
  `bundle_widen` pairs outer tracks by place alone. Once all joins are made, including those to loose ends of added
  tracks, `lay_joins` copies stored ways onto unset slots from the drawn-from
  end (else drawn-to end) all-or-nothing when every slot at that end meets a unique partner across (bare end, widening,
  or branch; R68, T-6188; a single gives its way only when stored one-way), clearing partners so
  `Tracks::repair` re-pairs by the bracket rule. After laying, only a player track edit changes a 2+ track's laid way
  (stop clicks never change track direction). Odd `n >= 3`
  bundles default to the middle track (`n / 2`) running both ways (`[Westbound, Two-way, Eastbound]` on 3-track, T-5140).
  From TWT7 body level 13 a double's tracks also carry `SET_BIT` (below 13, a non-default double track loads as set);
  from body level 14 (`LAID_BODY_LEVEL`) 3+ tracks keep their stored ways directly, and saves at body levels 11-13 run
  `Network::store_old_votes` (`bundle_ways.rs`) once on load to store what their unset 3+ tracks ran and pin any
  single-track group whose Pass-1 way would change; level 15-16 saves may hold `OPEN_BIT..OPEN_BIT + 2` (dropped D5
  openings), which a load promotes to player-set ways via `Tracks::set_slot_way` + `repair` (new saves never set them).
  From body level 16, bit 10 of a piece's flags marks a crossover, written when it is laid. Every walk along track
  asks one question of it (`is_crossover_single`): it carries the mark and isn't a merge (2+ tracks at one end, one at
  the other), since a merge drawn beside a double is marked too. A single the
  player draws gets the mark as it is laid if it then has a crossover's shape (`end_ops`), and never from a later edit.
  Trains can still turn back over a drawn link without it (`stub_crossover`).
  Older saves mark recognizable crossovers once on load, and older clips when pasted (`mark_laid_crossovers`). A host
  already made single in an older save cannot be distinguished from its crossover.
  Route searches
  (`route_cycle`, `loop_back`) and `check_line` skip an entry against the way (`Network::dir_ok`).
  An edit that changes a run's way moves each line it left running against it through its same stops
  (`CycleInput::on_track`), in the same edit (`TrackWorld::apply_rerouted`); one with no such way is left broken,
  never refused. Every two-way open rail line stores its return run's path once (`Network::line_back`, saved, set by `Op::Line`
  so an undo puts it back), its stops being the way back's own (`Circuit`), listed as the line's mode has them (`return_rows`); `back_path` reads only that store (and `None` for a line that runs once), and `build_run`
  builds the return run from it (a rail line runs only when all its track, stations and platforms are built; a loop that runs one way
  has no return run and needs none). On load and reload
  (`Network::keep_backs`, which also puts each line's stop list in the order its two runs give it, so that no later edit moves it), any two-way rail line saved without a return — or with a stale one that fails the route check
  while the worked-out return passes — stores its return (`Network::partner_back`
  where every step is a valid move or turn, else the cycle router). A return that passes the route and gap
  checks stays put. After repairs, a running line whose return failed those checks or whose route was repaired
  gets its turnbacks as an edit does, unless the mend already laid them, and a crossover partway only while it has no round
  trip without one. With Auto-build crossovers
  off, this final pass routes the line on existing track. Every load step routes a line whose saved route was all built
  on built track first (`TrackWorld::was_built`, noted before the first of them; a line saved with no return counts by its partner tracks).
  An open two-way line keeps its return stops even when no return path works,
  so the old-save mend can search for a turnback.
  A stored return is judged as stored
  by `check_line`; an edit that breaks it routes the line again in `rederive_ops`, while new track elsewhere moves
  it only to save a detour, as for forward paths. A line with no way back is broken (`check_line`) and is looked for again after every
  edit (`Network::back_watch`, which also names the lines keeping a return over the touched pieces, since
  `lines_on_edge` holds forward paths only). Setting the flag also moves the **forward** path of
  every line that ran against it, through its same stops (`CycleInput::on_track`), in the same edit (a Batch);
  the app asks first, listing the lines whose way changes ("{line} takes another way", `oneway_effects_many`) and
  those whose trains would then stop at another platform or station for a stop ("{line} will stop at another platform at
  {station}", T-4772: rows of three, line, kind and stop). A platform row appears only when the set of (node, place)
  pairs serving the station changes and a run that stops there before and after uses a platform it did not use there before.
  An unknown place matches any place at the same node. Swapping platforms between runs stays quiet (T-6474).
  A line with no other way is listed as stopping and shows broken until fixed. A line already on its way keeps it. A line
  already broken never refuses it (T-3647), and runs again when the edit gives it a way, with nothing asked about it.
  Splitting a piece keeps the flag on both halves; pieces join only with the same way along the joined
  piece. Capacity: single track that runs one way, set or by its run, is a directed track like double
  (section = `edge_section_s` + v / `SIGNAL_BRAKE`, per direction, `capacity::directed`), not shared.
  Platforms and stations on it are unchanged. The map draws per-track chevrons along one-way single and bundle tracks (at least one per segment, non-overlapping, hidden on hidden levels, T-5264), styled in darkened track colors in light mode and shown in Track, Station, Delete, and stop-editing modes,
  and the track hover's arrow points its way (ui-map.md "Hover tags on the network", T-4792).
- **Quad track** (T-255): the other setting. **One piece** (T-4776, T-4758 stage F): the 4 button lays one piece of 4
  tracks, priced as two double tracks. At the default 4 m spacing the outer two lie 6 m from the centre line.
  For routes of 3 or more tracks, `route_min_radius` adds the outer offset at the route's spacing (`outer_offset_at`)
  to the kind's least radius so the inner track keeps that radius. The network's check (`Network::check_edge`) refuses
  any edit that leaves such a track tighter, and Construct never builds a blueprint that breaks it; tight pieces in
  older saves load and run as before. A station
  on it has a platform on the tracks its template and count pick (ui-building.md); one on open ground, on every track.
  One router finds both of a line's runs (R21).
  Legacy older saves may still hold two-pair quads as two side-by-side double-track edges in one `EdgeData::bundle`
  (`LBN1`, found on pre-bundle loads by `legacy::find_bundles`); new quad track is always one 4-track piece (`docs/track-rules.md` R1-R2).
  Carrying on from two double tracks side by side in one bundle (an old two-pair quad), the 4 button lays two pairs, the second one Track spacing from the first (twice the spacing centre to centre).
  A station's name the player typed is flagged (`StationData::named`, bit 8 of its node flags in the save,
  set by `set_station_props` when the name changes): load's tidying of capitals
  skips it [T-2683].
  A station is bound to its complex's name, or unbound with a name of its own (`StationData::own`, empty while
  bound; the `LSN1` block in the save, level 27) [T-3759]. Its stored `name` is its part in the complex's name
  either way: the complex's name is its oldest typed name, else its oldest station's (T-3288, T-3750, ui-map.md
  "Station complexes"). A new station starts unbound with its placed name when the game's setting is off
  (`set_bind_new`); unbinding (`set_station_bound`) gives it its
  stored name to show. Saves of level 26 and older load all bound, then the app unbinds each typed station whose
  name was not its complex's (it showed its own then; `take_old_names`, `adopt_old_names`, off the undo history).
  A station building keeps only a name the player gave it (empty for none:
  it then shows its complex's name, worked out in the app); saves of level 23 and older stored a copy of a
  station's name in every building, so they load with none (T-3750).
- **Old saves and turnbacks**. The game tries to repair every 0.4 rail line that fails today's checks.
  It first tries real crossovers for free. Where a train reversed partway onto the other track, the game
  looks for a crossover on track the line already runs over. None is laid at a track end partway yet, since it would
  move the lines repaired after it (T-7460), and a line's stops are not picked for one either (T-7645). A line that finds none is tried once more after the
  save's track joins are converted, and may then get a crossover anywhere an edit would lay one.
  Once the line has a round trip, that last try keeps another crossover only if it also makes the trip at least 5% or a minute shorter.
  A repaired line that still takes a detour once the load's track steps are done gets the same last try, kept only if its
  round trip is quicker and shorter. A save from 0.5 (save levels 42 to 115) doesn't say which lines were repaired, so every
  built line in it with a detour is routed again once, on existing track and by the same rule, unless the player picked a
  platform, a one-way stop, Exact stops or a waypoint on it or removed a crossover. Both of these include one-way loops,
  which the line view marks no detour on.
  A working real turn stays even if it runs slowly. A line still without a cycle loads broken, as it would in a new game,
  except a loop set both ways whose track goes around only one way, which is set One way (E26).
  0.4 served a middle stop on one-way track once a round trip and stored no mark, so it loads as a one-way stop on the
  run along its track. A line whose saved route was built gets the planned track on its way back built free,
  only if it then runs (E37).
  Lines from a save before full cycles that turn back more than 450 m past
  their last stop get the crossover an edit would lay (R80).
  The [save update card](ui-panels.md#save-update-card) shows the results of the load's repairs once.
- **Crossovers** (`docs/track-rules.md` R13, D1): manual crossovers are ordinary single tracks laid wherever
  they fit. Automatic crossovers are laid only by the proposer (where no cycle closes on existing track, or one
  makes the cycle more than 20 s faster) and at a Terminal for the platforms in the end's list that trains lack a way in or out of
  (`lay_lit_turns`; the places in order: `turn_tries`). Where the platform tracks have come together on the line's two tracks further
  out, one crossover there serves them all, and the one for the other direction goes across it as an X. Elsewhere each platform gets a
  crossover straight to the line's track. One is laid at a time, and what
  is still missing is asked again after it. The line then takes its quickest way over them, and what its platforms lack on that way is
  laid too (`lay_end_turns`). A running line waits for a new crossover only when the player edits that line's own stops: an edit to a
  station or another line never moves it onto something unbuilt (`Laid::lent`). Where none of these opens a way, both crossovers go on the line's own two tracks past each
  joint with other track within 450 m (`past_joints`), and stay if the pair opens one; once all is laid, one that no way uses goes
  again (`lay_used`). Where the same edit laid a crossover beside the platform for the line's own turn, that
  one comes off again if the line then takes at most 20 s longer and every platform keeps its way in and out (`lay_used`). Where a platform
  picked at a Terminal still lacks a way after that, all is laid once more without the line's unbuilt crossovers from earlier edits at that
  end, and that is kept if more platforms get their ways, or as many with fewer crossovers, and the line takes at most 20 s longer (`lay_afresh`). A load repair
  lays them too, once the save's joins are stored: until then no way to a platform can be read, so a line laid again before that is
  laid once more at the end where a platform lacks its way (`relay_old_ends`; with automatic crossovers off only a line the load had to mend). The ends of a save from before the lists (`Network::ends_old`)
  ask only for their own platform and the paired one, which `light_old_ends` then gives them. Where a Terminal end of a line laid
  again or moved on opening has no way to the paired one, it gets the nearest platform it has a way to.
  The game first looks for a line's turnback crossover up to 450 m along its own tracks on either side of its platform — past existing crossovers, changes in track count, or junctions where both tracks continue onto one piece (on the arrival side, the piece the line uses), and on the arrival side between the two single tracks the line runs on where the double splits into them, even at a fork with other branches — and the router picks whichever side gives the quicker round trip (R80). Because turning past the platform adds the run out to reverse a train length plus 40 m beyond the crossover (R27) and back, before the platform wins almost everywhere a spot fits there. If the line still turns back more than 450 m past its platform, the game tries the nearest places before or past the platform where the line uses two different tracks in opposite directions on the same piece. It keeps the first crossover that fits and shortens the round trip by more than 20 seconds (D1).
- **High-speed track** (T-817, design notes/T-817.md): the third setting, single, double or quad (T-3352: single high-speed is 0.6 x 1.5 of double, one way or two; T-3126; 4 m apart, quad is one 4-track high-speed piece, priced at 1.8 times the double), a flyover's legs are one-way single high-speed (T-3170, "Flyovers" below), and a flying junction can be built by hand of the same.
  An edge flag (`EdgeData::hsr`, `TrackApi::set_route_hsr`), so a station placed on open ground
  with it set lays high-speed track too. It costs `HSR_COST` (1.5x) double track's price at the
  same level (6.4); stations, junctions and flyovers on it cost as on double track. It meets
  ordinary track at plain nodes like any two pieces; a split keeps the flag on both halves, and
  two pieces join under a platform only when both are high speed or both are not (`unjoin_near`).
  Blueprint track changes type with the Select tool's bar (`TrackApi::set_edges_kind`) by the rules of
  rebuilding constructed track below, keeping shape and level. High-speed track's cap is 320 km/h, which only a line's high-speed
  trains use; ordinary trains run on it at their 140. The track inspector shows the limit.
  **Some tracks of a piece** (T-8494): a piece is high speed if any of its tracks is, and its other tracks are marked ordinary
  (`TrackRec::ordinary`, save block `LOT1`; `Network::track_kind` is the one reader). `set_edge` keeps one form: all
  ordinary is an ordinary piece, and neither that nor an all high-speed piece has marks. Each track has its own type's top speed and pays its
  equal share of `tracks_share` at its own type's rate, in price and upkeep; what the piece shares (the tightest curve,
  station prices) is high speed's. Rebuilding some tracks moves no rail and pays for the tracks that change; stations and road crossings
  on the piece pay when the piece itself turns high speed or back. A track still in the blueprint beside built ones changes type
  with its piece, or picked alone, free; it charges no road crossing or station. A crossover is as the slower of the two tracks it joins.
- **Tram track** (T-2921, T-2926; design notes/T-2921.md): a third kind of track, `TrackKind::Tram` (the table
  `TRACK_SPECS` in params.rs holds every kind's figures; `game/trackKinds.ts` copies them for the app).
  Single, double or quad (T-3352: single tram is 0.6x its price and upkeep, a stop on it is a passing station or one with no passing loop as a rail station is, and its trams meet at one as trains do (T-3563: trams path as trains in every way); T-3166: quad is one 4-track tram piece, off-street, priced at 1.8 times the double), curves down to 15 m for both kinds of tram track (`TRAM_MIN_RADIUS`, T-2997), 75 km/h cap, priced by level at 0.1x (on streets,
  T-2927), 0.5x (off street) of the 75M a km, viaducts and tunnels 0.4 under rail's, plus a quarter of what hills
  and mountains add (`TRAM_TERRAIN`, T-3004), and it pays no road crossings. The track bar's
  Tram type (`TrackApi::set_route_kind(3)`, also the Build tab's Tram button) lays it at ground level; the ramp
  switch and target speed do not apply. Snapped to the real network (its own switch, T-3069; ui-building.md
  "Snapping to the real network") it follows real tram and light rail and is laid as this off-street kind, curves
  fitted to the rail at 10 m (25 m where that fails) down to the selected minimum radius. Tram track (both kinds) joins regular
  and high-speed track at nodes as rail joins rail (T-3889, Anita 2026-11-20): plain joints, junctions and switches,
  a junction priced as any (`junction_cost` takes no kind), every track a snap target whichever kind is picked. A
  node where they meet is rail's (`Network::node_kind`): a junction there holds rail's 120 s. No station stands where
  they meet (`StationFamily`: "A station can't be where tram track and train track meet."), so a station is a tram
  stop (`Network::tram_stop`) or a rail station by its track, and drawing or deleting track never changes that. They
  also cross flat (T-3032 below).
  A stop is a station with a 20 to 80 m platform (default 40, remembered apart from rail's), at US$4M
  at ground and 20% of a train station's price at every other level (US$18M at +1, US$25M at -1; `TrackSpec::station_price`) and
  US$20 a day upkeep ("Station upkeep by riders"), and takes only the Waiting room and Passage upgrades. A train line
  that has a route with a tram stop among its stops is a tram line (`line_tram`, T-3889; "Trains and lines"); it may stop at rail stations and run on regular and
  high-speed track, its trams capped at 75 km/h wherever they run (`line_top`; slower track and limits still apply),
  and shares that track's capacity as a train does. A train line is routed over rail
  track only, but with a tram stop among its stops (`Network::run_type`), and a stop edit that would need tram track is refused (`TramTrack`: "Trains can't run on tram track."), as is an edit that would leave a train line on tram track. A train or tram line takes no station without track as a stop, a ferry port or a bus station (`NoTrackStop`, `"PortStop"`: "Ferry ports are for ferry lines."; `"BrtStop"`: "Trains and trams can't stop at bus stations."; checked in `TrackWorld::check`, so an edit is refused when it adds such a stop and `set_stops` refuses while the stop stays; a save that has one drops that stop when it loads, and a line left with no route is routed again on its track where that works; the line tool's tier 10 keeps its marker hidden). A tram
  line that loses its last tram stop stays one. The stop tool hides tram stops once a line has only
  train stations, so a mixed tram line starts with a tram stop. A tram line (its figures are the `TRAM` row of `TRAIN_TYPES`)
  has a train's 30 s dwell (T-3921), 120 s turnaround and, when new, 2 cars of 20 m (1 to 4), brakes at 0.9 m/s²
  like a train (`TRAM.brake`, T-3921: 0.8 first, raised for consistency; with the dwell matched a tram stop costs
  what a train's does at the same speed; real trams brake harder, about 1.2-1.3 m/s² in service), and uses
  the tram fleet ("Tram cars" in the Money tab, `fleetTram` in the save header), US$2M a car, running costs as
  a train's. A tram car is 0.75 of a car to the trip model (demand-rules.md M132), boarding and load bars
  alike: 120 riders per section at rated load and 180 at crush.
- **Street tram track** (T-2927, `TrackKind::StreetTram`): tram track on streets, 0.1x at ground, 60 km/h cap at ground (raised or sunk it is priced as tram track and takes tram track's 75 km/h cap, T-4438), 0.6x the
  upkeep of ground rail, a quarter of what hills add (T-3004) and half what water adds (T-2928). It may run at ground level over water (T-3106, "Water, bridges and ramps"). With Tram picked, Snap to
  streets (on by default, remembered; Ctrl flips it while held, and in the
  tram tool with the switch on, Ctrl pauses the snap and the segment is free, T-3608) lays it, the streets a tram may follow tinted green over the map while it is on
  (T-2998; the bus tool's teal hint, motorways included since T-3831): a first click within 100 m of a street lands on it; the route to
  the pointer follows the basemap's streets and motorways, their bridges and tunnels too (T-3831), shortest with 200 m added for each turn over 30
  degrees, a turn back of 135 to 165 degrees costing 200 m rising to 400 m (T-3035) and none over 165 (nor any over 135
  at a chained start), never turning back within 60 m of street (no U-turn across a divided road's median), from and to the 12 nearest streets by each end; carrying on from the street route placed last, it
  leaves its start as a junction turn from the way that route came, so never back along it (T-2997). The street graph
  joins the end of a street's bridge or tunnel to a ground street it meets (T-3000). The street line is
  fitted as corners (`TrackApi::trace_kind`: curves from the track kind's minimum radius to 253 m, each passing at most 10 m from its junction) within
  10 m of the street, else 20, else 40, taking the first whose worst point is within 1.5 times its tolerance or
  45 m, and placed as one `add_route` along with the street line (`set_route_street`). From or to track with a
  heading, the lead-in is long enough for a minimum-radius curve onto the street, and up to 3 street corners by that end are
  dropped where the curve has no room before them, fewest first (`tram_ends`, T-2997). While the pointer moves, the
  last fitted route's ghost and tag stay until the next is ready; the street's line stands in only where none
  shows (T-2996). Once a fit finishes, the search and fit for the pointer's newest spot can run while the
  previous route is priced (T-3263). An older answer can replace the temporary street line but never a newer
  route, refusal or ordinary segment. A click asks for its own spot at once. Each curve whose middle lies more than 5 m from its two legs, or more than 10 m
  from the street line, and each straight any part of which lies more than 10 m from the street line (the fit cut a
  corner), is cut out as a piece of tram track (off-street, 0.5x), 1 m beyond each end of its arc, taking in a
  neighbouring curve where no joint fits between; such a piece at ground level over water stays street track, as it
  rounds the corner of a street on its bridge (T-3130). A pointer with no street
  within 100 m draws ordinary tram track; no street path is refused as the bus tool's are; no fit says "The streets
  are too tight here. Add a point on the way." Street track reshaped by hand becomes tram track. Both kinds look
  alike on the map: bare track takes rail's widths, Line-view tram lines (and the diagram's) are 0.75 of a train line's
  width at every zoom (T-7024), and Traffic-view tram lines keep rider widths as rail. Tram strokes carry two thin wires
  along the middle, white in light and near white in dark (`tramWire`, T-3006), at their true width with no cut-off
  (drawn fainter when under a pixel, as high speed's white is). Wires on a line move onto its tracks as a
  double's tracks part (4 m from 7 to 10 px on screen), so on single track the two meet as one down its middle; bare
  track keeps one along each track once drawn apart; blueprint's only then.
- **Snap to roads** (T-3129, rail with Regular or High speed; notes/T-3129.md): a switch in the track bar beside the
  real-network and beside-track ones, off by default, remembered, and off whenever either of those is on (and they
  turn it off). While it is on the roads rail may follow are tinted orange over the map (motorway, trunk, primary,
  secondary and tertiary; no minor streets, service ways, links or pedestrian streets). It is the street snap with a
  rail profile (`StreetSnap`, `SnapProfile`): a first click within 100 m of one of those roads lands on it; the
  route to the pointer follows them, motorways included, shortest with, for each turn over 30 degrees, the time lost
  slowing for it as metres at the target speed, `(v - 12.2 m/s)^2` (a right-angle corner at about 44 km/h; 20 m at
  60 km/h, 250 m at 100, 600 m at most), and the same turn-back rules as the tram's. The road's line is fitted as rail
  corners (`TrackApi::trace_road`, `Tracer::tight_within`): each curve as wide as the target speed's radius allows
  while it passes within 20 m of its road corner (else 40 m, taking the first whose worst point is within 1.5 times
  its tolerance), the kind's own smallest radius, quad's inner pair wider. A curve slower than the target is slow,
  never refused (the tag's lowest limit shows it); no fit says "The roads are too tight here. Add a point on the
  way." It is placed as an ordinary route through those corners at the level, track count and type picked (as the
  real snap's), the road's centre line at every level, in one undo step, and costs what any route does: no discount
  for following a road. Ctrl held draws by hand, free to the pointer (ui-building.md "Ctrl", T-3608). A pointer
  with no road within 100 m draws an ordinary segment. An old two-pair quad on roads carries both pairs on from a loose quad
  end and ends them apart, as quad drawn through points does (T-3261, below).
- **Remove a track** (T-7387, `TrackApi::remove_outer_track`). The selection bar's minus follows the same side as
  Add across the selected pieces. Only the widest pieces lose a track, so 4, 4, 2 becomes 3, 3, 2 and then 2, 2, 2.
  The last track stays. In the same edit, a platform on a removed track moves one track inward on its own piece
  and faces outward. If that side already has a platform, including an island, the existing platform stays.
  Planned platforms stay planned. A platform on an unselected piece keeps the track under it across a joint,
  including the usual 4 m margin. A legacy station without platform records goes as with Remove.
  The move is free and the track has no refund. Remove on an arrow selection still takes its platforms too.
- **Add a track** also lays the station stretch for Passing tracks, one side per running direction. From a station's platform picture (`TrackApi::add_platform_track`, T-7175, R107), `+` lays the new track only along the station's platform box (`platform_reach + STATION_TRIM_MARGIN_M`, 4 m past each platform end, snapped to piece ends within `CUT_ROOM_M` or where a cut cannot be made) with loose ends; Shift-click runs `add_track` across the whole segment. The bar (T-4024, her 11-21 call, `TrackApi::add_track`; it replaced doubling up, T-708): one more track
  record on every piece of each picked segment (through plain joints and stations into pieces of the same track
  count and kind, stopping at a junction, a crossover's end, a track end or another count or kind); crossovers in the
  pick stay as they are, and a crossover picked alone is refused with `AddTrack` "Crossover". No limit of the
  game's own (her 11-23 call, T-4085): the model holds 16 a piece (`tracks::MAX_TRACKS`, a path entry's 4-bit track
  key), and past that it is refused as any track that does not fit. A busway takes none; street tram track takes one
  and stays street tram (Anita 12-03, T-5355). One undoable blueprint edit for the whole pick; a segment that cannot take one is skipped and named
  ("Added a track on {done} of {total} segments."). Its side: the one asked for (the track picture's +), carried
  along the stretch through shared end nodes where segments run through (opposite port sides; by heading only for a
  segment not reached), else away from the nearest other track within 40 m of the first piece's middle, the left
  where neither side has any.
  The track carries on through the segment. At each end it joins the nearest free track end across within 0.5 m
  (`LEAD_M`), including a loose end from an earlier edit, or stays loose (`Join::Loose`). Existing pairs and ways stay put.
  The new track copies the joined track's way, starting end first, including through segments added together.
  Without a way to copy it runs opposite the first one-way track inward on a piece of two or more tracks, or
  two-way if there is none. A double then becomes A B A then A B A B. Beside a single the default is its slot's
  direction. Partners follow the bracket rule (A B A leaves it unpaired). **Connecting** (T-4067): single
  track drawn from or to a node, the pointer on a track there that connects to nothing across it (or one already
  linked: a turnout), is linked to that track alone, both ends in the route's own edit; the single takes that track's
  way and is drawn meeting it. The pointer on a connected track links nothing (the join as before), except at the end of
  3 or more tracks, where it takes the free track nearest the pointer ("Into a wider end", T-4674). Existing tracks keep their exact offsets, ramps, and station pushes without shifting (`Tracks::offs_widened`, T-5229; `Network::beside`, `Network::pushes_for_tracks`, T-6554), laying the new track one pitch outside using the bundle's spacing and copying the adjacent track's stored ramps and station pushes. Beside a platform, the station's spread bends the new track clear along the platform and returns it to normal spacing past it. When `side == 0` (automatic), if the roomier side is refused, the opposite side is tried. A station inside the segment or at its end keeps its platforms on their tracks of its home
  piece, whatever track counts meet there after (T-5860, T-5861).
  Refused with `AddTrack`: "Tight" (a curve bending toward the new track's side whose inside radius
  would be under the kind's smallest radius), "NoFit" (16 tracks, a busway, or the trial's own refusal). Other
  track, water or a bridge beside the segment are not checked (the game has no structure width). Priced by the
  track count (cost.rs `tracks_share`, T-6317). Price and upkeep are 0.2 of double track per piece plus 0.4 per track,
  regardless of direction. Four tracks on one piece cost 1.8 times double. Two separate doubles each cost 1.0. On constructed track the new track is **blueprint beside built tracks** (T-4085,
  `TrackRec::planned`): the piece stays constructed, the new track is drawn as blueprint, adds its share of the
  piece's track (`planned_cost`; the road crossings are the piece's, already paid) to the blueprint total, with what a
  constructed station beside it still owes for the tracks it gains (`station_price_owed`, a station-upgrade row), and is built
  by Construct (all, or a line's or piece's Construct taking its piece), undone like any blueprint edit before that.
  No line runs on it until then (`entry_built`: a path or return entry on it is unbuilt), so lines on the built
  tracks keep running. A two-way single keeps running both ways after Construct too. A station by its node's
  axis there is priced on its built tracks until then (`station_price_built`); a station off the track keeps its
  platforms on the built tracks (`anchor_at` lays none on a planned one), is priced as Construct will lay them
  (`station_tracks`: one on each track) and built on its platforms' tracks now, and Construct lays them so. On 3 or
  more tracks the station tool may put a platform on a planned track (below): it stays there, serves nothing and is
  charged at Construct.
  Upkeep and station capacity count built tracks only; a rebuild pays for the built tracks and leaves the new one in
  the blueprint, and does not change the count of a piece holding one.

#### Routes beside track, crossovers and junctions

- **A route beside track** (T-1685, T-1721, `TrackApi::set_route_beside(from_edge, to_edge)`, used by the
  next `preview_route` or `add_route` only): a route with no PIs whose end is open ground beside the
  run of track holding the start's piece (`from_edge`) and `to_edge` (walked through plain joints and
  stations, joined across branch nodes between them when they differ — fewest
  pieces, preferring more tracks then the leg toward the start's side — any track count, at most 400 pieces) ends on the line
  `beside_gap` from that run (the Track spacing setting between their nearest tracks: `route_pitch` plus the new
  track's outer offset plus that of the outermost track on the line's own side, over the pieces from the start's (with
  no `from_edge`, the run's piece nearest the start) to `to_edge`; a passing track on the other side or further along makes no difference, and an end dragged past a wider
  part moves the whole line out, its start too. Where the start's side is unknown, the largest offset on either side
  of those pieces; where the two pieces don't connect, of the whole of `to_edge`'s run. A placed start whose end is
  off the track or on track that doesn't connect is beside its own piece alone)
  and runs along it, sharing a bundle with the run's pieces between where it starts and ends for any track kind and any track count (T-3949, T-6318, "Quad
  track" above); stations along the run push the new track clear of their platforms through their stored spread (R16),
  matching Add a track: `express_verts` on the run's track as fitted, cut where the route starts and
  ends (inside a curve, a corner where the tangents at the cut part's ends cross, with the curve's
  radius), every corner concentric, with T-1678's easing of inside corners. Distances and sides
  are taken from the fitted track, curves and all. The line is on the start's side, so the route
  never crosses the run (T-1895), except where the start is on the run itself or is open ground
  within three spacings of it, which take the end's side. A start on the line (a node within half
  the spacing of it, open ground within three spacings of the track) runs along it from the start,
  an open-ground start moving onto it and no lead-ins at the ends. Any other start comes in: its
  route keeps its lead-in and turns, at an auto-radius corner, onto the line at the roundest of 17
  places (T-1781): from where it has gone along the run as far as the start is from the run (at
  most half the way to the end) out to 90% of the way, the one whose fitted corner is widest (to
  the design radius, then the nearest), the line's own corners still fitting and no part of it
  crossing the run. A line that would fold on the inside of a curve tighter than the spacing is
  refused as a curve too tight (`RadiusTooSmall`); when no way onto the line is clear of the run, or
  a lead-in crosses it, the plain route is laid as any route is (holding Ctrl draws it free of the
  track). Every PI is at the end's level
  (the run's ramps are not copied, T-1722); the route ramps over what it crosses as any route does.
  Otherwise it is an ordinary route: the same checks, its own loose ends, no crossovers. The
  drawing tool's side is [ui-building.md](ui-building.md) "Drawing track".
- **Drawn crossovers** (T-3974, T-5121, T-5156): single track drawn with no corners from one track of a piece of two or more to the
  track beside it, both ends inside that piece (each end's track the one under the pointer's join point projected onto the
  piece), splits the piece at both ends and runs between the two new nodes along the middle part. On built track the
  piece stays whole: each end is a planned junction on the piece's record (`BlueprintNode`, at most 15 a piece, else it
  splits), as is a branch drawn onto built track; it becomes real when a piece ending at it is built, or the host is
  edited or cut elsewhere (`world/ops.rs` `apply_host_edit`). At each node it is
  linked to the track it was drawn from, and every track of the parts is linked to its own across the node, so trains
  change track there only by the single; removing it takes those links off, leaving plain joints. It runs between the two
  clicks, each end where it was clicked, whatever the length; refused where an end or the stretch between (before or
  after split-point snapping) overlaps the target track's own platform or any crossed intermediate track's platform (+5 m
  clearance, `PLAT_TURNOUT_CLEAR`, `CrossoverOnPlatform` — including when an end snaps to the station node or lands
  within 1 m of a non-platformed track's piece anchor), is on a ramp (`SplitRamp`) or has no room to move in from an end where
  the tracks do not continue, or is tighter than the minimum curve radius of the kind it is laid as, the slower where it runs over two (`NoRoomForCrossover`); spread S-zones carry
  no blanket ban (`T-5173`). Its speed is its S's, the highest it allows up to its kind's cap: two equal curves from the
  one track to the other, `d` apart as drawn (`Rail`: eases and spreads), `s_cap` over its length L,
  radius (L^2 + d^2) / 4d (160 km/h from about 170 m), which a piece's limit never raises. The ghost draws that S (the preview's vertices are its two curves) and its curves'
  speed. A direct single-track draw with no corners whose ends fall on the same track of the same piece is refused
  (`CrossingOverlap`) instead of laying an overlapping rail; non-adjacent tracks outside stations fall back as before. On double track whose
  tracks run opposite ways no through line takes one (it leads against the other track's way).

##### Detours and crossover offers

- **Time between stops** (R123, `HOP_LATE_S`). Check the chosen round trip of an out-and-back line. Between consecutive stops without a waypoint, allow at most one hour extra compared with the quickest track in either direction. Count turns and stands along the way. Exclude the stand and turn at departure and charges for laying crossovers. Loops are exempt. Compare only track of a kind the line can use. For a built route count built pieces, the line's own crossovers and any planned crossovers allowed for the edit. For a planned route or a route already waiting on blueprint, include blueprint too. Without a comparison there is no limit. A search rejects the whole trip if any segment exceeds the limit. It does not try a more expensive trip or a blueprint alternative behind a rejected built trip. A caller that allows new crossovers can still try them. Saved routes keep their paths until routed again.
- **Long detours** (T-7681, T-7851, `TrackApi::line_detours`). A line has a detour when its trains go much farther between two stops in a row than they need to on your tracks: more than 1.5 times as far, and over 2 km extra. Count the distance trains really go. The shorter way has to be track they may run on in that direction, even if a missing crossover keeps them off it. It is not a detour if the longer way is quicker, or if a waypoint sends them that way. Skip broken lines and one-way circles. Mark a junction only if allowing a track change there lets the train follow the shorter way from its arriving track and continue on the line's route to the following stop, if any. After an edit, a line with a detour is routed again when the shorter way passes track the edit opened (a crossover opens the track it is on), and moves if that hop gets shorter and the round trip quicker (T-7960); a running line waits until the track is constructed.
- **Crossover offers** (T-3975, T-5054, T-5055; `wasm/crossovers.rs`, `wasm/detour.rs`, `app/src/game/crossoverOffer.ts`): when a rail line's own stop, platform or waypoint edit fails to reach a track without a crossover (`Auto-build crossovers` off) or routes a changed hop on 2+ track pieces `>= 1.5x` as long or `>= 2` minutes slower than a direct crossover route, the game previews the planned S-curve crossover(s) and offers to build them (with the minutes saved on a detour, and `Keep this way` to decline). With `Auto-build crossovers` on, every edit of a line (its stops, platforms and waypoints, turning its end) lays every crossover that saves the round trip more than 20 s (D1), in the middle of a run as at its ends. With it off, a stop goes where trains reach it on existing track if they can, unless that is over 2 minutes slower than its quickest place; a clicked platform is tried only at the place the stop would take. New crossovers lead onto unbuilt track only where no way over built track, with new crossovers there, serves the stops. With it off, a click that adds a platform at a line's end offers what trains lack to get in and out of it and what the line lacks to run on that platform alone (`offer_way_to_platform`), so the others can come off in any order. While the platform is in the list, those crossovers count as used and leaving Edit stops keeps them (`alone_crossovers`). Where a crossover was deleted since, the click that needs it offers it again. The price shown is what you pay for the new blueprint, junctions included, and the note about too little money to build them on leaving Edit stops names all that edit needs, trains included. Track edits lay a mid-run crossover only for a line that can't run without it, and never offer one. Drawing track that connects a broken line's stops and waypoints again lays the crossovers the line needs to run, as blueprint and in the same undo step (`relay_connected`); a line that still can't run gets none.
- **Old crossovers** (T-338, design notes/T-334.md; gone with T-3974): the tool that made two diagonals between two
  parallel tracks (edge flag 32, a flag the game no longer writes) is removed, and so is `EdgeData.crossover`. A save that
  holds them loads each diagonal as a plain piece of its own track count with a 50 km/h piece limit (`save::OLD_CROSSOVER_KMH`),
  left out of the legacy bundle search (`Network::loaded_crossovers`, cleared after it), so its trains run as before. The pieces
  are priced, built, removed and kept as any other track (nothing is paired any more); a crossing between the two diagonals is an
  ordinary flat crossing.

##### Junctions and flyovers

- **Junctions** (T-080): with the ramp switch off, a new junction is built flat (the branch crosses
  the other direction's track at the same level: cheaper, trains may wait for each other).
- **Flyovers** (T-3092, T-3120, T-3169, T-3170, T-3188, T-5246, T-8221, `wasm/flyover.rs`): with the ramp switch on, a
  double-track regular or high-speed route that makes a new junction **J** on double rail track (a split, or a plain two-end node) lays
  it as a flying junction of real track, all of it ahead of J, the point clicked: a branch clicked
  just past a station's platform gets one. Mid-way branches/merges involving 3+ track bundles stay flat (no automatic flyover). The route's first stretch, as drawn, J to **J3** (a new
  node on the route), is one-way single track for the direction that crosses nothing (the **plain
  leg**); the route stays double past J3. The other direction gets a **crossing leg**, one-way
  single track that leaves the main at J too, on its far side (J then has four ends, and no move
  through it crosses another), jogs 12 m out and runs beside the main, turns across
  it and goes a level over it (or under, from -1 or where the level above is taken), and comes down
  between the main and the plain leg to J3. **Where the route ends a level or more from the main** (T-8221), both legs go to
  the first level that way and meet there: the crossing leg ramps once, over or under the main, and stays at that level to
  J3. The route's ramp moves toward J onto the plain leg: it starts where the route is 12 m off the main, or where it was
  drawn if that is nearer, or past that where it clears other track, never ending later or with more flat crossings than
  drawn (`early_ramp`), at the length of `ramp_tries` with the fewest flat crossings, then the longest. Of a ramp of more levels only the
  first moves; the rest stays where it was drawn, past J3. Where that doesn't fit, or the route is laid as several pieces, the legs meet on the main's level and the
  route keeps its ramp as drawn. Into J3 the crossing leg runs along the route, 12 m from the plain leg
  before it, in an S of two equal curves (T-3117, T-3120). On a high-speed route both legs are
  one-way single high-speed track, the only single high-speed track there is (T-3170). Its
  ramps follow the track tool's grade rule (`ramp_for` at each aimed speed, capped at the track's
  speed cap, down to 160 m / 5% at 128 km/h and below; only if no aimed speed fits does it retry
  at 120 m / 6.7%) and set the least length:
  each needs the ramp plus 14.5 m level each side of the main and 20 m for the ramp to clear a curve
  (`ramp_room`, 194.5 m at 160 m, 154.5 m at the 120 m floor; 234.5 m at 160 km/h), and the J end also clears `RANK_D + shore`
  (214.5 m) so `derive_node` ranks the leg on the main's far side; a leg that stays on J3's level needs only the 14.5 m and
  the 20 m on that side. **Flyover speed** (the track bar's
  Advanced row, 80 km/h by default; T-3169): every curve of the leg, the jog and the S at J3 too, is
  at least the radius for that speed, or for the target max speed where that is lower (the route's
  own curves hold it to that), where the room allows; where it does not, the leg aims 20 km/h
  lower in turn, then as tight as it goes (5 m over the track's smallest radius: 30 m, 55 m on high-speed
  track), and is never under that. J3 is the first point 150 m or more out along the route (and past
  the S) where a leg fits at the speed aimed for (`J3_MIN`, steps of 10 m or the radius over 60),
  tried in turn: 12 m beside J3's tangent, then straight to the main at the angle that meets it,
  that crossing pushed further ahead and steeper while its curve wants more room (case A); straight
  to a crossing far enough ahead from 20 m or more past J3 (case B); or with its far side swung out
  at 20 to 50 degrees, for a crossing close to J (`LEGS`). The route at J3 may leave the main at
  anything from 80 degrees down to parallel with it (T-3188), J3 then 24 m or more off the main.
  Curves are as wide as their legs hold up to the target max speed's radius, and the
  ramps run through them (`geom::vertical`, T-1895). Measured on a route drawn as one curve at
  160 km/h: a 30-degree branch takes about 519 m of the main at 80 km/h (424 m as tight as it goes,
  1.45 km at 100), a 60-degree one 842 m at 80 (392 m tight; over 80 does not fit); a branch at 3 to
  12 degrees 477-889 m at 80 km/h. Which direction crosses comes from
  the running side: the move toward the branch crosses when the branch leaves on the side away from
  it. At J and J3 every move then merges or diverges, so no crossing resource is made, and each
  direction routes over its own leg (one-way track, below). Each leg is set one way and joins, at J and
  at J3, the track that runs its way (T-3137), so its run's own way is the one it is set to. The legs are ordinary track, priced as
  such; J3 is a junction and priced as one. The leg is drawn in the preview after a gap
  (`preview_route`), and undo takes the whole route. **No room:** the junction stays flat and the
  drawing tag says "No room for a flyover here" (`route_flyovers_flat`) when no candidate fits
  within 8 ramp tries across every speed (`RAMP_TRIES`): no J3 with a leg that fits within 3 km of
  J and before 50 m from the route's far end (or a station's platform less 40 m), J3 landing on a
  ramp or off the level the legs meet on or snapping away, the main ahead too short for the crossing (a
  station's platform, junction, crossover or track end within 40 m of it), no ramps that fit either
  way (including low over water), a move crossing another at J or J3, or the edit's checks failing
  with the leg (all judged per candidate, so a failed spot or shape tries the next). A route the checks refuse anyway gets no note; single, quad and
  tram routes and junctions on single track stay flat with none. Each end of a
  route that makes a junction gets its own flyover where it fits. The junction inspector's
  flyover flag stays as the fix for a junction already built: bought there
  ([ui-building.md](ui-building.md)), which gives its price and the waiting it saves per train at
  the demand level in force, paid at once on a constructed junction, else added to the blueprint,
  where it can be removed again.
- **Branching from a station** (T-1155, T-5173, T-6170, `branch_end` in `wasm/draw.rs`): a station's node takes
  no junction (`StationPorts`). A branch from a through station's node or inside its reach (including a plain
  joint there) moves to the nearest point clear of the branching tracks' platforms.
  The move follows the clicked track through its joins, including where the tracks
  split onto separate pieces. If the clicked track ends before the next station,
  the stroke continues from its loose end. Drawing back over a loose track at a joint with other pieces
  starts or ends the branch 5.1 m in along that track, subject to platform clearance.
  A platform needs 5 m (`PLAT_TURNOUT_CLEAR`), and a track without a platform keeps 1 m
  past the piece anchor. The new flat junction goes on the side the
  route's next point lies (for its end, the side its previous point lies), the branch leaving it
  away from the station. A plain joint within 8 m of that point takes the junction; a track end
  before it (a station's own piece of track ends 10 m past the platform) is carried on from. A click that
  names no single track (a station's marker) starts the branch at a junction between the platform's end and 8 m past that point. A
  station at the end of its track is extended from its node when the route heads out past that
  end (fewer tracks drawn off its end are some of its tracks carrying on one to one, the rest ending there, T-6115;
  a piece joining only loose tracks carries on at a terminal station's node or a plain joint inside its curve alike, T-6197;
  R59 allows a branch to start on the curve at the click).
  Drawn back toward its approach from either its node or its platform it branches past
  the track's own platform into a Y (T-4860, T-5173, T-6170).
  Refused only where another station's platform is in the way (`TrackPlatformBlock`: "A platform blocks this
  track."), and on a ramp as any split is. (Gap: a platform split over a fork still refuses a branch drawn from its
  marker over the fork, `PlatformRoom`.) The junction takes the track's level
  there and the branch ramps to the level selected. On an old two-pair quad only the pair clicked branches;
  high-speed track stays high speed on both halves. It is part of
  the route edit, so the ghost, the click, the real-network snap and the edit API agree, in one
  undo step.

#### Water, bridges and ramps

- **Ground track crosses up to 100 m of unbroken water** measured along the track, including across joints.
  Both water limits count through a junction only to the opposite side. A planned junction counts
  from its position on the host track, just as it will after Construct.
  The drawing counts gaps of one sample (12.5 m) or less as water. The mask misses some water at
  each bank, so 90 m counted stands for about 100 m drawn. Validation of laid track keeps the
  100 m limit plus two samples (25 m) because cutting an older crossing can shift the samples.
  A finished drawing is refused wherever it lies low over more than 90 m counted
  (`TrackApi::low_over_water`). A bridge with no room refuses nothing by itself.
  The whole crossing counts even when only part of it lies low. Street tram track has no such limit
  because the street has its own bridge. Off-street tram track, including street tram track reshaped
  or rebuilt as tram track, follows the same rule as rail.
  At ground level a station's middle must be dry on every kind of track. Its platforms must also
  stay clear of water of any length except on street tram track.
  Water adds 2.5 to ordinary double track's multiplier even at ground level (6.4). The mask is 25 m pixels in the city
  pack; water narrower than ~50 m (creeks, ditches, small ponds) is not in it, since a railway
  crosses those at grade (notes/T-030.md). A point counts as water where the 0/1 values of the four cells around it, weighted by closeness to
  their centres, add to 0.8 or more (`WATER_READ`, T-3553, which replaced T-3524's 12 m margin): the pixels
  reach up to ~15 m past the drawn coast, and this keeps track along a shore on land. A 50 m channel keeps a
  band about 35 m wide, which the sampling finds, and the raster's own edge repeats its last cell (it is not a
  shore). The world's coarse mask is read by its cell, without this. Outside every pack's mask the world's coarse mask
  decides (T-1285, zones.md 6): the sea and large lakes in cells of 1/60 degree, so open sea between
  zones is water like water inside them. Ground level means within half a level (4 m) of the
  ground, so the low end of a ramp counts too. Flat track at a fraction
  below a whole level also counts as low (so 0.4 and 0.6, and -0.4 and -0.6, count as low; a ramp's upper half
  passes as before), `geom::low_over_water` (T-4754).
- **A bridge by itself** (T-656, `track/bridge.rs`): a route drawn at level 0 (clicked corners and a snapped
  real route's included, T-667, T-727) is raised to level 1 over each crossing above the drawing limit. The ramp up (the route's length, "Levels": 200 m at 160, 400 m at 320, 750 m at 600) ends 14.5 m before the water and the ramp down starts 14.5 m after
  it, on straights and curves alike; at the first or last crossing, where the full ramp has no room and the end cannot stay up or be lifted, that ramp alone shortens to the room available down to the kind's floor, leaving the other ramps at full length (T-8158). Everything else stays level 0. Crossings less than two ramps and their shores apart (429 m with 200 m ramps) share
  one bridge, since the ramp down and the ramp up would not fit between them: it stays up over the land
  between, priced as any viaduct [T-2414]. The shape is unchanged and gets no corners: the ramps are stored
  beside it (`heights::Line`), and the route is cut into pieces as any other, with no joint on a ramp. An old
  two-pair quad bridges each pair on its own. One edit and one undo step; the preview (`preview_route`)
  and `add_route` share the code, so the ghost shows the bridge, its price and the elevation
  reached (`0 +1` in the tag). Another level is left as drawn.
  A new end (a free click, not track already there) over water of any length, or on land with no room for its
  ramp before the water, stays up at level 1, with no ramp on its side, so a segment may end or
  start mid-river or on an island with one ramp, or none; an old two-pair quad's express pair, sharing that
  end, must stay up there too [T-1269, T-2414]. A segment drawn at ground level from or to an end
  already at level 1 is bridged the same way: it stays up to the water, or comes down at once
  where there is room (400 m) to go up again before it [T-1269]. A segment from or to a dead end
  of blueprint track at ground level (no station; not on an old two-pair quad) with no room for its full ramp puts that
  end a level up in the same edit when the lifted piece passes the checks: the end's piece of track ramps up to it as close to it as fits,
  what that piece has up already staying up, so a bridge just before the end carries on to it
  (`raise_end`) [T-2414, T-8159]; if lifting fails the checks, the dead end stays at ground level and the drawn ramp shortens
  down to the kind's floor instead. With no room even at the floor (water within `floor` + 25 m of a station, a junction,
  track the segment branches off or built track at its start or end) the edit is refused, naming the end short of room where there is one:
  `BridgeNoRoomStation` "Not enough space for a bridge ramp between the station and the water",
  `BridgeNoRoomJunction` "... between the junction and the water", `BridgeNoRoomBuilt` "...
  between the built track and the water", else `BridgeNoRoom` "Not enough space for bridge ramps"
  (T-1852, T-2414)
- **Ramping over track** (T-1615, `wasm/bridges.rs` `shaped`, `bridge::over`): with the Build tab's
  ramp switch on (the default; `set_route_ramp`), a route that would cross other track flat (both
  at the route's level, the other not on a ramp, more than `SHARED_NODE_CLEAR` 25 m from the
  route's ends) goes a level over it, or under it from -1 down. It is the bridge above with the
  crossings as the stretches to clear (each a point, 14.5 m clear on either side), seen with the
  route's level as 0 and the way taken as up: the same ramps
  and sharing of one rise between crossings closer than two ramps and their shores.
  When the ends are one level apart, straight and curved routes change level once wherever one ramp
  clears the track and water, whichever way you draw them. Extra level changes you select while drawing stay.
  A crossing with a station
  within 400 m of it (any track's) is a stretch half that station's platform plus 10 m each way
  instead, so the bridge keeps a level stretch for a station of the new track there; `ramped` tries
  full length with that stretch, full length at the point, shorter ramps down to 200 m with that
  stretch, then down to the floor at the point (T-1708, T-8158). At level 0 going up the water
  is bridged in the same pass. With both ends on the same level, a new end with no room for the ramp back
  stays on the other level, as over water, except on street tram track. With ends one level apart on land,
  a straight or curved route keeps both levels, shortening the ramp or crossing flat if necessary.
  The route tries the preferred way, then the other, then a flat
  crossing as with the switch off: a way is skipped where the ramps have no room, where it would
  go away from the ground past +3 or -3 (+5 or -5 with the setting above on; track already further out may still
  ramp toward the ground), where it would make a flat crossing at the new level, or where the edit's checks
  fail (a ramp across other track, ground over water). An old two-pair quad's express pair ramps on its own the
  same way. The drawing tool sends the switch with each route (`ramp`); an edit API route
  without it crosses flat, a station placed on open ground never ramps, and saved track is never
  reshaped. The preview and the edit share the code. With the switch on, new junctions on double
  track are also laid as flyovers ("Flyovers" above).

#### Stations

- **Stations** are nodes on a route, platform length 60-400 m in 20 m steps, level and free of
  other nodes along it; curved platforms are fine. Through a station the platform is centred on
  the node; at a dead end it runs from the node along the track and trains stop at its middle
  (`service.rs`). At the end of a running line where blueprint track lies under the far part of an
  inside-a-piece platform, trains stand back so their front stays on built track (`service/build.rs`
  `end_short`, `net/stations.rs` `built_past`). Track drawn on from a dead-end station leaves the platform where it is: the
  station's node moves back to the platform's middle, keeping its id, and the new track starts
  from a plain node 2 m past the old end, so the platform clears it (T-1667,
  `end_station_shift`; where that split is refused the station centres on the old end as
  before). **Track removal** (`TrackApi::plan_removal`, T-5164) follows one unified per-track rule
  for node stations and mid-piece (anchor) stations, whether removing one track or all tracks:
  over the targeted stretch, any track with a platform keeps the platform plus a 4 m stub
  (`STATION_TRIM_MARGIN_M`), while any track without a platform goes straight through (matching
  cross-node track count across a staying `by_track` node station). Past a joint 1 m or more from the
  platform (`PLATFORM_CLEAR_M`) nothing is kept. Where every track goes, a ramp less than 1 m from the cut goes
  too: before the cut it moves onto the part removed, so what stays is level (`heights::off_cuts`, which
  `delete_stretches` asks as well). With only some of the tracks removed the ramp stays, and the cut is
  refused (`SplitRamp`). A removal is refused with
  `StationTrack` only when nothing would be removed; removing the station too takes all of it.
  Removing a selection (`TrackApi::delete_pick`, T-6441) also removes every platform standing on the
  removed track (and any station left with no platform, plus bus stations beside selected busways), in
  the same edit; the delete tool still stops at stations.
  The map draws it there, at its true length and bent as the track is, from
  zoom 14 ([ui-map.md](ui-map.md) "Stations"). Platform length caps train length (20 m cars).
  Platform tracks = the route's tracks, unless the station is a one-track station (below). Riders change between stations up to 300 m apart on foot,
  and platforms within 100 m of each other count as one station (demand-rules.md M98). Stations whose platforms
  come within 50 m form a station complex, which a click on a station selects as one (T-249) and
  the station ridership circles show as one (8, T-146, T-1449); the player can join any two stations up to 1 km
  apart into one complex by a **passage** and remove it (T-197, T-1281; saved with the network as
  `Network::links`; making one is outside the undo history, removing one is a free Ctrl+Z step; links from
  older saves are passages, never charged). The player can also take apart stations the distance rules join
  (T-4048, `Network::apart`, saved in a trailing `LAP1` block after `LBK1`, level 41; a Ctrl+Z step like a passage's removal): a pair
  kept apart is no complex by distance, no demand station at 100 m (not through a third station near both
  either) and no walk at 300 m; a passage, a building or a third station still joins it into one complex, and
  then it walks as any two of a complex. Removing a passage between stations the rule joins keeps them apart
  too. An edit that takes a pair out of joining range (a move) lets it go, inside the same edit. A station
  removed takes its passages and pairs with it, inside the same edit.
  Riders change between any two stations of a complex on foot, however far apart (demand-rules.md M103, T-161),
  through a passage along the straight line at 2 m/s. A bus stop takes no passage (its stops place themselves again with every edit); a bus station does, and there it saves the minute a change on foot without one takes (T-4079, demand-rules.md M110). A **station building** joins stations too
  (below).
- **Station templates** (T-3963, T-6316, notes/T-3963.md; `TrackApi::add_station_as`, `pick_plan` in `wasm/across.rs`): the
  station bar picks **Side platforms** (the default), **Island platform**, **Single platform** or **Side platforms on outer tracks** (remembered in the browser).
  On single and double track (each pair of an old two-pair quad) side platforms, outer and an island all put a platform on each track
  (T-4517 "an island is two edges"), told apart by their faces (below); side platforms on standalone two-way single track
  lay a **passing loop** in the same edit (T-3971, T-6574, notes/T-3971.md; `track/loops.rs`): the platform and
  `loop_run_out` (the shortest whole-metre stretch in which the kind's track parts one track spacing at its least
  radius: tram 21 m, rail 25 m, high speed 35 m) past each end become a piece of double track split from the single
  track, which joins both its tracks at each end by
  explicit track end ids and saved node pairs (T-4932, notes/T-4932.md; laid by `loop_link_ops`, and on load for old
  saves and pre-T-4932 loops still on `Auto`, and on double-to-single rebuild cuts), so
  the station is an ordinary one with a platform each way (several close together share one stretch of double). Each
  new loop end bends within that run-out at or above the kind's least radius (R89), keeping 4 m apart along the whole
  platform; loops laid before keep their run-out until their platform is lengthened. On
  constructed track the second track waits in the blueprint beside the first, which runs both ways with both platforms
  until Construct; the edit is priced as that track and a one-track station (a station on a loop, `loops::on_loop`, costs and pays upkeep as on one track; Anita 2026-11-30). A loop is a piece of
  double track no longer than the longest windows of its stations (`PLATFORM_MAX`), with single track beyond at least one
  end and nothing double or with a station at the other, so a shorter platform leaves it a loop. Loops and stub turns
  count tracks joined at either end (`Network::line_slots`). If none are joined, all count. Adding a loose track
  beside a connected one leaves the loop, its turns and its upkeep unchanged until that track is joined.
  A platform lengthened past its loop extends the loop into the adjacent two-way single pieces in the same edit, keeping `loop_run_out` past each end (T-4977, T-6574; charged with the platform on a constructed station, and refused as usual where the single track cannot be extended). The platform
  switch to both tracks on single track lays it too (`set_station_tracks`). A saved station with its loop only drawn (from
  before) has it laid on load at `loop_run_out`, free where the station is built (a blueprint station's second track waits in the blueprint with it;
  `TrackWorld::lay_old_loops`, after `pin_station_runs` too), its lines keeping their rates. All the pieces of such a
  station are doubled in one edit (`loop_edit`, the same as the station tool's), so its tracks don't meet in a point at the
  station. In a save a 0.4 build wrote (T-7350, `Network::legacy_04`), a station where double track becomes two-way single
  gets the second track on its single side too, and the new tracks bend only past the platform ends, except where the piece
  ends too soon after the platform for the run-out. Where a loop cannot be
  laid (a cut on a ramp, or a line that ran would break), the station stays on its one track and trains cannot pass there.
  An island on standalone single track (`lanes.len() == 1`, no parallel track and no other track the island rule below reaches) is refused (`IslandHere`); a single platform is the one-track station below.
  On standalone one-way single track every template places one platform (T-4675). For all track counts and parallel
  bundles (T-4774, T-5062, T-6316), `lane_window` picks `count` tracks side by side (`1` for Single, `2..=16` for Side and
  Island, `3..=16` for Outer, putting platforms on the window's first and last track only and matching Side on 1–2 tracks), centred on the pointer and kept inside the bundle, a track still in the blueprint counting as built (T-4849:
  its platform waits for Construct, is never laid onto a blueprint track by an edit, and is charged then). The pointer
  is read where it is, against the tracks as drawn there (base + end easing + smooth station spread, T-5034 / T-5168).
  Platforms are stored flat per track (T-5041) and keep their tracks through Construct, a longer platform and saves.
  A placement aligned within 12% of platform length (`STATION_MERGE_ALIGN`, T-5067), measured where the platform ends up
  (including after sliding against a loose track end, T-8479), with a station on its piece, on any
  track count (T-5034), snaps and appends platforms to it on the tracks it lacks (`join_op`), at its middle (a
  one-track station so becomes a two-way one), refused where it has them all (`PlatformsThere`); further offset stays a
  separate station (disjoint tracks of the same piece may overlap lengthwise, `check_anchor`). On a constructed station
  (T-5066) those added platforms land as blueprint (`face_blueprint`: planned sides in `face_plan`, with laid sides
  set equal to `face_plan` at once when taking their room moves no built track and left at 0 otherwise),
  undoable and free to place, drawn as blueprint boxes beside the built station (`station_planned_slots`), quoted and
  charged at Construct for the added tracks and any spread; trains on them wait for Construct too. The ghost previews the
  tracks along the platform, each with a chevron its way (`preview_station_pick`), snapped to the existing station's
  position while within the 12% merge window (`preview_boxes`): newly added platforms in blue and already-placed platforms
  joining the merged station in a lighter blue (T-5069), drawing one separate box per contiguous run of covered tracks on
  both the ghost and the placed station so uncovered middle tracks remain visible (T-5063). Tracks that part (a Y) get a
  box each, along the line the built station will use, with the island between two by the built stations' rule
  (`preview_island`, `island_between`) where the click puts both in one station (`leg_station`); a side platform joining a station across a gap as an island draws no island yet.
  **Across pieces** (T-4827, T-5062, T-6318, `wasm/across.rs`): the tracks side by side (`lanes_around`) include every
  live piece parallel there (within 0.1 in sine, level, rail or tram, busways aside, long enough for the platform; spreads
  also require the queried piece's own corridor to cover the span), chained outward across gaps up to 8.5 m between unrelated pieces. Parallel pieces in one bundle stay
  together however far the track drawn beside the station jogs around its platforms. A click's window (`lanes_at`) stays
  within the unbroken run of the clicked piece's family so one click lays platforms of one kind at that kind's length,
  while `beside_level` and spreads see every track side by side. The window runs left to right in the clicked piece's direction,
  its start read between the tracks' offsets as drawn (for Single template too). A window covering another piece puts
  one anchor on each covered piece, all
  stop nodes of one station, one edit. Each new platform joins the station beside its own track, else one that another
  track of the same click joins; if that station can't take platforms (built, or upgraded), the next one that can is
  used, and if none can, all new platforms form one new station with the same name. Legs beside two different stations
  join one each, with no island between them. A covered piece with a
  station aligned within 12% of platform length takes its platforms on the tracks it lacks; a window whose
  every track has a platform is refused (`PlatformsThere`). A window wholly on the clicked piece is placed on it as above; T-5034, T-5067:
  one aligned within 12% of platform length with a station on another piece of the tracks side by side, and none on its
  own, is placed level with that station's middle, a stop of it on the same rule (`beside_level`, `joining`), so a
  second click on any free tracks of a bundle joins the station there; further offset stays a separate station.
  **Joined island platforms and tapering wedges** (T-3979, T-5166, T-7878, notes/T-5166.md; `wasm/wedge.rs`): one geometry rule
  (`island_stretch`) governs both Y-junction auto-wedges and facing side-platform stations on separate tracks: same
  family and level (within 2 m), heading sin ≤ 0.7 (~45°), clear platform width ≥ 4 m and ≤ 30 m (track
  centres 8 m to ≤ 34 m), both platforms facing each other for at least two thirds of the shortest platform (40 m rail,
  about 13 m tram; T-7900: two 60 m platforms at an angle never share all 60 m), and no other same-level track between.
  Hovering **Island platform** between two tracks, joined in a Y or separate, auto-snaps a tapering wedge across both as
  one station. Within 2 m of a single track's centre line it looks both ways, further out on the pointer's side and then,
  with neither an island nor a gap too narrow there, on the other; on 2 or more tracks only past the outer track, on the
  pointer's side. Near a track end the platform slides back onto the track. A gap under 8 m refuses with
  `NoRoomToSpread`; a single track whose other track is over 34 m away (up to 60 m at the platform's middle) refuses
  with `IslandTooFar`. Placing
  a **Side**, **Outer** or **Single** station facing an existing non-lane station within that rule auto-joins it into one island
  platform (hover tag *"Joins {name} as an island platform"*; same `StationId` for an un-upgraded blueprint, same name
  for a built/upgraded station), keeping the placed position so overhangs stay ordinary side platforms. `Join to
  station` (`join_station`) also joins facing side-platform stations into an island even past 300 m centre distance.
  Neither tracks nor diverging legs shift for a joined island, while multi-track legs still spread internally. Derived
  island stretches render as a fused tapered/curved box and inner island platform in WebGL (`station_islands` 9-tuples)
  and give 0 fixed transfer minutes while keeping physical platform walking distance (`demand_islands`).
  **Copy layout** (T-3982, T-6316, `wasm/layout.rs`; the station panel's button): a station's template and track count read back, so the bar can place another like it: one platform is Single, two platforms with bare tracks between them both facing out are Outer with the span of tracks from one to the other, else Island where the leftmost covered track's platform has its edge toward the tracks beside it (across pieces too, through `lanes_around`), else Side platforms (stations from before faces included), the count the tracks with a platform. A station by its node's axis reads as Single for one platform, else Side platforms on 2.
- **Platforms take room** (T-3976, notes/T-3976.md; `Network::station_spread`, `net/spread.rs`): a platform the station tool
  places has a face, the side of its track its edge is on (`PlatformAt::On`'s `face`, kept against the fixed eastward axis
  so reversing or joining the piece keeps it, and preserved on surviving tracks whenever an anchor's platforms are re-laid
  by Add a track, Remove track, rebuild or one-track switches: T-4941, `Network::keep_faces`). The template sets the faces over its whole window: Side platforms face the
  window's two outer tracks out and pair the tracks between into islands from the left (an odd one left over facing right);
  Outer faces the window's first and last tracks out and leaves the tracks between bare (T-6316);
  Island pairs from the left, an odd last one facing out; Single faces the pointer's side of its track on 1-2 track pieces and inner tracks of 3+ track bundles, while outer tracks on 3+ track bundles face outward with zero spread (T-5254). A face between two
  tracks stands on a 6 m strip where the tracks can make room, or down to 4 m when 6 m fails with `NoRoomToSpread` (T-7878; two faces in one gap share it), and the tracks side by side there, whatever piece they are
  on, are pushed apart from the station's middle (between its outer platforms' tracks). Tracks already 8 m or more apart stay put, and a laid platform keeps the room it has on later edits. A strip at the middle pushes
  half each way. Moving outward, each gap needs 4 m plus its strip (6 m, or 4 m on retry; 0 short from 8 m up). Any spare room above 10 m absorbs the inner
  track's movement before the next track moves. Side-by-side faced stations
  on adjacent parallel pieces whose spans overlap and that face into gaps between tracks coordinate as one cluster (T-4941),
  so shared gaps take one strip and the cluster's spread is emitted and priced once. So an island on a double
  moves both tracks 3 m and side platforms on a quad's middle two move the outer two 6 m. A moved track is moved along the
  platforms, with an S at each end laid for its track's speed there (two equal curves, `geom::s_len`: about 147 m for
  3 m at 160 km/h). An S runs on through a plain joint where its track carries on slot to slot (T-4940, notes/T-4940.md:
  a drawn route is a piece per segment, so a curve is several pieces). New track off a station's curve starts on
  the drawn rail and stores its own shape. Where the new track already holds the shift, the station's curve stops
  at the joint. Later edits to that station ease only the new track's end onto the moved rail (R59), a branch's that is still
  planned too. Where such an edit moves a joint between two pieces of two or more tracks, their rails meet afterwards even if an
  older save has them apart, unless that would bend one too tightly (`ends.rs` `stale_ends`); nothing moves on load.
  You can draw track up or down straight from a station's end, or put a station right beside a ramp.
  The station's tracks come back together on the ramp or after it. Only the platforms have to be level.
  The S keeps 5 m (`SPREAD_CLEAR_M`, T-7878; 20 m on pre-`LSS1` loads) from a junction, another station's platform, or a ramp, and 20 m (`SPREAD_OPEN_CLEAR_M`) when deciding whether to close before a loose end or parting tracks. Where tracks part or continue as a narrower bundle
  before the full S and its margin fit, a bundle pushed evenly stays pushed to the joint and eases back over
  the room ahead, up to four times the full S length (R85). Other bundles follow the normal S through the joint.
  Before a hard obstacle the hold applies only if the full S still fits. Facing stations measure from the platforms
  so their pushes meet halfway when joined. Otherwise each uses at most one full S length.
  A loose outer track stays open if it ends alongside a held inner track.
  Drawing another track leaves an existing
  station push on a sibling track alone (R3). A platform edit works out the spread for both tracks again.
  Short of that room an S is shorter, laid for the speed its length allows (the highest that fits,
  up to the track's own, as a crossover's), down to the track kind's minimum-radius length (17 m for a 3 m push on rail), including an S that ends where its track branches; each end has its
  own, and inner tracks pushed the same way as an outer neighbour shorten their S to match so they never cross it (T-5088).
  Platform edits are refused (`NoRoomToSpread`) where a moved track would come within 4 m of or cross a neighbouring track at the same level
  (a track crossing the moved track flat is not one: the moved track crosses it, R87; a crossing at the platforms refuses
  with `PlatformCrossing`) along the platforms or either S (including a track laid at any spacing, another track family,
  a piece split inside the platform span, or a track moved
  by another nearby station's spread), or an S has less room than that. Platforms from before faces, and those `add_station` places, have none and take no room until a side is moved or added. Only unfaced stations marked on loading an older save offer the legacy redraw (`LLG1` keeps that offer across saves until redraw). Each station's spread is worked out and stored once when platforms are placed or edited by the player (`Station::spread`, saved in `LSS1` alongside `LFC1`; older saves without `LSS1` compute stored spreads once on load; T-5170), and an edit works out only the change from the stored spread around its middle so a track already clear stays put. Only player station/platform edits may recompute spreads or refuse with `NoRoomToSpread`: adding a track (Add a track, panel widen, passing tracks) copies the nearest old track's stored pushes onto the new track (`Network::pushes_for_tracks`, T-6554), deleting a track through a station drops only that track's pushes and leaves staying tracks and their gap in place, drawing track beside a side platform, branching, or placing crossovers never re-validates or shifts existing stations' spreads, and piece splits (`Op::Split`) and joins (`unjoin_near`) carry stored pushes along. A crossover or other single joined onto one track of a wider piece keeps its ends as stored. A station edit that moves that track eases the single's end onto it.
  A station pays for the tracks it moves over the platforms and both S (`spread_split`). On each piece, the
  longest moved track costs 0.6 of the double-track rate for its moved length. Each other moved track costs
  0.4 of that rate for its own moved length. Road crossings are paid once with the piece. An S extending past
  a joint uses each piece's rate for the part on that piece. Built value counts only the moved tracks already
  constructed. The quote is the difference between the completed spread and its built value, excluding
  switched-off blueprint pieces. Trains run moved tracks at the piece's length, held to each S's
  speed over it (`Network::track_limits`), so only trains on the moved tracks slow, and a line on one is timed again
  when its S changes. The map draws it from `TrackApi::spreads` (T-4828).
  **What an edge is for** (T-3977, notes/T-3977.md; `face_use`, `TrackApi::set_platform_edges`): each edge of a platform that has a
  face is for boarding and disembarking, boarding only or disembarking only (bits 2 to 5 of the face, save level 57). A
  track with an edge on each side is the Spanish solution (one platform record, one stop point), usually one side to board
  and the other to disembark; the second edge is a face like any other, so it makes a strip and spreads the tracks beside
  it, charged as above. The station panel's picture sets both (ui-inspectors.md "Station view"); a change of use alone costs nothing and is undoable even on a built station. Riders follow the edges as the panel shows them: nobody boards at a platform whose edges are all disembarking only, nobody disembarks where they are all boarding only, on top of the line's own stop setting (`face_only`, folded into `LineSvc::only`); where a run stands at two platforms for a stop (`Run::stands`, including `end_back`), riders may do whatever either platform allows. Platforms from before faces on a piece (except single-track passing loops) start on their drawn side in the picture (T-5024, notes/T-5024.md), so they can be dragged, have edges added/removed and uses set like new ones; a use-only change keeps laid sides at 0 (free, moves no track), and on a constructed station a side change holds its plan with laid sides at 0 so built track stays unmoved until Construct.
  **Held until Construct** (T-4829, notes/T-4829.md; `face_plan`): on a constructed station a change of which sides a platform's
  edges are on (an edge dragged across its track in the picture, added or taken away) moves built track, so it waits for
  Construct (her 11-29: "click construct to finalize and shift the tracks"): the face keeps the sides laid now, which trains run
  past and the map draws (an edge going away keeps no use), and holds the new sides in bits 6 and 7 (save level 59). The edit is undoable and costs nothing;
  setting the sides back as laid drops it. The station is in the blueprint meanwhile (Construct All, its own Construct button
  and the quote reach it), priced once per side-by-side group (`held_group`, with the first active held station carrying what
  the group adds over its partners' stored prices and never below its own laid price, whose tracks still in
  the blueprint, beside it, Construct no longer spreads), so Construct charges the spread it adds and taking a spread away
  charges and refunds nothing, whatever else the same Construct builds. The room check reads both. On a station still in the blueprint a change takes effect immediately unless it would move built track. In that case the platform sides wait for Construct. Whenever a held change moves track (on a built or unbuilt station), the map draws the planned curve in blueprint blue over the existing rails, and the station picture marks the held edges. A blueprint platform added to a constructed station whose room moves no built track has its sides laid at once and its room taken then, while still being built and charged at Construct.
- **One-track stations** (T-3332, notes/T-3332.md; `StationData::one`, `wasm/onetrack.rs`): a station's
  platform on one track only (a **one way station**; both tracks is a **two way station**), placed with the station
  bar's Single platform (T-3963) and switched in the station panel's platform picture (a platform block removed or a dashed box added, ui-inspectors.md "Station view"; T-3964). On double track (each pair of an old two-pair quad) the platform is on
  the track nearer the pointer, so it serves one way (on a piece with ways of its own, the way that track runs, T-4691): trains running that way stop, trains the other way
  run past on the other track (a **pass**: `Run::pass`, kept in every per-stop array, timed as the train
  goes by, no dwell; capacity gives the other track no platform). A line through it both ways stops the
  way it can; a line ending there, turning back there or a one-way loop must arrive on the platform's
  track, and a line every run of which passes it is refused (`OneTrackStop`). Removing or moving a station platform with stopping lines succeeds atomically: routable non-`ones` stops are reassigned, and unroutable stops are dropped or leave the line broken, undoably (T-5249). The half dots and chevrons
  show the way (`line_stop_ways`). Stored as the way along a fixed axis (`one_for_travel`: 1 eastward,
  north where the track runs due north-south, 2 the other way; save node flag bits 9-10, save level 18),
  not the physical side, so the running side picks the track and a running-side switch turns the way
  round to keep the platform on its track (listed after the switch). It is drawn as every one-platform station is: one
  box over its own track, wider on the platform's side, with a bulge there (ui-map.md "One-platform stations"). On two-way single track it is a
  stop where trains cannot pass: drawn as plain single track, and the single-track
  section runs on through it (6.2); on one-way single track it is the one platform that track's
  station naturally is (players, 2026-11-13). Placed only on track running through, the same tracks
  both sides, or at the end of single track (`OneTrackHere`; T-3411). Priced as a single-track station; switching a built one to both
  tracks pays the difference (the dashed box's hover says "Costs $X"), to one track is free with nothing back; a blueprint one switches free and
  undoes; a built station's switch plays the upgrade sound. A one-track station has no terminal, and has passing tracks only on one-way single track (elsewhere they go when it switches). Single
  track rebuilt double makes it an ordinary station; double rebuilt single keeps it one-track (no
  passing). Demand: a pass boards,
  alights and changes nobody (`span` -1 for that route node, demand-rules.md M128). A station of the
  same complex on the other way's track makes the pass a stop there instead (6.3
  "Per-direction stops").
- **Station buildings** (T-2217, `track/building.rs`, `wasm/buildings.rs`, `game/buildings.ts`;
  design notes/T-2208.md 3): an outline of 3 to 200 corners the player draws round stations. Its
  members are every station whose platform touches it, at any level, constructed or not: the
  platform's centre line (as the complexes see it) inside the outline or within 8 m of an edge
  (half a drawn box's width). Worked out again whenever stations or outlines change, never saved;
  a building joins its members into one complex as a passage would, at the plain change pace, and
  a change inside it counts 1 of its fixed 2 minutes, the walk whole, and a wait there counts as
  in a waiting room (T-2220, T-2276, demand-rules.md M106, M119).
  US$2,000 a m² of floor, paid at once, upkeep as a station upgrade's (0.2% of its price a day, shared evenly
  between its constructed members; an empty one's counts for the network only), counted in the built value; a new outline pays
  for the floor the old one did not cover and refunds nothing for floor given up; removing it
  refunds nothing. Not in the undo history (`Network::buildings`, saved in a trailing `BLD1` block
  after the ferries' block, save level 4, only when there are any, so a save without buildings is as before). Refused
  (`Building*` issues): fewer than 3 or more than 200 corners or two in one place
  (`BuildingCorners`), edges that cross (`BuildingEdgesCross`), two corners more than 1 km apart
  (`BuildingTooWide`), under 1,000 m² (`BuildingTooSmall`), more than 1 m² over another building
  (`BuildingOverlap`), no constructed station touching it (`BuildingNoStation`). Over water and
  other track is fine. A station removed leaves its building standing, empty. The clock worker's
  edit ops `addBuilding`, `reshapeBuilding`, `renameBuilding` and `removeBuilding` (T-2218) are
  handled as a passage is: the charge (`building_charge`) booked as construction that day and hour,
  in the region of the outline's middle; the `buildingQuote` query gives a drawn outline's floor,
  price, stations touching and refusal. The tool and panel: ui-inspectors.md "Station buildings".

#### Station upgrades

- **Station upgrades** (T-1281, `track/upgrades.rs`, notes/T-1281.md), bought from the station
  panel's row of icons like a flyover: into the blueprint with a blueprint station (built with
  it, in the quote as "Station upgrades"), paid at once on a constructed one; removing one is
  final and refunds nothing. Saved as bits 4 to 7 of the station's node flags (old readers ignore
  them, and drop bit 7, passing tracks), on `StationData::upgrades`, so undo, renames and platform
  changes keep them. Upkeep (T-3922, Anita 2026-11-21): each constructed upgrade, passage and station building pays
  `upgrades::UPKEEP_SHARE` (0.2%) of its price at today's prices a game day (twice a port's ratio and ground
  track's); a passage half at each end, a building evenly over its constructed members; counted with the station
  (its Upkeep row, its lines' shares, its region; a port's waiting room with the port). The buy buttons' hovers give
  it under the price ("Upkeep $5k per day").
  - **Terminal** (turnback sidings): a train turning at a line's end here is pooled over the platforms the line has
    lit there (R93) instead of holding one: 30 an hour a pair of tracks at the default turnaround, where without one it is 15 (6.2;
    T-3107, Anita 2026-11-10: a dead end and a through station turn alike, and "terminal = 30 trains an hour" is all a
    player needs). A train reversing partway keeps to one platform, terminal or not (6.2, T-4178). The
    map draws no sidings and no train past the platform (T-3053); it draws the box's two ends as thick dark bars
    reaching a little past its sides, like buffer stops (T-1416).
  - **Passing tracks** (T-2231, T-3972, T-4796; `track/passing.rs`, notes/T-3972.md): the button runs Add a track at the station
    on each running direction’s side. At any station on two or more tracks or on one-way single track (rail or off-street tram, up to 16 tracks; refused on two-way single track,
    a passing loop, a port, a bus station, a busway, street tram or a station joined across pieces), Add a track cuts the
    track past each platform end by the longest of the turnback distance (`loops::run_out`), the stored curve's reach
    plus `SPREAD_CLEAR_M` + 1 m and the distance needed to part by one track pitch (80 m for 4 m spacing)
    or around an outward-facing platform. Passing tracks cross plain joints and crossovers and seek that full distance
    beyond the last of them. At a loose end they run to the end without needing room to merge. Within the platform's
    clearance (`platform_clear`) they follow it across every joint, each beside the same track and running
    the same way throughout. The edit is refused where a track starts or ends beside the platform on a side
    getting a new track or the new tracks would meet head-on. Past that clearance, a branch or change in
    track count, kind or compatible sides within reach ends the passing tracks on
    that side alone, joined to the line, even below the turnback distance. Where several pieces meet across the end, a
    crossover counted, they join before it, which takes 25 m of regular track to bend in 4 m and 39 m to bend in 10 m
    from beside side platforms (21 and 33 m of tram track; `Network::may_stop`). Without that room they
    end at the last crossover or plain joint that has it. With none, nothing is laid: `TrackApi::passing_cost` gives
    `Infinity` and the button is greyed. When a platform, slope at the cut or short last piece
    blocks the extension, that side tries the longer of the turnback and curve requirements. Around outward-facing
    platforms the search keeps the longest cut that fits in whole meters down to that minimum. Cuts keep 1 m
    clear of other platforms except at the minimum, where only overlap matters. If the minimum fails, the
    passing tracks can end at the last plain joint at least `RUN_OUT_M` past the platform. The button
    lays one more track each way outside the outermost track running that way, with a platform on each (facing the old
    one where that faces out, else away; none where the station has no faces), meeting the tracks beyond by `Auto`'s
    rule. On constructed track the new tracks wait in the blueprint for Construct, priced as track and platforms
    (`TrackApi::passing_cost`). Nothing is marked: overtakes read the tracks the lines take. A slower train's stop is a
    passing point only where it arrives on another track from the faster train (`capacity::stretches`, `overtake::plan`,
    T-7185): where the runs part onto tracks of one piece, or hand-drawn separate passing sidings and two-piece quad
    detours up to 8 segments / 5 km where the slower run stops inside and rejoins the same track (T-4858). A move that
    lands farther across a node than the straightest one costs the router 1e-8 s, so where routes tie, trains keep the
    straight track (a save from before this routes each rail line that takes a passing stretch's side track without
    stopping there again once on load). A passing track has another track the same way beside it, parting before and meeting
    after, up to 4 nodes each way (`Network::passes_beside`). A change to built track or station platforms sorts the running lines there in each direction.
    Changing a running line's stops, platform choices, route or train type, or bringing a line into service, sorts the
    built passing stations along both runs. Planning never sorts. Cutting a piece or joining two is no change of track. If a new line runs as soon as it is drawn, the same edit can move an earlier line's
    stop and Ctrl+Z puts it back. If the new line needs its own crossovers, the earlier stop moves only when
    those crossovers are constructed. Construct clears undo, so Ctrl+Z cannot reverse that move.
    Where all lines end, nothing overtakes
    and the platforms stay as drawn. Elsewhere a lone stop takes the passing track.
    Where speeds differ, slower lines move to the passing track first. Then the fastest takes the platform nearest that
    track which no slower line still uses (its trains turn there, it has no way out over the passing track, or a pin, a
    platform list or a waypoint holds it), or the passing track where there is none. A list with the passing track in it
    holds no platform. Slower lines that made room for a fastest line go back in if it stays out, and make none where it
    can't move. Lines ending here rank last, and lines
    running through rank ahead of those stopping. Next come fewest stops per km on the way out (within 10% counts
    as equal), then Fast trains. Equal lines keep their platforms if all tie. Only automatic stops without a platform
    list can move. Each run must pass the same stations in order and change length by at most 100 m (`same_way`).
    The first search holds every platform. If it fails, a second search may meet only some targets, provided
    every stop without a target stays in place (`outer_plat_ops`). A waypoint that keeps
    one stop on its track leaves the other stops free to move. An edit or hover sorts only the stations it changed: on a
    line it routes again, those where the line calls or runs through otherwise than before. Where a line left (deleted, shortened, routed
    elsewhere, stopped by an edit) or runs at another pace, it sorts only if other lines are the fastest now, or the fastest
    waits outside and may have room (`passing_stations_touched`). A line that doesn't run doesn't count. Older saves sort all built passing stations once
    on load, after restoring Terminal platform lists (T-7193).
    The map's `trainGuard` keys occupancy by track so trains on separate tracks of the same piece pass freely. Old saves' `PASSING` bit is
    cleared on load and laid free as real track where it fits, keeping the original cuts to preserve routes
    (`TrackWorld::lay_old_passing`). The save update card names stations that lost their passing tracks.
    A tram stop has the
    terminal too (T-3574, Anita 2026-11-17), at the tram kind's level table instead of rail's (the terminal US$37.5M
    off street at grade, US$7.5M on a street; a tram stop with a terminal turns 30 an hour, without one 15); park and
    ride is a smaller lot at a tram stop (`TRAM_PARK_RIDE_COST`, US$5M, T-4344).
  - **Park and ride**: a ride to or from the station costs 10 perceived minutes less ([demand-rules.md](demand-rules.md) "Mode choice",
    `kernel::ride_fixed`); a P after the station's name. Drawn as a car park beside the complex (below).
  - **Waiting room**: a wait for a train there counts at 0.8 of its minutes in route and mode
    choice (`kernel::wait_factor`, [demand-rules.md](demand-rules.md) "Mode choice"). Drawn on one box of the
    complex as an annex as deep as the box is wide, with that platform's waiting riders (its fuller
    side) filling it from the middle out.
  - **Shared by a complex** (T-1528, notes/T-1528.md): each stays a bit on each station, which is
    all demand reads. The complex view builds park and ride or the waiting room at every station
    of the complex in one edit, at one station's price each; a station joining the complex later
    has none until the player builds it there, one leaving takes its own, and a complex split in
    two leaves each part the stations it had. However many of a complex's stations have one, it
    is drawn once.
  - **How they are drawn** (`map/facilityPlace.ts`, placed in the clock worker): from zoom 14.
    The waiting room joins one box's side at its middle, one outline and one white round box and
    annex: of the stations with one and both sides of each, the spot with the fewest other
    platforms, tracks, car parks and the name label's patch nearby, else outside the platform's
    bend; a station with one platform (a one way station, a single-track station with no passing loop) has it on
    the platform's side, joined to its bar (T-3540). The car park is a lot of its own outside the boxes (`map/parkingLots.ts`), drawn under
    the track and stations, true to size: a 6 m aisle with a row of 2.5 by 5 m spaces either side
    (a bay, 16 m), one bay for each station with park and ride up to three, as long as the
    longest such platform within 80-300 m, rounded to whole spaces, along a platform of the
    complex. Its spot is the first found, nearest first (near edge 20, 30, 42, 56 or 72 m from the
    platform's centre line, past a box drawn at zoom 14; along that platform's middle, then a
    quarter and a half of it either way; each platform of the complex, those with park and ride
    first; the side away from the name label first) that comes within 18 m of no platform's centre
    line, 6 m of no track and 4 m of no waiting room or other lot, and misses the label's patch
    (below the complex for an east-west platform, to its right otherwise, as the names are
    placed); failing that one bay, then 0.6 of the length (at least 60 m); failing all, the spot
    with the least in the way. The surface and its lines are a little off the land's colour
    (`lot`, `lotLine` in shadeTable.ts); the spaces' lines fade in once they are 2.5-4.5 px
    apart (about zoom 16). Its hover names park and ride, the station and how many stations
    share it, and a click selects that station's complex. A terminal's hover is on its buffer
    stop: a dark bar only at the end of its platform where the track ends (a station with one
    track leaving it, flag 512, T-1527); a terminal with track on both sides has none. Station
    flags 32 (the room drawn on this box), 64 (its side), 128 (park and ride), 256 and 512.
  - **Passage**: the link above, priced US$10M plus US$90M a km of the straight line between the
    two stations (`upgrades::passage_price`); paid at once between constructed stations, else
    built and paid with the second of them (`Network::passages`, quote row "Passages").

#### Train length

- **Train length** (T-733, `TrackApi::set_line_cars`, `build_line` in `service.rs`): each line
  stores its cars, 0 for the most its shortest platform fits; a new line starts at the length last
  set on any line in the game (5 cars until one is set, `NEW_LINE_CARS`, so a crowded line is the player's cue to
  lengthen it, Anita T-2271; the save keeps it, `newCars` in its header, and a save from before T-1094 starts at 5 too) [T-1094]; headways the player made the default in the schedule window ([ui-panels.md](ui-panels.md#schedule-panel), `newHeadway` in the header) apply separately to each mode [T-3543, T-8212]. Train, Metro and Intercity are choices on a single mode and share its default; a set length
  runs as set, at most that cap and its type's longest train (`max_cars`; 12 for metro), which never changes the setting either,
  so a line switched to metro and back runs its old length again [T-7984]. A platform later shortened below it caps the trains while the
  setting stays, so lengthening the platform brings the set length back. Riders a train holds
  (160 a car at its rated load, 100%, and 240 at crush, 150%, T-2186), the cars the fleet needs and the running cost (US$4 a train-km plus US$2.50 a car-km) follow the cars
  run. One undoable edit, buying any cars it needs as other fleet growth does (6.4).

### 6.2 Capacity and junctions

**The graph.** Nodes (end, junction, station; the kind follows from how many edge ends meet
there) and edges (one alignment between two nodes: its corners with radius, its ramps, and its track
count). **Flat crossings are not nodes**: where two edges cross at the same level (two edges of an imported real network, `EdgeData.sep`, or crossovers on them, never make one, T-1751), the crossing is
kept only where their drawn rails meet. Each rail intersection confirms the nearest eligible
centre-line intersection along the lower-numbered edge. Both must be at least 25 m from a
shared node and less than a full level apart. A flat crossing within 1 m of a platform is refused whichever is laid second (`PlatformCrossing` for a platform, `TrackPlatformBlock` for track); an older save's stays and does not block other edits. A flat crossing costs money and loads capacity,
but splits nothing, so dragging a PI
across track never rewrites the graph or line paths. Track a full level (8 m) or more apart passes
freely; nearer than that the crossing is refused (`Crossing`, "One track is still on its ramp where they cross."). A refusal is at a ramp: one passing track less than a level from it, two tracks at one level within
1 m of a ramp's foot, or (T-4754, flat track at other fifths) flat track under a full level from other track it crosses (`Network::find_crossings`, `CrossKind::Bad`) [T-2226]. The one
crossing left to its junction instead is a branch's over the track it leaves, on one level there and at each rail (`junctions_own`). **Tracks** (T-3137,
T-3444 stage 3a1, `compile.rs`): an edge stays one piece to place, price and delete. It holds its
tracks as records (T-4031, `tracks.rs`): 1 to 16, each with a key naming it in the piece (kept by a split, a join
of pieces and an undo), a way (single track's the player's or its run's, 6.1; a bundle's either all by the running
side, A B A B from the right, or all its own), its partner, and at each end its join (**auto**, which meets what the
node's pairs name; or **loose**, a track end that connects to nothing across its node: no move through the node starts or ends on
it, while the node's turn moves stay; or **linked** by hand, T-4067: its moves across the node are only to the track
ends its node pairs it with; one with no pair connects to nothing). **Connections** (T-4826): each track end has an
id of its own (`TrackRec::end`, never reused) and a node holds pairs of them (`Network::node_conns`, set by `Op::Conns`,
saved from body level 8, `net/conns.rs`): a move between two ends across a node exists only where
the node holds the pair. Every edit stores the pairs of the track it lays (R9, `lay_joins`), an older save has its
joins stored on load (`settle_old_joins`), invariant I6 reports an end left unstored, and a pasted piece takes fresh
ids with its node's pairs.
**Drawing** (`end_join`, R66) chooses the rails at each end from the clicked points before fitting the curve.
The curve aims halfway between the outermost joined rails in the chosen row. The preview rings and saved
pairs use that same choice. `pair_route_ends` resolves the track ids after a trial cut, so it can find both
halves even when the route cuts the same piece twice. The game saves pairs at a split (its
halves carry on slot to slot), at a node of two piece ends or more, and where a single picks one track of a double's
end. Onto a 2+ piece across, each drawn track pairs with the single nearest track across by position, ways aside (Edit
stops places crossovers); onto a single track across, each drawn track pairs with it if it carries a train either way. The drawn tracks sit toward the
side the route leaves to (a single's join side), as far as the tracks across reach, so a double leaving 4 tracks
to the left joins the two left ones; of two equally
near, the one toward that side, else nearer the running side. When a 2+ track route splits a wider piece with a picked
adjacent window (R66, T-6189, `pick_window`), `nearest_pairs` pairs those rails one to one in lateral order for any spacing.
**At a picked end** (`Network::clicked_ends`, `end_pick`), clearance, the preview and the connections use the same
left-to-right selection. At a joined track, the selection stays on its piece if it fits and extends to neighbouring
pieces across the node if it needs more ends. A loose track takes only adjacent loose ends, including those on
other pieces. The second slot breaks ties, then the direction of the bend, then the running side.
Extra tracks fan onto the nearest selected end.
A plain extension using every track of the only piece keeps its ordinary joins.
**Without a pick**, at a tangent X each drawn track pairs per piece across. When the tracks across several
pieces add up to the drawn count, they pair as one row if there are at least three tracks or the two rails
lie at least half a track spacing apart (2 m). Two singles sharing a point still each take both tracks of a double.
Into a single wider piece,
`Network::bundle_pick` prefers adjacent free tracks near the middle, breaking ties toward the stroke or the running side.
For explicit pairs, `bundle_ends` links each drawn track (`Join::Link`) in order so they never cross, and
a picked loose end stops being loose. Picked tracks are always side by side and keep the route one piece, one curve from the middle of its start tracks to the middle of its end tracks ("On the track's line", T-7617).
A crossover's single, which lies on the track it is linked onto, is no target. **From a narrower end without an explicit selection** (T-4993,
`Network::bundle_widen`): a route of 3 or more tracks drawn from a node where the one piece across has fewer (including
a dead-end station's shifted stub) carries that piece's active tracks on left to right into the drawn tracks nearest
their middle (ties toward the side the route leaves to, else the running side), and pairs each remaining drawn track
with the nearest same-way track across (both ways for a two-way track), written as node pairs (`Join::Auto`). So 4
tracks from a double's end come out A A B B (B B A A in right-hand running) with no flat crossing. A drawn piece of 2+ tracks meeting a piece of the same count across pairs 1-to-1 in lateral `pos` order (`nearest_pairs`, T-6111). A body level 7 link becomes ids and a pair on load. **Partners** follow one rule whenever tracks are laid or ways change
(T-4033): a two-way track is its own, pairs still running opposite ways are kept, a pair left running one way loses
them, and the unpaired one-way tracks pair in slot order, each with the nearest unpaired track before it running the
other way (A B A B pairs 0-1 and 2-3, A A B B 1-2 and 0-3, A B B A 0-1 and 2-3; A B A leaves one unpaired, its
lines' returns routed). A line's path names a track by its key (T-4033), and routing runs over track ends. At a
plain joint (two pieces end to end), tracks can fan into one track even when both pieces have the same number
of tracks. Joins stay in order across the node whatever ways the tracks run. Every joint stores its track-end ids
and pairs when track is laid. Edits and `mend_one` use `lay_joins` to store each new pair with its ramp.
Each new pair between multi-track pieces is stored with the ramp it needs to meet within `LEAD_M` (0.5 m).
If a rail cannot reach a second partner, only the pair it meets is kept.
At the end of `lay_joins`, each end still without a pair, hand-linked ones included, takes the nearest rail across a touched node that meets it
within `LEAD_M`, joined or not, clearing `Join::Loose` to `Auto` (`Network::meet_pairs`), skipping loose ends laid by
the same edit and pairs `off_track_in` would refuse.
On load or paste below `STORED_JOINS_LEVEL`, `settle_old_joins` stores Auto joins and keeps only saved pairs
when matching leftover ends whose rails do not meet. Deleting or adding a track changes no other track's joins
and never shifts or merges placed tracks. A new track laid
beside placed tracks first joins a new track of the same edit following the same paired neighbour across the
joint. Only after these pairs are made across the whole node can remaining tracks join a free rail across
within `LEAD_M` or a lone non-branch single. Passing tracks take the joins of the track
beside them, crossovers aside; with more than one piece across they need room to bend onto it, or the edit is refused
(an old save's stay loose). Before a fan they merge on the approach where there is room to cut, so the fork
keeps its width. Legacy passing stations use Auto until the batch is complete. Load keeps one-to-one hand links,
crossover hosts included. A save below `MEETING_JOINS_LEVEL` then has each join between two pieces of 2+ tracks
whose rails end over `LEAD_M` apart eased once onto the rail it joins, the end with more room moving
(`meet_old_joins`): placed rails move without an edit, a known gap against Track 1 that Anita took for old saves
(a-2026-12-16-14). Below `MET_PAIRS_LEVEL`, load then adds any missing pairs found by `meet_pairs` once without moving
rails or rerouting lines (`Network::pair_met_ends`).
Between multi-track pieces of different widths, a fresh cut on both sides pairs
aligned rails one to one. A new narrower piece takes only the matching tracks of a placed wider piece, and any of its tracks already drawn meeting the new rails. A new wider
piece can fan into a narrower piece. Storing a join creates no turning place. A stub turn through a single uses a
crossover, a direction-compatible fork or a passing loop end, including a built loop beside blueprint tracks and the
loop approach on the single-track side of a through station. Widening a single at a junction also keeps its fan
when both pieces now have the same number of tracks. Where counts differ and the wider piece carries on, the
narrower branch meets its tracks one to one in order.
A station on a track end or a joint is stored on its home piece
(`Where::End`, T-5481): the piece ending there with the most tracks (the lowest id on a tie), picked once, when it is
placed, when its track is drawn back after it had none, or when it is pasted, and never picked again (`TrackRemap::home`,
T-5861). Its pieces may differ in count: a train on the other piece stops at the platform of the home track its stored
link leads to (`home_track`; at a count change the one running away from the node first), and no link means no
platform for it. Only a station with no track goes by its node's axis, and an older save's node station by slot or by
axis goes onto its home piece as it loads. A station whose platforms name their tracks (T-4035: on its home piece, or
on a piece's tracks for a station off the track, an anchor) may have a piece there running two tracks one way, and a
track with no platform there runs past it: a line stopping there from that track is refused, as at a one-track station. A station is a record with an id of its own (`StationId`, T-4043) and one or more stop nodes;
lines, links, demand rows, platform ids and the app still name it by a stop node, a field set through one stop node is
every one's, and a station left with none is freed. Join to station (T-3964, `join_station`) puts every stop node of
one station into another within the change walk (300 m between stop nodes, `WAY_WALK_M`), both built or both
blueprints, neither a port nor a bus station (and not combining a terminal with a one-track stop node); it takes the
other's name, fare and the rest they share, unions their upgrades across every stop node (T-5273: free and undoable for
blueprints or matching upgrades; paid at once for the newly applied upgrades when both are built), and lets go any pair
of them the player separated (T-4048). Make a separate station
(`separate_station`) gives one stop node a station of its own, named as before; nothing is refused, as lines keep
their stops. Upkeep and prices stay per stop node, each with its own platforms. An edit of a shared field through
one stop node goes to every stop node and is priced at each (quote and charge alike): Construct, switching a blueprint
off, an upgrade (refused if any stop node is one-track and it is a terminal); one stop node going to
one track is refused while the station has a terminal (`OneTrackJoined`), and separating two stop
nodes of one station keeps nothing apart; the app's complexes take a station's
stop nodes as linked (`station_stop_joins`). The save lists the stop nodes after a station's first in `LSJ1`. A stop node holds any number of platform edges, each on one
track with an id of its own (`PlatformId`, T-4517, not saved): either a flat list of per-track platforms (`StationData::at`, `PlatformPlace::Track`, T-5041; any past the first two saved in `LPX1`), or for a station with no track by its node's axis (`PlatformPlace::Axis`, where `one` says which of the two exist; an older save's node station goes onto its home piece as it loads). A one-track station is a single platform (for by-track stations `station_one` is derived from that track's way). An anchor is a node with no ports at its platforms' middle, where the compile cuts every
track of its piece (`derived.rs`). The station tool places one inside a piece (`add_station` kind 2, `STATION_KIND` in
clockEdits.ts), and a station on open ground is one on
its own new piece (`add_free_station`): at the node a split would make, platforms on every track of single or double
track, on three or more the two outer ones, a one-track station's on the track nearer the point, with every line over
the piece written in parts at the new cut in the same edit. A split of its piece moves the anchors past it to the far
half and renumbers the parts; a join carries them onto the joined piece at the same place; an edit that lays the
piece again (a drag, a level) keeps each anchor's middle by chainage and moves its node there; surviving platforms stay
on their tracks (including a one-track anchor's platform through Add a track and Construct, T-5041, where its derived
way follows its track), and platforms are laid with `anchor_at` (each on a track running its way, the running side's
where that does, else the nearest that does; T-4691) when two stand on one built track of more (a passing loop
spreading onto two tracks), a multi-platform station is reduced to one usable track (staying a passing place with both
platforms on the remaining track, matching node stations), or no platform's track survives; Add a track, Construct and
a way change plan their lines with the platforms moved so (the edit's own line pass, T-5417). Such a relay keeps the
push of every track the station already had. A track the edit adds is set beside its kept neighbour with
the room its platforms will need, in the blueprint too (R3). Removing one makes the
two parts either side one again on every line over the piece, and removing a piece removes its anchors. Dragged
alone, an anchor slides along its piece to the nearest point, never past another station on it nor nearer the
piece's ends than a platform may come; a constructed one stays. An edit that would leave a platform off its piece's
tracks is refused (`PlatformOffTrack`). A path entry names a **part** of its track (T-4037): part k is the stretch
between the k-th and next cut along the piece, the same on every track of it, and part 0 is the whole track on a
piece nothing cuts; a run maps each entry to the one derived edge it names, and an entry's nodes are its part's, so
an anchor is a node of every path through it and stops are matched on a path's own nodes. At a cut a train runs
straight on into the next part of its track, or, at a stop there, turns back onto the same part on any track of the
piece running the other way, as at a station node; it never turns back at a cut it only passes, and the side it
arrives on is its direction along the piece. `TrackRemap` (`world/remap.rs`) writes a path in parts at a new cut and takes one away, as it carries every path, platform, waypoint and stop across a split or a join, hands a station on a deleted piece to the piece in line, and gives a station on track with no home piece one, renaming its lines' stops there. The app is sent a path's parts run in a row as one entry. An old save's station node that joins two pieces
becomes an anchor on the joined piece as the save loads (`TrackWorld::merge_old_stations`, `legacy::station_merge_within`):
the pieces join as `unjoin_near` joins them, only where the joined length is within 1 mm of the two pieces', the node
keeps its id (so the fare zone, links, kept stops and every other record keyed by it stay) and every line over the
pieces, and the return it keeps, is written in parts. A node stays a node at a track end (on its home piece) or a junction, beside unlike
pieces (another bundle, tracks, way, limit or built state, a piece or track in the blueprint, ways of their own), where the joint must stay a corner, where the joined piece's upkeep rate (its dearest structure) would not be the two pieces', within a platform of
another station, on single track with a passing loop, at a station with a platform past its two, and where a line turns back, closes its loop, has a one-way stop
the player set, or would break from the merge (keeping only the stations on that line as nodes); neighbours join in rounds. Only the save decides: water, terrain and roads are not read, so a save converts the same whatever has loaded (T-8536), and the joined piece is priced on the ground in force. Every line keeps the rates by slot it was loaded with. Saves at level 47 or lower (`save::OLD_NODE_STATIONS`) are merged. A real network's start loads at its pack's header level like any save (0 if absent). Its stations are already merged when the pack is built or re-saved (`realsave`, T-3965), with no water or terrain read, so the game prices its joined pieces again on load, and its lines' turnbacks are laid as a player's line-add lays them when built (`realsave`, T-6451). Each hop after a line's
first leaves by the moves and turns of the track it arrived on. The compile gives each track an id of its own, kept while the piece lives and across an undo:
single track one track on the centre line or at its base offset (T-4727, "On the track's line"; both ways, or one way as
its way says, 6.1 "Track settings"), double track two tracks 2 m either side, each carrying one direction by the running
side (keeping right, the right track looking from a to b carries a to b; keeping left, the left
one, T-3297). `(edge, direction)` is the segment in SPEC 2.1's keyframes; on double track the
direction names the track, and a track section's capacity is keyed by the track. At a node, every
edge end leaves along the node's heading or its reverse. That heading, the node's **axis**, is the mean line of where
all its ends leave, pointed east (northward where it runs due north-south, as `one_for_travel`), so which piece is
numbered first never turns it (T-5600, `derive_node`); the ends leaving along it are its side 1. A station stored on
its home piece (`Where::End`) instead points that axis line the way its home piece runs, so no reshape turns it
(T-5481, T-5861). Everything that goes
"by its node's axis" (a stop's side at a node, and an older save's saved slots on load) is stored against
it; a save from before (level 75 or lower) read the lowest-numbered end's way out, and is turned once on load at each
station where the two point opposite ways (`home_saved`). In rank order on each side, piece ends
share a place while every track on a new end stays at least 2 m from every track in the group at the
node and their rails do not intersect within the first 200 m of each piece from the node.
Ends sharing a place use their drawn offsets, including profiles and linked ends, before station pushes.
A piece end alone keeps its stored offsets so tracks easing onto the same point stay in order.
The next group starts 4 m beyond the previous group's outermost track. A crossover or tail merge
takes no place in that order and lies on its linked track across the node. These places join tracks and pick the
straightest way on. **What crosses goes by the ends' order, worked out for each two pieces on a side by themselves**
(`NodeTracks::beside`, nodes of 3 or more pieces). Where they start apart (no rail of one within 2 m of a rail of the
other), each two tracks lie as they start, swapped once for each place their rails cross within 200 m. Where they share a
start, the places above decide, except where one piece is shorter than 200 m and rails of the two that start 0.5 m or more
apart cross: then the whole piece lies on the side it crosses to. Coming together at a node both pieces end at is no
crossing, and rails lying on each other leave it to the places. A crossover's end lies on its linked track here too. The node's **moves**, compiled on
every edit with its ports, say which track ends a train arriving on each track may leave by: any
on the other side running the way the move needs. Routing, a line's check, the badge, junction
capacity and the train guard all read them. Each track has a **partner**, the track a return run
uses: on double track the edge's other track, on two-way single track itself, on one-way single
track none (stage 3a2). Apart from the moves, the compile
makes the node's **turn moves**: at a station, from every track bringing trains in to every track
taking them out on the same side; at a bare track end, from each track to its partner. A line's
path turns back (arrives and leaves on the same side) only by a turn move, and only at a station it stops
at or at a track end, a station there or not (T-797, T-3595, 6.3); a turn crosses nothing and
holds a turn place as before. In a **junction**, two moves conflict
when their paths cross at the same level (their tracks' drawn order swaps between the two
sides, `Network::moves_cross`); merges and diverges do not, as track capacity counts them. A plain double-track Y has one
crossing pair. Single track joined to the double's track beside it and running that track's way
crosses nothing; one running both ways (a branch to a terminus) or joined to the far track crosses
the other direction's track, as a real single-lead junction does. Running both ways, it reaches
both tracks whichever it is joined to (its track sits at its own place), and the map draws that link
as a short crossover from the sim's leads (ui-map.md "Single-lead crossovers", T-3161, T-3955). One-way single track that no
train can use (pieces pointing into each other, or away from each other, so a node's table has no
move out of one or into another) is badged on the map (`Network::node_unusable`, T-3164). A **flyover** removes it: real one-way legs that send the crossing move over the main
(T-3092, 6.1 "Flyovers"), or the junction inspector's flying flag, for its price (6.4). The map's
flat-junction badge marks a junction only where two moves in its table could cross
(`capacity::junction_crosses`, T-3103), and on built track only where two moves that lines run do cross
(`capacity::conflict_nodes`, T-3745: a line's own two directions count; a line going straight
through without taking the branch, or two lines merging or diverging, do not), since a junction
with no crossing pair run holds nothing. A **flat crossing** makes every move on one
route conflict with every move on the other, and holds one resource per track and direction of each route
(T-4875: the tracks of a piece of 3 or more tracks hold a crossing alone, as the same tracks drawn as separate
pieces do; the other route's trains all load each of them); one with no train on its other route (blueprint, or
constructed track no line runs on) holds nothing, and so does one in a period where a line on either side has no trains (T-3894:
no load, delay or limit on the lines across it; the idle line itself is still held to what the other's trains leave). A junction's
crossing moves are the same. A **tram or a bus on a busway** runs on sight and gives way to a train
or monorail at a flat crossing (T-3032). Monorail yields to no one. Where rail and monorail cross,
each counts against the other's capacity. Where a tram or bus gives way, only its route has a
crossing resource. Each tram or bus pass takes 45 s, each train pass 120 s and each monorail
pass 150 s. For example, a tram crossing rail has room for `(3600 - 120 x trains an hour) / 45`
trams an hour. Tram passes never count against the train's capacity, delay or warnings.
On the map a train never waits for a tram there and a tram waits for any train due over the
crossing while it would be. A node where only two edge ends carry running
lines is plain track for capacity: a branch no train uses yet does not cut the section through it
(T-1805).

#### Resources and utilisation

**Resources and utilisation.** Everything shared has an occupancy `s` per train, and per period
`rho = sum(trains per hour x s) / 3600` from the scheduled frequencies:

- track section (a run with the same set of lines, on through a junction where the same trains come in
  and go on, as where double track parts into a track each way and meets again: no queue starts
  there), per direction and per pass (a line that comes over the same track again the same way loads it
  each time, T-7557, and a section ends where the number of passes changes; one that carries on past a
  passing station is one pass, and an edit on either side of the station's passing tracks, or on them, builds both sides
  again, as a load does, T-8289, `hot_passing_ends`): `s = 70 s + v / 0.6 m/s²`
  (v the top speed reached on it), so at most 41 trains/h at 40 km/h, 34 at 80, 29 at 120, 25 at
  160, 16 at 320 (T-517). Tram track (both kinds) holds 60 s + v / 0.6 (41 an hour at the street
  tram's 60 km/h), its platform dwell + 60 s (40 an hour at the 30 s dwell), its own crossings
  and junction moves 45 s (T-3125, Anita 2026-11-10)
- single-track section between passing points (every station with two tracks, T-3332; T-3971: held from the stop of
  the loop station at each end, as while loops were only drawn, `loop_reach`: where the run's entry next to the section is
  directed track from a station within its platform's reach, `loop_run_out` and `CUT_ROOM_M` of the joint): run time + 120 s (`SINGLE_TRACK_MARGIN_S`, T-3112, halved by T-4662), each pass on its own unless the train is off the section no longer than that margin (T-7557), counting both directions (a line with one train, on track no other line uses, has no train to keep the margin from and takes the run time alone; T-3201): a headway each way of
  about 6 minutes over 1 km, 8 over 2 km, 10 over 5 km, 16 over 10 km; single track that every
  running train uses one way (whatever its set way: her 12-10), or set one way, or one way by its
  run's joins (6.1) takes the track-section rule above, per direction (T-3094, T-3137)
- platform track: each train holds the platform track it arrives on, dwell + 60 s per stopping train, 40 s per passing
  one, turnaround + 60 s for a short-turn ending at a through station (15 an hour at the default 3 minutes). A
  single-track platform shares both directions. A one-track station on double track (T-3332) has the
  platform on its one track; trains on the other track hold nothing there.
  A train held for a platform it does not stop at (or a junction move at a station) waits with its front 20 m short of the platform's near end (`LineSvc::platform_span`, T-5801).
- turning at a station (T-3107, Anita 2026-11-10: a dead end and a through station are the same to
  the game; no player text mentions a dead end): a train turning back there or reversing partway
  holds one place for max(turnaround + 60 s, 240 s), pooled over the places it can stand on
  (`upgrades::pooled_turn_s`). E7's whole-station pool (`capacity::turn_places`) is 1 at a one-track
  station, every platform track at a **terminal**, and half the platform tracks elsewhere (15 an hour
  per place at the default 3 minutes, 30 an hour across a terminal's pair at 3 minutes and at 2; never
  counted quicker than 240 s, so no turnaround setting beats 30). Each turn carries its own platform
  set (E30, T-7000/T-7005): a run end takes its arrival platform track from `LineSvc::ends` (`Network::end_turn`),
  plus, at a terminal, the other platforms in the end stop's list (`RunStop::lit`, T-7911) that trains have a way in to
  and a way out of. Clicks on the platforms set the list (R93); without one it uses its own alone. A new end, and an automatic one whose station gets a terminal, is given its list by the game ("Platform picks"); a partway reversal stands on its arrival platform track alone.
  `Network::turn_ways` finds the ways (T-7911): from the platform outward on the side trains arrive, over the
  fewest crossovers, then the shortest, to where the track meets the line's own run in and its run out, up to 450 m
  or as far as the crossover the line itself turns over. A crossover the player placed counts like any other.
  `build_nodes` builds one turning resource for the whole station (always, over every turning train at
  `turn_places`) plus one turning resource per distinct smaller platform set a turn uses, sized by that
  set and pooling every turn whose set is a subset of it, plus one per group of overlapping sets for all their
  platforms together (turns on {1,2} and on {2,3} share three). Thus picked ends, terminals missing a scissors
  leg, non-terminal quad ends, and 3+-track terminal pairs each count the platforms their trains actually
  use, while E7's whole-station pool still caps all turns together (T-6542; turning delay is deduplicated
  per `(line, run, node, position)` in `holds_with` and `line_delays_at`, and `turn_limits` collapses
  turning resources at one station). Each platform track on a multi-track station adds its own place to
  the pool (see `docs/track-rules.md` E7 for Terminal throat turn legs). Everything a turn takes at its
  station lives in these Turning resources, owned by the turning lines only: its short throat stub's
  return leg is excluded from track sections (`throat::turn_holds`), and the turn holds no platform
  resource of its own. **Turning on another line's platform track** (T-5800): where another line has a
  platform hold (stopping or passing) on a platform track in the turn's platform set, the turn adds
  `CROSS_TURN_S` (25 s) once per turn after pooling (so a terminal's second place does not halve it:
  13.6 an hour plain, 24.8 with a terminal; a partway reversal pays half each way, once per round trip).
  Through trains do not load the turn and are never limited by it. Turning on a track of its own (a bay,
  pocket or stub no through line uses) pays nothing extra. A track end with
  no station has one place. Unused blueprint extensions add no active platform capacity. A station's
  turning is wire kind 3, so the hint is "build a terminal" without one and "turn some trains at another station"
  with one. Where all trains turn beyond the station, on no more platforms than are counted, it is kind 16, with the second hint always, since a terminal
  gives them nothing; at a track end it is kind 15, worded "Trains reverse here." with no hint (T-7671, T-7725).
  **Why an end uses one platform** (T-7766): `Network::end_turn` gives one reason (`EndWhy`) where the end has a second
  platform, the first that holds: trains turn past the station, no Terminal (never on a tram stop), a crossover to a
  platform in its list is missing. At a Terminal, a missing leg of its crossover that has no
  spot (`Network::leg_has_room`) reads as no room to fit a crossover, also where trains turn past the station because
  they reverse before they are back at it. A turning resource on one platform carries the reason its turns share. The
  turning dot, the platform buttons' hover (no Terminal), the Terminal's hover and the full-turning advice all read it (`game/endWhy.ts`),
  and the notice for building a Terminal adds the no-room sentence. Before the click, the Terminal hover gives the
  same warning from a dry run of the build. **Build at ends** previews both ends together and names each affected
  station. The hover and the notice stay silent where a line ending there has no reason.
  **A reversal partway turns on its arrival platform track** (T-4178, Anita 2026-11-24; T-7005): a line
  holds a place no longer a round trip than one turn, so a reversal, turned by each direction, counts
  half a turn each way (15 an hour at 3 minutes, even at a terminal). No track section joins across the
  turn; the stretch a switchback runs out and back over carries each train twice each way, so at 160 km/h it
  takes 12.5 an hour, fewer than the turn's 15. A line's own trains at the turn and on that stretch are one
  stream (Delay, below), with no wait until it is full, as at its end. The map's reversal icon shows only where the turn limits its line (`Capacity::turn_limits`,
  docs/ui-map.md "Reversal icons").
- a loop line (T-798): a circle's first stop is a stop on the way around (dwell + 60 s on its arrival
  platform, the move from its last path entry into its first a junction move, sections joined across
  it); the hold there to the headway is not counted. A balloon's first stop turns as any
  line's end. The loop itself is plain track, so a balloon has no turnback limit (about 34 an hour
  at 80 km/h). A loop that one-way track takes round only one way runs one way (6.3 "One way by its
  track", T-3835), so no station on it turns trains.
- junction move, with the moves it crosses; flat crossing, all moves: 120 s (45 s for a tram's own
  passes, and a tram's crossing of a train route loads only that tram's resource, above)

#### Delay and slower trains

**Delay per train** (seconds), Kingman's queueing formula with a small variability term because
trains are timetabled:

    mix = 1 - sum over (line, direction) streams of (share of trains)²   (a line on two-way single track, at a turn or on double track: one stream, T-4178)
    W   = 0.2 x mix x s x rho / (1 - rho)        rho <= 0.9; straight-line continuation above
        + 1800 x (1 - 1/rho)                     when rho > 1 (the queue builds for an hour)

One line alone has no queueing delay (its trains are evenly spaced) until it is over capacity. On
two-way single track that holds for both its directions together: they are taken as timetabled to meet, the
margin being the meeting, so a line alone there waits for nothing and the trains past what the stretch
carries are held at the ends, as at a terminal (T-3526, Anita 2026-11-17). The lie: a real pair of
trains also waits at the meeting station whenever the round trip is not a whole number of headways
(two trains on 5 km of single track in a 15 km line: about 3 minutes a round trip); the game counts
the running trains' round trip without it and holds part of a train instead, so trains an hour are
right and ride times a little short. Different lines on one stretch still queue. A
90 s junction shared by two equal lines: 27 s at 75%, 81 s at 90%, ~3 min at 100%, ~7 min at 110%.

**Behind slower trains** (T-1924, notes/T-1900.md N1; Anita 2026-11-02). A faster line on a stretch
of track it shares with a slower one in the same direction catches it up and follows it, unless the
slower one stops at a station where it can be passed inside the stretch (below). A shared stretch is a run of path entries both
lines take one after the other (same edge, same direction), cut where either turns back or they part (a parting onto
another track of the same piece, part and way carries the stretch on only where the slower run stops there and comes
back onto the faster run's track, T-3972).
Lines on different tracks of a multi-track piece share no track section, so an express on its own track keeps
its speed. Over the stretch the slower line takes `D` longer than the faster one from their free
profiles (leaving the entry; the faster one reaching the exit, the slower one leaving it, or reaching
it where either run ends there), with headway `H` and the spacing a train behind it keeps `s` (the
section occupancy above at its top speed there). **Timetabled together** (T-2419, notes/T-2413.md):
behind one slower line and no other, the timetable sends each faster train out as late as it can,
`s` before the next slower train, at the headways the two keep (`overtake::pattern_tph`). That one
closes the gap `H - 2s` to the slower train ahead before it catches it, so it loses
`max(0, D + 2s - H)`; where the faster line runs more often, each of a slower headway's faster trains
leaves a faster headway `h` earlier than the next and loses `h` more, the last one in the headway
counting by its share so the loss runs smoothly with the rates (`capacity::follow_best`). So a fast
line catches a slow one only when it gains more than the gap: 180 km of high-speed track with
ordinary trains at all seven stations every 30 min and high-speed ones at three every 30 min, the
high-speed train loses 11.7 min of the 36.9 it would gain; every 10 min each, 31.7 min (each besides
the queue on the shared track, a minute or two). Two lines that
differ by less than 30 s (`FOLLOW_TIMED_MIN_S`) are one pattern. **Behind several slower lines** on one
stretch, where no phase suits them all, the faster train meets them at a random place in their
headway, so its loss on average is `D - (H - s)/2` when `D >= H - s`, else `D² / 2(H - s)`; slower
lines are taken together from the slowest: for each, the loss behind those at least as slow with
their trains summed; the largest counts (`capacity::follow_loss`). A high-speed train behind
ordinary trains on high-speed track counts the same way. Stretches of one direction with different slower lines that
overlap are one resource (`ResKind::Follow`, wire kind 11, `build_follow`), with no utilisation, so
no map dot, and it neither fills nor caps track. The loss is a hold like the others, so it is in round
trips, trains needed, average speed and demand. It is run off as slower running over the whole
stretch (T-2018): one speed cap from the stretch's start to its end, the same in every hop there,
bisected so the run takes exactly the loss longer (`profile::Hold::span`); the train never stands
between stops for it. A loss too big even at 0.5 m/s (`FOLLOW_CRAWL_MIN_V`) waits its rest at the
stop before the stretch. Behind the one slower line it is timetabled with, the drawn timetable times
each faster train behind the slower train ahead of it (T-3346 stage 2, `timing::follow_one`): a train
that never comes within `s` of it loses nothing; one that would runs slower from the node before the
first place it would, losing just enough to keep `s` at every node of the stretch (and stands at the
stretch's start if it reaches it too close), in at most 255 versions per slot as for waits at passing
stations below; the averaged loss stays the figure. A train loses at most the averaged loss plus its
stand at the far end less 60 s (`timing::TURN_MIN_S`), so it still takes its next departure (the fleet
is sized on the averaged loss); past that it is held behind the slower train by the display guard.
On t1965's track (8 km, a station a km, one train each): own losses 6-154 s a run against 35
averaged. Elsewhere the faster train closes on the one ahead
while that one stands at its stations and is held behind it by the display guard ([ui-map.md](ui-map.md)
"Never through the train ahead"), so it trails it. Worked example (20 km, a station every
km, 10 locals an hour, 6 expresses from the second station to the end, double track,
`express_behind_local_takes_about_its_time`): the local takes 33.4 min one way, the express 8.0 min
free and 29.5 min behind it. An express and a local on one double track every 3 minutes each, as
New York's 7 runs (16 km, a station every 800 m, the express at every fourth,
`seven_express_and_local_on_one_double_track`): the express loses more than all of its 16.7 minute
gain behind the local, and the track is 142% full. A line's following losses are built again whenever any edge it runs over is (the
slower line's path and stops change its `D`), and solved again when a line on them is rescheduled.

**Waiting for faster trains** (T-2231, `track/overtake.rs`, notes/T-2228.md 5). Where the slower run
stops at a station with passing tracks strictly inside the stretch (a passing point), the timetable
makes it wait there instead. A line never passes the station where it ends, wherever its trains turn back
(`Network::ends_at`). Per demand level, from the two
lines' headways and free profiles, train by train over one cycle of departures (the shortest whole
number of the slower headway that is a whole number of the faster one, at most 12 of them and 2 hours,
else 2 hours), among the trains before and after it that could meet them (T-4590: within what one run gains on the
other by some point, the holds and the longer headway; within the slower run's whole stretch and two headways where the
two lines' trains need 90% of each hour at `s`). The headways are those the timetable runs to (T-2245,
`overtake::pattern_tph`): a line keeping a headway the player set is timetabled at it, as its trains
run it (or up to 0.5% over it, 6.3 "Headway mode"), so two lines set to 10 minutes meet at the same
stations every trip; other lines at their rates. At every place either run stops, each train keeps `s` behind the one ahead (only
`PASS_CLEAR_S`, 60 s, behind a slower train stepping aside at a passing point); at each passing point
a slower train waits for every faster train that would otherwise come within `s` of it before its next
passing point, leaving 60 s after the last of them passes and late enough to be `s` behind it at the
next place either run stops (T-2245), unless the wait would pass its own headway minus its platform clearance
(`(dwell + 30 s).max(PASS_CLEAR_S)`, T-4858, so tight rush-hour headways still overtake without blocking the next
slower train) or one faster headway plus that lead (T-3238: the next faster train would catch it
just the same, and a wait growing with its own headway left a line with fewer trains than such waits
no rate its fleet could run); the faster one then follows it. A headway over 4 hours is timetabled as
4 hours (`HEADWAY_MAX_S`), so a rate near zero cannot make the sweep's trains unbounded. The faster line's trains are placed at the one of
24 offsets a faster headway that gives the least waiting, loss and time the slower trains are held
behind faster ones an hour (`Plan::outcome`; time held behind is not charged, and is nil at the best
offset on the test line). Averaged over the cycle, the slower line's wait at each passing point is a
hold at that stop (`stop_holds`; `ResKind::Wait`, wire kind 13, `Resource::node` the station, one per
faster run and passing point, with no utilisation, so no map dot, and it neither fills nor caps
track), and the faster line's remaining loss is its following loss (kind 11) for that slower line;
behind several slower lines the largest loss counts, as above. The departures placement (6.3) puts
the faster line's trains where the offset costs least, read for both directions (T-3929: a count or
headway line's return run leaves where its round trip leaves it, so the two directions of a pair can't
both be at the best), and never, where another offset allows, where the slower train that waits
longest would miss its next departure. These averages are the figures: round
trips, trains needed and demand. **The drawn timetable is worked out train by train** (T-3346 stage 2,
`track/timing.rs`): once an edit has settled and the departures are placed (redone only for the lines joined by such waits to what the edit moved, T-4132;
a rail line the edit looked at counts as moved only where its rebuilt service, a setting its trains run by, or track it runs over
changed, so a new color or name moves no train, T-7738), each slower train's waits
come from the faster trains as they really run (both lines' placed departures, each direction at the
phase it gets, `overtake::train_waits`, which takes the two lines' departures as lists), by the same
rule and caps, so a local waits for exactly the expresses that would catch it and leaves 60 s after
the last of them (sooner where its line is short of time: the floor below). Before the first passing point there is nowhere to step aside: a faster train that
would get there less than 10 s after the slower one it caught on the way (`timing::LEAD_IN_CLEAR_S`) is
timed behind it to there, standing at the stretch's start or running slower, no more than its stand at
the far end allows (`timing::lead_in`, T-3929; T-4858: across multiple slower lines sharing a trunk), and the slower
train's waits read it as it runs. Past the last passing point (`timing::tail_follow`, T-4858), faster trains catching a
slower train on the rest of the shared stretch are likewise timed behind it to the stretch's end, keeping any `lead_in`
holds. A run keeps at most 255 versions of its timetable per slot (`timing::MAX_VARS`; waits
rounded up to whole 2 s, and past 255 the two versions, of any, that add the least waiting merge into
one whose waits cover both, T-3931). A merged version can wait longer at a station than one of its
trains needs and leave just in front of the next faster train, so a train runs one only where it then
meets no faster train at a station its own waits do not (`overtake::conflicts`; at its own, only where
the wait it needs is past its cap), and a merge every train of may run is taken first. Each weekday departure names its version by its place in the day, its stretch
and its number in it (`Run::pattern`, into `Trip::var`; the renderer, boarding, the chart, the board and
the train's stops read the trip's). Weekends of a line's own run the slot's timetable (the versions
were worked out against weekday trains). A train whose own version runs longer than the slot's stands
less at its last stop, down to 60 s (`timing::TURN_MIN_S`), so it still takes its next departure.
**Round trips on the trains' own waits** (T-3931, Anita 2026-11-21; count lines T-7192, Anita 2026-12-20; unified T-7202): on a headway
line or an eligible count line (sharing no merge with another line, not on a daily timetable, not mixed across period
counts, and with enough trains for the whole gaps needed, `k0 + k1 < N`), where some
train's own version still reaches an end too late for the departure the slot's train takes there (at
10/30 one local in three waits about 6 min for its express, more than any split of the spare time
covers), every train of that run and slot stands whole gaps more at that end, as many as the latest
train misses by (stored once per line, slot and end in `Network::line_end_k`, converted to seconds at the slot's weekday
rate by `LineSvc::gaps_s`, over the reference weekday; a departure whose
next is in another stretch of the day is left out, as the fleet changes there anyway, and so is a moved
train, which fits its move into its own stand or runs the slot's timetable (the floor below), so its own waits never
change the line's stand, round trip or fleet, T-5536, though the longer wait a move gives a neighboring train can add a
gap; a run and slot whose every departure is moved has none to size it on and
stands none, and its moved trains go through the per-train floor below). A whole gap
moves no departure, so the waits stand: `LineSvc::round_trip_at` adds `k * gap` (on a headway slot, where
the settle buys the trains: at 10/30, 11 trains to 12, and at an express phase where both directions miss, a gap at each
end; or `base / (N - k)` on an eligible count slot, solved once as `base * N / (N - k)`, where the rate falls). For both
kinds `line_end_k` is part of the timetable: searched once (`timing::search_end_k`: from `[0, 0]` upward for count slots,
and after `tail_follow` on the timed variants for headway slots) when an edit touches the line or a line sharing its
passing stations or a merge, saved in `LEK1`, restored on undo/redo/rollback (`LineRates::end_k`), and read unchanged on
load (a save below `save::END_GAPS_LEVEL` searches once on its first load). When a search moves `line_end_k`,
`TrackWorld::retime` resolves those lines, settles their `sharing_closure` and weekends once, and times once more; weekend
trains stand the same seconds as weekday trains (`Network::weekday_tph`). A count line's search starts from the round trip and
rate its stored wait made, so searching again can give another wait. Letting count lines that share a merge have this wait would
need the search to start with none stored first (clear it, settle, then search, in `retime_with`). **The floor**: on a count line sharing a merge, on a daily timetable, mixed across period counts, or with too few trains for the whole gaps needed
(`timing::has_end_wait` false), where the waits would make one slower train miss its next departure, all the line's trains of that
direction and slot give up the gap behind each faster train, never the pass: they leave 1 s after the last of them (`LATE_LEAD_S`, T-8089),
closer than the spacing further on, and one misses its trip only if it is late even so. All of them, since a late one alone would overtake
the trains ahead on its own line. There, a run whose trains on their own versions would on average stand less than that at their last
stop (the round trip is sized on the averages, and the trains run at another phase than the plan's
best, as the two directions of a pair can) keeps the slot's timetable for that slot, as before; so
does a pair of lines only one of which runs its own weekends. On any line, a moved train, one whose next departure is
moved, or one timed to wait for or follow a train the player moved, whose own version leaves it less than that at its last stop
before the departure it really takes next (without counting stand a move adds, matching `hand_over`'s unmoved pairing)
runs the slot's timetable alone (T-4546, T-8028; `LineSvc::stand_left`, the same test as a move's range). A train no
move touches keeps its own version. The one exception is a train beside a moved one, on a headway line, that the
end-wait search of the same pass is sure to add a gap for (more gaps needed than are stored): the new wait has the line
timed once more, which checks it again. Every moved train is checked,
one moved earlier too, as `line_end_k` is sized without its own waits. `line_end_k` is in `timing::cluster_key`, so the second timing pass after a search
times the moved trains on it. The lie (DECISIONS 2026-11-19): riders
choose, and fleets are sized, on the averages, so in a direction whose phase is not the plan's best the
figures can differ from the drawn trains by the difference in waits. When the headways are multiples
of each other every slower trip waits at the same stations.
Worked example (180 km of high-speed track, stations every 30 km, high-speed locals at all seven and
expresses at three, passing tracks at the five between, `passing_tracks_let_the_express_by`): free,
49.3 and 38.6 min one way; every 10 minutes each, the express loses 8 s to overtakes (9.3 min
behind the local without them; 3 min with locals every 30) and the local waits 117 s and 277 s at two stations, 7.7 min more in
all; locals every 30 minutes, the express loses nothing and the local 7.1 min. Both still pay the
queue on track two lines share (about a minute at 12 trains an hour). The same with both lines
keeping a 10 minute headway (`passing_tracks_on_headway_lines`): the same waits, 12 locals and 9
expresses.

#### Capacity limits in the clock worker

**No resource carries more trains than its capacity** (T-517): `rho` stops at 100% on every one.
**Full track is first come, first served** (T-7517). A line keeps the trains an hour it ran just before the edit, and only
the room left goes to what an edit asks past that (`Capacity::fill` with the rates of before, `FirstCome`). So a new line, one
given more trains or one rerouted onto full track takes nothing from the lines there, and what a line stops running is free for the next edit
that asks. Nothing extra is saved: the saved rates are each line's place, and a load sets every line to what it runs (weekends too:
`stale_weekend_lines`). A save with no settled rates starts every line level.
- **Room that shrinks** (a track edit that lowers a limit, exact daily trains added there, a save made when the track carried more) cuts every line
  on it by the same percent. A line cut further somewhere else leaves the rest of its share to the others. After the cut, what a line got is
  its place, so the last train of a line set by count, which may wait, takes nothing from the others.
- **Lines that start in one edit** (constructed together, or put on headways or counts together) share what is left by the
  same percent of what they ask. A headway line asks for its headway, even where its whole trains run up to 0.5% slower, so two
  set to the same headway get the same one (a period whose hours several rows share asks for what its trains run).
- **A line whose stops, waypoints, route or run times the edit changed** gets the room left before any line gets more, up to what it
  ran. Several share it by the same percent. One whose track was only split under it has not moved.
- **A stop clicked off and straight back on** (or on and off, or a waypoint added and taken out) takes the first click back, as a new undo
  step: the line's route and every line's trains are as they were before it (`TrackWorld::click_undone`). After any edit in between, or a change of the Auto-build crossovers setting, it is an edit like any other. On an exact line a click changes only its own stop.
- **Exact daily timetables** are never cut.
- Track 99.99% full (`FULL_RHO`) has no room.

**The boxes hold what runs.** After the settle, each row of a line the edit set, and of one it cut below what it ran, is set to what the
full track gives it (`TrackWorld::snap_once`): its headway to the one it runs, rounded up to 5 s (1 s under a minute), its trains to the whole
trains that takes. The last of those may wait at the ends for part of its round trip. A row that ran no trains gets its first
only where there is room for one every 4 hours. A row that ran keeps at least one, however slow, on a load too. A row over several slots takes its fullest, so it keeps one headway all through. The weekends do the same on
their own rates. A line not on full track keeps what is set, and so does a blueprint until it is constructed. Changing how a line is set (counts or
headways) buys and sells no train.

**A row the game lowers keeps the number it had** (`Network::line_lost`, saved in `LWT1`), and so does a weekend percent, which
a cut turns into numbers set by hand. Nothing goes up by itself: the player puts it back with a button
([ui-inspectors.md](ui-inspectors.md) "Schedule and trains"). A second cut keeps the first number. The row forgets it when the player sets
another number or it runs the old one again; the whole line does on a switch between headways and counts, another number of rows, or
exact timetables. Undo and redo bring it back with the row's number, and undoing a deletion with the line. A number a row was only
asked for and never ran isn't kept, except a new line's: a copy cut on full track keeps the headway it asked for.

A count level held this way counts as settled, so an edit elsewhere leaves it to the bit, except past full on single track only that
line runs over: only its own rate can do that (a lone train's, which keeps no margin, when a second comes), so it is
cut to the stretch (T-3526). Nor is a line the edit changed that ran nothing at that level before, or one still under what it
ran: it steps with the lines already filling the track until its rate moves less than 0.01 trains an hour
a round (T-3482). The settle's trial step, which finds how round trips answer to 1% more trains, starts every line level.
Every settle, weekdays or weekends, starts by cutting the lines on over-full track to what it carries by the same rule
(T-7499, `TrackWorld::cut_to_capacity`), before a headway line's trains are
counted: the queue of over-full track would lengthen its round trip and give it trains that can't run.

**Settled in the clock worker before demand runs.** Whole-line train allocations derive their
frequencies from capacity-adjusted round trips with a bounded, damped solve on edits (T-104).
Delays and derived frequencies feed back until settled, with at most 80 iterations and continuous
delays on resources used by count schedules. Each level settles on its own (levels share no
capacity): a level whose fleets already match their counts within 0.0001 trains is not stepped,
so its rates and run times stay the same to the bit (T-415). On an edit, a line within 0.0001
trains of its fleet is left as it is while the rest of its level steps (T-1787: on shared track
each line moved re-times its neighbours), and only the lines the edit changed and those that share
track with them, directly or through others, are read or stepped at all: the rest keep their rates, run
times to the bit (T-1863, T-7313; `TrackWorld::settle_scope`, every line on a load). Sharing counts as it was before the edit too, so removing a line (one with no
trains among them) steps the lines it shared track with (T-3646). An undo or redo is not settled: it puts
back every rate, train count and departure the edit moved, to the bit, and the services those lines
run, so it lands where the edit started (or ended) rather than wherever a settle from the edited state would
go. A bus or ferry line shares no track, so it is stepped exactly when its own
counts or headways change (T-3704). On edits the step's 1% probe reads each round trip's rise
from the capacity solve alone, as the change in the line's hold delays, so the run profiles are
worked out once a round. Below capacity the lines probe upward together so their changes in
load cannot cancel each other. A line over its fleet on full track probes downward because
only a lower rate can show how quickly its trip shortens. The same fill limits the probe and
the step. If it leaves a line short of its fleet at most 0.01% of growth, the line steps
straight to its fleet's rate and the fill shares the track.
A save carries the settled rates to the bit, so a load
without repairs settles from them with an edit's settle and changes nothing. A load that repairs
lines settles once, after the last repair, from the saved counts and rates. A save without rates (older ones, or
one changed to another frame) settles in full, every line of an unsettled level stepped. A line a save loads at a frequency
rather than trains takes the whole trains that frequency needs first (architecture.md 11).
The underlying capacity pass is incremental: an edit
rebuilds only the resources around the edges, nodes and lines it touched and re-solves those and
the ones a rescheduled line uses, with the same result as rebuilding everything (T-050; timings
in notes/T-050.md). Each delay is baked into the line's run-time profile per demand level as a hold
at the resource's entry: a slower approach when the delay is shorter than what braking to a stop
and starting again there would cost, otherwise a stop in front of it. So trains visibly crawl or
queue at a tangle. Exception (T-7106): a delay on a directed double-track section out of a turning
line end that would otherwise stand at the run's first stop is run off as slower running over that
section (from clear of the platform to the section's end, as a following loss), so a train holds
its turning place only for its stand there.

**Shown** on the map as a round dot on every resource at 75% and up, for the demand period in
force (T-3542: its slot's); nothing shows below 75%. It is a gauge (T-1893; before it a clock face whose hand was the
wait): a white disc with a ring whose colour runs from yellow at 75% through orange at 90% to red
at 100%, red when over 100% or full with some line's trains waiting for room (overloaded). Inside,
a three quarter dial and a needle at the utilisation (full scale at 100%, so lower right when full
or over). No number on the dot (T-1772); the wait is in the hover. Hovering it shows three lines: what it is and its
utilisation ("shared track at 81% of capacity", ">100%" when over), its trains an hour against the
most it takes ("20/25 trains per hour"), and the wait per train in the period in force ("Slows
trains by 1m21s in the morning peak", at midday, in the evening peak, in the evening, at night; no line without a wait). Each resource has a kind the app words by
(`Capacity::wire_kind`, `game/capacityKinds.ts`, the hover's word in brackets): track, single track,
platform, turning (kinds 3, 15 and 16, the pooled turn of 6.2, worded "Turning at Nerul Village is full"; T-3107
folded the older kinds 6, 8, 9, 10 and 14 into it, and they are no longer made), junction, flat
crossing, track several lines run over ("shared track"), and a **merge** (T-2185, wire kind 12, "merge"): shared double track
whose lines come onto it from two or more edges at one node (a line turning back there, or starting
there, joins nothing). Its trains wait for it at that node, so its point is the node, where they
stand; other track sits midway along its first edge. On a Y two lines run, the way towards the
main line is a merge and the way out from it plain shared track. A line whose fleet is cut shows an
alert under its schedule naming the full resource ("Turning on the platform at Nerul Village is
full") and, per demand level, how many of its trains are held out of service (they wait at the
ends of the line instead of running), with the resource's limit in trains an hour and what helps on
hover (`TrackApi.line_held`). Only whole trains count: a fleet that runs all but part of a train
has no such line, and its dot is not marked as holding trains back (T-2935). Dots sit over the
network, under station names and the demand views' bubbles (T-099). Like station names, they hide
below zoom 12; each sits on its resource's point, and where two would touch the larger delay wins,
then the higher utilisation (T-102); names never move or hide them ([ui-map.md](ui-map.md)
"Station names and capacity tags", T-1772). A junction's dot, like the junction itself, opens the
junction inspector.
The junction inspector (T-031, [ui-building.md](ui-building.md)) lists the junction's moves (from
one station or direction to another), with the lines on each, trains an hour at the level in
force, the wait per train, which moves each crosses, and the busiest crossing's utilisation. The
line panel's round-trip split, waiting at busy track among it: [ui-inspectors.md](ui-inspectors.md).

### 6.3 Trains, lines, schedules

#### Trains and lines

- **Train kinds** (T-817; Anita 2026-10-21): **normal** (top speed 140
  km/h) and **high speed** (320, on high-speed track only; 160 elsewhere). How a type of train runs (top speed,
  dwell, turnaround, riders a car, longest train, running cost, which fleet) is its row of `TRAIN_TYPES` in params.rs:
  these two, tram, monorail, rubber-tired metro, maglev, metro, intercity, the cabins of a cable and the three boats (`Network::line_type` gives a line's; the app reads a rail line's as `LineStats.type`, and a ferry line has its boat); a kind of track's row says only what the track
  does. A line stores no dwell or turnaround: they are its type's row or a bus's (`BUS_DWELL_S`, `BUS_TURN_S`)
  (`Network::stands`), and a save's old ones are read past (T-7928). A line stores its type (`LineData::pick`). Each edit that stores the line settles it
  (`Network::store_type`), by its listed stops and the platforms of both ways; undo puts the old one back. Without stops, a type the player picks
  (`TrainType::PICKS`: Train, Metro, Intercity or HighSpeed) stays and any other becomes Train. A picked type becomes Tram where the line has
  a route with a tram stop. Else the type stays while any stop can take it, so a tram stop or a monorail station
  out of the line's reach changes nothing, and a tram line keeps to rail stations; where none can, the stops decide as for a new line
  (`TrainType::of_line`). A search or price for stops a line doesn't have yet takes the type it would run with them (`Network::run_type`). A line
  that changes type with more cars than the new one runs gets that type's `new_cars` (only a tram has them: over 4 become
  2), and one that loses it with its last stop gets a new line's. The player picks (`TrackApi.set_line_type`) only on a line that runs one of the picked types. A save below
  `LINE_MODES_LEVEL` gets its lines' types by their stops on load (`give_types`). The line panel's choices are `picksFor` in app/src/game/trainPicks.ts.
  Maglev trains reach 600 km/h, accelerate at 1.4 m/s² and stand for 90 s at stops. Up to 16 cars carry 100 riders
  each at rated load and 150 full. Maglev track joins only its own kind (R109). Its minimum radius is 100 m,
  with about 25.3 km needed for 600 km/h. Full speed needs 750 m of ramp per level.
  Double track costs US$168.75M a km at ground level and about US$200M at +1, then US$37.5M more per level.
  Below ground and for terrain and water it costs 4.5 times regular track.
  A cable's cabins (10 riders) turn onto the other track at each end in 60 s and wait for nothing: like buses and boats
  they hold no track or platform (`TrainSpec::holds_track`). At most 300 an hour run, one every 12 s (`TrainSpec::min_gap_s`,
  `LineSvc::max_tph`): a shorter headway becomes 12 s and more cabins than that takes are not kept, as on full track.
  A normal train carries 150 riders a car (225 packed), and a
  high-speed train accelerates at 0.8 m/s² (the bands below scale with it), stands 60 s at a stop and carries 140 a car
  (210 packed) (T-8014).
  Each type's row sets its braking rate, its acceleration and the share of it left in each of three speed bands (`pull`:
  1, 0.5 and 0.3 for trains; a boat's holds): 1.2 for metro, 0.9 for intercity, 1.0 for other trains. At 1.0 trains accelerate at 1.0 m/s² to 60 km/h, 0.5 m/s² to 200 and 0.3 m/s² above
  (a power-limited EMU, kept as constant rates so motion stays exact; only high-speed trains reach
  the third band: 0 to 320 in 206 s and 11 km) and brake at 0.9 m/s²: a 1 km stop-to-stop run
  takes 67.5 s. The whole train must be under a limit before it may speed up again, so where
  high-speed track meets ordinary track the train brakes to 160 before the joint as for a curve.
  The line panel's stop times carry a hover with the top speed reached from the stop before and
  what limits it (the trains, ordinary track, curves or a piece's speed limit; `TrackApi.line_stretch_speeds`).
  **A line's speed limit** (T-2987; Anita 2026-11-10, for realism on metro lines): a rail line may carry a limit,
  40 km/h up to its kind's top speed in whole km/h (`LineData::limit`, 0 none; `TrackApi.set_line_limit`), that
  takes the place of the trains' top speed in `build_run` (`Network::line_run_top`, the lowest of curve, track cap and
  this), so run times, round trip, fleet for headway lines, capacity and demand all follow; the stop-time hover
  names it as "the trains". Saved in the `LSL1` block (count, then line index and km/h), save level 13; old saves load
  with none. Bus and ferry lines ignore it. Where the limit slows trains, see "Running cost" below for the saving.
  **A piece's speed limit** (T-3405; Anita 2026-11-15 and 2026-11-17): any piece of track may carry
  a limit, 40 km/h up to under its kind's top speed in whole km/h (`EdgeData::limit`, 0 none, kept in range by
  `set_edge` through `piece_limit`: a limit at or over the top is none, T-3525, so such a piece joins unlimited track
  and an old save's limit at the top loads as none; `TrackApi.set_edges_limit`, free, one undoable edit for any
  number of pieces, constructed or blueprint). Street tram track's top here is tram track's, as it may run raised
  (T-4438): at grade it stores limits from 60 to under 75 that change nothing there. It lowers the piece's cap
  (`Network::v_cap`; the kind's own is `v_kind_cap`), so every train on it, the run times, headway fleets, routing
  times, the map's speed colours and the stop-time hover ("A speed limit on the track") follow; with a line's limit
  too, the lower holds. The track panel's curve and ramp speed limits and the curve labels leave it out. A split keeps it on
  both halves; pieces join under a new station only where their limits match (`unjoin_near`, as for one-way track).
  Saved in the `LPS1` block (count, then edge index and km/h), save level 20; old saves load with none.
- **Lines**: ordered stops, plus the exact path between them stored as edges with a direction, so
  new track reroutes only a line it saves a detour (T-7960). Splitting an edge rewrites the paths through it;
  deleting one reroutes by the fastest path, unless that path reverses where the old one did not
  or the line would not run on it (`check_line`'s rules, a way back over one-way track included, T-4000), or marks the line broken. Removing a station a line stops at takes it out of the line's stops
  as a stop edit does (`edited_stops`: a loop that loses its first stop closes again on its new first stop,
  T-3050) and routes the line through the rest the same way; failing that the line keeps its path where that
  still runs the rest, or is left broken (T-859) and stores no path until it routes again. The removal itself is never
  refused for a line (R35). One undo restores both. The two pieces left either side of a removed station become one where they
  would join under a platform (on one straight, alike in track count, type and built state;
  `unjoin_near`), in the same edit (T-1299). A line may pass a station without stopping, and may stop at a station
  twice, even twice in a row on different platforms with Exact stops. In the station list, consecutive
  repeats count once (`distinct_stops` in
  `sim/src/track/wasm/lines.rs`), so taking out a loop's only middle stop leaves a one-stop line.
- **Per-direction stops and smart allocation** (T-3348 stage 1, T-3960, T-5674, T-7764; `runs::autofill`,
  `perdir.rs` `serving_members`): a line stops at a station only in the directions that station's own platforms serve
  (including another platform of the same multi-track station). Clicking a one-way station adds only that station; click
  the station on the other track to stop there too. A stand-in already stored (from an older save or picked in the stop
  list's track chip) stays while that station is still in the complex, still serves the way and is no other stop's
  stand-in; clicking a stored stand-in turns it into its own stop in that run. On a constructed line, a run goes past
  a stand-in that isn't built yet, and Construct on the line builds it. A run has to pass only the stops it makes
  itself: one only the other run makes may lie on track it never takes (`match_rows`). Both runs keep a one-way middle
  stop where both already stand at its own node (saved detours are left as they are until edited), while `resplit` drops
  a run's copy if its stored path still runs but no longer stands there (track just made one way). On load of an older
  save (`stops_on_route`), each run keeps every stop its stored route makes by storing passed complex neighbors as
  stand-ins. A free click adds a station where the round trip is quickest, using a hop-time estimate where neither stored
  run passes a one-way station (its hover draws nothing for interior places; adding after a station or waypoint puts it
  right after that row, before any waypoints that follow it). Clicking another platform of a station moves the line's stop there
  (or adds another stop on an unstopped second pass, or when Exact stops has a picked platform). Shift-clicking a one-way
  station adds it when not on the line, refuses when served one way (`OneTrackStop`), and drops a stand-in or keeps the
  quicker run when served both ways. Ends and stops where trains turn back keep both directions. A plain tap takes out the
  stop at its listed node or another node of the same station. A separate one-way leg remains a stop of its own.
  These nodes show as stops. Other nodes use the ordinary route tiers. A tap on a free node applies the platform
  click rule (R67) to each side in one edit, keeping the listed stop, boarding restrictions and one-way setting. A save from before stored picks gets its stand-ins from the load's settle (R44), including run 0's stand-ins at stations whose listed platform serves only the return direction. Capacity, boarding, money and the stop ways read each run's own
  stations; a stop served both ways this way has no half dot.
  Demand follows: the snapshot gives a line's run stations where they differ (`stops` from
  `TrackApi::line_fwd_stops`, `backStops` from `line_back_stops`), demand's route node stands at that station
  (`demand::Network::back_stops`, `NetIn::back`), so its riders board and alight there and it counts as the
  line's station for access; the figures credit each run's riders to its own station. The map draws the return
  run's station as a stop of the line.
- **Stations on one-way track** (T-3565, notes/T-3565.md; `track/perdir.rs` `leg_stop`): a station on
  one-way single track (both its pieces single and one way, or an anchor on a one-way single piece, T-3961; a
  one-track station on double track is none) is a station on one-way track. A line stopping at one is served there once a round trip, by the run whose track passes it, where
  that run passes it; the other run goes by on its own track, neither turning back nor looping to reach it. The cycle router
  places stations on one-way track in the run that can serve them (`runs.rs` `autofill_in`, `net/cycle.rs` `route_cycle`). The other run keeps the stop in its per-stop arrays as a pass (`run.pass`,
  `Run::away`; placed at its path's node nearest the station; no dwell, no riders, no departures there).
  An edit to the stops, waypoints or one-way stops of a line that was running when the edit began routes it as
  `View::AsBuilt`, its previews and offers included, unless a stop, picked platform or waypoint is blueprint (then
  `View::Planned`). A new line runs, and so keeps to built track even beside quicker blueprint track, once its first two
  stops are on built track. Its own blueprint crossovers count as built: those it runs over, and those the
  edit lays (`Network::edit_from`, `EditFrom::see`, `Laid::see`; T-7352).
  For stop edits eligible under R77, `commit_line_in` compares the edit with up to three
  orders from `quickest_runs`. The hop table ranks moves near the edit and then across the line.
  It can miss a shortcut that needs a new crossover. Only a routed improvement greater than 0.001 s wins.
  A refused reorder or one that would stop a running line falls back to the edit's own order.
  Hover previews, station deletion, End the line here and edits that first change the track skip this comparison.
  While you point at a station, the other markers and the stop order keep to the line's stored route (E25).
  Clicked alone, a station on one-way track is added only for the direction its own platform serves (T-7764, R44);
  clicking the station on the other leg adds a second stop served the other way (T-3605, Anita 2026-11-17), so the
  stop list and its half dot say where trains stop, and taking one out leaves the other served one way. Shift-clicking
  a one-way station on the line in both runs (a stored stand-in or kept detour) drops the stand-in or keeps the
  quicker run; on the line in one run it is refused (`OneTrackStop`). Any number may sit on a leg, none on the other
  included. Half dots and the departures board show each one served once one way. A line's end at a station on
  one-way track (T-4748,
  `Network::end_once`) is served once too, by the run arriving there, where the train turns back before the leaving
  run's next stop: it carries on along its leg to turn back further on, and the run leaving passes it (riders only
  disembark at a last stop there, only board at a first one). A run that goes on round a one-way loop without turning
  back stops at its first stop as at any end (T-4818); an end that was one keeps no pick when a stop past it is added. The leaving run's trains still start from that
  stop, where the arriving run's stand, so its timetable is timed from there (T-4810: a run's first and last stops are
  always where its profile starts and ends; a line out to a station on a loop that runs one way goes round it this way).
- **One-way stops the player sets** (T-3711, Anita 2026-11-18; T-6029, `RunStop::one`, `Network::one_stop_side`): a shift-click in the line tool makes a stop of an open rail line or a loop run both ways served one
  way only, at any plain station through which track runs both ways (not a station on one-way track, which is one already,
  nor one with its platform on one track). It is served once a round trip as a station on one-way track is (routing, passes,
  half dots, departures), by the run arriving by the side it keeps (its port side); the other run passes through it
  without stopping or keeps to other track. Its way is the one with the quicker round trip; where both are as quick, a
  stop already on the line takes the way of the stop next to it that is one way already, else the way out (T-7496), and a
  new one breaks the tie as any clicked stop (after the last stop, then closest stops, then run 0; D4). No later edit changes its way: a shift-click changes the clicked stop and no other (T-7496, her 12-22). A shift-click on a station on
  one-way track (`leg_stop`) goes through the click pricer (`best_runs`) with no stand-in pick (T-5684); a two-way
  station made one-way by the player (`can_one_stop`) expands each interior candidate from `slot_cands` into its two
  one-way variants (run 0 or run 1, `one = true`) and prices them (T-5686), the ones whose trains run straight through
  the station first (`one_way_slot`: neither run reverses there or goes over it twice), keeping the other stops' order, and only with
  none of those the rest and the ends together. A middle stop in both runs always takes the click, a half dot too. **A shift-click on an end** (T-7496, `one_way_end`) serves
  it one way if trains can run straight through it, put in the same way, and the stop next to it becomes the end: one
  direction down each of two branches that rejoin. Its route is picked with no new crossover at a track end partway
  (`Candidates::not_partway`, T-7460), since a detour over those runs through any stop; the edit may still lay one there
  where it saves more than 20 s (D1), as after any edit. If they turn back there, nothing changes and the click says so
  (`TurnsBackHere`). An end they already run straight through (a half dot) is one way already. Plain clicks never split a line that can run without it. So a stop on each leg of a split single goes in side by
  side, one run serving each, not at the line's start with the line running out and back over the same track. On a loop run both ways (T-7256) a one-way stop is in one lap; the loop's first stop stays both ways, and each lap
  keeps a stop besides it. A one-way stop that becomes an end loses the setting. Shift-clicked
  again, it is served both ways, back between the stops it was between. Taken out, it loses the setting. Saved in the runs (`LRS1`, flag 16; older saves take it from their pins); `LOS1` is read from pre-`LRS1` saves. The case: legs that split and
  join again with one leg two-way (a bypass joined to the far track, notes/T-3672.md), where a line listing both
  side platforms otherwise stops at the two-way one both ways and zigzags.
- **Platform stops** (T-4749, Anita 2026-11-29: "one for each stoppable platform. each one should add a one-way stop";
  `TrackApi::platform_stop`, `line_platforms` in `track/wasm/platforms.rs`): the line tool's platform buttons (ui-building.md)
  turn one platform of a station on or off for an open rail line, the others as they were. A through station that can
  be a one-way stop the player sets has two, one per side its trains arrive by; a station on one-way track or a one-track
  station on double track one. Off to on: a station not on the line goes in as itself (comparing every insertion slot
  priced through `choose_runs` on the one router; on an exact line as one stop, see "Exact stops") as a
  one-way stop the player set by that side, or for a one-platform station a stop with no pick; a
  station already stopped at the other way (another stop's pick) becomes a stop served both ways. On to off: a through
  station served both ways becomes a one-way stop served by the other side; a stop's only platform goes, and its pick,
  if it has one, becomes the stop served one way; a pick is dropped, its stop served one way. At the line's ends a
  through station's two are one stop (it is served as any stop there) and either click takes it out. T-4773: where a
  side has two or more platforms (a station on 4 tracks, or 3 or more with platforms by track) it has a button for each,
  `line_platforms` giving each its key (`place`) and where it lies across the station (`across`); the one the line's pick
  (`RunStop::place`) names is on. A click on another platform of that station moves the visit
  going that way (`move_target`). A platform passed that way without stopping on another pass adds a stop there.
  On an exact line another node also adds a stop (R67). The line is routed with its other picks as they
  are, and, trains keeping their track between stations, with only the new one where they leave no way to it (the
  other stops follow where the line then stops); neither reaching it, the stop is added where it adds the least track
  (`nearest_runs`) and the line is broken.
  Where a line turns back, each platform has one circle, on the side `TurnEnd::circle` gives: at a Terminal the side its
  trains arrive by, elsewhere its track's own arrow. At a Terminal a click adds the platform or takes it off, elsewhere it
  moves the stop, trains arriving by the same side as before (R93, R67). A list the player clicked, down to one platform, holds
  the line's trains there: they turn back at the station on every later route, never past it, and the line stops where they can't
  (`RunStop::turns_here`). A list the game gave, or a pick without one, leaves the route free to turn past the station. So a player's list
  is dropped where the line's way already goes past: on opening a save from before this rule, and where Exact stops turned on would make
  the game's list the player's (`passes_end`). A normal line's last stop lists the circles of the
  lit one's side only; where trains come in against the track, a two-way platform isn't among them. The side is
  weighed again on later edits as any one-way stop the player set (above), so a platform whose trains would have to
  turn back more is served by the other. T-5140, T-6827: in exact stops mode, `by_track` stations offer platform buttons for the ways each track runs (`platform_sides_for`, `exact_places_for_side`); a stop trains come in to against its one-way track and turn at shows on that track's own arrow, the platform's one circle (`circle_side`, T-8498), except at a Terminal; clicking a stop never changes a track's direction, and `line_platform_users` reports other rail lines stopping at, turning back at or passing through each platform direction, for a normal line at its own stops only.
- **Platform picks** (T-4772, T-4910, stage 2b of notes/T-4758.md; `track/platgoal.rs`): at a station whose platforms name
  their tracks, a line keeps, per stop (or stand-in (`RunStop::serves`), or exact return stop) and side its trains arrive
  by where two or more platforms serve that way, the platform they stop at (the run stop's `place`, saved as the run stop's
  platform in `LRS1`; `LPF2` and `LPF1` are read from older saves). Its stored path wins: after every edit (`apply_runs`), a load and a
  running-side switch (`settle_lines`) the picks are set again from where the path and the return run stop, so a pick follows its line, and one whose platform no longer serves that way goes. A pick steers
  only a fresh route (a stop edit, a reroute): the cycle router leans toward the platform the stop had, but by
  1.5 s off one that more other lines run through than another (a line that ends at the station doesn't count,
  wherever it turns back). A stop with no platform yet leans by 1.5 s toward the
  one fewest stop at too (`aimed_platform`, track-rules.md). While crossovers are laid, the lean
  off platforms others run through only decides between equal plans (`RUN_THROUGH_LAYING_S`), so it never moves a
  crossover; the lean toward the platform fewest stop at, or the running side where none do, stays 1.5 s, and exact stops require their pinned platform track except at an end with a list of several platforms (`RunStop::lit`, `LRS1` flag 32), which takes any of them from either side (R24); an automatic end keeps to its list too, unless that leaves no route. A loop's closing hop arrives on the platform it
  leaves from (`closes_on_track`, checked by `check_route_with` where two or more serve that way). **Free platforms for a new end**
  (`pick_free_platforms`, T-7911): an edit that makes a line turn back at a station where it didn't (both ends, when it gives a line without a way one: edited, or by track drawn for it, with automatic crossovers off too) gives that end, unless the
  player picked its platform, two platforms side by side at a terminal, else one. Best first: fewest other lines stopping, turning or passing there (`place_users`),
  fewest ways in or out missing, two of one island, nearest the quickest route's. The first that existing track reaches with at most 60 s more
  round trip is taken, three routes searched at most, else the best that has the quickest route's platform.
  The game picks before laying crossovers only if the round trip is within 60 s of the router's lower bound, otherwise it picks and counts the extra time from the trip after laying them.
  The best two at a terminal that trains
  get into but lack a way out of get that crossover laid and are tried once more by the same 60 s (`lay_way_out`). With automatic crossovers off, only platforms that
  already have a way in and out count. It is an automatic end's list, of one platform too, so later edits keep it. Buying a
  terminal gives an end no one picked the platform beside its own by the same order; its trains keep their way, and no other edit moves a line's end to a free platform. One router finds
  and stores both runs (R21). A way change
  never moves a line silently: the question lists it (above).
- **Exact stops** (T-3980, stage 11a of notes/T-3444-design/04-stops.md; `LineData::exact`, `TrackApi::set_line_exact`,
  saved in `LXS1`, notes/T-3980.md): a rail line can be switched to exact stops, its stops as stop points in running order,
  out and back (`TrackApi::line_visits`: per visit the run, the stop's place in the list, the station the run stops at there
  and its number, below). A stop point is what a run already has: the station it stops at (the stop's own
  platform, a stored pick, a one-way stop's side, `plats`), so the switch is one undoable edit that changes no run,
  stop time, path or train (an end keeps its list of platforms). Switching back keeps the runs
  but can change the line's ridership when demand counts both ways on one list with a passed stop.
  On switching back, an intermediate stop served in only one direction keeps that direction through later edits
  where the player can set it one way and the track does not force it. What exact changes is
  pinned stop points and Add a stop after (the principle at the top of docs/track-rules.md). No bus or ferry line is exact. A copy of an exact line is. The line
  panel switches it and lists the visits (T-4896, ui-building.md "Exact stops"). A line holds each stop once,
  where trains arrive at it, with the player's platform: an open line's runs start at each other's last stop, a loop's laps
  at their own (`circuit.rs` `join`, `runs_of`). **Every click on an exact line changes one stop** (T-7864): an open line's stops are one ring in running
  order, each end once (`ring.rs` `ring`), the edit adds, moves or takes off one stop of it, and `cut` makes the two
  runs again, with waypoints and pick up or drop off only stops kept where they were (`LineData::recut`). A new stop is
  priced in every gap of the ring, and next to an end also as that end; the old end then stays the one stop it was, on
  the way its trains arrived. An end taken off passes to the stop before it, or to a
  one-way stop just past that one. Where two stops come to share a pick up or drop off only setting (the two ways of a new
  end), riders get on if they did at either, and off likewise (`only_after`). Where the
  quickest place can't be built, a click or shift-click on a station, a click on a platform, or Add a stop after, takes the next quickest that
  can or that a crossover offer can make run (`put_stop`). **Where none can** (`nearest_runs`), the stop goes in where the
  fewest hops run the wrong way (the shortest track between two stops comes in at a stop's other side, leaves a stop that is no end back the way
  the train came, or isn't found within twice the straight line plus 2 km), then the fewest come in to a new end that can be turned round (below),
  then where it adds the least track; level, where
  the ends are farthest apart, then where they stay as they are. The ends and the 8 places between stops nearest in a
  straight line are measured. A place where the click would be refused (a stop twice at one platform, or a hop it adds that only runs against
  one-way track; `unrouted_refusal`) comes after every place where it wouldn't; refused in all, the click gives the reason of the first. An exception to
  D4: a station no track joins to the line has no track to measure, so it goes in where the straight line grows least, and on a line
  without exact stops two places level there go by their order in the list, not by how far apart the ends are. Where the place taken is a new end, picked on
  one-way track that the shortest way in runs against, trains can come in along the track or turned round, against it (`end_turned`).
  A way with a route goes first, then one on existing track, then along the track, however long each takes: a platform on the way home
  from a one-way loop keeps the loop. With no route either way, or one that can't be laid, it stays as clicked and the line stops.
  So too for the end left by a stop taken off, or on an exact line the stop after it (`left_end_turned`): as it is on existing track, turned round
  there, as it is over new crossovers, then turned round over new ones. The first that can be laid is kept.
  **A rail line that is already stopped**, exact or not, gets its new stop in one of at most two places (`choose_near`): the one `nearest_runs`
  gives and the next one level with it, then that end turned round. The first with a route is taken, and where none has one the stop goes in at
  the first place. Finding out that a place has no route takes longest, so no others are tried.
  **Only a line's ends turn its trains**, on any rail line (`turn_passed_ends`, in `settle_edit`, so a place is priced as it is stored): when an
  edit leaves a station in the middle that was an end, or closes the line into a loop, a stop there picked on one-way track that runs against the trains
  coming in goes over to the line's other way, at the same platform, which is the way its arrow points. An automatic stop of the
  station there changes places with it; with none there it only moves (a stop of an open exact line, or on the stem of an end loop). A stop
  both laps start at always stays in both, and on a loop run one way it turns automatic. It stays as it is where the shortest track to the stops
  before and after it leaves the station by the same side (a station on a spur), and at a station that was no end. Undo gives the
  turning end back.
  **The ends are where trains turn around** (R110): each time a route is stored,
  `LineData::cut_at_turns` puts them at the stops nearest the middle of its turns, whatever order the stops were clicked
  in. No stop, order or way changes. A line saved with a route that holds keeps its ends on opening, until its next edit.
  A click on a circle that shows several numbers takes off the stop with the highest (`exactRows.ts` `lastRowAt`). Zoomed out, a click on a station adds a stop each way, or
  one as the new end past an end (`StopPlaces::choose`), or takes off all its stops. On the stem of an end loop run both
  ways the first lap gets the stop on the way out and the second the one on the way home, whichever is quicker (`stem_stops`).
  Demand packs two runs that share no order as two one-way lines and keeps their figures per
  run. Riders pay on their own run's stretches (T-4897, T-6879), and the boarding account runs each on its own
  stops (T-6957), with per-stop counts listing the line's stops followed by any stations only the way back stops at
  (T-6979). Left for later (T-3981, T-2920):
  clicks on a stop point's circle, a station stopped at twice.
- **Waypoints** (T-4929, T-5175, T-6488, notes/T-4929.md, notes/T-5175.md; `track/vias.rs`, `LineData::circuit`): a rail line may
  hold points it passes through without stopping, each on one single track (a piece's track at a place along it). A
  line has one list per run, out and back, with its stops and waypoints in the order trains pass them (`Circuit`), any
  number of waypoints between two stops. A waypoint belongs to its own run alone, like an exact stop: a fresh route of that run's hop goes
  through its waypoints in order without repeating a directed `(piece, window, dir)` segment across sub-legs, each the
  first arrival on its own track. It counts only on the stretch the trains travel (`travelled`): one farther along the
  piece than they go before reversing past a switch is not passed, and they never shunt farther to reach it. A new
  route is judged as if the drawn crossovers it turns by were built. One whose
  track is gone is passed over, and one no loop-free route reaches leaves the hop with no route and the line broken.
  Trains cannot take waypoints on tram track, and neither trains nor trams can take one on a busway (R26).
  On a stopped line a waypoint goes where it adds the least straight-line distance, within the chosen hop for a row click.
  On a tie try the way out first (the original direction for a drag), then the other direction.
  Search one place per direction. Keep automatic ends' platform lists and retry without them only if no trip works.
  On an exact loop that went around without reversing partway, allow a partway reversal only after those tries fail.
  With Auto-build crossovers on, each search can include new crossovers
  if the waypoint is on two or more tracks outside a ring. A row gets only its own direction, even on one-way track.
  The first trip found goes through the usual commit. With no trip the waypoint stays in the first place and the line stays stopped.
  On a running line an unreachable waypoint uses the same distance rule. A row pinned to the wrong
  direction on one-way track still refuses the click. Where the quickest place cannot be built, the same trials as for
  a stop take the next place that works, or keep the first with the line broken. Unpinned placement (`add_line_via`) estimates every hop on both runs
  and picks the quickest round trip it finds (run 0 wins ties). Each search on existing track tries all places without estimates
  first, then those with estimates in increasing order. Among places with estimates it checks at most 15 more after finding
  a trip that keeps the return run and has no step the router ranks last (`RouteCost::past`), such as a shunt
  across an unbuilt station.
  For a line with a waypoint, where the game may build crossovers, a
  stop edit or a waypoint edit on a running line looks for a trip on existing track up to twice the trip's least possible time (`near_limit`), then for one over
  new crossovers (`propose_cycle`), and then on existing track again, up to that one's time or without a limit where there is none: new
  crossovers are looked for on built track first, so a planned line can have a quicker way over blueprint track. A running line's near trip that waits on something unbuilt may
  hide a slower one on built track (`RouteCost::may_hide`), so existing track is then searched without the limit before any new crossover. Without that order, a waypoint one row off its
  place, which makes the line double back, holds the search until it runs out of memory. A stop still weighs the first two by cost, where
  a waypoint takes existing track first. Crossovers laid for it stay only if the line's final trip crosses one (`end_trip`), and an edit whose
  line ends up with no trip leaves none behind (`lay_line`). With Auto-build
  crossovers off, and when a save opens, existing track is searched without that limit first. A crossover that saves more than 20 s is laid once the place is picked,
  as for a stop (D1), so a hop that would win only with a new crossover isn't found. A waypoint on a piece that a new
  crossover cuts stays at its spot on the ground. Every stop and waypoint of a line has one number, its place in
  running order, stops and waypoints counted alike and each once (`Circuit::nth`), and one message takes a place off, moves it or puts a stop
  or waypoint in next to it (`linePlace`; `take_place`, `put_via`, `put_stop_by`). Next to a stop, a new waypoint goes in the
  hop after it. Next to a waypoint, both searches use only the place next to it among that hop's waypoints. Whatever was asked, the waypoints
  of a hop are kept in the order the line's route passes them, worked out when the route is
  written to the line (`Network::set_line`, `passing_order`): two on one stretch of track go the way trains run there, since a search takes them in
  either order. Adding a stop there splits the waypoints between the two new hops at the same slot and keeps the
  requested stop order. Taking a stop off an open line takes it off the line's ring (`ring.rs` `drop_stops`, `drop_visits`)
  and leaves every waypoint in its place in the trip: between the stops on each side, or past the new end, first on the
  way that leaves it. Trains run on to it and turn there. Any other edit compares each run with itself, by station, when the
  line's stops are written (`Circuit::set_runs`): a change at one place moves no waypoint, and a stop put in between the
  same two stops goes on the side of it that adds least straight distance, unless the click named the row. So where stops were only put in or
  taken off, a waypoint stays between the nearest two left that it stood between, also on a loop its trains go round twice,
  where the second round puts the same stations in again (`circuit.rs` `around`). Where the stops
  come in a new order, a waypoint between P and Q goes where its own run has P and later Q, else where the other run
  does, right after P or right before Q if stops come between them. Else it goes where its run has Q right before P, two
  of them in reverse order, else right after P, else right before Q, else after the nearest stop before it that is left.
  No edit is refused over the way a waypoint faces: where no train passes it so, the line stops and says why.
  The route decides only the order within a hop, never the run, the hop or the spot on the track. Only a waypoint whose track is gone is
  dropped, and a hop with one the path no longer passes keeps its order. Where the line has no route, and where the other run's waypoints come into a
  hop, each goes where it adds least straight distance between those already there. The line's rows also list stops only the other run makes, so one hop can
  span several rows: a plain list shows the waypoint after the nearest of them (`via_row`), and an exact list, which has
  the run's own stops, after its own. A loop the player set to One way, and a line set so that then closes, has no way
  back (`Circuit::run_once`): the way back's waypoints that also work forward move to the forward run and the rest come off.
  On setting it, those that moved come off too when the loop has a route only without them; one undo brings them back. On load of an old save, any waypoint whose own run's path does not
  pass its track moves onto the other run when that run's path passes it, or onto its track's partner on a one-way loop
  (`vias_to_passing_run`), and a hop's waypoints saved in another order than the path passes them are put in it; on a running-side switch, each one-way waypoint follows its run onto the track `rekeyed`
  gives. Free; no dwell, riders or departures. No bus or ferry line has any. Forward-run
  waypoints are saved in `LRW1` (save level 53) and return-run waypoints in `LRW2` (after `LEX1`,
  `save-levels/T-5175.level`), both counted in the line's rows; a load puts them in the line's lists once (`own_vias`), those of a run still without stops when it gets them. The line tool puts one with a Shift click on track and takes it out with a click on its
  dot (ui-building.md "Making and editing lines").
- **Boarding-only and disembarking-only stops** (T-4013, T-4333, T-8160; `LineData::only`, `BusRoute::only`,
  `TrackApi::set_stop_only`, notes/T-4013.md, notes/T-4333.md): a stop of a rail line (train or tram) or a bus line can
  be kept to boarding only (riders board, never disembark) or disembarking only (disembark, never board), independently
  per direction (`pack_only(run0, run1)`, 2 bits per run); `set_stop_only(line, station, run, kind)` edits one line in
  one direction and changes no other line; vehicles still stop and stand the dwell there. A direction whose trains do not stop there (`LineSvc::runs_at`) has no setting in force, and a stored setting applies again once they do (T-5892). Keyed by
  station node in `LineData::only` (rail and bus station stops) and by route point `[x, y]` in `BusRoute::only`
  (non-station bus stops, with the one direction the stop serves if it is one way: `bus::marked` puts the mark on the nearest
  stop within `ONLY_MATCH_M` ground metres that serves that direction, at each of its passes, so circles and looping-back
  routes restrict all visits alike and one of two one way stops side by side leaves the other alone), one undoable edit, free; stop edits, station builds, BRT toggles and
  route redraws keep it on stops that remain (projecting bus points onto a redrawn route), and where a bus stop's buses are then the
  other run's, a one way stop turned round or a route drawn again from its other end, its setting goes to that run
  (`bus::moved_only`); a one way stop made to serve both ways has its setting both ways, and one made one way keeps none for the other way. Removed stops lose it,
  and copies keep it. Demand reads each run's bits through
  the service span (`LineSvc::only`, `LineSvc::stop_only_at`, `span::line_span`; docs/demand-rules.md M126–M128), where
  the stopped platform's edges (`face_only`, T-7180) add to the line's own setting and a stop both rule out takes no
  riders (`SPAN_PASS`); a
  change wakes demand as a stop edit does; `busmerge::places_ok` leaves restricted bus stops unmerged. The line panel's
  split stop circle sets it (ui-inspectors.md). Saved in `LBO2` (after `LFC1`, save-levels/T-4333.level: count, then per
  rail or bus line its index, count, and per stop its index in `line_stops` or `plan_route` and packed kind); legacy
  `LBO1` (level 38) decodes as both directions.

#### Line groups

- **Line groups** (T-1791; Anita 2026-10-29): a grouping for the player's eyes only, each line
  still its own service. A group is a number on each line (`LineData::group`, 0 for none) with
  the group's name beside it (`group_name`, empty for its oldest line's name, the same on every
  line of it), so a copy, an undo and a delete carry it. **Groups nest** to any depth (T-3423): a
  line also carries the groups its group sits in, nearest first, each with its name and bullet
  (`LineData::outer`), so every line below a group has that group's name and bullet, and a group
  holding only groups needs no table of its own. `TrackApi.set_group_members(lines, groups, group,
  parent)` puts lines and groups straight in a group (0: none) as one undoable edit, making a new
  one inside `parent`, refused for a group put in itself or in one inside it. A joining line takes the group's
  chain. A group lasts while at least one line carries it at any depth, except that deleting a line
  also dissolves its outermost group in the same edit when only one line is left directly in it and
  that group has no name or custom bullet (T-7839).
  `set_line_group_name` renames the group on every line in it at any depth, in one edit. Copy line puts the copy in its
  source's group, making a new one of the two when the source had none (one edit). The service
  never reads the group: a group edit rebuilds the lines' service like a colour change, wakes no
  demand and shows no pending label. Saved in a trailing `LGR1` block (architecture.md, the
  save format); a save without it loads every line ungrouped. The group's bullet set by hand
  (`group_look`, text and colour, T-1813) rides beside the name the same way, `set_line_group_look`
  one undoable edit, saved in `LGL1`. A group in another is saved in `LGN1` (each such group, the
  group around it and that one's name and bullet); a save without it loads no group in another.
  The Lines and Stations tabs' hand order is a rank per line
  and per node on the network (`set_list_order`, `list_order`), outside the undo history, saved in
  `LOR1`; a deleted line's rank stays with its id, so an undo puts it back in its place.
  The group view edits stops (`wasm/lines.rs`): `take_stop(line, station)`, which the map's click and the line
  panel's × ask for too, takes every visit of a station off both ways, an exact line's too, and routes the line again. A
  loop's two ways both start again at the first station both stop at (once each), so that one list still holds the stops only one of them makes. `end_line_at(line,
  i)` drops the stops past `i` toward the nearer end (the later end when level) the same way.
  `stop_passed(line, station)` makes a station the path passes a stop. Each is
  one ordinary service edit and one undo. Per `docs/track-rules.md` R35, `take_stop` never refuses for a
  rail line even if a train turned back there or the line stops running (`take_stop` and `end_line_at` do
  not apply to bus or ferry lines; `end_line_at` requires an interior stop on a 3+ stop rail line).
  A line with one stop or none is inactive: no route, no trains, nothing refused (T-1242).

#### Reversals and loops

- **Reversing partway** (T-797, notes/T-797.md; T-5543; T-5348): a line's path may turn back at a stop, at a
  track end (a node with one edge end, such as a headshunt; or one with one constructed edge end and
  only blueprint beyond, so blueprint drawn on from an end never moves a running line's turn there,
  T-3541), by a stub move (at a stop or track end; walking past unbuilt stations and unbuilt crossovers on
  built track with those moves marked in `StubTurns::past`, free when unbuilt stations are ignored (`View::AsBuilt`) and last choice under
  `View::Planned` so running lines keep their turn until Construct, T-7319; under `View::AsBuilt` any unbuilt track or blueprint platform is last choice via `waits_on` / `waits_on_stop`, T-7334; `View::Waiting` counts unbuilt stations and crossovers as
  there and other unbuilt track as last choice, so Construct brings only the crossovers a running line has no way round without; a train backing out of a stop runs straight on past
  crossovers and branches on its track, built or not, up to 450 m from the one it takes. Such an unbuilt one counts as passed only on a longer
  turn (`stub_walk`). A run against a track's way, between two places where the train turned, stopped or ran its own one-way track, has a
  single at exactly one of its two ends, with both-ways track counted into the run: so no train goes from one crossover to another against
  the way without turning, whatever lies between them, and none runs from its own way straight onto track against it and turns there. The router, the reach tool,
  the no-way proof and the line check all step a train by this rule (`ways_along`). A station only drawn on built track counts as
  built for the lines that stop there, both ways, since they don't run before it is; lines that only pass it are routed again at Construct (`starts_anew`)), at a lent turn point (built
  stations or unbuilt stations on unbuilt track, not unbuilt stations on built track), or in a shunt right
  past a non-station switch (`shunt.rs`). A shunt passes stations with no platform on its track. On built track
  it also passes planned platforms on its track until construction, marked `past` under `View::Planned`. A shunt can follow built two-way track across several single-track pieces.
  A proposed turnback past a platform and a shunt against a track's way both require at least two tracks
  on each piece. One-way entries and exits use `StubTurns::shunt_in` and `shunt_out`.
  The train takes the first usable continuation at each joint or switch, avoiding busways and staying
  off tram track when coming from rail. A shunt is measured from the first switch on the way in
  that leaves room to turn on the final piece, unless the return passes both switches and a station
  separates them. Then the nearer switch with room counts. The train retraces the same track
  (`shunt_walk`, `reversal`) after running E = the longest train that the platforms
  of both runs' own stops take + 40 m; intermediate pieces run whole and the reversal pair runs the
  remaining stretch, drawn, timed and booked on those tracks. The first reversal after a run end's stop
  is that stop's turn and costs nothing more (including a fresh shunt); a shunt runs against a track's
  way only between that reversal and the crossover next to it (`wrong_cost` skips every move in the shunt).
  A reversal short of E follows the ordinary turn rules. It needs a stop, a track end or a turn point
  lent by an end stop that cannot turn trains. A station at a track end that is no stop of the
  line is turned at the same way, without stopping (T-3595: so building on from a loose end a line turns
  at, to a station, never leaves it nowhere to turn; Network::turn_end). An edit that builds past a
  line's track end routes the line again through its same stops in the same edit, never with more turns
  back.
  Nothing stores it: a reversal is two path entries arriving at and leaving a node on the same
  side, and stops are matched to the path so every reversal that is not a `free_turn` falls on a stop or a lent turn point. A line's
  partway reversals are its changes of ends per round trip beyond its line ends (open line 2, balloon lap 1,
  circle 0; `Network::partway`), wherever they happen. The
  route search may reverse at a hop's first stop for the line's turnaround less its dwell (`TurnCosts::change_ends(true)`), or at
  a track end on the way, or in a shunt, for the line's turnaround (`TurnCosts::change_ends(false)`) (T-5415, T-6027, `docs/track-rules.md` R21/R28: effective seconds only,
  no fixed reversal penalty; a hop given only the side it arrived by never reverses there). Away from a stop, braking to
  the reversal and starting again count too (`profile::stand_loss`), and so do the dwell, braking and starting of a second
  stand at the first stop's platform after a turn past it (`own_platform_again`); stop-insertion
  pricing (`choose_runs`, T-5685) compares every insertion slot on
  the one cycle router (`route_existing` + `line_cycle_cost`, else the proposer's cycle with the crossovers it lays
  (`propose_cycle`)), ranking by routed cycle time in effective seconds alone
  (real reversal dwell and turnaround are already in that time, with no extra reversal charge in `choose_runs`). A reversing train
  stands the line's turnaround there, not its dwell; its middle stands d short of the node on
  arrival and leaves from d past it in the run's unfolded offsets (`Run::jump`, the same place on
  the ground; d is half the train at a through station, half the platform at a dead end, half the
  train plus 20 m at a bare end, each at most half the way to the next place a train stands), so
  it is drawn jumping once as it stops. A turn back at no stop is no stop: the profile stands the turnaround
  there (`Run::ends`) and leaves it out of the stop times, so riders through it pay the stand in
  their ride. On 2+ track, a partway reversal at a stop gets an automatic blueprint turnback
  crossover where room fits (within 450 m of the platform along its own tracks, `THROAT_MAX_M`, R80, T-4860), matching
  termini. The stand is inside the run's duration, so the round trip, fleet
  and demand need nothing new; trains still enter and leave only at the two ends.
  **Loops** (T-798, notes/T-797.md): a line whose last stop is its first (three stops or more) is a
  loop. A **circle** carries straight on through its first stop A (its last
  path entry and first are a through move); a **balloon** turns back there (e.g. out along a stem,
  around a loop, back down the stem). Closing an open line stores `LoopKind::Circle`; a loop with no
  stored kind chooses circle against balloon by real seconds alone (`cost_s + dwell_s` against `cost_s`, tie to
  circle, T-6026). A reroute after a deletion or removing a circle's first stop never turns a circle into a
  balloon.
  **Turning around a loop at an end** (T-3021, T-5233, notes/T-2988.md): where track leads on from an end
  stop, never turning back, round and onto the line's own path headed back toward the other end, the
  line can be turned around it (`TrackApi::turn_end`, one edit) into a loop closing at its first stop, both ways
  unless the track allows only one lap (R62). Each lap keeps the stations either run stopped at: it stops there on every
  pass where a track running its way has a platform (`runs::lap_stops`), so one only one lap reaches is that lap's stop. A second lap that would miss every stop on the
  loop itself is no lap, and the line is One way (`runs::return_lap`); a loop with no stop of its own has both.
  The laps keep the platforms picked on the open line. From an open line
  either end may be turned (the line is reversed for its first end); a balloon's first stop's end can
  be turned later the same way, its stops from the first after the rejoin. Offered only when the
  turned line, routed on existing track by the same router and writer as the click, is at least as quick
  as the line now (fewer partway reversals per round trip only break a tie); finding the loop is one search per end, cut
  off at that budget. On a balloon, the open marker sits at its rejoin stop, read from the stored lap. At an open line's terminus,
  reversing in-place on a turnback crossover pays no mid-run reversal penalty (R100, `TurnCosts`),
  so a faster crossover always beats detouring around a far end loop (players who want a slower end
  loop can add a waypoint or exact stop).
  **Only the right click turns an end** (T-3140, `TrackApi::add_stop`, the line tool's click): a click puts
  the station in where `add_stop` puts it and never turns the line around a loop or sets it one way, so
  a line clicked onto a loop runs out onto it and back (both ways). A balloon's stem still grows past its
  turning stop (`slot_orders` tries the station before the first stop and after the last there, and `settle_edit`
  clears the loop kind during pricing as the commit does), so a loop
  turned early keeps working as the stem is clicked. A stem with a loop at each end becomes a circle round
  both with a right click on each.
  **A one-way circle's lone branch is its end** (T-3141, `Network::branch_end`, run by `set_line` on every
  line edit and load): a rail circle run one way whose trains turn back at exactly one place, a stop
  (a branch off the loop, run out and back), is started at that stop: the same stops round the lap and
  the same path, now a balloon, so trains turn there with the turnaround as at an end of the line, not
  a reversal partway. A circle run both ways, or with two such turns, is left as it is.
  **A loop stops at every pass** (T-3122, `every_pass`): after every stop edit of a loop line (a load
  leaves a saved loop's stops as they are), each pass of its path over a station it stops at is a stop,
  except one that would come straight before or after a stop at the same station (a turn around a loop
  with no stop of its own: one stop there). The path is kept. So a turned line's stem is served both
  ways, a circle whose way back runs down the stem stops there, and taking a station out takes every
  visit. Switching One way off gives the other lap its stops by `lap_stops` too. `open_loop` takes a loop back to the stops up to where
  they start coming back (a circle's closing stop off, a turned line's way back), keeping the way back's stops as
  stored (`runs::opened`, T-6030). On a loop set both ways, run 0 goes around one way and run 1 the other.
  As on an open line, a stop only one lap makes has an empty row in the other's list (`return_rows`), and laps that make
  their shared stops in different orders or start at different stations each have their own list and count as two one-way lines (`shared_order_differs`).
  Each lap has its own trains and ends at its starting station. A circle stands the dwell there and a balloon
  stands the turnaround. Where both laps share track in the same direction (an end loop's stem or a
  barbell's middle, `LineSvc::loop_meet`), lap 1 is offset so it passes the exit of their first shared
  track entry half a headway after lap 0 (for headway/count periods, weekends, and exact daily counts
  alike); circles share no same-direction track and keep offset 0 (R106).
  **One way** (T-2981, `LineData::one_way`, toggled in the line
  panel, `TrackApi::set_line_one_way`): run 1 carries no trains. Its lattice's `off` is infinite, so it has
  no departures, trips, account or boarding (its span is 0: demand sees no train due, T-842), and it takes
  no capacity (`LineSvc::live_runs`); the round trip is one lap (run 0 and the closing stand), the fleet
  any count, the running cost one way's train-km. Riders going the other way ride around the long way or
  take another mode. A train line starts both ways, a new bus or ferry line one way (`set_bus_line`,
  `set_ferry_line`); the flag stays on an open line, which ignores it, so it carries over opening and
  closing. Run 1 exists unless `line_runs_once` (`made` in `net/cycle.rs`), so a reopened one-way loop still lists and
  numbers its way-back stops and an exact ring set both ways lists both laps. The direction is the one drawn: no reverse state (redrawing reverses it); arrows on the map
  show it (T-2991, ui-map.md "Bus lines"). **How many laps a loop runs** (T-6122, `Network::runs_once`, D3, E9, E26, R62):
  a rail loop runs one lap iff it is set One way. A loop set both ways runs two laps or none: when
  one-way track leaves no return lap, `check_route_with` fails with `Issue::NoLapBack` and the line shows as broken
  through the normal broken/mend path, keeping its Both ways setting (nothing silently changes the player's setting).
  Closing an open line into a loop on existing track that goes around only one way sets it One way (`close_way` in
  `wasm/lines.rs`), since an open line has no direction toggle. End loops saved or copied at levels 42 through 95
  load One way because those versions only ran the first lap. Through level 41 and from level 96,
  the saved direction counts. If the old-save mend cannot restore a second lap in a 0.4 save (level 41 or lower), the
  line keeps its saved first lap when it passes, otherwise tries a new one, and is set One way (`one_way_old_loops`).
  A loop whose return run has track of its own (one leg of a split
  double each way) still runs both ways. **Which way a stop is served** (T-3122, `TrackApi::line_stop_ways`,
  `LineStats.oneWayAt`): a rail line run one way serves a station it stops at one way when its run passes
  the station only heading one way (the side of the station node its trains leave by; the heading is
  `node_heading`, the track's tangent there, radians counter-clockwise from east in the world frame);
  passing both ways, or turning back there, is both ways (a terminal whose loop has no stop, stopped at
  once, is both ways). Every other line serves every stop both ways. The map's half-filled markers, the
  stop list's half dots and the hover's chevrons all read this. Stops closed into a loop whose lap only runs out and back the same way (a
  lollipop's loop stops taken out, leaving A, M, A; it turns halfway and passes the same nodes back, past a crossover too) make no loop: a stop edit keeps the stops up
  to where the path turns, which becomes the line's end, a terminus rather than a reversal
  partway (T-1273, `edited_stops` in `sim/src/track/wasm/lines.rs`).
  There is no manual mode (T-3109 dropped T-3023's): a stop list never holds every visit by hand. A save that has a
  trailing `LMN1` block (lines once in manual mode) loads each listed line whose stops and path read the same both ways
  (`[A, B, C, B, A]`) as its open line (`[A, B, C]`, both ways; `save::decode::fold_manual`); any other
  listed line loads as the normal line with those stops. Nothing writes the block now.
  Empty and one-stop lines are valid inactive drafts with an empty path. Older saves can list manually ordered
  lines in `LHO1`. The reader skips those indices and loads the saved stops in order. R77 applies at the
  next stop addition or removal on a normal open line (T-6283).
  Copying preserves stops, exact path, cars,
  colour and custom badge as independent inputs, and starts with no trains (counts at 0, or a
  headway line's headways at none) until the player sets them, so a copy never doubles a
  service (T-1161); edits and removal are undoable.

#### Scheduling

- **Scheduling** (T-104, Anita): every line sets a whole number of trains on the entire line,
  both directions together, for **high, medium and low demand** (the column header is "Demand").
  High runs 6-20 (the morning peak, midday and evening peak), medium 20-24, low 0-6
  (`PERIOD_ROW`; Anita, 2026-10-27, T-1536) on every kind of day. The track side keeps its figures
  per period (`SLOTS`, slot = period, T-3542); a row's periods share its first period's slot
  (`Network::period_slot`), so only three are worked out. **Hours** (T-3542 stage 2, Anita
  2026-11-17): the five hours a line's day splits at (`params::Cuts`, 6, 10, 16, 20 and 24 at first)
  are the game's, or a line's own once it has its own periods (it keeps the game's hours as its own
  then; "Same as game" drops both). Whole hours, each stretch two hours at least (high on a line of
  three rows holds three stretches, so six), the evening may run past midnight. Demand's periods
  never move: a row reaching into another period is **averaged into that period's slot**
  (`Network::mixed`, `Mix`): the slot runs the time-weighted rate of its rows (the settle counts each
  row's trains for its share of the slot's hours), each row's piece of it leaves at the row's own
  rate there (the slot's shared out by what each row's trains run, `place_tph`; on weekends its
  weekend trains, `Service::rest_fleet`, T-4227) and runs the
  timetable of its row's own slot where the row has one (`Hours::row_piece`, T-3931: its waits,
  round trip, spare time and phase, so the morning from 5 runs 5-6 as the morning does), departures break
  at the line's hours and at the period bounds (`service::Hours`, `day_stretches`), and demand reads
  the rate of the mean headway the period's riders meet, riders arriving by the period's shape and
  those in a piece with no trains left to the span (`Service::demand_tph`). A row's borrowed hours
  run no more often than the row does in a slot of its own (`running_borrowed`), and the lead and the overtake sweep's longest headway are capped at half and
  all of the line's shortest row (2 h and 4 h at the default hours, so those games run as before).
  Weekends keep the same hours. **Weekends** (T-3521, from
  GabrielMoraez's PR 13; `LineData::weekend`): Saturday and Sunday (a country's own weekend) and
  public holidays run a line's weekend trains; a superholiday's days and the weekend days a country
  works run its weekday ones (`rowOfIn` in `game/holidayCalendar.ts`, sent per line as
  `service::Cal`; `Boarding::kind_row` agrees). A line's weekends are a **percent** of its weekdays,
  10% to 200% in 5% steps, 100% at first: a count line's counts times the percent rounded up, a
  headway line's headway divided by it and rounded down to a whole minute, its count from the
  weekday round trip (and under 100% never more than its weekday count), and it keeps that headway
  as the weekdays keep theirs, its trains standing at the ends for the rest; a weekday edit moves the
  weekends with it. Or **manual weekend rows** independent of weekday settings. A headway set
  manually takes the trains it needs as the round trip changes. Without a round trip a line
  keeps its stored trains on both kinds of day. A line in an inactive city keeps its stored
  manual weekend counts until active again. A count stays fixed. Switching
  to counts keeps the current weekend trains and clears the manual weekend headways. The panel
  keeps the percent, and picking a percent again drops the manual settings.
  One edit sets every line's percent (`set_weekend_share_all`). Every line runs at once on weekends
  too, so where any line's weekend counts or headways differ from its weekday ones the weekends are settled on their own after the weekdays'
  (`TrackWorld::settle_weekend`: weekend counts use the weekday round trip that trains run
  on both days, with capacity limited by the weekend track, rates in
  `Network::line_tph_rest`, `rest_solved`), on a weekend service kept between edits (`svc_rest`,
  following each edit's rebuild; not saved, worked out again at the first edit after a load); the
  weekdays' figures and service are left to the bit. An edit settles and places the weekends of the lines sharing track
  with what it touched, directly or through others, as it does their weekdays. With no line's weekends other than 100% there
  is no weekend settle and every day runs the weekday pattern. A weekend-only edit settles only the
  weekends (no weekday settle, no demand solve). The track limit a line's weekend count is capped by and the panel shows on
  weekends (`TrackWorld::weekend_limits`, T-4728) is the shortest headway with every line's weekend rate
  (`line_tph_rest`) and trains, over the weekdays' service's occupancies (`Capacity::line_limits_at`); the weekdays' limit where no line
  runs other trains on weekends. The fleet a line needs is its most trains on
  either kind of day (`cars_needed`); running cost is per kind of day (`line_run_rates`). Saved
  in a trailing `LWE1` block (save level 21). A load keeps the exact saved weekend rates unless a
  line's weekend rate is past what its track carries on weekends by more than 0.01% (T-7499),
  a weekend headway runs more than 0.5% slower than set on full track or was set manually
  and runs that far behind without a matching saved hold, or a
  count line needs more or fewer trains than its weekend fleet on the drawn round trip by more than the
  settle's swing bounds, or a version before T-7654 held the line to another's headway at a merge. A saved hold matching
  the line, slot and exact rate stays valid even
  outside those bounds, since rebuilding end waits can change the trip. A stale line and those
  sharing its track settle their weekends again. Saves without end waits use the stored manual
  weekend counts until the weekday waits are timed, then check the manual headways. A line on a daily timetable takes its weekend rates from
  the timetable at the load. Without the block every line
  runs weekends at 100%. New rail lines start at 0 / 0 / 0 and each level is
  set on its own, so a line given trains at high alone stops at 20:00 (T-2123; the tutorial's last
  steps ask for trains at every level); bus lines start with buses at every level; zero means no new departures. The panel shows the integer allocation and resulting headway.
  Frequency is derived from the capacity-adjusted round trip, with a bounded solve on edits (at
  most 80 rounds, ending at the first round that changes no rate or round trip, T-747, or, where
  the rounds come back to a state seen before, at the round the cap would end on, T-3233, T-4194).
  A line whose round trip jumps as its rate passes a threshold (a hold, a wait at a passing station
  or a following loss coming and going) has no rate its fleet fits, and its shortfall circles. One
  within 0.05 trains of its fleet (0.25 on headways) that has changed sign three times without
  halving is settled on the side with trains to spare (T-1283). One whose circle reaches past that,
  within 3% of its trains (under one train on headways), whose shortfall has turned to one side
  three times at 80% or more of the first of them (a converging swing shrinks below that within a
  turn or two) is settled there (T-4239): on counts on the side its fleet falls short, the longer
  round trip, whose waits a circling local's trains need on their own timetables; on headways on
  the side with trains to spare, where the next settle buys it no train. Lines sharing track are
  settled this way one at a time, and settling one lets those settled before it (once a settle) show
  whether they still circle. Either stays so while its rate, round trip, trains and headway
  (and where its hours mix rows, its other slots' rates) are unchanged; a circle wider than both
  still runs to the cap.
  Extending track or changing congestion adjusts the headway while preserving the allocation.
  It never exceeds what the line's track can carry (6.2): trains beyond that wait at the ends.
  **Lines set by count at a merge** (T-7654): each runs the headway its trains and round trip give, as
  anywhere else. Two branches with nearly the same headway drift in and out of even turns over the day.
  Give both the same headway to keep them even (6.3 "Departures").
  An open line's round trip includes both runs and the stand at each end. Where a train carries on
  into the next run without reversing, it takes the usual dwell and holds the platform as a stopping
  train. Timetable slack still applies. A turn beyond the platform or a nearby turn using the end's
  turnaround still costs that turnaround once (`LineSvc::carries_on`). Route choice prices both ends
  as turns even when the train carries on (R100). Riders stay on there (T-6632, T-6855). A reversal on track beyond an end's stop is that
  end's turn, whether trains stop before or after it, so everyone disembarks.
  A two-way loop's lap is a run and its closing stand. Its round trip is twice the longer lap, and its count
  is even, half each way (the stepper moves by 2, headway mode doubles each way's count, an odd
  count from a save or an edit rounds up), so each way's trains keep the headway over their lap.
  Resources used by count schedules keep continuous delays so rounding cannot make the solve
  oscillate. Legacy saves preserve their original frequencies until a schedule is edited.
- **Headway mode** (T-625, `LineData::auto`, `Op::AutoTrains`): instead of a count per level a
  line can keep a headway per level, in seconds (0 is no service; the panel offers up to 4
  hours, `HEADWAY_MAX_S`, and down to what 1000 vehicles give, `headwayFloor`, T-5702: the day's shortest stretch of one demand level is 4 hours and the
  timetable lays at least one departure in each, so a longer headway would run more trains than it
  asks for; T-2519). Its counts are then derived: the fewest trains with round trip over headway, the round
  trip being the capacity-adjusted one with running, dwell, turnaround and waiting (`auto_trains`;
  the real headway may run 0.5% over the chosen one, so a few seconds of drift in the round trip
  buy no train, except a line timed with another running line at passing stations keeps its exact
  headway (`slack = 1.0`, T-5039) so the pair does not drift apart). **The headway set is the headway run** (T-2607, `Network::running_trains`): where
  the fleet's round trip leaves time over at that headway (one train an hour on a 38 minute round
  trip, say), its trains wait it out at the ends, as much at each as the spacing chose (half at each where
  nothing decides it), standing at the terminal platform (6.3 "Departures"), so the departures, the drawn trains, demand's rates and the running cost are
  the headway set's; the waits are not counted as terminal occupancy (6.2). Only a fleet short of
  the headway (the 0.5% above, or held by the track below) runs at its round trip over its trains.
  A line never has, runs or buys more trains than its track carries with the other lines as they run: past that its
  headway or count is set to what runs (6.2 "Capacity limits in the clock worker", T-7517). A shorter headway never gives fewer trains (T-7137).
  The panel stops at the same limit before it sends an edit (`line_held`'s limit and cap, `TrackWorld::count_caps`; ui-inspectors.md).
  A copy, the game's defaults and Construct are set to what runs like any edit. A game-wide change edits the lines
  following the game's schedule. Automatic follow-ups to line edits belong to those edits.
  A count takes the lowest limit across its row's slots, with single track's margin even for a
  lone train (`line_limits_lone`; T-3526), so a line of one train is
  capped by what two would meet, not by its lone figure (T-3201). Exact daily schedules are excluded.
  Every edit that changes the line, its track or shared track settles the counts
  again (`TrackWorld::settle_train_counts`: count from the round trip, settle the rates, repeat up
  to 5 rounds), and whole trains that full track would keep waiting at the ends (6.2) are dropped,
  so the fleet is what runs. On track exact daily trains alone fill past its
  capacity they are kept, held out of service, and a fleet short of its rate there counts as
  settled (T-752). A count that grows buys cars as any fleet growth does (6.4), and the
  edit that grows it is refused with nothing changed if the cash is short. A hand-set count ends
  the headways; switching to headways starts from the headway the current trains give. Switching
  either way buys and sells no train: that edit keeps the line's counts as they stand (T-752),
  except at a level with no trains, which takes its headway's count (T-849: a new line set
  straight to headways runs), following its round trip and trimmed of the trains full track
  leaves waiting as any headway line's (T-3482). Saved in a
  trailing `LAU1` block of the track save (line index and three headways, only when a line has
  them); a save without it loads every line by hand.
- **Departures** (`Service::run_deps`): per stretch of one level (consecutive periods at the same
  level: high demand's 6-20 is one stretch, `level_stretches`, T-1536; each day at its kind's
  trains, `Lattice::levels_on` and `slot`, T-3521) of the line's local time (T-309: its first
  stop's region's, `Lattice::shift`; a New York to Toronto line is on one offset, a London to
  Paris line would run on London's), the first departure half a one-way run before the stretch's
  start and then one a headway, until half a run before its end (T-835, `Lattice::lead`: the mean
  of the two runs at medium, at most 2 hours). So a train belongs to the period in force when it
  reaches the line's middle, which changes service on the hour; stops near the ends change up to
  half a run early or late. A loop's middle is half a lap from its first stop (the same figure), and
  both its runs leave A together. A stretch followed by no service (the evening before a line's night
  without trains, high demand before an empty evening) departs until its own end, so the line's last
  trains are not pulled early; it runs half a run longer at its level. Trains still run end to end.
  A whole-line fleet's reverse departures are offset by the forward trip so
  each train turns straight back; a headway line's by the forward trip and a share of the time its trains
  wait out (Headway mode above, `Service::spare`), so they stand that share at the last stop and the
  rest at the first (T-2607; the share is `Network::line_split`, below, 0.5 where none is set). A two-way
  loop offsets lap 1 by `(t0 + h / 2 - t1) mod h` at its first shared same-direction track entry (`LineSvc::loop_meet`,
  0 when none, R106), and `span::gaps` counts both laps together on shared hops (while `gap_pass` still moves
  only different lines apart). **Spaced from other lines** (T-1925, notes/T-1900.md D1): every
  departure of a level, both runs, leaves a phase after those times, under a headway
  (`Network::line_phase`, `Lattice::phase`), picked so the line's trains and those of each line it
  shares track, a platform or a flat junction move with reach the first place they meet as far apart
  as they can (`spacing::place`: per train of an hour, how far it falls short of half the smaller
  headway from the other line's nearest there, squared, summed; 24 phases tried a headway). At a flat
  junction move the trains need only the crossing's own time apart (120 s), not half a headway. A
  merge comes first (T-2960): it counts 25 times any other meeting (`MERGE_FIRST`), so lines joining
  one track take even turns there and the other meetings choose only among phases nearly as good at
  the merge. **Where the spare time stands** (T-2972, T-7106): a headway line's share of its spare time at its
  last stop sets its reverse departures without a train more or less. Each end has room for
  `(end_places - others) * headway - (end_stand + 60 s)` of spare per train (at least 0,
  `end_stand = close_stand + gaps_s`, `others` counting whole places `ceil((whole_stand + 60 s) / headway)` for each other running rail line turning
  at that station from the same end track, `TERMINUS_MARGIN_S = 60 s`). The share stays inside the range
  `[min(lo, hi), max(lo, hi)]` (`hi = min(1, room(last) / spare)`, `lo = max(0, 1 - room(first) / spare)`)
  that leaves the least spare beyond those rooms. Only lines with trains in a period count in it. A line that
  meets no other stands half its spare time at each end, within that range. Where only one end's track is shared
  with another running rail line (`spacing::seed_share`), the line keeps the share in that range nearest its unshared end (all
  at its own end when it has room; otherwise filling the shared end to its room and keeping the least
  overflow at its own end so only its own trains wait). Where both ends or neither are shared and it meets
  another, the share starts clamped to that range from where it stood and is placed with the phase over the 9
  grid shares inside the range (plus its current share). Meeting lines with spare time, those that shared track
  with the edit's lines before the edit or do after it (`spacing::beside`, `Begun::was_sharing`), are seeded before the edit's
  lines are placed (re-seeding the edit's lines if any meeting line moved); after that pass, meeting lines
  without a fixed share move only their share against them, and the edit's lines are placed once more if
  any moved. So both directions take even turns
  through a merge; a flat junction's crossing still weighs against the direction leaving it (up to
  about 1.4:1). A fleet set by count has no spare time and one phase serves both its runs. A pair
timetabled together (6.2, "Behind slower trains", T-2419) is placed the other way: each of the
faster line's trains as near as it can be to its place after one of the slower line's (the share of
half the smaller headway it is off, squared): `s` before the next slower train. A pair that passes at
passing stations (T-2231) is placed by what its overtake plan says each offset costs (T-3929), at
the stretch's start in each direction, as a share of the worst offset per train, plus twice a
merge's weight per train where the slower train that waits longest would wait more past the averaged
waits than the stand at its run's far end allows beyond 60 s (it would miss its next departure).
Greedy on
  edits: only the lines an edit changes directly are placed, in id order, against the others as they
  run, and a line keeps its phase unless another cuts that sum by more than 10%; so two lines on one
  track at one headway leave half a headway apart, and an edit elsewhere moves no one. Outside the undo
  history (a refused or trial edit puts the phases back), saved in trailing `LPH1` and `LSP1` (the
  shares) blocks and in the eras (`ERA2` on, whose reverse offset carries the share); a save without them has every line placed once, in id order, on load.
  **On weekends** (T-3735): a line whose weekend rates differ from its weekday ones lays out its weekend
  departures on its weekend headway and spare time, with weekend phases and shares of its own
  (`Network::line_phase_rest`, `line_split_rest`), placed the same way among every line's weekend trains
  (`TrackWorld::place_weekend`: the lines an edit changes, its weekend-only edits' too, with the weekend
  rates and headways swapped in). Every other line runs its weekday departures on weekends too,
  so the weekday pattern of every line is left to the bit. A line with no weekend phase or share stored uses its
  weekday ones everywhere (`LineSchedule::phases_of`): in the timetable, in an undo and in finding which lines an
  edit moved. A quieter weekend track cannot shorten
  the round trip used to set a count line's headway (`TrackWorld::drawn_trip`). The run times are the weekdays': weekend
  trains run their slot's timetable (6.2), and the weekend service's run times differ only where the
  holds do (DECISIONS 2026-11-20). Saved in a trailing
  `LWP1` block (save level 32); a save without it places them on load.
  **Nudged** (T-3742, notes/T-3742.md): a rail line's row nudged in the schedule panel's Offset column (1 min
  a click, 15 s with Shift, 10 min with Ctrl, within half its headway either way; wrapped into that where the headway
  is shorter since) is held: its slots (`Network::line_offset`, in the undo history as `Op::Nudge`, saved in a trailing
  `LOF1` block, save level 43) are never placed again, and their phases already include the offset. Weekends are nudged
  on their own (T-4510): a weekend row's offset and held phase are `Network::line_offset_rest` and `line_hold_rest`
  (`LOF1` too: slot plus 5, the phase's bits after the offset), read over the phase the weekend would run otherwise
  (`weekend_phase_of`: the line's own weekend phase, else its weekdays'), so a line running its weekday departures on
  weekends has its own weekend phase only for the slots held, and a weekday nudge no longer moves the weekends. A
  weekend nudge holds every line timed with the nudged one (any slot), so a timed pair keeps one `rest_on` and
  `timing::retime` keeps timing it. Back at 0 the row is released and placed again at its line's next edit;
  a line removed holds none, its undo holding them again. A line timed behind a slower one (`Capacity::follow_pairs`)
  holds no offset: a nudge of either moves the slower line's (up the chain), and every line timed with it by the
  same seconds, so passes and waits stay as sized. A nudge settles nothing. It calculates trips only where it moves the
  wait on a shared stretch (lines leaving one platform for one at the next stop, `span::gaps`, T-4514) by more than
  5 s since the network demand last got; other waits are by headway, and a stop's first and last trains, which move by
  up to the offset, reach demand at the line's next edit. A nudge cannot keep an express from catching a local far down a
  long stretch (its slower running above and the display guard keep it trailing). When the pattern changes (a new period, or an edit) a new
  departure closer than half a headway after the old pattern's last one is left out, so trains
  never leave a terminal in pairs.

- **Moved trains** (T-4511, notes/T-4511.md; `track/moves.rs`, `move_train.rs`): a rail or tram line's single departure moves earlier or
  later than its pattern draws it, the whole way along the line and one way only (a step 1 min, Shift 15 s, Ctrl 10 min;
  `Op::MoveTrain`: one undoable service edit with the edit lead, nothing to settle). No train enters or leaves service for it:
  a `Trip` carries its move and `hand_over` pairs trains by the unmoved times. **Range** (`move_range`, on each trip's own
  timetable as it runs now (`Trip::var`), so a slow train's waits for faster trains still fit, and with every day of the train's own
  kind, so next to a holiday it goes as far as it is then held at): later, its train stands at least `TURN_MIN_S.min(close_stand)` (60 s) at the far end before its next
  departure; earlier, the train that runs it stood that long at the first stop; a train going into or out of service has no stand
  to keep, so only its own line's trains limit it; at least the longer of 60 s and the line's
  longest `User::occ` that way from its own neighbours, so the order never changes; at most 12 h either way (`MAX_MOVE_S`: a move
  shifts a time of day), and stays on its own local day (never past the next midnight or before the last); on a running rail or tram line that isn't a circle (a circle's trains never stand at an end). Lookups
  widen by the line's own moves (`Service::move_reach`). A step past a limit goes to the limit; the
  next is refused with its reason (`Why`: Leaves, Arrives, Close, Far, Midnight, NoTimetable, Gap). **Kept**: the player's moves are the
  network's, per line (`Network::line_moves`): run, kind of day, seconds, own or with another train, and a key, the time of day of
  the pattern's point for the departure (`departure + shift + lead`). A departure takes the nearest key of its run within half
  its headway (`moves::secs`), so a move stays on "the 7:32" through a rate change, a new stop or a reroute. A move no
  departure is that near waits: not run, kept, saved and cleared by Reset. The seconds run are clamped to the room there is now on a
  day of the move's own kind, whatever date it is (`clamp_moves`, in `retime`). `Op::Nudge` rewrites the keys with the phases it moves; a line's removal and its undo carry its
  moves; a line with its ends swapped swaps its moves' runs; eras keep the moves they ran. Saved in `LMV1`, after `LOF1`, with
  the auto-space flags (save level 44). A line with a move is held as with an offset (`Service::move_holds`: `spacing::place`
  leaves its row). **Timed partners**: the trains `retime` timed directly with a moved train (`Service::pairs`, from
  `following` and `passing_waits`; one step, never through a partner) move by the same seconds as moves "with" it, the range
  the tightest of the group's (`move_room`, which the arrows' hover reads). Reset takes a
  partner's move away too, without asking for room. **Weekends**: a move belongs to its kind of day (`Move::row`); every line's lattice carries
  the line's calendar and never `rest_on`, so timed pairs stay timed; a weekend train moves alone. `retime` takes each train's
  moved stand off its room and checks it per train (`train_lost`, `floor`). **A train that has left** keeps running as it did:
  the arrows step from, and show, the seconds its departure is moved from its next day on (`Lattice::secs_now`). **Lies**: capacity's queueing and the spacing see
  the even pattern (a line placed later can meet a moved train); an uneven pattern's mean wait is longer than by headway, up to
  about half a minute where every other train of a 30 min row moves 6 min, and riders see it only at shared stops (6.3 above,
  demand-rules.md M124).
- **Stop time** (T-8314). In Exact, select a station above the departures board to set the minimum for each arriving
  train or tram visit separately, in seconds, minutes and seconds or a duration such as `5min`, up to one hour.
  Every departure on both
  kinds of day uses the longer of that time and the current vehicle type's normal dwell. Entering the normal time
  clears the choice. Passing waits come on top. A continuing end counts once, on arrival, and trains cannot leave
  early out of the extra time set there. Reversals keep their turnaround. The platform counts the full stop and
  its usual margin. Overload can add delay and require more trains but leaves Exact departures in place.
  The choice stays with the visit through edits and changes of train type (`LRS1` flag 64, seconds after the platform
  list). New visits and copies start without one. Confirming Simple drops all choices with the daily schedule.
- **Exact daily trains** (T-5116, pairing with T-3346 Exact mode; `track/daily.rs`, `Network::line_daily`, `Op::DailySchedule`):
  a rail line may switch from Simple (period-based) mode to Exact mode in the schedule panel, storing explicit sorted local-day
  departure times (`0..86400` s, up to 1440 per direction per day) for each direction (`run 0`, `run 1`; run 0 alone on a one-way
  loop) and optionally a separate custom weekend list. Switching to Exact keeps the line's trains (T-7586): it takes the current
  departures in whole seconds, without those its trains can't make (at a change of period the pattern has some that no train
  runs). On each kind of day with departures both ways, it balances the counts by removing one departure at a time
  from the longer list and checking the fleet again. It takes an interior departure with the closest neighbours,
  preferring one the player hasn't moved. With just two left it takes the last unmoved one, stopping if both moved.
  A train moved by more than about 30 s can still cost one more. Leaving Exact asks before dropping them and restoring period mode. Until then no edit to the line itself changes the
  Simple schedule it goes back to (`Traits.simple`), a change of train kind included; settings for every line (periods, hours,
  the weekend percent) still do. **Changing the count** (T-7587; `set_line_daily_count`, `step_line_daily_count`) never moves a train
  the player placed. A kind of day that is empty, or whose trains were spaced by their count with none moved, added or removed
  since (`Mark::even`, kept and saved, never worked out from the times), spaces only the chosen direction evenly at its new count (1 at 08:00; 2 at 08:00
  and 17:00; 3-16 across 06:00-22:00; 17-36 across 05:00-23:00; >36 across 24 h), with run 1 offset by run 0's trip and turnaround.
  On any other day, one switched from Simple included, + adds one train in the chosen direction in the middle of the widest gap between that
  way's first and last trains (the earliest of equals), or of the night where no such gap has 30 s, an empty way's at 08:00. - takes
  back what + added in that direction, press by press (`Mark::steps`). Typing a count, adding, removing or moving a train
  on that day, or reloading, clears both histories. With no + left, - takes out the train whose neighbours are closest
  together, never the first or last (of two trains, the later). A typed number adds or takes out until that direction
  has that many. Emptying all directions lets the next count space trains evenly again. An exact line in an older
  save counts as changed. The schedule window uses the stored second for each departure, even after it has left.
  The board inside the schedule window follows it. Running trains on the map and the separate station window keep their history. Individual trains may be added on the timetable or chart
  (`add_daily_train`), removed (`remove_daily_train`), dragged horizontally on the Marey chart (`move_daily_train`, 15 s snap; close to one where it meets a train coming the other way at
  a station on single track it takes that, [ui-inspectors.md](ui-inspectors.md) "The timetable chart"), or
  nudged freely anywhere in the 24-hour day (`move_train`, 1 min / 15 s Shift / 10 min Ctrl). Each departure takes the profile of
  the slot in force at the line's middle (`sec + lead`); slot and demand period rates (`Service::demand_tph`) are exact counts per
  period hour, and the physical fleet needed (`Service::daily_fleet`, `DailySchedule::fleet_needed`) is counted by running
  the day over and over until it takes no more trains (`daily::run_day`): a departure takes the train that last became ready at
  its end, else one with time to run over empty from the other end, else a train more. Each trip (and each empty one) is as long as its own slot's, so the busy
  hours' longer trips count (T-6278). A train may leave up to 30 s before its turn is over, at most a quarter of the turn
  (`LineSvc::exact_early_s`, which `hand_over` pairs the drawn trains by too); the more of the two kinds of day is bought (buying cars when the peak grows). Saved in a trailing `LEX1` block (after `LBO2`;
  flags 2 and 4, weekdays and weekends `even`: save-levels/T-7587.level), omitted when no line uses Exact mode.
- **The 90 s gap** (T-4552, T-4553, T-6454, T-6569; `track/gap_pass.rs`, `MIN_GAP_S`): at every stop where trains of two or more rail or tram
  lines leave one platform for the same next one (`span::gaps::shared_hops`), departures of different lines are at least 90 s
  apart on both kinds of day, wherever a train can move that far; one 90 s for trains and trams. It runs once per
  `TrackWorld::retime` pass, after the player's moves are clamped and before `timing::retime`, per component of lines joined by shared
  hops or trains timed together, each kept in `gap_cache` under a key of what it reads. An owed edit reads a line's own part of that key, and of the timing
  clusters' keys, only where the line moved since the run began (`timing::GroupKey`, T-7483). Each kind of day is worked out on one
  fixed day of the plain week (`timing::DAY_REF`, day 10 for weekdays and day 13 for weekends) from current timetables alone — never
  eras, shifts or the calendar — so moves depend only on current timetables, player moves and track. What it reads never depends on what it moved:
  each train's next departure and room come from the slot's own timetable and the player's moves (`line_trips_plain`), and the pairs
  moved as one are those timed together at the player's spacing (`timing::spaced_pairs`, cached per cluster in `Service::spaced`).
  At a pair under 90 s the train of the
  line that runs less often moves (the lower line id on a tie, the other where it can't), by the smallest shift that clears
  every shared stop it leaves, within the range's first two rules and its own local day (`moves::day_room`); trains timed together move as one group; the player's moved
  trains and their partners, a circle's trains and trains with no shared stop stay. Its moves are `MoveKind::Gap`, worked out
  again on every edit and never saved or held. Pairs no move clears are counted (`gap_pairs_left`, in diagnostics). A player's
  step is refused when it would leave a pair under 90 s that the other train can't move aside from (`Why::Gap`, naming the
  other line and when its train leaves). `TrackWorld::gap_on` switches the pass and the real-gap waits together (on in a
  game). **Lie**: retime's passing holds, worked out after, can bring a pair back under 90 s further down a stretch; two trains
  timed together at the player's spacing move as one even where the shift costs the second its own timetable (it then runs the slot's,
  held behind the first on screen by the train guard); a day that is a holiday or weekend for one line and a weekday for another
  (lines of two countries on shared track) is not paired across kinds of day; old in-flight trains finishing just after an edit are
  not spaced against the new timetable; and each day is taken alone, so trains either side of midnight (or in different time zones)
  are not spaced across the day boundary.
- **Auto-space** (T-4554; `gap_pass/auto.rs`, `Network::line_autospace`, `Op::AutoSpace`, the flag in `LMV1`): a per-line option,
  off by default. In each component's pass a flagged line's trains (line id order, time order, two sweeps) go to the place within
  their auto-space range (`Model::auto_range`), 15 s steps: as far as each train stands at the ends, stays clear of its own
  line's trains (the first two rules of a move), stays on its own local day (`moves::day_room`), and moves at most 30 min (`SHIFT_MAX_S`). A train stays put when
  the train before or after it on its own line is not one of the day's trains, or leaves the other side of a pause
  (`Model::at_edge`), so the service day never gets shorter or longer. A pause is a period of the line's own timetable with no
  trains, however short (`Lattice::pauses`); a long gap between trains is not one. The score is the least sum of squared gaps at the hops
  they leave, T-4514's wait over twice the day: at a shared hop every line's departures together, at a stop the line runs alone
  its own two gaps to its neighbours, so a line with a short shared stretch barely moves. A pause never counts in it: a train that
  may move has its own line running all through the gaps it changes. The player's moved trains stay; a weekday partner
  timed with a ticked train moves with it as one group (even on an unticked line), bounded by both trains' auto-space ranges.
  The 90 s pass then starts from where auto put each train; the moves are `MoveKind::Auto`, derived and never saved, and worked
  out again with every edit near them, not on a button. **Caveat**: as in the 90 s pass, each day is taken alone, so on a line
  running through midnight, trains either side of midnight (or in different time zones) are not spaced across the day boundary
  and neighbours in the adjacent day are treated as unshifted.

#### Trains on a running line

- **Trains join and leave at the ends** (T-206, notes/T-206.md). An edit that changes a running
  line's departures (its train count, a whole-line fleet's headway after track or congestion
  changes, its turnaround) takes effect at one game time (the edit's, a moment later for a train
  count, below; the map draws it then, or at once if the game is paused before that moment): departures before it keep the
  old pattern (an *era*, `Service::eras`), so every train already running carries on where it was;
  departures after it follow the new one. A train running when its profile changed is drawn from
  where it was (`Service::shifts`: at the same place, or at the same stop with the dwell it had
  left); only trains of lines the edit noted or whose pattern moved, and whose profile or path
  then differs, are worked out again (T-4133). At each terminal trains are handed over (`Service::hand_over`): a train that has finished
  its run and turnaround takes the next departure from there if it comes within that departure's
  headway (an hour at most). Its stand ends when that departure leaves, even if moved earlier, and so does its
  trip on the map (`shownSeconds` in map/profiles.ts): one train is never drawn on two trips.
  An empty terminal starts a train only if the line has room in its set fleet. Otherwise that
  departure does not run. A train that finds another already waiting, or no departure
  soon enough, leaves service at the end of its turnaround. A train standing at a terminal when a
  change makes its run quicker (its turnaround then ends before the change) waits from the change
  instead, for up to one and a half new headways, and leaves service no earlier than the change
  (T-2429). So an added train enters at a
  terminal, a removed one finishes its trip and leaves at a terminal (on a loop, a train finishing
  a run takes that run's next departure from A, standing there as the timing hold, and trains enter
  and leave service at A only), and headways even out as
  trains turn. At a change of period the new departures share the fleet already out.
  A train that had left service before
  a change never comes back. A line that had trains and stopped only to wait for its own unbuilt crossovers
  (`Service::waited`, not saved) gets no era when it runs again: its timetable's trains are out at once, partway along
  it too, as in an opened save (T-8373); where its trains had opened a moment before, only those that left since are out. Every other line that starts fills from its ends. In steady service with a fleet set by count every train is ready at
  exactly its next departure and nothing stands longer; a headway line's stand their share of the
  time over at each end. Each drawn trip names the trip its train
  runs next: the fourth number per trip of `TrackApi.trips` is that trip's profile (line, direction,
  slot and variant), NaN when the train leaves service, and it leaves at this trip's end. The app
  looks it up by those two (`nextTrip` in map/profiles.ts) and never works out its direction, so a
  selected train is followed onto its next trip (T-245), the same way around on a loop. Eras are dropped
  once no train of theirs can be drawn (an hour and 20 minutes plus the longest trip and two headways after the
  change); until then a save carries them and the shifts (T-1071, [architecture.md](architecture.md)
  11), so a game saved mid-change loads with its trains where they were. Deterministic: the drawn
  trips are a function of the service, its eras and the hour asked for, and every window agrees.
- **Changing a train count** (T-229, notes/T-229.md). The stepper shows the new count at
  once (`game/world.ts` `pendingRowTrains`), and clicks made while an edit is in flight are folded
  into one edit sent when it lands. The headway stepper (`pendingRowHeadway`) and the train length
  stepper (`pendingCars`, T-1526) work the same way, each click counting from the length shown. The worker sends a service-only state for it: no geometry
  moved, so it skips rebuilding the renderer's buffers and the main thread swaps in only the new
  run profiles (`renderer.setService`). A count or headway edit takes effect a moment ahead of the
  clock (T-1071, notes/T-1071.md): the clock worker's lead is 0.25 s plus twice what its last such
  edit took it, at most 2 s, of wall time at the clock's rate (`serviceLeadS`, `TrackApi.
  set_edit_lead`; nothing when paused), and the state carries that game time (`effectiveAt`). The
  renderer stages the state (`renderer.stage`) and puts it in, with the trips of its version, at
  the first frame at or past that time, so the old and new service draw every train at the same
  place when they swap, however fast the clock runs. The edit's charge, fleet and panel figures change at once.
  Any other state puts in the staged ones first.
- **Trip times on the stops list**: each stop shows the time from the start of the line, next to
  the station (e.g. Grand Central 1m23s, Long Island City 2m59s), and the panel shows the whole
  round trip.

### 6.4 Costs and money

#### Construction prices

Money is present, not tight: construction, train purchase, operating cost per
train-km and car-km, a player-set fare curve by distance. One price list worldwide. Track costs a **base of
US$75M per route-km of double track** (single track 0.6x, high-speed track 1.5x, T-817; ramps at
the dearer level) times a
multiplier per level (Anita, 2026-11-02, T-1928, T-2017, notes/T-1897.md: round numbers, +1 and -1 at 1.0).
Ground is the cheap level, as open country is; in a city it pays for the roads it crosses (below). A
bored tunnel is near a cheap-country metro such as Korea's or Spain's, about
US$100-150M a tunnelled km with its stations (T-805):

| Level | +5 | +4 | +3 | +2 | +1 | 0 | -1 | -2 | -3 | -4 | -5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Multiplier | 3.0 | 2.5 | 2.0 | 1.5 | 1.0 | 0.5 | 1.0 | 1.6 | 2.0 | 2.4 | 2.8 |
| US$M per km | 225 | 187.5 | 150 | 112.5 | 75 | 37.5 | 75 | 120 | 150 | 180 | 210 |

Past +1 each level up adds 0.5, past -2 each level down 0.4 (T-3691 carried both on). Tram track's table is rail's
less 0.4 off the ground: 2.6, 2.1, 1.6, 1.1, 0.6 from +5 to +1 and 0.6, 1.2, 1.6, 2.0, 2.4 from -1 to -5.

In a **sandbox** game [T-728] every price, fare and cost is the same, but no edit is refused for
money: it pays, and the cash may go below zero (the cash is not shown; docs/ui-panels.md).

- **Over or under water: track's multiplier +2.5** at any level (T-1890, T-1928: a +1 bridge is
  3.5x, a -2 tunnel 4.1x). Stations, junctions and crossings over water cost 2x. At level 0 a short
  crossing still pays the water surcharge (6.1, "Water, bridges and ramps"). Water comes from a
  mask in the pack (T-030), and outside every pack's mask from the world's coarse mask (T-1285).
- **Long water** (T-1930, Anita 2026-11-02): a viaduct (+1 and up, the bridge a ground segment
  becomes included) or a cut and cover tunnel (-1) is refused over more than 30 km of unbroken
  water, including for a cable (`WATER_SPAN_MAX`, `Issue::WaterTooLong`; Hangzhou Bay's rail bridge is 29 km), counted
  along the track and across edges that meet at a node in the water. Bored tunnels (-2 and down) have no
  limit, and a bored stretch ends the count. No depth is known, so there is no depth rule. Track
  already built is not refused again, but an edit touching it is checked.
- **Terrain** (T-1270, Anita 2026-10-25, design notes/T-1270.md; added, not multiplied, since
  T-1890): each zone's ground is in four classes, and track at elevation -1 and up adds the class's
  surcharge to its level's multiplier; bored tunnels (-2 and down) cost the same anywhere. So in
  mountains a tunnel is the cheapest way through, then ground track, then a viaduct. Over water
  only the water's +2.5 counts. A ramp is charged at the dearer of its two levels with the surcharge
  counted. Stations, junctions, crossings and upkeep take no surcharge; nothing is refused for
  steep ground; grades do not slow trains.

  | Class | Flat | Hills (low) | Hills (high) | Mountains |
  |---|---|---|---|---|
  | Mean 30 m slope over a cell | under 2.5° | 2.5-5.5° | 5.5-11° | 11° and over |
  | Ground around it (the cap) | under 1.25° | 1.25-2.5° | 2.5-5° | 5° and over |
  | Surcharge at -1 to +5 (`TERRAIN_SURCHARGE`) | +0 | +0.5 | +1.2 | +3 |
  | US$M a km at ground level (0.5 +) | 37.5 | 75 | 127.5 | 262.5 |
  | US$M a km on a +1 viaduct (1.0 +) | 75 | 112.5 | 165 | 300 |
  | US$M a km in a -2 tunnel (1.6) | 120 | 120 | 120 | 120 |

  The classes come from GEDTM30 (OpenGeoHub's bare-earth terrain model at 30 m, CC BY 4.0, T-1854)
  by `pipeline/world_terrain.py` (with `zone_terrain.py`'s classes) from the intermediate in
  `data/built/terrain-fine-world/` (`terrain_fine.py`): the mean slope of the 30 m pixels over each cell of a world lattice of 1/960
  degree (about 115 m north-south), classed, a 3 x 3 majority filter (drops single-cell specks, keeps
  a valley floor two cells wide), then capped at the class of the ground around it: the slope between
  the 1/240 degree mean elevations, about 920 m apart (second row), taken bilinearly at the cell's
  centre so the cap's borders follow the ground at 115 m and not in 460 m squares (T-3372), since 30 m
  bare earth still carries towers and raised roads that would read as hills in dense centres. Before any of that, tower
  fields are cut out of the 30 m surface (`terrain_fine.tower_ground`, T-1881): built-up land (GHSL
  built volume at 1 km, CC BY 4.0, at least 5 m of building over the cell's area) whose 30 m surface
  is rough (the rms about a 60 m smoothing, over about 150 m: from nothing at 5.5 m to all at 8.5 m),
  on ground whose low envelope (an opening of 600 m half-width, smoothed) slopes under 3-6°, takes
  that envelope's height. Midtown Manhattan stood 50-100 m above its streets in GEDTM30 and Chicago's
  Loop the same; built hillsides (San Francisco, Seoul, Wellington) are smooth or steep and keep
  their ground. Worldwide, by degree block (T-2901): one gzip file per block of land
  (`data/terrain-world-v2/<la>_<lo>.terrain`, `pipeline/world_terrain.py`; 19,341 blocks, 0.75 GB, 960 x 960
  cells, `cost::ClassGrid`, 230 KB a block in memory) and `index.bin`, the list of which blocks have a
  file. A block not listed is open sea or Antarctica, flat, with nothing to fetch. The clock worker
  fetches the blocks under what the track model prices and what the view reaches (zones.md 6). No
  preview or edit waits for one: track drawn before its block lands is priced on flat ground and priced
  again when it lands, the blueprint quote following. A game being opened waits for the blocks under
  it, within 15 s, so its Built figure is right from the first state; one later than that reprices its
  stretch when it lands (Built moves, no cash). Construct and Rebuild wait for terrain blocks and water data
  under the track they will build or change, including planned tracks on built pieces, approaches
  in the rebuild price and moves that belong to the selection. Stations need water data even when
  built alone. Construct all respects the switches. A selected piece, station, line or move group
  can be built even when switched off [T-7238]. The wait lasts while downloads keep landing.
  The edit is refused ("The terrain here did not load. Try again.") once what is still missing
  has not changed for 20 s or one of
  them could not be had, so nothing is paid on a guess (T-2613, T-7122). A listed block that answers 404, or
  bytes that are not a block, is a failure like any other, never flat. A download gives up after 60 s; a
  failed one still needed by the view or by track on the map is fetched again 2 s later, doubling to
  30 s (the status tag says so, ui-panels.md). Blocks stay in the track model while an edge stands on
  them or the view has them; the rest beyond the newest 300 are dropped. Track is charged by hex (T-2890, T-3372): a point takes the class of the lattice cell
  under the centre of its hex (`cost::hex_centre`), pointy-topped hexes regular on the mercator plane, 1/768
  of a degree of longitude across (`TERRAIN_HEX`, about 110 m at 40 N), the same hexes the build tools'
  wash draws, so a hex that looks like hills is charged as hills. Each edge keeps
  its spans of rough ground (`Network::edge_terrain`, sampled every 25 m, `TERRAIN_STEP`); a block
  landing reprices only the track inside its box. The track tool's tag gives the roughest class a
  segment crosses where it is charged with its surcharge ("Mountains +3.0x", T-1394, T-1890), and
  "Water +2.5x" when it crosses water (T-1887); its multiplier includes both, and the blueprint breakdown has a
  Terrain row per class with what the ground adds.
- **Road crossings** (T-1929, Anita 2026-11-02, notes/T-1929.md; US$10M since T-2732): track adds **US$10M for each road
  it crosses at level 0** (`ROAD_CROSSING_COST`; its height under half a level, so the low half of
  a ramp too), standing for the knockdowns and road works of a city. Roads are the basemap's zoom
  14 lines (OpenMapTiles `transportation`): trunk, primary, secondary, tertiary, minor and busway
  count 1, a motorway 3; service ways, tracks, paths, and any road on a bridge or in a tunnel count
  none. A road meeting the track at under 20 degrees is run along, not crossed (T-3129), so track on a road does
  not pay for its fit wandering over the road's centre line. A divided road is two lines, so it counts twice. So ground track through a dense centre
  (11-13 crossings a km) costs about US$145-165M a km, more than a +1 viaduct (dearer from about 3.75
  crossings a km), and in open country (under 1 a km) about US$40M. The clock worker fetches the tiles from the basemap's own server (the URL template the page
  sends, `roadFeed.ts`, decoded by `map/roadTiles.ts`) under each route preview and under the
  blueprint after a load, and puts each in the track model (`TrackApi::add_road_tile`,
  `track/roads.rs`: in Web Mercator tile units, indexed 32 x 32 cells a tile, never dropped in a
  session). Like terrain, each edge keeps its crossings' chainages (`Network::edge_roads`, the
  alignment sampled every 20 m, `ROAD_STEP`; none on track wholly half a level
  or more off the ground, which can never be charged). Each crossing is found in one tile, so a
  tile landing adds its own to the edges near it (found in the 1 km edge grid) and changes nothing
  else; a split, a reshape or a load works them out from the tiles in hand, nothing is saved.
  No preview or quote waits for tiles: one priced before they land is asked again when they do, and
  Construct and Rebuild wait for road tiles under the same pieces as terrain blocks, however long
  they take while they keep landing. The edit is refused ("The roads here did not load.
  Try again.") once what is still missing has not changed for 20 s or one cannot be fetched, so nothing is paid on a guess (T-2613, T-7122; a 404 or 204 tile
  has no roads). The blueprint quote has one "Road crossings" row, kind 7,
  the weighted count and price.
- The Build tab shows only the multiplier and price of the level currently selected, not the
  whole table.
- Stations (200 m, two platform tracks), US$M: a fixed 50 that every station has wherever it is
  (platforms, halls, systems), plus a part by level, 25 at grade, 25 + 15 a level up, 50 + 25 a
  level down: 75 at grade, 90/105/120/135/150 at +1 to +5, 125/150/175/200/225 at -1 to -5 (T-1267, T-3691). So a ground
  station costs half a -2 one, where ground track costs under a third of -2 track. Scaled by
  `0.4 + 0.6 x length / 200`.
- Junction: 0.25 km of track at its level; a flyover adds 0.6 km one level away from the ground (toward it
  from +3 and -3 out); flat
  crossing 0.1 km (cheap to build, dear in delay). Station upgrades (6.1, T-1281): a terminal
  1 km of track at the station's level (US$37.5M at grade, US$120M at -2, 2x over water; a tram stop's at the tram kind's table, T-3574: the same US$37.5M off street at grade, US$7.5M on a street), passing
  tracks the platform plus 0.4 km of it, 1.5x on high-speed track (US$22.5M for a 200 m station at
  grade, US$72M at -2; T-2231), park and ride US$20M (US$5M at a tram stop, T-4344), waiting room US$5M, a passage US$10M plus US$90M a km, a station building US$2,000 a m² of floor (T-2217).

#### Blueprint, trains and running costs

- **Blueprint, then construct** (Anita, 2026-10-09). New track, stations and junctions are drawn
  as a **blueprint**: free, freely edited and undone, drawn faded, shown with its total cost. The
  player pays when they click **Construct**, which builds the blueprint at once if the money is
  there: all of it, what one line still lacks (the line panel shows its price), one stretch of
  track, or one station. Only constructed track carries trains. Lines can be planned over
  blueprint track: they show their stop times, and run (load capacity, have trains, count for
  demand) once every edge, station and platform they use is constructed (`Network::line_constructed`, `service/build.rs` `build_line`),
  so a line drawn over constructed track runs as soon as it has trains; Construct with nothing
  left to build is refused with the issue `NothingToConstruct` (T-849).
  **A partly built line** stays planned (no trains, no riders, "Planned" in the Lines tab) until all of its track,
  stations and platforms are built; stop edits, Construct and its price, and the line tool work on all of it, and the
  map draws it faded. A junction is paid when its third
  edge is constructed, a flat crossing when its second is.
  **Rebuilding constructed track** (T-3059, Anita 2026-11-10; `rebuild_pieces`, `rebuild_quote` in `wasm/rebuild.rs`):
  constructed edges and stations change level (as `set_edges_level` does for blueprint) and track changes
  between regular, high speed, tram, monorail, rubber-tired metro and maglev, in place, with the same edge, node and station ids, so lines,
  names and upgrades stay and no train is removed. **Stations go with the track** (T-3241, Anita 2026-11-11):
  a station on the picked track goes with it, picked or not. At a joint this includes a platform on the picked
  piece within one level's ramp length of the end. A station on the neighbouring piece stays, as does a built
  station beside a blueprint pick. The ramp on the track beyond starts 2 m past the joint or the end of any
  platform reaching over it. It uses the piece's own ramp length per level, or the shortest if needed on a piece
  with no other ramps. It goes where the least track changes height, and the piece's corners stay. The nearest ramp
  already on that piece is the station's, and goes first, when it stands where the station would lay one of its length now
  (as near as it goes or, only where that isn't clear of other track, moved clear of it), whoever laid it (`stands_at_station`). Any other ramp is placed
  track and stays, unless the new one has no room in front of it: then the two become one. Where the
  next piece has no room it moves whole and the ramp runs on through plain joints, up to 8 pieces. A piece
  with a station on it can take the ramp before the platform but never moves whole outside the pick. Track that
  runs on to another station that moves, or back into the pick, moves whole; a short piece to a loose end moves
  whole with its end; a station at a dead end just moves. A station whose ramp has no room (a junction or a
  station that stays too close, constructed track beyond a blueprint pick) stays, and the picked piece ramps to it
  inside itself as for any staying end. Any picked piece whose end stays at another level (a joint with unpicked track,
  a junction, or a station that stayed), straight or with corners, ramps inside itself from that end (starting 2 m past
  any platform reaching in over the joint, ending before any platform on the piece, using its own ramp length per level
  or the kind's shortest where that fits); with no room it is refused, saying there is no room to change level.
  The whole pick is tried at once; a refusal blames the pieces its problems name (a ramp with no room, a crossing between levels,
  for a problem on the track beyond, the picked piece at that station), which stay as they were while the rest
  changes whole, ramping only to them (T-3087).
  Crossovers follow when all their host pieces change. A change between join groups (R109) needs every piece
  joined to the selection. If one cannot change, its whole connected group stays. Cable and busway keep their type.
  Rail and tram may join (T-3889), so a change between them takes any part of a stretch. It is tried whole, with its
  stations and lines; a piece refused (a curve too tight for trains, track under a train line, which would then run
  on tram track) stays and the rest is tried again, never one group or piece alone. Stations on track that changes
  family get a platform their new kind allows (a tram stop's 20 to 80 m, a rail station's 60 m and up; a piece that
  would leave a station where the two meet is refused), and lines on it take the type their stops then give (`Network::store_type`), with its
  dwell and turnaround, and 2 cars on a tram line that had more than 4. It is one final edit (undo is cleared) that pays the full price of the changed edges, of the
  stations whose level at the platform middle or track type changed and of every station whose track changed family, of the track beyond
  the pick as far as it changes (its track and road crossings over that stretch), and of each pair of built pieces whose flat-crossing cost changed, as if built new at the new
  settings, with nothing back for the old (`TrackWorld::commit_edit`, `EditMode`), plus the trains the lines
  then need. The quote includes replacement trains when lines change type. The Select tool's bar does it ([ui-building.md](ui-building.md) "The Select tool").
  A rebuild takes whole pieces and never changes how many tracks they have: that is Add a track's and Delete's. A
  station on a picked piece changes with it, charged as a station at a picked piece's end is, and a ramp beyond keeps
  off the platforms of stations on that track. Only the Delete tool names a part of a piece: the stretch between two
  cuts or between one and the piece's end (`delete_stretches`, T-4518, T-7763), where stations on the piece and planned branches and
  crossovers joined to it are its cuts (`pick_cuts`).
  An unused blueprint extension leaves a constructed line's endpoint stopping position, run
  time and capacity unchanged. Planned lines preview the full planned station geometry (T-108).
  **Disabled blueprint** (T-333, T-6362): a blueprint edge or station can be switched off (`off` on
  `EdgeData` and `StationData`, an undoable edit, saved as spare flag bits so an old reader
  ignores it). A station and each piece of track under it keep their own built state and their own
  on/off switch: Disable and Enable change only what is picked, a new station starts enabled even
  over disabled track, and a platform added to a station takes that station's setting.
  Construct all and its quote build what is switched on and leave out what is switched off. A junction or crossing
  is priced only when the included pieces complete it. Lines can still plan over disabled track
  and the player can reshape it. Construct on a line, station or piece builds the selection even
  if disabled, clearing the switches on what it builds. Constructing a line also constructs the
  track under the platforms it stops at; constructing a piece builds that piece alone. Splitting keeps the switch on both
  halves and joining only merges pieces in the same state.
- **Removing constructed track refunds nothing**, and the game asks before doing it (T-096). Undo applies to blueprint edits, lines,
  schedules and removing constructed track or stations (T-1649: the undo puts back what was
  removed, free, charging only trains it needs). Any edit that charges for something built is final
  (`EditMode::charged`), as is removing a constructed bus route (no track to put back): they clear the undo
  history, so undo never builds anything for free. The exception is a crossover the game built for an edit, as Edit stops
  closed (T-8352, `EditHistory::Built`, `world/again.rs`): undoing the edit that needed it takes it back and gives its price
  back, and redo builds and pays for it again, refused if the cash is short. One an earlier edit needs stays built. Trains stay bought.
- **Trains** (T-028): a 20 m car costs US$2.5M, a high-speed car US$3.75M (T-817), a tram car US$2M, a monorail
  car US$3M, a rubber-tired metro car US$2.5M, a maglev car US$10M. The network owns cars of
  each kind apart, and spares of one kind never serve another: a line switched to high-speed
  trains buys its cars beyond the spare high-speed ones, and its ordinary cars stay as spares (and
  the same the other way). The running lines need
  their busiest schedule's trains times their cars. Any edit that makes them need more than are
  owned (a construct that starts a line, a larger allocation, a headway that needs more trains,
  longer trains, or an undo) buys the difference with it, and is refused with nothing changed if
  construction plus trains is more than the cash. Placing a station, removing one, deleting track, deleting or copying a line, and editing a rail line's stops or route are never
  refused for money (Anita 11-25, T-4272, T-6460, T-6567, T-7238): they build nothing, and the cars they make the running lines need are
  bought right after their answer, once their services are worked out, with any the running lines lacked before it,
  the cash going below zero if short as a loan payment can, and a notice says what they cost (an undo of one buys only
  what it needs then, as any undo). Cars are never sold or refunded: those a line no
  longer needs stay in the depot as spares and serve the next line that grows, any line's (T-631).
  A loaded fleet counts as already paid. A game that opens short of cars, buses or boats (an update
  can make trains need longer for a round trip) buys them as it opens [T-8016], at the usual price,
  the cash going below zero if need be, so no later edit is refused for them; the same notice says what
  they cost once the loading card is gone. A sandbox game, a new game from a real network and a shared
  game only looked at pay nothing. The Money tab's **Vehicles** list has a row per kind owned (train cars, high-speed
  cars, tram cars, monorail cars, rubber-tired metro cars, maglev cars, Standard and Articulated buses, each boat size): its name, a bar and the count [T-7679]. The bar's
  length is log(1 + owned) over the same of the kind owned most; its parts are true shares: in use (the kind's color,
  `TRANSIT_COLOURS`), what the running lines run at the demand level in force on each line's own clock (`vehiclesInUse`);
  not in use (the same, faded), needed only at other hours or by a line not running, an inactive city's too; spare (tan),
  owned beyond what the lines need. The three add up to the count. The line
  panel's train buttons say in their hover what a step buys or frees; the blueprint quote and a
  planned line's Construct button include the cars.
- **Running cost** US$4 per train-km plus US$2.50 per car-km (trains an hour at the current level
  times the combined distance of the runs carrying trains, including track past a stop used to turn
  back and counting a one-way loop once, `LineSvc::lap_m`,
  times 4 + 2.50 x cars: a 4-car train US$14 a train-km, 9 cars US$26.50, 12 cars US$34; under real
  figures so fares can cover it, T-805, T-807, T-8182, real figures in research/running-costs.md;
  each train type's in `TRAIN_TYPES`; high-speed trains US$5 a train-km plus US$3.50 a car-km,
  T-817, T-867; monorails US$2 a train-km plus US$2.50 a car-km, T-8506). Maglev trains pay US$10 per train-km plus US$5 per car-km worldwide. Their distance fare above the base starts at 1.25 times the usual fare, as high speed's does.
  **Line speed limits** (T-8489) reduce both rates on weekdays and weekends. Between each pair of stops,
  compare the limit with the highest speed the train would reach without it, keeping track restrictions
  and ignoring waits for other trains. The saving grows linearly from zero at that speed to 10% at 70%
  of it and stays at 10% below that. A stretch with no speed or distance saves nothing. Average by distance
  over the runs carrying trains. Limits on pieces of track earn no saving of their own.
  **Other running costs follow the country** (T-2669, Anita 2026-11-06,
  notes/T-2668.md option N): these are US prices; a country's are them times (its GDP per head over
  the US's)^0.5 to a hundredth (`runScale`, game/income.ts: Mexico 0.39x, India 0.17x, Japan 0.63x;
  1 outside every zone), since running trains is mostly wages. A line pays the mean of its km's
  countries, each stretch between stops half to each stop's (its `run` shares, the same split as the
  region ledgers; `lineRunFactorOf`, `lineRunFactor` in game/regionMoney.ts), and so does a bus or ferry
  line. The track model gives each line's running cost an hour in each period, on weekdays and on
  weekends, at world prices (`TrackApi::line_run_rates`, with the trains that finish after service
  ends, "Fares and the ledgers"). The charge and every profit figure (line panel, Lines tab, Profit
  track display, edit note, leaderboard) and the points' cover are those times the line's factor, and a network total is
  the sum of its lines. Construction and trains stay at world prices; upkeep follows the country too (below).
  The Money tab's Running trains hover adds "Running costs in Mexico: 0.39x" for the country it shows,
  and the line panel's train length hover "Running costs on this line: 0.39x", where not 1.

#### Upkeep

- **Upkeep** (T-867, notes/T-867.md): constructed track and stations cost money every game day
  whether trains run or not, draining evenly through the day: a route-km of double track US$35k
  on the ground, US$50k on a viaduct (+1 and up), US$100k in cut and cover (-1) and US$130k in a
  bored tunnel (-2 and down), minus what the kind's trains pay ("Track upkeep by trains") (T-1931; figures Anita's, T-2619, 2026-11-06, after research/upkeep-france.md),
  so a tunnel's gains are mountains and long water, a
  viaduct's cheaper upkeep. An edge pays the dearest structure between its lowest and highest level
  (a ramp into a tunnel makes the whole edge a tunnel's rate; a -1 to -2 edge pays bored); a
  fraction of a level is blended (`cost::upkeep_km_along`).
  Each piece pays 0.2 of the double-track rate plus 0.4 per constructed track, regardless of direction
  (`tracks_share`). Four tracks on one piece pay 1.8 times the rate. High-speed track multiplies
  upkeep by 1.5. A constructed station pays US$40k underground (its level -1 and down, where its price takes
  the dearer step a level, 6.4 "Stations") and US$10k at grade or above (T-7996), either one times
  `UPKEEP_ONE_PLATFORM_SHARE` (0.6, Anita 2026-11-13) when its platform is on one track only: a one way
  station, or a stop on single track without a passing loop (`Network::one_platform`; the app reads the set
  from `one_platform_stations`); what is bought on a station 0.2% of its price ("Station upgrades", T-3922; the
  app reads each station's from `station_upgrade_upkeep`); junctions and flyovers
  nothing on top; blueprint nothing, and nothing in an inactive city (6.5, T-7505) (`UPKEEP_GROUND_KM`, `UPKEEP_VIADUCT_KM`, `UPKEEP_CUT_KM`,
  `UPKEEP_BORED_KM`, `UPKEEP_STATION`, `UPKEEP_STATION_UNDER`, real US$350, 500, 1,000, 1,300, 100 and
  400 times `ECONOMY`; `cost::track_upkeep_km`, `cost::station_upkeep`, `TrackApi::upkeep`; the app
  reads the two levels from `edges_info` and a station's from its own level). A line's share (`TrackApi::line_upkeep_periods`): each edge's
  upkeep split between the running lines on it by vehicles a weekday (buses on a busway), each station's between
  the running lines stopping there; what no running line uses counts only for the network. Its
  profit (line panel, Lines tab) is fares less its running cost and that share. By region, each
  edge's upkeep counts where its midpoint is and each station's in its own region
  (`upkeepShares`, game/regionMoney.ts). The ledgers keep it as `upkeep` beside `running`. Shown
  in the Money tab's Upkeep row, an Upkeep row a day in the station panel (constructed stations)
  and the track inspector , and "$X / day upkeep" under the Build tab's
  blueprint total (the pieces switched off left out); the Money tab's hover states the rule, and the track
  inspector's and blueprint total's give what applies to their pieces (T-7972). The panels' upkeep
  figures (station, track and the Build tab's) are in the alert red, as a cost [T-1893].
  **Upkeep follows the country** (T-7983, Anita 12-24): the prices above
  are France's, and a country's are them times its running-cost factor over France's (`upkeepScale`,
  game/income.ts: US 1.35x, China 0.53x, India 0.23x; 1 outside every country and for one without an income figure).
  The track model knows no countries and gives the total and each line's share at world prices. The clock worker charges
  that total times `upkeepSharesFor`'s `factor`, all upkeep at its countries' prices over all of it at world prices,
  worked out with the shares, at a load before the first trips too (`setUpkeep`, workers/clockWorked.ts). A line's share
  is the track model's times the mean of its km's countries (`lineUpkeepFactor`), so across a border it is near, not
  exact. A figure for one thing is what is charged; a list of prices keeps world prices with "Upkeep in India: 0.23x"
  under it (`upkeepHereLines`).

#### Station upkeep by riders

**A station's upkeep also follows its riders** (T-7996, Anita 12-24): a flat amount a day,
and an amount each time a rider boards or disembarks there, riders changing trains included, both at the country's prices
(sim `UpkeepRates`, times `ECONOMY`).

| Station | Flat a day | Each rider boarding or disembarking |
|---|---|---|
| Train, monorail, rubber-tired metro | US$10k | US$10 |
| the same, underground | US$40k | US$10 |
| Port or cable car station | US$2k | US$10 |
| Tram stop | US$2k | US$5 |
| Bus station | US$1k | US$2 |
| Street bus stop | free | free |

A bus's riders pay only at bus stations. A one-platform station's 0.6 is on the flat part only, and a station in an
inactive city has neither part. The rider part is each line's own, worked out with its fares from the same riders
(`useByStop`, `LineMoney.use`, game/moneyRules.ts) and paid hour by hour as the fares are, while the flat part drains
evenly; it goes in the same `upkeep` of the ledgers, by region where the line's riders board. A line's upkeep is its
share of the flat part plus its riders' and its trains' (below). A load whose clock is behind its ledgers gives back the upkeep they hold, as it
does the fares (`unsettleAfter`).

#### Track upkeep by trains

**Each train pays the track for the km it runs, and track itself costs that much less to keep** (T-7997, Anita 12-24): a kind's
rate is the ground, viaduct, cut and cover or bored one times the kind's factor, minus the kind's cut
(`TrackSpec::upkeep_cut`), and then its tracks' share of double track. A line pays for every train-km on top
(`TrainSpec::wear_train_km`).

| Track | Cut a km a day | A km of double track on the ground, on a viaduct, in cut and cover, bored |
|---|---|---|
| Train, monorail, rubber-tired metro | US$20k | US$15k, 30k, 80k, 110k |
| Maglev | US$20k | US$85k, 130k, 280k, 370k |
| High-speed | US$20k | US$32.5k, 55k, 130k, 175k |
| Tram, off street | US$10k | US$25k, 40k, 90k, 120k |
| Tram, on streets | US$10k | US$11k, 20k, 50k, 68k |
| Busway | none | US$35k, 50k, 100k, 130k |
| Cable | none | US$10k on a viaduct, its only structure |

A maglev train pays US$10 a km, other trains US$50 and a tram US$25. Cabins, buses and boats pay nothing. The trains' part is a share of the line's running cost at world prices, by the cars its
trains run (`wearShare`, game/runningCost.ts), at its countries' upkeep prices. The share factors out any speed limit
saving so upkeep per train-km stays the same. The clock charges it evenly within the hour
as running cost, into the ledgers' `upkeep`, by region where the line runs; `lineWearADay` is the page's figure for a day.
It is on top of the flat part: `MoneyState.upkeep`, the track model's figures and a piece of track's own have none of it.

#### Fares and the ledgers

- Running costs, upkeep and **fares**
  are settled by the clock worker into the cash and a ledger per day (days older than 120 fold into one entry per Monday
  week cut at month starts while the ledger spans at most 90 weeks, and into one entry per calendar month once it spans
  more, where the History chart groups by week or month anyway, `workers/ledgerFold.ts`) and per hour (48
  kept, T-447) as the game runs, not once an hour (T-284). The ledgers hold one entry per day or
  hour (or folded week-part / month, keyed by its earliest day), in order; a day runs midnight to midnight in the start zone's local time, an hour is the
  clock's ([world.md](world.md) "Local time", T-2271); a load merges any day or hour an older save lists twice. Money time never goes
  back: a clock set behind the time already settled adds nothing until it passes it, and a charge
  meanwhile lands on the latest day. Both threads time the clock on `performance.timeOrigin +
  performance.now()`, never `Date.now()`, which drifts from it (T-488). Each clock message carries
  the load it follows, and the worker ignores one sent before the main thread saw the latest load,
  which still holds the previous game's time (T-715). A load settles again from the save's clock, so
  ledger entries after it are dropped and their net returned to the cash (the running cost worked
  out again on the loaded network at the rate the kept whole days show); edits' charges in them stay, on the clock's day. After a load the main thread sends the
  income, region shares and points again even when they match the last game's. **How much each
  game hour gets** (T-736, `app/src/game/moneyTiming.ts`): demand gives fares and rides per hour of
  each period and kind of day, the timetable each line's running cost per hour of each period on
  weekdays and on weekends, its country's holidays running the weekend's (`costHour` in
  `app/src/game/runningCost.ts`). The running cost paid is the sum of the lines', and the line and
  region histories keep the same figures. An hour's rides
  are the period's spread over its hours by the boarding account's arrival shape (6.6: tent, falling
  or valley, at the busiest-hour factor of that kind of day), counted when riders set out; its fares
  and points follow the same shape but land as the ride ends, spread over a trailing window as long
  as the network's typical one-way run (each running line's one-way run at medium, weighted by its
  car-km; at most 2 hours); its running cost is the timetable's car-km spread over the same window
  moved half its length earlier, as trains leave half a run before their period (T-835) and keep
  running into the next; a period followed by no service on that kind of day has its line's half run
  (`LineSvc::lead`) added a day, spread over the period (in `line_run_rates` itself). So no period or day
  change is a cliff, a ride late on Friday pays on Saturday, and any run of whole days with the same
  tables keeps its totals. **Within the hour**, its fares are paid as that hour's trains pick up
  riders (the boarding account's trains leaving platforms, 6.6, weighted by the riders each takes;
  evenly in an hour without one), its running cost drains evenly, and both are paid in full by the
  hour's end. The worker settles and sends the cash and today's
  and this hour's ledger four times a wall second while the clock runs; the top bar shows the cash to the dollar,
  and only it and the Money tab's cash, Today column and History re-render. **What runs or stands in a city whose data is missing neither
  pays nor earns**: while a city the network reaches has no riders in the figures shown because its own pack failed
  (`missingCities` in `app/src/game/demand.ts`, sent with every demand feed), the clock leaves out its part of the flat
  upkeep and of each line's running cost, and the same part of the line's fares and of its trains' and riders' upkeep
  (`charged` in `workers/clockMoney.ts`). So a line wholly inside earns and costs nothing, one half inside (by its route's
  km) half of both, and blocking a file earns nothing. Both start again with the first figures that include the city, and
  nothing is paid back. Riders and points that could be worked out still count; loans, purchases and construction are
  charged as ever. A city still in the figures shown, kept ones included, pays and earns as usual, as does one whose market
  pack alone failed. Prices, profit figures (a line's past 24 hours of fares among them) and the points' cover keep the
  full fares and cost. Figures short of a missing city are not kept for the next load. The fare for a trip
  follows one curve of trip length for the network, set in the Money tab [T-883, T-1112, T-1143,
  `app/src/game/fareCurve.ts`]: straight stretches through the player's nodes, carried on
  past the last at its slope: three in the Money tab, 1 to `MAX_NODES` 50 set in the Advanced fares panel
  (T-3739; one node is a flat fare, a step is two nodes 0.1 km apart, `NODE_GAP_KM`). The first node is the
  base fare at 0 km; each later one is farther and
  never cheaper, so no fare is below the base or falls with distance, and none (nor the transfer fare)
is over `FARE_MAX`, curve US$1,000 (T-3303: a typed 90 billion once went into every money sum;
`tidyNodes` holds it, so a loaded save is held too). **Fares by country**
  (T-1277, T-1906, `app/src/game/income.ts`): each country charges the curve times its fare scale,
  by default its `incomeScale`: since T-2670 (Anita, 2026-11-06, notes/T-2668.md option N; T-1521 had
  India's income to the 0.7) the US's 11.6 times (its GDP per head at market rates over the US's)^0.5 in
  tenths (the UK 9.3, Japan 7.3, Mexico and China 4.6, India 2.0, Nigeria 1.6). In new and saved games, national income per head
  counts as at least 2% of the US figure for all purposes, including running costs and upkeep (T-7690).
  The power is the minutes
  a dollar's too (docs/demand-rules.md M66), so a default fare weighs the same with riders everywhere and
  fares follow income more gently than T-1521's: a US start's Japan $1.55, Mexico $1.00, India $0.45.
  The US keeps 11.6, so every saved curve charges the US as before; a save's start key from before
  (`Fares.income` absent: set under 0.7) becomes its country's scale now (`startFromOld`; a US start's
  11.6 stays), and the fares carry `income: 0.5` from then on. A new game's curve is its start country's fares and
  it stores that country's income scale as `scales["@"]` (`START`), so a country's default is its
  income scale over that one (1 where it started). There the player's own scales are kept as multiples
  of the country's default; a save from before T-1906 has no `"@"`, its curve in India's units and its
  scales absolute (`scales["*"]`, `EVERY`, in a few saves of 2026-11-02, is one default for every
  country). **The Money tab shows each country's fares as a multiple of the reference country's**
  (T-2679, Anita): the country of the first built station (the lowest node id among constructed
  stations), kept in `Fares.ref` as soon as one is built, until the player makes another country the
  reference; with nothing built, the start zone's country, else the home city's. The reference reads a
  plain 1.00x; any other country its scale over the reference's (`shownScale`), so in a US-started game
  Mexico reads 0.40x and Japan 0.63x until set. **A multiple the player sets is kept to 0.01x** and
  stored so it charges exactly that many times the reference's scale (`storedScale`, T-2021), in fares
  charged, income and the demand sent to the sim alike. Making another country the reference changes
  only `ref`: no stored scale, fare or demand input changes (demand's network and the save's demand
  cache key leave `ref` out), so with Mexico the reference Mexico reads 1.00x and the US 2.52x, every
  fare the same to the cent. A reference country whose own scale was set before keeps it (its row and
  the curve show what it charges). A save without `ref` has each own scale rounded to 0.01x of the
  country's default as it loads (`tidyOwn`), so it charges what it did; from then on scales are kept as
  set (`keepOwn`). A new game's curve is set once from the country it starts in (`startNodes` in
  `game/fareDefault.ts`, T-1906): `START_NODES` (nodes at 0, 20 and 100 km at $0.0862, $0.2241 and
  $0.7757, one straight line, T-1670) times the factor giving the US $2.50, times the country's
  `incomeScale`, each fare rounded: the US $2.50, $6.50 and $22.50, Japan $1.55, $4.10 and $14. While
  that curve is untouched, a country without the player's scale charges its own round start curve
  (`roundedDefault`: a US start's Japan $1.55, not $1.5733).
  **Fares by city** (T-3766, Anita 2026-11-19): the player picks country multiples or city multiples,
  never both (`Fares.byCity`; absent, as in every save from before, is by country). By city each zone
  (the city a station is in, the Cities list's unit) charges its own multiple (`Fares.cityScales`, by
  zone id, stored as a country's are) where its country's would stand, and no country's own multiple
  applies: a city with none charges its country's default (the rounded default included). One resolver
  does it for every reader (`faresIn`, `cityFareScales`, game/fareDefault.ts: the fares with only the
  start and every-country keys plus the city's own under its country's key), so a trip between cities
  pays and is weighed as one between countries: the base at the mean of the first and last stops'
  multiples (`base_pair`, `lineBaseScale`), each stretch at the mean of its two stops' multiples
  (`meanScale`, `scalesOf`, `FareIn.mul`), and a stop outside every city zone takes its nearest
  city's (`stationFareCity`). Zone prices are charged times the population's own rate multiple, as a country's.
  Both lists are kept whichever is in use (switching changes no stored number), and demand sees only the
  one in use (`demandFares`). The multiples read against the reference country's default fares then,
  since its own multiple does not apply.
  In a save from before, while a country's scale and the curve (the old start's) are untouched, its
  three fares are rounded (`game/fareDefault.ts`, T-1662). A save keeps its whole curve and is marked
  `basis: "usd"`; one from before T-1521 has its curve multiplied by `oldCurveFactor` and each
  scale the player set kept at its factor over the income's, so its home country's fares weigh
  exactly as before and the rest within the scales' rounding (`game/income.ts`). A save from before T-1277 carries no
  `baseline` and its curve, New York's fares, is divided by the home country's old scale as it loads.
  A save from before T-1521, or one with no nodes, takes its base and rate from its tidied (rounded)
  nodes as it loads, the same as the slot writes next, so its first reload's network is every later one's
  and the demand cache hits on it (`loadFares`, T-2559).
  A save keeps its nodes as set, 1 to `MAX_NODES` (50) (no other field; an older build loads a count other than
  three as the line through its first and last node). A save from before T-1521 with two nodes, or a
  base and rate, loads as the three nodes on their line (one below $0 at 0 km starting at $0 instead),
  any other count as the line through its first and last node (`simpleNodes`).
  The curve's fares are kept to a hundredth of a cent, so a fare typed where the scale is not 1
  reads back as typed. A trip that changes lines pays it once on its whole length, and costs the same
  in both directions (T-6525): **riders weigh the exact fare income charges** — the base at the mean of
  the first and last stops' multiples (`FareIn.base_at`, `base_pair`, `lineBaseScale`), and each stretch at
  the mean of its two stops' multiples (`meanScale`, `scalesOf`, `FareIn.mul`; a stop outside every
  city zone takes its nearest city's, `stationFareCity`). Each population's `fare_extra` and `base_extra`
  come back in dollars charged directly (`DemandNetwork` per-station `fareS` and `baseS`, `setUpPops`; no
  `sumAll` conversion); the transfer fare stays at the rider's own multiple in choice and income. On the
  regional market, `FareIn.weight` and `fareFactors` scale charged dollars to each origin country's
  value of time without multiplying by its fare scale. The region split (`regionRules.ts`) still divides
  a line's base fares by each boarding stop's multiple (the line's total is unaffected). In
  demand, route search charges the first stretch as a base and a rate per km on each ride
  (`set_fare_inputs`; T-3739: a first stretch shorter than 10 km charges no more a km than the curve's average
  over its first 10 km, `firstStretch`, so a step 0.1 km out does not price every long ride at the step's
  slope; what riders pay is still the curve, the pair's extra making up the difference), and each station pair's cost adds what the rest of the curve adds at the expected
  km of its strategy (the riders' split over lines by their departures; `FareIn.curve`,
  `kernel::trip_km`). The assignment puts that extra, the trips times the curve's extra at their
  pair's km, on the stretches they ride, each by its km, split as they split (`Loads::rn_fare_x`,
  each population's `fare_extra`, T-1516); the trip explorer shows each route's extra on its rides
  by km. So a trip that changes lines pays each line the base share of its boarding and the curve's
  fare a km on that line's km, and no line's fares go below zero. **High-speed fares** [T-1626]: a
  line with high-speed trains charges its rate and its share of the curve's extra times the
  high-speed multiplier (`Fares.hsr`, default `HSR_FARE` 1.25 [was 1.5 until T-3338], 0 to 5, saved in the header; a save
  without one charges the default, a save with one keeps it); the base stays once a trip; a ferry line likewise with the Ferry multiplier
  (`Fares.ferry`, default `FERRY_FARES` 1.5, 1, 1 by boat size, `lineFareMul`, T-2195) and a bus line with the Bus multiplier
  (`Fares.bus`, default `BUS_FARE` 0.80 [1.00 until T-3856; a save that set it keeps its own], 0 to 5 as the others, T-3028),
  a bus line on BRT with the BRT multiplier instead (`Fares.brt`, default `BRT_FARE` 1.00, T-3915). Each kind's row
  (high speed, Bus, BRT, each boat size) shows in the Money tab and Advanced fares only while one of its lines exists
  (`fareKindsInUse`; the Bus row for a bus line not on BRT; Advanced fares shows Medium's "Ferry" row with any ferry
  line). The fields are copied by one list, `KIND_FARE_KEYS`.
  **A line's own multiple** [T-3567, T-4253]: `Fares.lines` (line id to multiple, 0 to `LINE_FARE_MAX` 10 in hundredths,
  refused when the line's base fare in its country or city times it is over `FARE_MAX` US$1,000; old saves keep theirs;
  only lines set off 1, saved in the header; an older save has none), set in the line's panel, times the line's
  kind's multiple in `lineFareMul`, so it rides the same path everywhere, and it scales the base too [T-3578]: a
  trip pays the base times the largest own multiple among its lines (`FareIn.base_mul`, `Graph::rn_base_mul`, taken per
  station pair by `trip_base_mul` into the route cost; in income the base pool takes it, `base_extra` and
  `baseTrips`, demand-runtime.md "Fare calculation").
  A deleted line's is kept in hand, not saved, until an undo brings the line
  back [T-3581] (the clock's `tidyLineFares`). So a trip pays base x M + (curve(km) - base) x
  (1 + (m - 1) x its share of km on high-speed lines), M its lines' largest own multiple.
  **Fare per stop** [T-3744] adds a signed amount for each intermediate stop where a rider stays aboard,
  on all modes and in fare zones. A stop where riders may only board or only disembark counts. A transfer,
  a waypoint or a station passed without stopping adds nothing. A through train's joining stop counts once.
  `Fares.perStop` ranges from −US$1,000 to US$1,000 in curve units and is absent at zero. It takes the
  station's fare scale without line or mode multiples. A discount at a stop can use only the distance
  fare of the hop into it at the curve's average slope from first to last point. The estimate uses
  the line's mean hop length and fare multiple. A lower zone price or a bend in the curve can further limit the discount
  to what the rest of the trip pays above the base, so on a curve that starts flat, stops near the end of a trip may take
  nothing off. A completely flat curve gives no hop a distance fare, so a discount does nothing, in fare zones too.
  Transfer fares are separate.
  **Trip limit** [T-6532]: after all multiples, fare zones and the fare per stop, riders weigh and pay at most US$500 plus US$5 per
  fare km for the whole trip, with the base and distance or zone charges reduced by the same percentage.
  Transfer fares are added separately.
  **Fare zones** [T-3740, `game/fareZones.ts`]: a station may carry a fare area and zone number (`StationData::fare`,
  area id << 8 | zone 1-255, saved in `LFZ1`, an undoable edit); the areas and their prices (one per zone count,
  1 to `MAX_ZONES` 12, the last for any more, never falling, held to `FARE_MAX`, and as charged never below the base)
  are `Fares.zones` in the header, with `zoneNext` so no area id is used twice. Each line (rail, bus or ferry) is set
  to zone fares, the default, or the distance fare [T-3758] (`LineData::fare_dist`, saved in `LFD1`, an undoable
  edit a copy keeps; the line panel's Fares row, shown only once the game has an area). A ride on a zone line whose
  boarding and alighting stations are in one area is a zone ride; zone rides one after another in one area
  (changes between them allowed) are a run, paying that area's price for the zones from the lowest to the highest
  of its stations the rides stop at or pass (2 -> 1 -> 2 is 2 zones; stations without a zone between count
  nothing). Every other ride is a distance ride. A new station (track, free or a port) takes the zone of the nearest station with one within 2 km on the
  ground, in the placing edit itself (`neighbour_fare`, `NEIGHBOUR_FARE_M`), else none; a bus stop that is no
  station is in the zone of the nearest station with one within the same 2 km, worked out for each network demand
  reads and never stored (the clock's `busStopFares`), else it has none. Removing an area takes its stations out
  of it, on no undo history, and so do a load and every undo or redo that brings back a removed area's code
  (`tidy_station_fares`), so neither the model nor a save holds one. A trip pays
  base x M + (curve(distance rides' km) - base) x their multiplier + the sum over its runs of (price - base) x each
  run's multiplier, a zone, distance, zone trip paying two runs (`kernel::ZoneWork`; exact on a single route, where
  riders split onto runs in one area their lowest and highest zones are averaged before pricing). A change between two
  rides of one run pays no transfer fare [T-3784, Anita 2026-11-19]; every other change (to or from a distance ride,
  or between two runs) pays it. Route cost, mode choice, income and the trip explorer take it off; route choice
  inside the network still weighs it, as it weighs only the straight line and never the zone prices (DECISIONS
  2026-11-19). Income puts each
  trip's run part on its zone rides and its distance part on its distance rides, by weighted km. Prices are curve
  units: a city's populations take them times their country's rate multiple (`countryFareScales`), the market as set.
  The player sets them with the Fare zones tool and the Advanced fares panel
  ([ui-panels.md](ui-panels.md#advanced-fares), notes/T-3740.md). An area's name, its next id and an area no station
  is in reach no demand input, so naming or making one recalculates no trips.
  Demand takes it as each route node's
  multiplier (`FareIn.mul`, `Graph::rn_fare_mul`): ride edges charge their rate times it, a
  station pair's curve extra is times the strategy's expected high-speed-weighted km over its km,
  and the assignment spreads the extra over each km times its multiplier; the market's income
  groups weigh the same fares (`IntercityApi::fare_col`). Fare income takes the rate times it on
  that line's passenger-km. **Transfer fare** [T-1801]: `Fares.transfer` (curve units, absent for
  $0, saved in the header; an older save loads with none) is paid on each boarding after a trip's
  first except a change inside a fare zone run (above), never above the base fare (T-3689: `transferFare` holds it at read, and a lowered base, a typed fare and a
  loaded save bring the stored one down; a base of 0 leaves none), times the trip's country's scale, in route choice and mode choice (docs/demand-runtime.md "Fare calculation")
  and in fare income on the line boarded after the change (`fare_extra`, so inside `LineDemand.fareX`);
  the regional market's trips change free. Fare income is the first stretch's base on
  each of demand's trips and its rate on their passenger-km per period, plus demand's extra on the
  line it is counted at (`LineDemand.fareX`, `app/src/game/money.ts`; on a weekend the extra follows
  each stretch's riders), so demand and income charge the same trips the same fares. **The base's
  share between lines** [T-2104, `baseTrips`]: the network's base fares a day (every boarding times
  rail trips over boardings, each at its boarding stop's fare scale) go half by each line's boardings
  and half by its passenger-km (weights and cap scaled as in demand-runtime.md “Base income”),
  with a cap of one scaled base a boarding, the excess going to
  the others by the same weights; buses and trains alike. So a short leg (a feeder bus) takes less
  than an even share of the base and a long line more, and the network's fares are the same as an
  even share per boarding would give. Each line's base goes over its periods by passenger-km. Changing the fare
  recalculates demand: higher prices can lose riders (T-067). Running costs can take the cash below zero; edits that cost nothing still
  work then. notes/T-028.md.

#### Regions, points and stars

- **Money by region** (T-531, `app/src/game/regionMoney.ts`): beside the network's, the worker
  keeps both ledgers per region, a region being a zone as `stationZone` places it (the Lines and
  Stations tabs' place), and "" for anything outside every zone, so the regions add up to the
  network. Settling divides each running line's hour: fares by the line's day of riders, the base
  part by the region of each boarding stop and the per-km part by passenger-km, each stretch
  between two stops half to each stop's region (a bus route by its own points, about 200 m at a time to the region there); running cost by route km, split the same way.
  A paid edit's construction goes to regions by the cost of the track it newly built in each
  (track midpoint's region; built track cut in two, as by a crossover, lays nothing, T-8415; with no track, its new stations' regions, evenly; with neither, a station
  building's by the region of its outline's middle, T-2218); its new trains by the
  route km of the line the edit names, else as its construction. The main thread works out these
  shares (it has the zone boundaries) and sends them; a charge waits under "" until its shares
  arrive. Cash, the fleet and the fare curve stay network-wide. Saved in the header (`regions`);
  older saves start empty.
- **Train rides** (T-565): each day and hour entry of every ledger also counts the train rides
  taken, the same rides the fares are charged on (a line's riders a day less rides that change
  lines, as `money.ts` has them, not scaled by the economy). A period's rides are the line's by that
  period's share of passenger-km, each hour's as above (when riders set out), counted within the
  hour as its fares are paid, and divided between regions by the region of each ride's boarding stop.
- **Points** (T-684, T-694, `app/src/game/points.ts`): a measure per region of how good its
  network is: the points its network earns on a forecast weekday, from the current solve (`pointsPerDay`'s weekday row, `pointsScore`), so an edit moves it as soon as the solve answers and the clock, weekends and holidays never do; from a load until its first full result it shows a dash (`pointsShown`); never a running total. 20 a rail trip and 1 a
  passenger-km, not scaled by the economy, unlocking nothing yet. A trip is a rider's whole rail
  journey (changes of line and walks between stations within it included), counted in the region
  it starts in: each region's rail trips a day are the solve's (its own demand's, plus half of each
  regional corridor's at each end, all of one within a place), spread over the boardings at the
  region's stations, so a region's day is exact and the hour follows its boardings (a region whose
  riders all board at another region's stations scores no trips). Passenger-km are each line's
  period loads times its stretches' lengths, carried by the period's boardings onto the line
  (each boarding the line's average km), so they count where riders get on. **Cover** (T-3657,
  `coverFor`): each line's points are times its fare income on the forecast weekday over the running
  cost its profit counts that day (`weekdayCost`, at the service its riders were solved with; upkeep
  not included), at most 1, and 1 for a line with no running
  cost. A trip's points sit on its
  boardings, so each leg takes its own line's cover (a free feeder costs the paying line it feeds
  nothing), and free fares cannot raise a score. The same weekday cover scales every kind of day's
  points. A region whose lines all have a cover of 0 shows 0 (not the past 24 hours), and a game
  whose riders earn points before cover sends a 0 to the boards like any other score. The main thread sends
  each line's points per game hour by region, kind of day and period; the worker settles them as
  fares land (each line at its local period), into a `points` figure in every day and hour entry
  (saved with the ledgers; older entries read as 0). A region's points are the sum of its last 24
  closed hour entries; the Cities list shows them, the top bar's city name in its hover.
- **Stars** (T-685): a region earns a star the first time a final solve's train share for it (of
  its Trips within: its local trips and the market's between its own far-apart parts, T-3509), on
  the average day (the top bar's goal number as it shows by default; never the weekday or weekend
  view, so switching the day shown earns nothing), reaches 10%. The header keeps the game second it was
  earned (`stars`), and it stays if the share falls. The star is the first of a region's goals,
  10, 20, 30, 40 and 50% (`GOAL_SHARES` in `game/goalRules.ts`, T-1437, T-8344), each reached and kept the same way
  (the higher ones in the header's `goals`); the top bar draws ticks for 10 and 20% only (T-2145), and
  the city view's Goals reached row lists them all. Outside sandbox games each pays achievement points
  (ui-windows.md "Achievements").

#### Starting money, loan and the economy's scale

- **Starting money $10B** (T-805, Anita T-2271): about two real first lines, each a 20 km line at -2
  with 18 stations plus its trains (about $4.2B).
- **A fare edit pays when its riders show** (T-2266, `game/fareInEffect.ts`): the fare controls
  change at once, but a line's income keeps the fares its riders were solved with (`solvedFares`)
  until riders solved with the new ones show, whether the change raised or cut them. An edit made
  while a solve runs waits for it, so that solve's own final shows its lines at its own fares before the later edit's solve. A result that did not solve the regional market
  (the local solve after an edit, a cluster without the market) holds its lines' longer trips as
  last solved, so it never replaces a shown line solved at other fares: that line keeps its figures
  and fares until the whole solve's final (T-3303). Nothing of this is saved: a loaded game solves its
  riders with its saved fares.
- **The loan** (T-1661, T-2022, T-1906, `game/loan.ts`): one at a time, of $1B, $5B or $10B, at the
  bottom of the Money tab. It pays itself back in 60 equal daily payments, the same for every size:
  an annuity at 1% interest a game day on what is left ($22.2M a day for $1B, $1.33B in all),
  drained evenly through each day like upkeep and shown in the ledger and history as "Loan". A
  payment goes whatever the cash, which can go below zero as with upkeep. Repay pays off what is
  left (the payments still due less the interest they would carry) once the cash covers it; after
  the last payment or a repay another can be taken. A sandbox has none. The loan (its amount,
  payment and days left) is saved with the game; a save from before T-2022 starts its loan's 60
  days from the load. A loan is refused while its payment a day is more than the profit a day
  (fares minus running costs and upkeep) averaged over the last 7 whole game days, fewer in a
  younger game; before a whole day with fares, only the $1B loan can be taken.
- **Economy at 100x** (Anita, 2026-10-09; T-081): fares and running costs
  per game day count 100 times the real figures (`ECONOMY` in `sim/src/track/params.rs`, the one
  constant; running costs scale in the track model, fares in `app/src/game/money.ts`), so a game
  day earns and spends what a hundred real days would. The fare the player sets and the US$4 a
  train-km plus US$2.50 a car-km shown (Money tab, line panel and train length hovers) are the figures
  before that scaling; upkeep is shown as the game day's figure (US$35k on the ground, real US$350); construction
  and train prices are not scaled.

### 6.5 Edits

The clock worker owns the network. The main thread sends edit operations (each with an inverse,
for undo); the worker answers with the new state, then the edit's answer (or the reasons it was
refused). The alignment being drawn is previewed by the worker as a trial edit, applied, measured
and rolled back, so the preview knows everything an edit would refuse (timings in notes/T-025.md);
the trial leaves the services alone (`TrackWorld::trial`, T-1779), as no preview shows a train's
run. An edit that rebuilds, reschedules or re-times no line (a station on track no line runs over), and a blueprint
route that changes no line for demand, sends no new trips or boarding hour (T-1780, T-4249). A line is rebuilt for the track whose change it reads (`Derived::moved`): track set, re-fitted or with another way, and a node's ends where their side, rank, lane positions or moves changed or where the node's end count or built ends did; the other lines through the nodes a station on or off track splits or joins stay as they were. The
worker sends the whole network state after an edit, with the renderer's buffers already built;
the main thread uploads them. Both sides redo only what the edit changed (T-496): the worker keeps
each edge's, line's and station's piece of the buffers from the last build and reuses any whose
inputs are bit for bit the same, then lays the pieces end to end; on the main thread station names
keep their elements and measured sizes unless their text or look changed, capacity tags are rebuilt
only when one changed, complexes are built once for every user, and DOM markers read the overlay's
kept size instead of forcing a layout (docs/architecture.md). An edit dirties only what it touched:
render tiles (zoom-12 grid) of the old and new extent, crossings of the touched edges, the
resources on them, and the lines whose path uses them, then the other lines sharing those
resources. Count schedules then settle their derived rates against changed round trips before
the worker sends service to demand (T-104). A city's demand is dirtied only by service
changes: a line's stops or frequency, a station-to-station time moving 5 s or more, or the fare
curve changing. Fare edits use the same debounce and supersede older solves. Drawing
track no line uses, or building stations no line stops at yet (T-2410), never wakes demand. Demand starts after edits pause (~0.5 s); a newer edit waits
for a running edit's solve to finish (T-1734, docs/demand-runtime.md) and cuts a load's solve short. An edit is refused for problems it adds (radius, ramps, crossings,
platforms, ground over water). Existing problems, say from a newer water mask, do not block
edits nearby. A blueprint's own faults do stop its construction. Every edit returns its inverse, which is undo (for blueprint edits; 6.4). Blueprint
track wakes neither profiles nor demand until it is constructed, except a line planned over it,
which may show a preview. Edit timings: notes/T-050.md. A save holds PIs, nodes, stations and
lines; its format is in [architecture.md](architecture.md) 11.

**Inactive cities** (T-7505). A line runs only if it is built and, on either way, has no stop in an inactive city and
has no track there, crossovers at its ends included (`inactive::line_inactive`; the page's `lineCities`). A piece of track over a
border is in the city its middle is in, and a line has track there once its trains reach that middle: one that ends at a station
short of it keeps running, and that end of the piece costs it nothing.
A bus line's track is its busways: on ordinary road it may drive through. An inactive city's people and stations take no part in trips, and what is built there costs nothing to keep, in the
network's upkeep and in the lines' shares alike: the track model leaves it out of both
(`edge_upkeep`, `upkept_station`, `inactive::bus_paid`: a bus route by the middle of each 200 m or so of its road). The
player picks them from the Cities tab ([ui-panels.md](ui-panels.md#cities-tab)). The list is stored once, in the save
(`SaveHeader.inactive`, left out when empty), and changes only at a reload:
`leave` with `inactive` writes the save with the new list, and the game opens with it (`game/inactiveCities.ts`,
`workers/clockInactive.ts`). The track model asks the app about each stop and each piece of track as it builds a line (`track/inactive.rs`), so
an edit that gives a line a stop or track there stops it, and undo runs it again. `LineSvc::built` is the line's plan all
constructed; `running` is `built` and no stop or track in an inactive city. A line that is built but not running keeps its route,
timetable and trains (cars needed count every built line), takes no room on shared track, and its status is
"inactive". Its trains stay reserved until every city it runs through is active again: a line on headways is counted again on every load,
but an inactive one never for fewer (`LineSvc::inactive`). Building there costs the normal price, a loan goes on, and earned achievements stay. A place's city is the
one zone boundaries give it (`placeAt`), a piece of track's the one its middle is in. An inactive city with nothing
left in it leaves the list at the next load. The save keeps what it remembers of an inactive city's detail and trip-worker
costs (`demandFine`, `demandBuilt`, `demandCosts`), so the city loads as before once active again.

### 6.6 Boarding: each train's load, each platform's crowd

The boarding account (T-164, `sim/src/track/boarding.rs`, `app/src/game/boarding.ts`, notes/T-164.md)
turns demand's riders per period into a load per train and a crowd per platform. It adds nothing
per person and does not change who travels: demand still decides that (SPEC 4).

- **Input**: per line, direction, stop and period, demand's boardings and alightings (transfers
  included), each run on its own stops (T-6957), sent by the main thread with each demand result, and each period's busiest-hour
  factor (docs/demand-rules.md M42). One set per kind of day (T-260): a weekday's and a weekend's riders
  make two accounts of the same trains. A train reads the day whose timetable it runs, to its last
  stop (`Trip::day`: a night's first trains leave before its midnight), a platform the hour's (`day_kind_at`; a kind with no riders yet reads the
  weekday's). A line's panel shows the day chosen in the top bar.
- **Arrivals**: the riders coming to a stop in a period (T-1255: demand's `arrive`, sent with
  `TrackApi.set_arrivals` after `set_riders`: the boardings, plus the riders demand's queue turned
  away there because this line's own trains were full, its boardings before the hold less after
  (T-5901); without it, the boardings, so the account boards about demand's riders) arrive spread over it by
  a fixed shape, scaled so the
  busiest clock hour is the busiest-hour factor times the mean hour: a tent (rising to the middle,
  falling away) for the two peaks and midday, falling from its start for the evening, highest at
  both ends for the night. The period's total is kept exactly. Riders arrive only as demand's
  service span lets them (T-842b, docs/demand-rules.md M126–M128): the shape at each moment is
  multiplied by the share of riders whose tolerance (30 minutes to 6 hours, log-uniform) covers the
  wait for the stop's next departure in a steady day, and scaled so the period's total is the same.
  So the only riders who come hours before a peak-only line's next train, or overnight before the first, are those who would wait that long; a
  stop with a train every half hour or better arrives by the plain shape exactly, and a period with no
  train due within 6 hours at all keeps the plain shape (demand sends it almost nobody).
- **Each train, in the order it leaves each stop**: the line's share alighting there gets off
  (demand's alightings over the riders it has arriving, per period; everyone at the last stop), then
  it takes whoever is waiting up to its crush load (240 a car, 150% of the rated 160, T-2186). The rest wait for the next train of
  the same line and direction. Lines sharing stops keep separate queues: demand has already split
  the riders between them (demand-rules.md M121–M124), and a rider left behind does not
  switch to another line. Where the train carries on at the end (a circle's every lap, T-798, T-6855)
  the last stop lets off only its share; the riders staying aboard join the first stop's queue of the
  run it carries on into when their train arrives there, ahead of later arrivals, so they leave on
  that run's next departure, normally the same train after its hold (a second pass of the account).
  They are not arrivals there, so the line's riders count each of them once, where they first boarded.
- **Riders go another way** (T-1067, T-1255, T-4052; `WAIT_FOR_ROOM_S`, `GIVE_UP_S`, `LineSvc::waiting_cap`): a
  rider comes and waits only for a train with room within 30 minutes. As each train leaves, one
  platform side (a direction of a line at a stop) holds whoever this train and every train due in
  the next 30 minutes would take (this train's room each; the gap since the last train stands for
  the headway), at most what the stop holds, 5 m deep at 0.3 m² a rider: 5,000 on a station's or a port's
  platform side (300 m, `WAITING_CAP`, whatever its platform), 200 at a bus stop, which has no platform (a
  bus's 12 m, `BUS_STOP_WAITING`), 667 for a BRT line at a bus station (its 40 m platform). Whoever comes when it is full is
  turned away, the latest arrivals first. Demand holds its riders to the same queue, though not to what the
  stop holds (docs/demand-rules.md "Capacity and crowding"), so on a line
  short of trains the platforms fill and every peak train leaves full, and the riders beyond those
  who ride (those demand's queue turned away at that stop) are the ones
  turned away. A rider whom full trains have still kept more
  than 90 minutes past the first train they came for leaves too (as a train leaves, the oldest
  first). None of these boards, so none counts in the line's boardings (`RunAccount::gone`).
  Fares are demand's riders, already held to the queue; the account's boardings differ from them
  a little and do not change the money (T-1069). A drawn crowd between two trains stops at 5,000 too.
- **Local time** (T-309): a line's account runs on its own local time (`LineAccount::shift`): its
  hours, busiest hours, kind of day and "today" from its local midnight. The money settles each
  line's running cost, fares and rides by its own period and day (`settle` in the clock worker).
- **A day at a time**: worked out for a day of departures from 03:00, from empty platforms; a
  direction where anyone is still waiting when that day ends is run again from a day earlier, so
  the queue carries round. Departures are the drawn trips to the bit (`Service::run_deps`). While
  a line has eras (T-206) its day starts six hours before its latest change instead, so the
  account holds the departures actually drawn around the change: a train that has not entered
  service carries nobody, and trains that left before the change keep their loads. When a
  line's trains start within that day (a change from a pattern with no trains: a new line, or
  trains set on one that had none, but not one back from waiting for its own crossovers; T-680, `RunAccount::open`), its platforms start empty and
  riders arrive at the arrival rate, each stop from one headway before the first train to reach
  it (T-848, `RunAccount::stop_open`): trains enter only at the ends, so a stop along a long line
  sees its first train up to a run after the opening, and its riders come for that train as on
  any day. Nobody who would have arrived earlier waits (they went another way). The hour's crowds,
  "today" and the riders arriving in the hour start there too: departures earlier by time of day
  are the account's day wrapping round, not trains that ran. So the opening day's account counts
  fewer trains (none in the hours before the opening) but no rider waits for a train that could
  not yet be there. Nothing is saved: it follows from the service and the riders. Each line's inputs are hashed, so an edit
  works out again only the lines it changed. New riders leave every line to be redone on a timer,
  one line per step, yielding after 8 ms of steps. An edit still takes 3 lines per step before sending
  its state and trips. These wait only for the lines whose
  service it changed: a line out of date for new riders alone gives the loads of its last riders until the steps
  reach it, and their last step sends the hour again (T-4240); while the track tool is asking ghosts (one
  in the last 220 ms) the steps wait, at most 3 s a round of them, then run to the end (T-2404). New transfers (T-554) while that runs wait
  for its last step to send the hour, and the same transfers again send nothing; after the riders
  or transfers, the next hour's slice goes a task after this hour's (T-1810).
- **Figures by hour or period read a whole day** (T-5691, `LineAccount::typical`): load by hour, the periods' loads
  and waits, Average load, the crowding panel and the crowded stretches describe the line's service as it is set, every
  departure of the day on its current pattern; trips' loads, platforms and "today" read the day around the change. While
  a line has eras the whole day is worked out afterwards, never in an edit (`Boarding::typical_step`; the clock worker's
  `typicalLater`, 300 ms after the hours last went out, in the boarding steps' slices, never within a preview's rest or
  while the account has steps to do; the hours go out once, when none is left owed). Until it is in, the line
  shows its last whole day; one with none (new, new stops, a loaded save) has no figures by hour or period yet, and its
  schedule rows no crowding.
- **Each game hour** the worker sends, with the hour's trips, each trip's riders per stop-to-stop
  stretch and each platform's departures with the riders each left behind and when each train
  stopped there (its stand before it leaves, the closing stand at a first stop, never before the
  train ahead left; T-1123), its steady arrival rate, its pulses of riders changing lines (below),
  the hour's riders left behind and longest wait, and the stretches at capacity (below). The
  renderer reads the train's load for the stretch it is drawn on (past the rated load a second
  band, packed to crush with a red edge, T-207, T-218, T-2186), and a platform's crowd at any moment is what the last train to stop
  there left plus, once it has left, who has arrived since. The steady rate counts only inside the hour: after a
  train that left before the hour (the first after a night or a peak-only line's gap), the hour also sends the riders
  the account has waiting when it starts, and the crowd grows from those (T-5903, `hour::waiting_at_start`). While a train stands at a stop its
  riders move aboard evenly over the stand (T-1785): the platform falls linearly from the crowd it
  found to the one it leaves, and the train's load goes linearly from the stretch it came in on to
  the one it leaves on (held at the incoming until it stops). At its last stop everyone gets off as
  it arrives, and through its stand there the train fills linearly to its next trip's first
  stretch (`trainStands` in game/boarding.ts: the stand is the platform's, from when the train
  stopped to its departure). Where the account carries riders on past that stop (`ridesOn`: a loop's
  first station, an open line's end where trains carry on) it is as any other stop: the load goes from the one it came
  in with to the one it leaves with. The hover, the train panel and the station's faces read the same stand. Only the drawing does this: the account, its boardings and the fares
  are unchanged. The crowd is drawn as the platform filling up
  wherever platforms are drawn (zoom 14 and in, T-189, T-204, T-219, T-553; [ui-map.md](ui-map.md)).
- **Riders changing lines arrive with their train** (T-554, `Boarding::pulses`, notes/T-554.md):
  in the drawn crowd, not the account. Demand's transfers a day between platforms (the solve
  shown, every population; `platformTransfers`) give each platform the share of its boardings
  that change there from each other platform. Each clock hour, that share of the hour's arrivals
  is split over the feeding platform's trains reaching it in the hour by the riders each has aboard
  arriving, and reaches the platform a transfer walk after the train stops (T-1124; demand's: the
  straight line between the two stations x 1.3 at 1.2 m/s; nothing at the same station). Each
  pulse carries the station it walks from and its walk, which the map draws as a bubble walking
  between the two (ui-map.md "Platform crowds"). The
  rest of the hour's arrivals, and the share of a feeding platform whose trains bring none or
  under one rider each that hour, arrive steadily. Each platform's arrivals in the hour are the account's; so
  that a train finds the crowd it boards (T-1793), the pulses between two departures (cut at the hour's ends too) are
  scaled to the arrivals the account has there minus the steady ones, which keeps their timing; a stretch between two
  departures with no pulse keeps the steady share alone. The
  account's loads, departures and riders left behind do not read the pulses, so they and
  demand's crowding feedback stay one rule. The fares' timing within the hour (T-284) reads
  the same boarded count as the map (`boardedBy` in game/boarding.ts), pulses and steady arrivals together.
- **Crowded stretches** (T-2236; `RunAccount::hour_loads`, `Boarding::stretch_hours`, `period_peaks`): per
  stretch between two stops, direction and hour of the day, the mean riders aboard the trains leaving its
  first stop in that hour; as a share of the line's rated load (`LineSvc::rated`, two thirds of crush for
  vehicles with standing room, all 10 seats for a cabin), the fuller direction's. The account's hour lists
  stretches from 95% for cabins (9.5 riders rounds to full) and `CROWDED_FROM` (1.005) for other vehicles,
  with that load and hour, and the traffic view marks them by the load ([ui-map.md](ui-map.md) "Track
  display"); `line_periods` ends with each period's busiest hour per stretch and then the line's load by hour (the fullest stretch's in each of the 24 hours, `hour_peaks`, T-2337; the hover's plot), and `Boarding::window` with the
  period now's on the fullest stretch (the line panel's crowding dots and the Lines tab's train count).
- **Room on a platform** (T-219, `platformRoom` in `game/boarding.ts`): what counts as a full
  platform for drawing. Each direction's riders wait on one side, 2.5 m of usable width (half a
  6 m island platform less the edge strip kept clear) along the platform's length, at 0.3 m² a
  rider (Anita, T-219). A 150 m platform holds 1,250 a side. Only the drawing uses it: the
  account lets a crowd grow past it, up to `WAITING_CAP` (above).
- **Cost and how full trains get**: measured on the real New York save in notes/T-164.md,
  notes/T-554.md and notes/T-207.md.
- **What the panels show** (T-230): every train-fullness figure is the account's: the gauge on
  trains, the train tag and inspector, the line inspector's "Trains today" (`Boarding::line_summary`:
  fullest train, trains leaving full and when, riders left behind a day, longest wait), the Lines
  tab's train count and the schedule's crowding dots (the busiest hour's load past the rated load,
  `period_peaks`, T-2236) and the platforms. Demand's busiest-hour average train
  is not shown: riders arrive fastest mid-peak, so a line it puts under 100% can still leave riders
  behind (notes/T-230.md). Riders left behind, wherever shown (a day, the past 24 hours, a platform's hour),
  are those who joined a queue and could not get on the first train to leave after they came, each counted once
  at that train however many more they miss (`Queues::left`, T-4052); riders turned away by a full platform
  never joined, and are not among them. The hover's "riders who wanted a vehicle" (the Issues row's 3% share and the line
  panel's "x/y") is the riders who came to the stops in the window, turned away included, each once (`Stop::came`, T-4232),
  not riders boarded plus left behind, which counts a rider who boards a later vehicle twice.

Riders left behind feed back into demand (T-188): each crowding round runs this rule on the
period's own trains and adds the average extra wait at each line, direction and stop to that
boarding's cost (docs/demand-rules.md "Capacity and crowding"), so a line that leaves people behind loses riders to
other routes or the car. After the rounds, riders are held to the room on trains due within
30 minutes (M141). The account itself is not read back: the clock worker's day and demand's
periods give the same rule, but demand's is worked out inside the solve, so it settles with the
crowding rounds. There are no signals (SPEC 2.1).

### 6.7 Bus lines

A bus line (T-1464, T-1465; design notes/T-1445.md) is a line with no track: the player clicks points
and between two clicks the route follows the basemap's roads, motorways and their bridges and tunnels
included (T-2469), a one-way street only the way it runs when Settings > "Buses obey one-way streets" is ticked, off by default (T-3480; ui-building.md "Drawing a bus line"); the app refuses a point they do not reach (T-2451, T-2467). Any road in the basemap data
counts (T-3172): streets of every class, service ways of every kind, tracks, bus guideways and pedestrian
streets. Footways, cycleways, steps, bridleways, platforms, raceways, piers, rail and ferries do not. Street
trams use the same roads, motorways too (T-3831). It shares lines' ids, schedules (buses or a headway per
demand level), trips, the boarding account and the fare curve; a bus is one 12 m vehicle.

- **The route** is points, each with two bits: a corner (the player clicked it) and a road stretch
  (the stretch ending at it follows roads). The app lays the roads (ui-building.md, "Drawing a bus
  line"); the sim takes the points as they come. At most 8,000 points.
- **Road length**: a road stretch counts at its drawn ground length, a straight one (from a save made
  before T-2451, or the edit API) at 1.2 times it (`bus::ROAD_FACTOR`). It sets the run time, the price and the running cost; the bus is drawn along
  the route. Stops, crossings and each stop's stretch of route (`cover`) are in road metres.
- **Stops place themselves** (`bus::plan`), never saved: every train station within 200 m of the
  route (two within 100 m of each other along it: the nearer to the route), both ends (an end within
  200 m of a station is that station), each kept stop near it (below), a stop where it crosses another bus route, and a stop about
  every 400 m of road between (each gap between those cut evenly, `STREET_STOP_M`; a route over 400 km
  long spaces them its length / 1,000, so its stop ids fit). **An end drawn to a station stays at it** (`BusRoute::ends`,
  T-7544; a loop has one end), under every stop rule, wherever the route can serve it (within 200 m of the end; a
  constructed route: constructed stations only), whatever is built nearer; a train station within 100 m of it along the
  road, and any station past it, then gets no stop by itself. Deleting the station makes the end a street one in the same edit; an end
  drawn to the street takes the station near it, one built later too. A redraw keeps an end left at its point and
  stores one drawn somewhere new afresh (`redrawn_ends`, `end_stations`). An end drawn to a blueprint station is
  stored too, and a constructed route ends there once it is constructed. The Save keeps them (`LBY1`); a save from
  before it has each end stored at the station it is at once on load, none moving. Demand sees every stop (T-3924). Each stop's `cover` runs half way to the stops
  either side. A constructed route stops at constructed stations and crosses constructed routes; a
  planned one previews all.
- **Crossings** (T-2952) are decided alike from both lines, so two crossing lines always have one place
  to change at. Where one station is a stop of both within 200 m of the crossing along each, they change
  there and neither stops at the crossing. Otherwise both stop at the crossing, except a line with a stop
  of its own within 50 m of it (`CROSS_NEAR_M`; a station's from its own place), which stops there only:
  half demand's 100 m merge, so the two lines' stops are always one place for demand. Two crossings of
  the same two lines within 200 m of each other along both are one, the first along the lower-numbered
  line. A line with its own spacing or stops by hand keeps its own stops (below); a line crossing it
  still stops at the crossing, where a hand stop placed at it is shared.
  An edit places again the stops of the bus lines it can move (T-4249, `bus::lines_touched`): those within 200 m of a
  station made, removed, constructed, made a bus station or moved (constructed lines see constructed stations and all bus stations),
  and every bus line crossing one of those (each reads the stations the other reaches); those crossing a bus route
  set, as it was and as it is; those within 50 m of a kept stop made, moved or removed. Every stop is on the route
  (T-2982): a station's stop where the route passes nearest the station, never on the station's
  centre (`BusStop::x`, `y`). Its id is still the station's node, so riders change between bus and
  train there as at the station itself: the walk from the route to the station is not counted.
  Two stops of different bus lines within demand's 100 m station merge of each other (a station's stop
  from the station's place) are one demand station, so riders change there with no walk, whoever placed
  them (T-2992; further apart they change on foot, up to 150 m from a bus stop and 300 m between stations, T-4079, `walk_reach_m`, with a minute added where no passage joins them, `connection_min`);
  the map draws such a pair, and a pair a walk apart, a connector (ui-map.md "Bus lines", T-3890), and
  Manual stop editing and the bus route tool snap within 60 m of the target (ui-building.md, T-6446).
- **A line's own stop spacing** (T-2885; `BusRoute::spacing`, m; 0, the default, is the placing above).
  Set from 400 m to 100 km in the bus panel, where 400 m, the least, is the placing above (`spacing_from`
  stores it as 0, T-2947: the placing has a stop about every 400 m, so the panel reads it as that distance).
  From 600 m up the stops then run from end to end about that far apart
  along the road: each lands on the station nearest its place within half the spacing, else a crossing,
  else the place itself, and no two come closer than half the spacing, so a line passes the stations
  it does not stop at. Its stretch of route
  (`cover`) reaches at most 400 m each way, so homes between far apart stops have no bus (kept
  stops at most 800 m apart leave no gap). The bus stands 20 s at each plain stop inside the hop's time
  (`bus::spaced_profile`). The Save keeps it (`LBP1`); a redraw keeps it. Free, on a constructed line
  too: a stop costs nothing by itself.
- **Stop names** (T-8250). Each end, manually placed stop and Manual loop's automatic half-way stop gets
  a name once (see "Placing stations"). Avoid names already on this line. Within 50 m, use another bus
  stop's name even across lines unless it is in use farther along this line. A station shows its own name.
  A name the player types takes precedence until cleared. Adding stops, changing the setting, undoing
  and redoing an edit and reopening a save preserve the names. On redraw each end keeps the nearest old
  end's name within 200 m, once each, or a dropped stop's there. Cutting back to a placed stop within
  50 m takes its name. A loop's half-way name follows its point within 200 m or stays with the promoted stop.
  Saves store automatic names by line and stop slot in `LNB1`. A saved stop without one gets a small
  neighbourhood, nearest place or town in line order after loading, avoiding station names.
- **Stops by hand** (T-2891; `BusRoute::hand`, each a point on the route and what it is at, `HandAt`; the spacing is then 0). The route's ends
  stay stops, at their stations as above; between them the bus stops only where the player placed a stop (at most 1,000), taken along
  the road. **A stop placed at a station stays at it** (`HandAt::Station`, T-6490) wherever the route can serve it (within
  200 m, between the line's two end stops; a constructed route: constructed stations only), whatever is built nearer: on
  the station's pass within 120 m along the road, or its nearest pass once the station or the route has moved. Where the
  route can't serve it, it acts as a street stop until the route can again. Deleting the station makes it a street stop
  in the same edit. A street stop (`HandAt::Near`) within 120 m along the road of a station the route reaches is that
  station's, one built later too, and joins the nearest. No two stops come closer than 50 m along the road, except two stations' own; adding a stop never removes one you placed, and the automatic half-way stop gives way to a stop placed within 50 m of it (`bus_stop_try` / `put_bus_stop`, T-7748). A station the route passes twice at
  least 1 km apart along the road (`REPASS_M`, measured around the loop on a closed route) is a stop on each pass
  (Manual only; Auto and spaced lines still take the one nearest pass). A station's boarding-only or disembarking-only
  mark is keyed by station, so both passes share it. It stops at nothing else, crossings and
  other stations included. A loop (T-3123) keeps at least one stop between: with none placed its stop at half its
  length (below) stands, the first stop placed makes that one a placed stop too, and the last placed one cannot be
  taken out. An edit that leaves the stops as they were (compared stop by stop) is no edit. **A placed stop serves both ways, or the one direction on the road the
  player chose, wherever a bus comes by in that direction** (T-8198; `HandStop::way`, a plane heading; `HandRoute::places`): on
  either run, a bus stops where it drives within 90 degrees of it, and drives by the other way without stopping (`Run::pass`, as
  a train passes a stop). The other pass of a one-way loop is then no stop at all. The 50 m count only between stops that serve
  the same direction, so the stop for one way can stand anywhere beside the one for the other. Two for opposite directions at one
  point of the road (within 1 m) are one stop for both ways, however they got there: a click, a redraw onto one street, a station
  built beside them (`hand_stops`, `HandRoute::joined`); it turns and comes out as one. The line's first and last stops
  serve both ways always, and so does one where the route turns round (`heading_at`) or whose direction no bus drives any
  more. A stop with a direction is always looked up along the road driven that way (`Poly::project_driven`), never at the nearest point
  of the route: a redraw keeps it on its own road where the ways run side by side. A reversal, a copy and a loop turned one way
  or two keep the direction too; the Save keeps it
  (`LBW1`). In all other ways it is a line with its own spacing: 400 m of
  `cover` each way (up to halfway to the next stop its buses make, the farther where its two directions' differ), `bus::spaced_profile`. A redraw keeps the stops within 200 m of the new route, moved onto
  it, and those whose station is. Leaving to a spacing keeps the stops in `BusRoute::hand_kept` for the session (not saved); choosing hand again gives them back (T-2939). The Save keeps them (`LBH1`). A stop placed with Ctrl+click (T-4069) is never a station's (`HandAt::Exact`). The Save keeps these in `LBE1` and the stations of stops placed at one in `LBA1`; a save from before `LBA1` has each street stop that is at a station stored as that station's once on load, none moving (`store_hand_stations`).
- **Kept stops** (T-4080, `bus::keep`; design notes/T-4080-design.md). A plain stop's id lasts only until its line's
  stops are placed again, so a name or a connection belongs to a point, the stop's place when it was made: a kept stop,
  with its name (or none) and its connections (stations and other kept stops up to 1 km away, `LINK_MAX_M`; free, no
  upkeep). Every plain stop within 50 m of it (`KEEP_M`, `CROSS_NEAR_M`) is that stop (of two in reach, a held stop
  is its own and any other the nearer's); a station's stop never is. A line that places its own stops holds a stop at the route's point nearest each kept stop within 50 m,
  once per pass, as at a station: between its first and last stops, and not where an end, a station's stop or another
  held stop is within 50 m (an end then is that stop; a station's stop wins and the kept stop waits); a crossing within
  50 m folds into it. So naming a stop moves no stop of its line (its gap's two parts round to the same steps), and
  extending the line, a station built near it or a line crossing near it leave it where it is. On a line with its own
  spacing a kept stop is a candidate with the stations' priority; by hand only the player's stops hold, and one within
  50 m is that kept stop. Held stops count toward a line's 1,000. Edits are undoable (`Op::Keep`), and a kept stop left
  with no name and no connection goes in that edit; a connection to a removed station no longer counts, as passages.
  Making, moving or removing a kept stop places again the stops of the lines passing within 50 m of it; a name or a
  connection alone moves no stop. One no stop takes waits for the session (an undo finds it again, and a line drawn past
  it stops there) and is forgotten at the next load. Saved in a trailing `LBK1` block after `LBY1` (level 40). The
  panels name and connect them (docs/ui-inspectors.md "A bus stop's panel"); a named stop's map label is one for each kept stop some bus stop takes its name from, at the spot named (`StationLabels.setBusNames`).
- **Run** (T-2904, `streets.rs`, `bus::Pace`): a hop between two stops takes the car's time over its road
  at the bus's moving speed, plus 28 s for the stop (`BUS_STOP_S`: 20 standing, 8 speeding up and slowing
  down). The moving speed is 85% of the car's (`BUS_SHARE`, 90% until T-3856), never under 25 km/h (`BUS_LANE_KMH`, its own
  lane; 30 until T-3907). A **BRT** line's (T-3907, `BusRoute::brt`, the bus panel's BRT upgrade, once its lanes are built) is never under 35 km/h,
  the plain floor plus 10 (`BRT_LANE_BONUS_KMH`), along its whole route. The car's speeds are demand's: road within 2 km of the line's first or last stop, or 500 m
  (`BUS_STOP_LOCAL_M`) of a stop between, is on local streets; road over 10 km from both of a hop's stops is on open
  highway at 110; the rest is on main roads (a hop with no road left between its local stretches is all local);
  local streets 44 km/h in open country falling to 16.5 where homes and jobs are dense, main roads 88
  falling the same way (half way at 5,000 a km² in the 2 km zone, demand-rules.md M76). Each 100 m of road takes
  the density where it is; a stretch on a trunk road (`K_TRUNK`, below) counts the car at 88 at the least
  (`CAR_TRUNK_KMH`), however dense the place and however short the hop, but lifts the bus to no more than 1.4
  times the line's own street speed there (`BUS_TRUNK_MAX_X`, Anita 11-21: "25 35 35 49"; `streets::bus_fast_kmh`):
  35 km/h for a plain bus in a dense centre, 49 for a BRT one, 52 on open country's streets; never under the same
  road without the trunk (open country's main roads keep 75), and never under 93.5 km/h (the bus's open-highway
  speed) times the place's openness, (car street speed - 16.5) / (44 - 16.5), 0 in a dense centre to 1 in open country
  (`streets::bus_open_road_kmh`, Anita 12-06, T-5565): 73 where the car's streets run 38, so a coach out of town runs
  near the car while a city bus keeps the cap. A line on automatic stops counts
  its whole road as local streets, with one stop cost every 400 m: a line spaced at 400 m runs the same.
  The street speeds come from the packs (below); a route in a zone with none runs as open country. The
  line's dwell stands at train stations on top of the hop's time, the line's turnaround at the ends (120 s
  for a new bus line). At each stop that is no station the bus stands 20 s (`bus::STREET_DWELL_S`, T-1798;
  on automatic stops at most 40% of the hop) inside the hop's time, so the run times do not see the stands.
  Buses speed up and brake at 1.1 m/s² within the hop's time (`BUS_ACCEL`), no capacity, no holds.
- **Trunk roads**: the route tool marks each stretch of route that lies on an OpenMapTiles `trunk` or `motorway` road (`RoadGraph.stretch`)
  (`K_TRUNK` in the point's kind, saved with it); a route from before T-2904 has no marks until it is redrawn.
- **Riders**: a Standard bus is 7/24 of a train car (T-2919, T-5950; Anita, 2026-12-09): 47 at the rated load, 70 at
  crush, 13 seats, so crowding is counted and shown as a train's (`BUS_CRUSH`, demand's `BUS_CARS`). **Bus sizes**
  (T-5565, Anita 12-06, `bus::BusSize`): each bus line has one, chosen on its panel (the Bus row, Standard or
  Articulated, as a ferry's Boat row), any bus line, BRT included; a new line starts Standard. An Articulated bus is
  18 m, half a train car: 80 at the rated load, 120 at crush; same speed and stops. Choosing a size is one undoable
  edit; the buses it needs beyond that size's spares are bought, the old ones stay as spares. The game marks both sizes as buses for demand. The
  boarding account keeps no platform crowd at its stops that are no station, and a stop holds at most 200
  waiting each way, or 667 for a BRT line at a bus station (6.6, T-4052). The riders full buses leave at a stop (the line panel, the
  issues list's crowding row) count once each, however many buses they miss, and not those turned away from a
  full stop (6.6 "What the panels show").
- **Street speeds**: a zone's pack gives its cells' people and jobs, the zone of each cell and the zones'
  squares and land, which the clock worker fetches as ranges of the `.bin` with the masks of the view and
  of edits (and for the zones a bus route is drawn or loaded in) and `TrackApi::add_pack_streets` turns into
  a grid of the car's local street speed per zone. A game's load fetches only the zones under its bus routes
  (not every zone its track meets, T-3686), read from the save, and puts them in before the network, so the load's one
  settle times its buses on them (T-4193) and its network comes from the save alone: a reload finds its demand cache (T-2499); otherwise nothing waits for them, and the bus lines whose
  pace along the road a zone's speeds move are timed again when they land (T-4585). Not saved, carried over a load like the terrain.
  Every Range fetch takes the bytes it asked for whether the answer is a 206, the whole file or a 200
  holding the range alone (`workers/rangeFetch.ts`; Chrome's cache gives the last while the pack
  downloads whole for demand).
- **Money**: US$0.1M a road-km (`BUS_ROUTE_COST_PER_KM`, a token since T-3856, was US$1M), paid on Construct with US$0.6M a bus, a fleet of its own with spares
  shared between bus lines (Articulated: US$0.9M a bus, US$8 a bus-km, `ART_BUS_PRICE`, `ART_RUN_COST_BUS_KM`, the
  eighth fleet, the save header's `fleetBusArt`); running US$6 a bus-km and upkeep US$30 a road-km a day off busways (real figures,
  `ECONOMY` times in the game). BRT is paid and upkept only over its road **in town** (`streets::brt_in_town`: where a plain
  bus moves under BRT's floor, the car's local streets under about 41 km/h; trunk roads there too; `bus::Pace::town_m`
  at the pace's 100 m steps, none where no street grid reaches); out of town a BRT route costs what a plain one does
  (Anita, 11-21). In town it adds US$5M a road-km (`BRT_COST_PER_KM`; real BRT US$5-20M a km, the low end, stations
  priced apart), its own Construct row (kind 16). Switching it on puts the lanes in the blueprint, free,
  on a constructed line too (T-3944, `BusRoute::brt_bp`: no speed, fare or lane room until built), and Construct (the
  line's, beside the BRT upgrade, or the Build tab's) pays the rise in built value; off takes a blueprint's lanes
  out, or takes built ones away, giving nothing back, and an undo or redo moves no money; and its upkeep there is street tram
  track's, US$210 a road-km a day in place of the US$30 (`UPKEEP_BRT_KM`), in the line's and the network's upkeep.
  **Shared lanes** (T-3378, `bus/lanes.rs`): BRT lines on one road share its lanes. A 100 m step of one line shares
  another's lane where its middle lies within 20 m of that line's road in town and the two run within 30 degrees,
  either way (`MATCH_M`, `MATCH_DEG`); a line never shares with itself, so a route out and back along one road pays
  both ways. The lanes' built value counts each shared step once: constructed lines first, then planned ones, each
  part by id, a step counted only when no line before it has a lane there, so a planned line's Construct row is what
  it adds beyond the constructed lanes and a second line switched on pays only its own road. Each line's lane
  upkeep is its steps split evenly between the lines on them (`Network::brt_upkeep_m`). Taking a line off BRT or
  deleting a bus line charges nothing, though the lanes it shared are then counted on the other line. A level-34
  game loads with its overlapping lanes shared, its upkeep lower there and its cash as saved. Removing or redrawing
  a constructed route is final and refunds nothing.
- **Bus stations** (T-3378 stage 3, Anita 11-21; `StationData::road`, `TrackApi::add_brt_station`): a station on no
  track, placed with the Station tool's Bus station kind (T-3999) beside a bus line's route within 80 screen pixels of
  ground (146 m at zoom 15 at 40° latitude; 50 m to 400 m), else beside the nearest road a bus may use within 50 m
  (the app's road tiles, `BusRoads::kerb`; the sim knows no roads); a pointer within 8 m of another road, the route
  more than 8 m further, takes that road (`brtSpot` in app/src/map/stationTool.ts). 10 m off the route's or road's
  centre line on the click's side, its 40 m
  platform (`BRT_STATION_PLATFORM`) along the road, drawn as a tram stop's box. US$2M and US$10 a day real (US$1k a
  game day) (`BRT_STATION_COST`, `UPKEEP_BRT_STATION`), its own Construct row (kind 17);
  it is sold no upgrade (Anita 11-21, T-4012: the waiting room is built in, shown in the station's upgrades as bought and
  not removable; no park and ride, though one from an older save still loads and can be removed; a waiting room an
  older save bought is dropped on load), a passage joins it as any station, no building, no platform or track rows. Any
  bus line can stop there. A constructed line lists unbuilt bus stations in `Plan::reach` with `unbuilt` set so
  its panel and Manual hover can say what to build. On saves before level 109, `store_hand_stations` keeps
  placed Manual stops that would newly snap to a bus station where they were: on the street, or at their train station. Neither bus type adds line dwell here. A BRT bus's stop costs 18 s
  (`BRT_STATION_STOP_S`) in place of 28: the hop arriving there is 10 s shorter and the bus stands the 18 s inside it
  (`bus::profile_cut`). People reach it as any station (walk, car, 6 nearest); in demand's snapshot it carries
  `upgrades::BRT_STATION`, so a wait there counts 0.8 as in a waiting room (`wait_factor`), and a station of bus
  stations alone takes a tram stop's slot (`TRAM_SLOTS`, `tram_stops`). Removed as any station; a bus line never
  holds it among its stops, so it can be removed while a line stops there, as a train station a bus passes can.
- **Busways** (T-3378 stage 4, Anita 11-21; `TrackKind::Busway`, kind 4 in an edge's flag bits 8-10, save level 37):
  an off-road road for buses only, the track tool's fourth type after Tram. Drawn and built as off-street tram track
  (`set_route_kind(4)`: tram's curves and leads, levels, bridges, blueprint and Construct, no street or real-network
  snap, always double, no ramp switch, 12 m smallest radius); join group 1, so it joins only busways (R109)
  (`JoinsOwnOnly:Busway`: "Busways can only join other busways."), holds no station (`BuswayStation`: "Train and tram stations can't go on
  busways. Bus stations go beside them."; the station tool never snaps to one, so a click on a busway places a bus station beside it, and Auto picks the bus kind there; the station tool's road graph includes busways like the bus tool's), takes no crossover and is never retyped (`KeepsKind:Busway`: "Trains and
  trams can't run on busways."); every train and tram path search keeps off it (`Network::edge_barred`), and it
  crosses rail and tram flat, giving way as a tram does. Price: off-street tram track's level table times two thirds
  (`BUSWAY_COST`: US$25M a km at ground, 30 at +1 and -1), its terrain and water shares, its own Construct row
  (`BUSWAY_ROW` 9); upkeep off-street tram track's (1.0x ground rail, US$350 a km a day real). The bus tool's router
  takes every busway, constructed or planned, as a street, each end joined to both ends of the nearest road piece
  within 60 m (`BusRoads::withBusways`, fed from the drawn network by `busDraw.ts`). The router marks each stretch it takes on a busway
  with `K_BUSWAY` (8), keeping both ends through thinning. Construct on the line prices and builds the live
  busway pieces along those stretches, including disabled pieces. The track panel lists a busway's bus lines, those
  whose marked stretches it holds (`Network::bus_busways`); running lines share its upkeep by buses a day.
  Matched metres on constructed pieces pay no road upkeep. Removing a piece restores road upkeep there.
  The blueprint upkeep quote also accounts for pieces to be constructed. Until construction the line stays planned, including
  after a redraw onto a planned busway. Construct blueprints skips disabled pieces. The sim samples only marked
  stretches at intervals of at most 10 m with the distance and angle test below. Each sample counts toward
  the nearest matching piece, preferring a built one on a tie, so an extension beyond the route is left out. A busway planned alongside
  a road route or across it cannot hold that route. Speed is independent of the marks. The sim decides where a route
  runs on one: a 100 m pace step whose middle lies within 8 m of a constructed busway and runs within 30 degrees of
  it, either way (`BUSWAY_MATCH_M`, `BUSWAY_MATCH_DEG`, `bus::busway::Busways`, cached on `Network::busways` with
  `busway_key`), so deleting a busway takes its speed away. There any bus, plain or BRT (Anita 11-21: "off road every
  bus uses the busway"), runs 60 km/h (`BUSWAY_KMH`), out of town at least a trunk road's 93.5 times openness
  (`streets::busway_kmh`, T-5565), each stop costing 7 s more (`BUSWAY_STOP_EXTRA_S`: the run has
  no acceleration), and a BRT line needs no lane there: no lane price, upkeep or lane marks. Its buses there still
  count toward lane room (`Room` takes a BRT line's busway steps as lane steps); a plain line's do not. An edit that
  adds, changes or removes a busway re-times every bus line (`Touch::busways`). On the map a built busway (`F_BUSWAY`,
  with `F_TRAM`) is one road as wide as double track's two tracks, in a road grey (`u_track` mixed 30% toward the
  casing): solid kerbs, see-through between (the bus lines are drawn under the track and show through), no casing,
  and a white centre line dashed every 12 m of ground (6 px at least); its blueprint is tram track's. It takes
  no added track (`can_add_track`), and the tool lays it double whatever track count is remembered.
- A new bus line starts at a bus every 8, 15 and 30 minutes by level (Anita, 2026-11-09; the bus default for new lines instead once set, T-3703; `NEW_LINE` in app/src/game/newLine.ts, the one place for what a new
  line of each mode starts with, but for a train or tram line's cars, its type's in `TRAIN_TYPES`). Every bus stands 30 s at
  train stations and turns around in 120 s (`BUS_DWELL_S`, `BUS_TURN_S`). A copy is planned.
- **Loops** (T-2899; `bus::is_closed`): a route of four points or more whose last point is its first is a loop.
  A loop is a circle (T-798): its service kind is
  `LoopKind::Circle`, so everything a train circle does follows: one way or both ways (6.3, T-2981; a new bus
  line one way), both ways a bus each way on an even fleet (the stepper moves by 2), a lap with the line's dwell standing at the first stop, both ways the round trip twice the
  longer lap, demand riding on through the first stop (`NetIn::on`) and the boarding account carrying who
  stays aboard. Run 1 is the same ring the other way. Its stops are placed as an open route's with these
  changes: the first and the closing stop are one stop (the same id, at road metres 0 and the full length),
  the station the end is stored at, else the nearest, within `STATION_REACH_M` of the closing point (none: a plain stop, kind
  end), no other stop merges into the ends, and a ring with no stop between gets one at half its length. The
  stop's `cover` is two stretches, the first and last of the ring. A drawn route out and back along one road
  and closed is a loop all the same.
- **Looping back** (T-3109, T-3063; `bus::loop_back_at`): a loop whose last points are its first ones in reverse,
  with three stretches or more between where they meet, runs out, around the loop at its far end and back the way it
  came: it is a loop as above (a circle, one way by default), its way out run twice. A place on the way out is on
  both passes (`Poly::project_passes`): a station within reach of the way out is a stop on the way out and on the
  way back. A stop placed by hand for both ways (`on_route_at`) is a stop on every pass over its place and goes from all of them when taken
  out, whatever the route's shape, on the loop's part too where the bus uses a road twice (T-8112): on each run of stretches within 25 m of the nearest one (`Poly::near_passes`, T-3131, T-3210; on a Manual line a station passed twice at least 1 km apart along the road is a stop on each pass, while Auto and spaced lines still take the one nearest pass), and two stops of a one-way loop within 25 m of each other that the route leaves by opposite headings are one place, served both ways (`route_stop_ways`); one on a road the loop uses once is a stop once, served the way the bus goes around (both ways when the line runs both ways). The app sends the route so (ui-building.md "Loop back").
- **Saves**: a trailing `LBS2` block holds each bus line's route (points and their bits, including `K_BUSWAY`, absent on older routes) and whether it
  is constructed; an `LBS1` block (T-1464) loads with every stretch straight. A trailing `LBP1` block
  (T-2885) lists the lines with a stop spacing of their own, a trailing `LBH1` block (T-2891) those with stops
  placed by hand and the stops; without them, stops place themselves. A trailing `LOW1` block (T-2981, save
  level 11) lists the lines whose loop runs the other way from their mode's default (a train line one way, a
  bus or ferry line both ways); a save without it loads every bus and ferry loop one way. A trailing `LBR1` block
  (T-3907, save level 34) lists the bus lines on BRT; without it none is. A trailing `LBT1` block (T-3378, save
  level 35) lists the bus stations and their road headings; without it none is. A trailing `LBQ1` block (T-3944,
  level 36) lists the constructed lines whose BRT lanes are in the blueprint; without it a constructed line on BRT
  has its lanes built. A trailing `LBZ1` block (T-5565) lists the bus lines whose buses are other than Standard (line
  index, `BusSize::code`: 1 Articulated); without it every bus line's are Standard.

### 6.8 Ferry routes

The router for ferry lines (T-2192; design notes/T-2177.md, which also holds the format the sim takes,
"F1 -> F2 route format"); the lines themselves are 6.9, the player's tool T-2194. All in the app (`ferry/route.ts`, in `workers/ferryWater.worker.ts`); the sim never
searches water.

- **The water** is the basemap's own: the `water` layer of its zoom 12 tiles, fetched from its tile server
  as the bus tool fetches roads, filled at cell centres (no swimming pools, water in tunnels or intermittent
  water). OSM's water stops at many canal bridges: along a `transportation` line marked as a bridge, land
  with water both ways across the line, 60 m or less in all, counts as water (a viaduct along a shore has
  water on one side only and stays land).
- **Ports**: a click within the reach of the shore, on land or on the water (T-2468), gives a landing on the
  shore (where the line from the click to the nearest cell of the other kind changes kind) and a berth,
  the nearest water with 6 m of room within 300 m of it, where routes start and end. Only water a boat can get
  out of counts (T-3186): a body of sailable cells reaching the snap raster's edge with 20,000 m² or 15 m of
  room, or wholly inside it with 150,000 m². A pond, a moat or a stream in a field is not one, and a click by
  only that is `far-from-water`. The reach is the
  tool's 40 screen pixels of ground, 200 m to 1500 m (`portReachM`, T-3127); the snap raster is about 600
  cells across, 2.5 m each at the least. No shore within the reach: refused (`far-from-water` on land, `on-water` on the water).
- **A leg** between two berths is searched on a raster of its box (the two ends plus 35% of their distance,
  at least 800 m round; then 3 km or their distance round; then 15 km or three times their distance round,
  capped at 400 km for a leg up to that long, if the waters still do not meet, T-3837), its cell the finest
  of 2.5 m or more that keeps the raster under 1.5M cells. A cell is sailable if its centre is 5 m or more
  from land's (a channel of 10 m and a cell passes all along). Where that leaves no path, or one at least 1.15
  times the path through cells 3 m or more from land's (canals 6 to 10 m wide: Amsterdam's grachten, which save
  25-40% over going round by the Amstel; Venice's rii, 3-5 m, stay shut at 1%), the leg is searched with those
  cells (`SQUEEZE_M`, T-2209); its raster records it, so the shape step below keeps the same 3 m. A* over 16 neighbours; a metre costs
  1 + 2 (1 - room / 15 m)² where the room is under 15 m (narrow water keeps a boat to its middle), plus
  the 400 m preference: 3 (1 - room / 400 m)² times a weight, fading out within 300 m of either end. First
  the plain path (weight 0), then weights 3, 1 and 0.3, the first whose path is at most 1.3 times the plain
  one's taken, else the plain one.
- **Straight legs** (T-4808): before any search, a leg of 2 km or more whose straight line keeps 400 m off land, ends
  and all, takes it; over 400 km, 5 m off land is enough.
- **Coarse legs**: where that cell would be over 5 m, the leg is planned on the coarse raster (its tiles at
  the finest zoom from 12 down to 4 that takes 80 or fewer) and each end's first 700 m or so searched on a 2.5 m
  raster of its own, the coarse plan starting and ending where those reach, at their distance by water. Where
  the coarse raster has no sailable cell near an end, or no path, the ends are searched wider and coarser
  (3 km at 5 m, then 9 km at 12.5 m) and the plan tried again (T-3186). Waters that do not meet, or
  meet only outside the third box, are `no-water-path`. The tool says "No water path found" for any refusal.
  Land thinner than a coarse cell is missed by the plan, so the plan's path is then tested against the shapes in the same
  tiles (T-7622): each stretch within 25 m of land, with 1.5 km either side, is searched again as a leg of its own, and that
  one's coarse path once more. A stretch with no other way (a dam) keeps its path. An islet those tiles leave out is
  still crossed.
  The player's waypoints (T-3809, ui-building.md "Drawing a ferry line") split a line into legs searched one by one.
- **Legs over 400 km** (T-7603): the same search, its cells too coarse to see spits and small islands, only says which way
  around land to go. Its path is cut into stretches of 300 km or less, each cut moved up to 50 km along it to where the
  room is widest, and every stretch is routed as a leg of its own. Where one has no path the leg is refused.
- **Shape**: the cells are simplified (Douglas-Peucker at 25 m, or a quarter of the room, never off sailable
  water), with the piece's two ends (T-3809: a first or last cell a metre off its end made a kink no bend fit,
  and the boat all but stopped there), then every corner but a port's gets the widest arc that fits its two sides
  and stays sailable, at most 300 m. Where pieces of a leg meet, and at a waypoint, two corners either side take
  the turn so the route passes straight.
- **Speeds**, one a point: 45 km/h 200 m or more from land (T-2450, T-3435), 10 km/h at 20 m or less, straight between, at
  most √(0.3 m/s² x radius) on a bend; points every 25 m or so where the speed changes. Acceleration (0.15
  m/s²) and stops are the sim's.
- **Cost**: 0.2 to 1 s a leg in the browser once its tiles are in (`checks/t2192-ferry-routes.mjs`), about 1 s for
  each 300 km of coast on a leg over 400 km, and 1 to 2 s for each stretch searched again around land, up to about 8 s where the
  way round is far. Tiles,
  each leg's search and its rasters are kept, so moving one port searches only its two legs. A search stops partway
  once a newer request for the same line no longer has its leg.

### 6.9 Ferry lines

Over 180 degrees, each point lies the short way round from the one before.

A ferry line (T-2193; design notes/T-2177.md) is a line on water between ports, with no track. The app
searches the route on the basemap's water (T-2192) and hands the sim its points; the sim never sees the
water. The player's tool and panel are ui-building.md "Drawing a ferry line" and ui-inspectors.md
(T-2194), demand's side docs/demand-rules.md M129–M130, M133 and docs/demand-runtime.md “Ferry fans”
(T-2195: a line like any other, its ports stations, a boat one, two or eight cars by size).
Code: `track/ferry.rs`, exports `wasm/ferry.rs`.

- **On the map** (T-2194, `map/busLayer.ts`, whose rows a ferry line shares: the app's line row for a
  ferry is a bus row with `ferry` set): the route dashed in the line's colour on a continuous casing,
  half a rail line's width, under the track; a solid stroke from each port's landing to its berth; no
  corridor. Ports draw as stations. Boats are pointed hulls 25, 35 or 90 m long and 8 m wide in the line's colour,
  run 0's bow ahead (`buildLines`, networkLines.ts). A ferry line's bullet is a pill by default (ui-inspectors.md "Line shapes").
- **The boat fleet** is in the game header (`fleetFerry`, absent for none), as `fleetBus`.

- **Ports** are stations of their own kind (`Network::is_port`): a node with no track, at level 0,
  with a name, walking access, the boarding account's waiting crowd, passages to stations and bus
  stops like any station (a bus route within 200 m stops there). Two points: the **landing** on the
  shore (the node, where riders walk to) and the **berth** in the water (`StationData::berth`, within
  320 m of it), where routes start, stop and end. No platform, track or upgrades (refused as
  `NotAtPort`; a berth out of reach as `PortBerth`). Any number of ferry lines share a port. Removing
  one takes it out of its lines (`ferry::without_ports`, R35), which keep their route: its point becomes plain
  route, passed without stopping, and what is left past the first or last stop goes. A port left twice in a row
  is one stop, without the trip between; a loop starts at its first port left, and a loop of three becomes a line
  of two on its shorter side. A line left with one port or none stays, inactive.
- **The route** is points in the network frame, each with a kind (0 route, 1 a port's berth, 2 a
  waypoint passed without stopping) and the most the boat may do there, m/s (kept on a mm/s grid,
  0.25 to 12.5). Its stops are the line's ports, in order, one per kind 1 point, each within 50 m of
  that port's berth; the first and last points are ports. At most 8,000 points; a route the player draws
  has two ports or more and is at least 100 m (`ferry::check_drawn`).
- **Run**: between two points the boat runs at most the lower of their two speeds; it accelerates and
  brakes at its row's rate (Small 0.25 m/s², Medium 0.2, Large 0.15; a Medium takes 63 s and 391 m to reach 45 km/h), stops at every port, stands
  the line's dwell at the ports between its ends and the turnaround at the ends. The trains' `profile::run` works it out. Out and back like a
  bus line. No capacity holds.
- **Boats** (T-3892, `ferry::Boat`): each ferry line has one boat size, chosen on its panel (the Boat row, where a
  train line has its train type); a new line starts Medium. Its numbers are its row of `TRAIN_TYPES` (`Boat::kind`, "Trains and
  lines"), but for its price (`FLEET_ROWS`) and drawn length.

  | | Small | Medium | Large |
  |---|---|---|---|
  | Riders at 100% / crush (train cars' worth) | 160 / 240 (1) | 320 / 480 (2) | 1,280 / 1,920 (8) |
  | Open water speed | 65 km/h | 45 km/h | 45 km/h |
  | A boat | US$15M | US$8M | US$50M |
  | Running a boat-km | US$30 | US$30 | US$75 |
  | Dwell between the ends / turnaround | 60 s / 300 s | 60 s / 300 s | 300 s / 1,200 s |
  | Drawn | 25 m | 35 m | 90 m |

  The route keeps its speeds as searched for a 45 km/h boat; a Small boat does each point over 10 km/h at the same
  share of the way from 10 to 65 km/h (`Boat::v`, as an old save's speeds are raised), its bends' limits rising
  with it. Choosing a size is one undoable edit, and the dwell and turnaround are the size's; the boats it needs
  beyond that size's spares are bought, and the old ones stay as spares. Demand takes a boat as its train cars
  (the app's `BOATS`). Running costs are the design's (US$40, 40, 100) cut by a quarter (Anita, 2026-11-20, "for
  fun over realism").
- **Money**: a port US$10M, paid on Construct (a constructed line redrawn to a new port pays for it
  then), upkeep US$20 a day (US$2k a game day) and its riders'; boats as above, each size a fleet of its own (Medium the
  fourth in `fleets()`; Small and Large the sixth and seventh) with
  spares shared between ferry lines; running cost real, `ECONOMY` times in the game. The route is free, and redrawing
  it is free; removing a ferry line leaves its ports and is undoable. The Construct quote lists ports as kind 12,
  boats of every size as kind 13 and the route's metres (free) as kind 14. A new ferry line starts at a boat every
  20, 30 and 60 minutes at high, medium and low demand (T-2273, T-3400), or, over 40 km of route, a boat an hour at
  high and medium demand and none at night (T-3892, `NEW_LINE.ferryLong`); the ferry default for new lines instead
  once set (T-3703). A new line's Medium boat has 60 s dwell and 300 s turnaround.
- **Loops** (T-2899; `ferry::is_closed`): a line of four stops or more whose last port is its first is a loop,
  as for a bus line (6.7): a circle in the service, one way unless set both ways (T-2981). The route runs from the first
  port's berth round to it again, so its first and last `K_PORT` points are that berth. The port is named
  twice in the stop list and is built, paid for and kept once.
- **Saves**: a trailing `LFR3` block (save level 19) holds the ports' berths (as mm deltas from their
  landings) and each ferry line's route (points, kinds, speeds) and whether it is constructed. A save
  without it has no ports or ferries and loads as before. An `LFR2` block (level 5, speeds searched at 32 km/h) and an `LFR1` block (level 3, at 25) are the same:
  each speed over 10 km/h loads at the same share of the way from 10 to 45 (`ferry::v_from_lfr2`,
  `v_from_lfr1`; a bend's limit rises with it, T-2450, T-3435). A trailing `LFB1` block (level 33, T-3892) lists
  the ferry lines whose boats are other than Medium (line index, `Boat::code`: 0 Small, 2 Large); a save without it
  loads every boat as Medium, and an older build reading one loads them as Medium. The game header's `fleetFerry` is
  the Medium boats, `fleetFerrySmall` and `fleetFerryLarge` the others (absent when none).
