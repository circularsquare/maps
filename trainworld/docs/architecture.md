[Back to the spec](../SPEC.md)

# Architecture: performance ideas, technology and saves

Sections 2, 7 and 11 of the spec in detail. [Where files live](code-map.md) · [How the parts fit together](code-tour.md)

[Map](#app-map-and-basemap) · [Edits](#order-of-answers) · [Drawing](#frame-loop-and-the-draw-caches) · [Workers](#workers) · [Loading](#loading-panics-and-memory) · [Saves](#11-saves) · [Account](#demand-cache-old-saves-and-the-account)

## 2. The core performance idea

**Trains are cheap; passengers are expensive.** Passenger work is what has to stay cheap and
never come in bursts (the evidence: notes/architecture-history.md).

- **Trains are a function of time, not things that get stepped.** A line has a route, a run-time
  profile (accelerate, cruise at the curve-limited speed, brake, dwell, plus junction delays,
  [track-and-service.md](track-and-service.md) 6.2) and trains per period. A train's position is
  `profile(t - departure)`; the renderer culls trains outside the view.
- **Passengers are flows, not agents.** Demand is trips per period between places. Route and mode
  choice run on that in workers when the network changes, producing loads per line segment per
  period. The clock worker turns those into the boarding account ([track-and-service.md](track-and-service.md) 6.6):
  each train's load and each platform's crowd,
  worked out a day at a time when service or demand changes, never stepped per frame. Demand's
  crowding rounds run the same rule per period, so a line that leaves riders behind loses some.
- **Recompute only what changed**: [what an edit leaves as it is](demand-runtime.md#what-an-edit-leaves-as-it-is).
- **Optional flavour agents**: if the screen wants little people, sample a few from the flows for
  display; they never drive the simulation.

See notes/architecture-history.md and research/performance-big-sims.md.

### 2.1 No signals, with the door left open

Running times never depend on another train's position; the map holds a train back on screen only (`map/trainGuard.ts`). Tangles are
discouraged by capacity and junction delays computed from scheduled frequencies
([track-and-service.md](track-and-service.md) 6.2), and by the price of junctions and crossings.

The track is already a graph of directed segments between nodes, the shape a block system needs.
The renderer reads **keyframes**: constant-acceleration phases (time, offset, speed, acceleration)
along a path. The passenger model reads the service ([demand-runtime.md](demand-runtime.md) "Station search").

## 7. Technology

Web first, so it can be shared as a link.

### App, map and basemap

- **App and UI**: TypeScript, Vite, Preact with signals. No game engine: the map is the game. The
  main thread holds UI state and read-only snapshots from the workers (the `WorldView`: the save's
  inputs plus worker results) and changes the game only by sending edit operations to the clock
  worker ([track-and-service.md](track-and-service.md) 6.5).
- **Map**: MapLibre GL 6 for the basemap, flat or as its globe (a Settings choice). Track, stations and trains are drawn
  by our own WebGL2 renderer on a **separate canvas
  over the map**, neither GeoJSON sources nor a drawing custom layer (why:
  notes/architecture-history.md). Track buffers are built in the clock
  worker on each edit, made from per-edge, per-line and per-station pieces (with each line's train
  speeds and samples) the worker keeps and rebuilds only when their inputs change (`NetCache` in
  map/network.ts). An edit's network is posted as changes to the last (`NetPatch`):
  stroke runs found by identity of the reused pieces, arrays as last posted left out; each stroke set
  is posted whole, as the last network's with no arrays, or as only its new segments, which the page
  writes over the ones they replace in the arrays it has (a segment that moves, because one was
  inserted or removed before it, makes the set whole again; `map/strokePost.ts`).
- **Stroke buffers**: the renderer keeps each network stroke set in its own buffers, its segments in draw order with a quarter more slots
  spread between and after them (`map/strokeSlots.ts`): the runs kept stay in their slots, an
  edit's new segments are written into the room where they belong and the slots they free are marked as
  holes, which the stroke shader skips; where the room there is too small a nearby stretch is laid out
  again, and only when that stretch would pass 64 times the new segments is the set laid out afresh
  (in its buffers while they have room, else in larger ones). A set's zoomed-out simplified copies are
  carried through an edit (`carryLod`): the significance of the runs it kept is copied from a run
  start of both sets to the last one inside them and worked out only between; the copy the view shows
  takes its merged segments over those ranges from the last copy, makes the rest and writes them into
  its own slots (a sixteenth of room); the other copies are made again from the carried significance
  when drawn. An edit that made more than a quarter of a set (and 20,000 segments) has its copies made
  afresh between frames, as a new set's.
- **The trains' tables** sit in slots of their own (`map/trainSlots.ts`): each line's run holds a
  slot in the per-sample tables (samples, bend codes, stretches, lanes, fill, levels) and one in the bend
  points, each line one in the phase tables (with an eighth of room: a stop more changes a line's phase
  count). A slot keeps its place while its line fits, a deleted line's goes to the next line it fits best,
  and a line that outgrows its slot moves to the free room that fits it best or past the last; only the
  index tables (a line row's first sample, a profile's first phase, a sample's first bend point) are
  rewritten, so an edit writes only the lines it moved and those the clock worker names as changed:
  `ClockState.touched.paths` for samples and bends (named where a line is sampled again into other values),
  `touched.phases` for the phase tables (since the last state that carried them, a network's or a train
  count's), `NetPatch.stretches` and `lanes` for stretches and lanes (named where the build made a line's samples
  again to other values, or moved its passing places). The renderer compares nothing then; a table last written
  from other arrays than a list is about (the Traffic view's bands, the demand views' fill, hidden levels)
  is compared line by line with them instead. The tables keep an eighth of room past the last slot, and
  at least the largest line's; past that, or 2^19 bend points, they are laid out afresh. The network's
  arrays stay packed for every reader on the CPU.
- Other network textures are kept, written only in the rows whose data changed; the pick grids are
  carried over through the same runs instead of built again, their old items renumbered by the runs
  themselves and each edit's new segments put in a small grid of their own (the small grids merged into one past
  eight), so a carry costs the runs and that edit's segments, never a pass over every segment.
  A level is carried when a pick first asks for it. One not asked for before the next edit is built anew, since
  the older network's arrays are rewritten by then. Whole pick levels build in timer slices sharing about 4 ms per task.
  The search radius sets the first level to build, defaulting to the coarsest. Picks can also use a completed
  level one step finer or any coarser level. While a suitable grid builds, hovers skip that network stroke set
  and clicks scan it. Searches beyond the grid's range still scan. Snap grids use the same slices when a completed
  level can answer. Otherwise they build immediately. Hidden track marks and patch
  comparisons always use the requested cell size. Drawing and picking share line block boxes while the
  samples, line table, sample bend indices and bend offsets stay unchanged.
- The snap grids (`map/snapIndex.ts`) are the last ones with the edges and nodes an edit changed laid over them, found from the network's changed edges
  (`mergeNet`'s `edgeStep`, a patch's edges) and the worlds' diffs; past 4096 laid over, built whole.
  Anything that cannot be taken as changes (a load, a new draw anchor, a mismatch) goes whole;
  `?patch=check` compares the changes with whole builds
  (notes/T-1029.md). Trains are instanced and positioned on the GPU from keyframes
  and the clock. World coordinates and the moving draw anchor: [world.md](world.md).
- A lost WebGL context (phones drop them) is taken on both our canvases; on restore the renderer and the demand
  canvas compile again and upload what they last drew, and the camera layer is added back to
  MapLibre's restored style. Shaders are written to WebGL2's guaranteed limits and highp
  floats in every fragment shader that measures px (notes/T-953.md), highp whole numbers in every
  fragment shader (`compile` in map/gl.ts adds the line), and each program's varyings to
  8 vectors, what Firefox with fingerprinting resistance allows (`checks/shader-varyings.mjs`). A
  decorative layer's program the browser refuses is logged and the layer left out (`compileOptional`
  in map/gl.ts); a view wider than the context's largest renderbuffer draws its strokes every frame
  without the stroke cache.

#### Order of answers

- **A state and its trips land together**: the clock worker posts each full state with trips, then its
  trips, before anything else. The client holds the state until those trips (at most 250 ms), so
  the world, the network and the trips are taken in one task and no frame draws old trips on new run
  profiles; a first state, one built at another draw anchor, or one with no trips to wait for (`noTrips`), is
  taken at once.
- **Previews go before an edit's follow-up**: after applying an edit the
  worker answers the track previews and station checks asked meanwhile, then builds and posts its
  state, trips and boarding hour and answers it (`later` in the clock worker). The station tool asks
  for a track hover check after the input that came with the move and waits until its last queued
  or active click finishes, even on refusal. A station check goes
  behind a waiting edit. If the edit changed the world, the worker answers the outdated check
  without running it. A refused edit still gets the full check. Follow-up timers yield
  to queued edits unless the first edit itself needs that state.
- **New riders and transfers** leave any pending boarding work to a shared timer. It checks its 8 ms
  budget after each line so a slow line gives queued edits a turn before the next line.
- **A service edit's loads can follow**: a count or headway edit takes one step of the boarding account (3 lines)
  first; with lines it changed still to redo (lines out of date for new riders alone never hold an edit), its state, its
  trips without loads and its answer go, the steps go
  on using the same timer, and the last sends the hour's trips with loads, which the page waits for. These steps, and
  any edit's before its state, make only the kind of day this hour and the next read (`boarding_step_hours`);
  the other kinds of day follow in the steps after, whose last sends the hours again; the page waits for the first
  before drawing the staged state (`loadsFollow`; a state a newer one replaced goes in with that one;
  past 2 s it is drawn without loads until they come).
- A full state is built
  in pieces outside the message queue when a network is posted and the anchor is steady.
  As with boarding, each task runs pieces until it reaches 8 ms of work or finishes the state.
  The rows take four pieces (the complete row read, run tables, marks and track, then the remaining
  state). The network follows in pieces, with its post and trips kept together (`stateSteps`, `networkSteps`).
  On a first build that reaches `BUSY_MS` by the station step, the worker sends `trackAhead`.
  The first build reads run tables and station complexes after the station step, just before drawing lines.
  A page with no world or no stations draws it until the first full state replaces it.
  Previews and eligible edits can go between tasks. Any other message runs what is left first, so nothing
  else sees the model ahead of its state and an edit's answer comes with the first world holding it (the page splits a
  paid edit's charge by it).
- **Ground that lands asks for a state, never builds one** (`sendStateOutside`, `landingState`): fetched ground, water or streets that
  reprice the network begin a waiting network state again, which brings them; behind a light one (a train count) a full state is asked
  for once it went; with nothing waiting they get a follow-up of their own. A follow-up begins again for two landings only.
  At later ones its state goes as begun, and one more is owed, which the next edit's state brings if it comes first. Until then the
  page keeps the old edge prices, since no patch goes once the state's read has begun (`patchOutside`). The rows built before the
  landing are dropped, so none go ahead of an edit. Street speeds always begin it again, since a state half read would mix two timetables.
  Only a landing while an edit or a save is handled runs what is left in one block. One during a load or a rebuild asks for nothing.
- **Every message kind has its answer to a waiting follow-up**: [the message table](../app/src/workers/clockFollowUpOrder.ts)
  (`CLOCK_MSG_CLASS`) says which pass, wait or run it first, and when an edit is answered (`answerAt`). A panel reads its figures against the world it holds,
  so its questions wait in order (`keepUntilState`; a question from a game no longer in hand is answered empty,
  riders are dropped). Trips from a timer go after their state (`whenNoneWaits`). A new hour normally waits too.
  An epoch at least two hours ahead runs the follow-up first and replaces waiting epochs. Each edit's answer names the blocks run
  whole since the edit before it and what ran each (`ms["forced:…"]`).
- **A map someone else is building on refuses changes** (`saves.turn`, `setTurn` in slots.ts; nothing sets it yet, as taking turns
  on a shared map is still to come): a table beside the message table says which kinds change the map (`changesMap`). While the turn
  isn't this page's those are refused as they are taken from the queue, before a waiting follow-up is touched. The gate is asked again
  right before the message is handled, as a panic's repair can run in between, and for an edit after its downloads. An edit waiting for a download is let go at once (`holdEdit`): the queue moves on and nothing of it runs when the
  download ends. What the page has drawn already (drawings, a line's shape, new lines' headways) is sent back as it was. The player's
  own view, ghosts, questions, trains and the clock go on. While the turn is handed over (`handing`) the slot is still written, so the
  name of a station built before counts as unsaved; while `watching` nothing is written or counts as edited. Crossovers built on leaving or hiding are left out too; a panic's replay isn't,
  since it only repeats edits accepted before.
- **An edit goes ahead**: after the first network, a same-game edit that changes no service and needs neither its own
  state nor tidy-up can come before or between the pieces of a follow-up that
  builds the network (`goesAhead`, `standAside`). An edit in that follow-up still waiting for a world
  holding it (its answer, or the page's split of an early answer's money) gets the rows built so far,
  or new ones, as a rows state and then its answer; the rest of the follow-up joins the new edit's
  (one state for both, not held), or goes on its own when the new edit makes none. So in a run of quick
  clicks the redrawn network, new trips and autosave wait for a pause, up to a limit
  (`holdLimitMs`): an edit half a game hour or more after the follow-up's first edit (30 s at 1x, 7.5 s at 4x) runs it
  whole first, since the page holds trips only for this game hour and the next. A clock paused or slower than 1x counts
  as 1x. The limit is at least 250 ms. The network cache
  is written only at the end of a build, so one dropped part way leaves it as the last finished build
  did. The track tool's blueprint segment that changes no line for demand asks `early`: it is
  answered before its state, the tool asks the next ghost from the answer's node, and the ghost
  just placed is drawn as the stand-in for the new blueprint until the next network is set
  (`Renderer.keepPreviewAsPlaced`). Its follow-up starts as soon as that ghost is answered (or after
  `EARLY_WAIT_MS`, 30 ms, when none comes). The client takes the state after the next paint (`ghostFirst`).
- **A stop click's rows go first**: the line tool's stop clicks ask `rows`; the worker applies the edit, posts a state
  of the rows alone (`rows`: world and money, no network, no trips; the renderer keeps its network)
  and then answers, so a refusal for money comes at its click. The rows go a task after the edit through the message
  queue, so queued clicks share one rows state and each gets an answer after it. While train work is owed, a
  rows state reads only the lines edits changed: the lines that work moved keep their last whole rows until the
  next full state reads them. Consecutive plain stop
  clicks waiting on the same line in the same game with the same automatic speed setting go to the sim together.
  It places them in one undo step, skips a group that cancels out, or asks the worker to retry each click in order. A
  click already being placed cannot join a group. Its
  network, trips and boarding follow at once in pieces.
  Panel stop edits answer from the rows of the first network build before its drawing steps. Crossover
  finalization waits in queue order while the follow-up finishes in pieces, so a later undo cannot pass it.

#### Drawing ahead

While the newest edit can still be undone at the click, the page keeps a copy of the strokes each network since that edit
replaced, made before the network is written over them, and an undo draws exactly those. No copy is made of a network that
isn't a patch on the one drawn, or that replaces more than 40,000 segments: that undo is drawn from its word.

- **Every edit's word goes first of all**: right after an edit is applied, before anything else it
  sends, the worker posts `applied` (workers/clockWord.ts, one file per kind of edit: a line's new edges, edges and
  stations hidden or with a new look, station boxes, colours, the charge). The page shows edits ahead of the network
  from one list (game/pending.ts). **One path**: an edit's entry is made in one place, as it is sent
  (`pendingSent`, which every edit passes once), so no edit has two. Its guess is read from the op there
  (game/editGuess.ts, one part per kind of edit as the word has; an undo's from the strokes kept from before the edit it
  takes back), joined with what the caller drew at the click with `ahead()` (only what the op cannot say: the station tool's
  ghost, a drag's preview, a price the panel quoted). The worker's word arms the entry and replaces the parts it
  supplies. When the word says no network follows, as for a service edit, the map part is done. A refusal drops
  the entry in the same frame. Each entry keeps the draw anchor of its positions and shifts them to the current
  anchor before drawing or merging new parts.
  An undo's word leaves the kept strokes in place. The next edit ends them, and the undo is drawn from its patch.
  An undo is not drawn ahead across a move of the draw anchor, nor after an edit an undo would not take back
  whole, such as Construct (the word says `noUndo`).
- **Money at the click**: a price is shown only when it is the charge exactly (a worker quote for
  the world drawn, with no other edit out: Construct all, line and piece from their quotes, Rebuild, upgrades and
  passages from the panel's), else the cash moves with the word's charge (0 for a free edit); an edit the cash cannot
  pay shows nothing. Without a quote, the track estimate can suppress a likely refusal on the map but never changes the cash.
- **The worker numbers edits and outside changes**.
  Each state keeps the number at the start of its row read, even if more changes happen before it goes out.
  Through that number, the network clears each entry's map part, rows clear its panel part and money clears its cost.

#### Patches

- **The map the tools click on is patched right after each edit**: with an edit's word the worker
  sends the records the edits since its last state read touched (`peek_touched`), read as that state will read them:
  edge and node rows, each live edge's points and the ids gone, and any other node whose flags, upgrade upkeep or complex
  they moved (`peek_flag_nodes`) or whose shown name they moved (workers/clockPatch.ts; a few ms, at most
  `PATCH_MAX` 2,000 records). When those flagged nodes don't fit, or a water mask landed since the last state (every
  node's flags count as moved), only the touched records go: an untouched station may show its old upkeep or complex
  until the state. Each patch lives on its waiting entry in game/pending.ts. In map/clickMap.ts, `clickWorld`
  starts with the last state's rows and applies the patches newer than those rows in change order. It reuses
  that view until the state or waiting rows change. `clickNet` takes points and their snap grid from the same
  entries over the drawn network, whose strokes, stations and marks stay as drawn. Rows and points stop using
  a patch independently as each catches up to its number. The panels, layers and money follow `world`, which
  waits for the state so they run only once per edit.
  The patch compares the fields it sends against the page for each line noted since the
  last read, consulting line stamps only when services are owed and a line has return stops.
  A line whose path the edits moved with its stops as they were (a station on its track,
  track it runs over gone) comes with its paths, laid on its row so the edges say what runs on them.
  None is sent when a line is new, gone, starts or stops running or stops elsewhere, for a service edit or a rename, when
  everything was touched (a load), past the cap, or with the draw anchor moving. Ground that lands outside an edit (a
  road tile, a terrain block, a water mask) and re-prices an edge a patch laid since the last state posted sends the
  patch again with those edges, with the station names' message ("outside"), so the patches and the state after them
  agree (clockPatch.ts `patchOutside`). Each state read makes the same test first, since a road tile prices
  track as it lands while its burst's patch waits for the burst's end; since the last state posted, not the
  last read, as a read whose state was dropped for an edit between its pieces leaves the page its patches.
  A station or delete clicked on the map, a platform side change and a blueprint level change can answer with the patch.
  Paid edits need rail records for the money split. The panel gets the station picture or the picked levels and the undo
  controls with the patch. A patch touching any station in the open picture, including undo or redo, brings a new
  picture. The inspector keeps the latest picture from a patch or query until it closes. Replies for a closed inspector
  expire with it. The blueprint price waits for a pause after the state arrives.

#### Edits that owe services

- **Blueprint track, stations, track deletes, line deletes and line copies are applied from what they touch**. Each
  click is applied and checked where it lands (the edit, its geometry, crossings and platforms), charged no
  construction (it builds nothing: a split's or a join's re-pricing is no purchase) and never refused for money; it goes
  on the undo history and is answered at once (`commit_local`). Services follow the answer. When nothing running trains
  read changed, trips and boarding stay as they were; the undo and redo of such an edit are answered the same way
  (`step_local`), never joined by a click. Track under a running line's end platform counts even in
  blueprint because the train must stand on built track. Rail stop and route edits can owe services the same way. A copy
  includes the badge and schedule defaults in the line edit. Its word and panel rows can go before its services, without
  forcing a map patch for the new line.
  When train work can move running trains, only a follow-up with a stop click posts the network without trips first.
  Station and delete clicks show their map patches and wait for train work before the full update.
  Patches and rows share each owed line's stored stop service for that click. The stop list, directions, loop and path reflect
  the edit. A rail line with a route and no service yet is drawn from its path until the work is done (`drawnLine`), all of
  it faded where a track of the route, way back included, or a station it stops at isn't built (`routeBuilt`, for the strokes drawn ahead too). Stop times stay blank while the old trains and round trip remain visible. Only a state with trips requires
  services to be ready (`?patch=check`). The follow-up works them out in four pieces
  (`settle_owed_step`: the weekdays' services rebuilt, their weekend copy, the settle and placing, the timing), so a click
  can come between them, with the run keeping the pre-run line pointers, moves and flat rate tables and reading old
  trains at the end only for lines that changed (every field of `Network` and `Service` is named as kept for them
  or not, in `line_tables` and `line_state`, or the crate doesn't build); then the
  trains the services need bought whatever the cash, which may go below zero as a loan payment
  can (Anita 11-25), with any the running lines lacked before the click (the click raises no fleet), booked by the
  lines whose trains rose and told to the page for its notice (`trainsBought`); then the drawn lines they moved are
  dropped and the boarding account's lines they moved stepped before the final state and trips (`StateAsk.board`). Any
  other edit, any other undo or redo, a trial with services and a reload for the water work them out first in the track model
  (`TrackApi::pay_owed`), a save does, and autosave waits for them and for the cars so bought to be booked
  (`owed_left`), and for a quiet moment (1.5 s with no edit, nothing waiting; 3 minutes after the game first went unsaved
  it goes anyway; a paid edit's save waits for it too; never while a panic's rebuild runs). Clicks are owed together,
  those that can move a running line's trains too (Anita 11-27): one that comes
  before the work of those before it ends joins it, and the work begins again over all of them (after the settle, with
  every line's rates, trains and departures put back as before the run, `put_back_run`; where that settle
  dropped the weekend service it began from, the work is finished before the click instead), so a quick run is worked
  out as the whole path's one edit making all of it, with its trains noted and bought once. Lie: on shared track a
  settle depends on where it starts, so a line
  there can end a train up or down from the same clicks made slowly. The run's first click's undo puts back exactly
  what was there before the run once its later clicks are undone, unless a line they did not move moved since; a later
  click's undo settles as an edit does.
- **A click undone before its train work ends leaves the run**, which begins
  again with one click fewer; with none left it puts the rates back and settles nothing. Its redo is the click again
  (`take_back_local`, `redo_click`). A click that sets a line's service, and a run whose weekend service was dropped, are worked out first.
  A stop click, an undo or a redo also calls off the settle of the work before it, once (`signForEdit` in
  `workers/stopSign.ts`), with the rates put back in the same call. The run captures pre-apply line pointers, moves and flat rate tables before its
  first click (`Owed::snap`), so deleting or setting a line settles identically to the whole path while its undo stays whole;
  one that sets schedules or weekend rows still goes the whole way at the click, unrefused too. The patch leaves out a
  line whose owed services could say otherwise of it (mended, planned or running, its return run's
  stops); a line an edit breaks runs nothing from the click, its row, junction moves and track in use included
  (`svc_any`, `capacity::line_active_rail`). The client's rows the worker's changes are posted against are never patched.

#### Waiting clicks

- **Clicks wait for the map**: a click on the map with a tool (a tap, the touch bar's confirm) made while an edit sent before it is not
  yet in the map the tools pick on waits, the tool's tag showing the spinner after 0.3 s, and is carried out at the same
  map spot once every such edit's patch is laid on or its network set (game/pending.ts
  `editsOut`, map/toolWait.ts). The wait is read from the same entries, including edits with no drawing.
  Waiting clicks go in order, each after the edits the one before sent. Edits from panels, drags and keys also
  hold up clicks, though they never wait themselves. A click counts from the moment
  it is made until its tool has sent (a delete's question). A refusal, a word saying no network follows or an
  abandoned network build ends the wait for that edit. If the model cannot recover, all waiting clicks are dropped.

- **A track run's next segment never waits**: it is sent at its
  own click from the end of the one before, named by that edit (`RouteEnd` "endOf"), which the worker reads at the apply
  as the node that edit's route ended at (workers/clockRunEnds.ts; edits apply in arrival order); a segment from the end
  of an edit refused or never applied is refused with nothing to say, and the page draws the run on from the refused
  segment's start. A click (a tap, the touch bar's confirm) on the run's own track the map lacks yet (a segment still
  unanswered) waits as any other (`Tools.ownTrackOut`). An undo or redo the run did not
  send (Backspace's is its own) ends the run at its send, since it may take away the node the run goes on from, and so
  does a panic's rebuild (game/pending.ts `breakRun`). Stop clicks never count. A tool switch the player makes
  meanwhile (the toolbar, its keys, a panel's tool button, leaving a tool) waits its turn behind the waiting clicks, as
  do Enter, the touch bar's stop ending a run and a station kind pick, so each click goes with the tool and station kind
  it was made with (game/ui.ts `inClickOrder`). A waiting click is dropped when its spot has left the
  screen, on Escape or a load. Undo and redo wait for it as
  for stop clicks. Every edit carries the game stamp, so one made before a load or a restart is refused.
- **A station is sent at its click**: with no name and a ticket, its name (the page's lookup, after the next paint) as
  "stationName" once found; the worker gives it to the station edit if that is still queued, else names the stations
  that edit placed outside the undo history, in the state its follow-up sends (workers/clockNames.ts). The tools' map
  takes that name immediately in a patch of the nodes touched since the last read. This keeps complex names current
  without rebuilding lines or rails ahead of the next click. Undo and redo
  wait for names still being looked up. The station tool's check and the delete question's trial of a removal leave
  the services as they are (`trial_light`), and the removal's trial goes ahead of a follow-up as previews do.

#### Drawing and picking

- **Drawing and picking share the pending edits**. Each edit keeps its patch in
  game/pending.ts. Outside changes such as re-pricing have their own entries. At the drawn anchor, later patches
  replace earlier ones by edge id. The tools use their points and rails. The map hides removed edges and draws new
  or reshaped track from the patch's own points, row and rails. Lines on reshaped track wait for the network.
  Where the points match, the word restyles the drawn track and its lines together. A station's ghost box gives
  way to the box on the patched node (map/stationTool.ts `placedBox`). The renderer draws the list (map/lineAhead.ts): a
  line drawn ahead on its own segments it keeps and
  the track's in its colour on the edges it gained, its network strokes off by a per-line texture; edges off by a
  per-edge texture, or redrawn with their new look; station boxes by a second draw of the station shader; a deleted
  line's colour transparent (a new line's colour drawn opaque past the network's ones). **Pieces**: a track type
  change or a rebuild gives an edge the new type's flags (`kind`); one way gives it a way (`oneWay`) and the one-way
  chevrons are drawn again without those on the edges it names, with the new ones laid on the strokes of those it sets; a
  switched off station is drawn from its flags changed. A guess sent waits for its
  answer however long its ground takes. Only an unsent guess expires after 15 s. Stop clicks and stop removals
  wait for the calculated network to change the line's path. While the pointer hovers, `editPath` runs the
  click's edit as a dry run for the hover tag's reversal, refusal and warning and the ghost band over the path.
  The line panel's Delete line hides the line at the click (`edges: null`). For a stop click the network follows
  in pieces, ahead of train work that can move running trains. A click arriving between pieces goes ahead
  and shares the final state and trips.
  While a stop click is unanswered, the client holds reads other than the line tool's
  (`STOP_READS`) and releases them as soon as it is answered. The clicked marker is drawn
  in its new tier at the click (`StopMarkers.guessClick`, settled when the edit is answered) and a rows world
  rebuilds no demand layers (`worldIsRows`).
- **A name edit's rows go first too** (`nameOnly`: a station,
  complex or line renamed, a station bound): rows, then the answer, then a state at once, unheld, with no trips and
  the renderer's network left as it is (a train count's kind, the schematic's graph sent again for its names), since
  the network drawn has no names and no train's run changed. Line colours and badges follow the same
  rule. The diagram takes the new line rows. The worker and page both apply colours from edit words to the last posted
  network, including the changed colours on undo and redo.
- **Stop clicks** wait in the page in order (`queueStopEdit` in
  game/world.ts), each holding its line and game stamp from the click; a plain click goes at once by station
  (`toggleStop`, `sendStopEdit`: the worker takes the station out when it is a stop, else puts it in where
  `TrackApi::add_stop` fits it), still counted with the queue so what waits for clicks waits for it: stop editing ending sends them all (the busy
  tag says "Saving stops" meanwhile) and only a game loaded since drops one, on the page or, for one sent before the
  page heard of the load, in the worker; an undo or redo, a save, leaving the game
  and a reload wait for them (closing the tab does not: Anita, 2026-11-18). The line panel's own
  stop edits (a row's remove, a dot click, Add, Shift-click end) join the same queue, each naming its
  stops by station and visit and resolving them against the list the one before left.

#### What a state carries

- A state carries only the edges,
  nodes and lines that differ from the last one posted, with the ids in order when they changed
  (`delta`); the client rebuilds the full lists from its last ones before anything reads it.
  `toWorld` keeps each record's view (station, line, line figures, edge, node) the same object while its row is (a row
  posted again whole that equals the one held keeps the held object), so the page reads what an edit changed off identity:
  `game/worldDiff.ts` `worldDiff` gives the records that differ between any two worlds. Each world the page builds notes
  the edges and nodes its states' deltas named (and the edges whose lines changed); between a world and one built from it
  within 32 states, the diff looks up only those ids, and between any other two it walks both lists. A per-line reader
  redoes only the lines the diff `reading` names (lines whose row or figures changed, and lines stopping at a station that
  changed: `PerLine`, or `lineGeo`'s kept geos); `PerRecord` keeps a value per record while its inputs are the same
  objects. A reader of `world` that works per record or patches a total goes through these and checks against a whole
  build under `?patch=check`. `toWorld` lays a world's stations and nodes on the last kept world's by the node
  ids its rows changed, and the tools' click world (`clickMap.ts`) is noted as built from its state's world with the
  patches' ids (`noteSide`), so its diff and grids go by those ids too. The demand layers keep each line's numbers per
  demand view, and the trains' fill per line table row from the last layers where its line's numbers and samples'
  stretches are the same; only the changed rows are written to the GPU.
- The money record goes with each state and "money" message the same way: its non-ledger fields as changes from the last
  one posted (`moneyPatch`, `workers/valuePatch.ts`: key by key, entry by entry; a patch made against a record the page
  does not hold asks for a whole state), and the network and per-region day/hour ledgers alongside them as
  keyed changes (`put` / `drop` by day or hour) from `workers/ledgerStore.ts` (whole lists only on the first post, load,
  or whole-state recovery), so hourly and edit posts send only the ledger entries written, folded or dropped since the
  last post. The waiting rooms and car parks are placed again only for the complexes whose stations, the
  segments in the grid cells their search read, the station buildings, or a room or lot placed before them near their
  tries changed (`map/facilityPlace.ts` `FacilityCache`, in the network cache).

#### What the worker reads again

- The worker itself reads from the track model only the rows an edit changed: it keeps the last
  rows, the track model lists the lines whose service or net was touched and the stations whose name
  was set since the last read, and a station's name is kept by node (`stateRows.ts`). Edges and
  nodes are read (`edges_info_of`, `nodes_info_of`) only where an edit touched them (`take_touched`, which lists every
  record whose numbers an edit or the model's own working out moved: an edge's ends, a run of single track's ways and their
  ends), at the ends of track whose lines moved (a path entry, or a move on through a node, that came or went; a line that
  starts or stops counting, running, or running back), where a list the rows read whole changed (one way, joins, limits and
  the like), and in the regions those lie in: the world split into regions of at most 64 stations
  (`workers/regions.ts`, a quadtree that is a function of the station set). No other record is visited. A rows
  state with many regions dirty does those of the edit and the view first and leaves the rest for the next read. A noted
  line whose stamp (everything the worker reads of it) is unchanged is left off the list.
  An interruptible full state stamps noted lines in slices before reading rows so a queued edit can go first.
  Peeks and the read reuse those stamps and drawn rows while the kept money's generation and the noted list
  still match, finishing any lines left. A load and a water mask
  that moves a price still look at every record; a terrain block or road tile names the edges it re-prices
  (`Network::priced`), and only those are read again. Each read goes in a numbered log of the ids whose rows
  changed or went (`workers/rowLog.ts`): the post sends the rows the reads since the page's last state changed, and the
  lists, the platforms' tracks and line counts (`platformLines.ts`), the line ends and each edge's drawn points kept beside
  the edges' list are patched by those ids; a whole read among them, or a state built before a later read, compares every
  row. The simulation gives each station its complex and distance group on its row, numbered
  by the lowest node id in each group. `Kept` retests near pairs for touched stations and groups
  them with the current links, shared stops and buildings. The page patches
  two `GroupIndex` maps from `worldDiff`, with `complexChanges` naming affected members for labels and achievements.
  The demand snapshot keeps consecutive numbers.
- While a stop or waypoint edit still owes train work, trains keep their last posted paths and times together.
  If the running lines change or the old tables lack a line, only the rows go ahead of the new services.
  A line's drawn runs are sampled again only where the
  model says they lie anywhere new on the track (`take_moved_lines`: their entries, offsets or length
  moved, or an edge under either run was touched); a settle's new timing, or a rebuild onto the same track, keeps
  them, ways back included. Where a run (its own way back too) moved only in a stretch (`take_moved_spans`: the entries from the first unlike one to the
  last before the alike end, the edges an edit touched counted unlike), only the samples and bends there are taken
  again (`run_samples`, including both adjoining bend intervals) and the rest kept, after the stretch moved along the track by the
  run's length change (a few mm for a station on its track); a run is sampled whole once those changes add up
  past 5 cm (`DRIFT_MAX_M`), when the count of samples changes, or with no stretch known.
- Each rail line's drawn rows (`line_polylines`) are kept per line in the worker and read again only for the lines whose
  row changed in the reads since. That includes every noted line whose rows moved, because a line's stamp hashes them; a
  line the sim does not note is caught only by the dev sweep's compare. Both whole and incremental reads reuse the drawn
  rows just stamped for the lines they need. The dev invariant sweep compares them with a fresh read. Each state names
  what it holds that the last one posted did not (`ClockState.touched`: the rows
  changed or gone, the lines whose run samples or bends differ from the last network's, compared only for
  the lines sampled again, and those whose phase tables differ from the last posted), the one list a
  reader patches by. The
  run profiles' phase tables are kept per line the same way and laid end to end only when a line's
  differ; what the track model prices (the cost sums) asks the water mask
  once for a node while the node and the mask stay as they are.
- The money and the lists a state reads whole
  (upkeep, the cost sums, fleet needs, each line's upkeep share, the station upgrades' upkeep, the junction
  conflicts, crossings, busy stations, `profile_meta` and the 15 flag lists) are kept per record in the track model
  (`wasm/kept.rs`): a record's old part comes off and its new one goes on, summed exactly (steps of 2^-64), so a
  fresh build gives the same bits. Player edits charge from these kept
  sums (subtracting in the exact `i128` totals before converting to float). Price previews and Construct quotes
  reuse the station, upgrade and junction prices in the original addition order so the bill keeps the same bits.
  A sketch, an applied plan or a dry run can change track without naming it, so a trial on top of one prices
  the nodes itself. A rollback names the trial's changes for the next read.
  Parts move for the records an edit names (applied edits, the ends of
  their edges, re-priced edges, the lines the service noted) and the
  passages and buildings (set outside an edit). A station with platform faces follows nearby track before and after
  the edit, changed spread pushes and both its old and current spread groups. Built stations with held sides and
  their partners need fresh prices after any edge or node change because planned curves can reach farther.
  Fleet needs follow service notes and changes to line money. A load, a reload or a water mask
  change builds everything whole. Each state's
  first read also compares every line's money key and the passages and buildings, a net for a namer missing. The worker patches its flag lists from the
  model's log of records whose flags moved (`take_flag_changes`). The track limits, markers, full track and turn limits
  are still worked out whole when requested, at most once per change. `?patch=check` compares all of it, as the reads between states read it,
  with a whole build (`kept_check`), and reports anything that net caught. The construct-all quote and
  a planned line's price each run a trial construction, so they are no part of a state: the Build
  tab and the line panel ask for them.

#### Camera and time

- **Staying in step with the basemap** [notes/T-015.md, notes/T-075.md]: an empty MapLibre
  custom layer hands over the camera matrix on every frame MapLibre draws, and the overlay is drawn
  right there with the same matrix; our own frame loop drives the overlay only for the clock and
  skips duplicate draws when MapLibre has a frame queued. The map and station snapshot share the display
  frame's game time. Train picks and tags use the last picture, while timers, sound and money use live time.
- **Flat map or globe** ([Globe](ui-map.md#globe)): the camera handed over is
  `map/gl.ts` `Camera`, from the custom layer's `defaultProjectionData`: the flat map's matrix
  (Mercator 0..1 to clip space) and, while MapLibre draws its globe (out to zoom 12), the globe's
  matrix (unit sphere to clip space), the horizon's plane and how far the view has blended to flat.
  Every vertex shader of ours (the renderer's, the crossing marks', the transfer bubbles', the demand
  canvas's and the shade's) places points with `project()` (`PROJECT_GLSL`): on the flat map
  exactly `u_matrix * p`, on the globe MapLibre's own sphere, horizon depth and blend (its
  `_projection_globe.vertex.glsl`), computed from the anchor's Mercator position plus the local
  offset in float32, which holds to a few metres where the globe is drawn (zoom 12 and out; closer in
  it is the flat map with its centimetre precision). The CPU twin is `mercToCss`, behind
  `overlay.toScreen`, the one call from local units to screen px. Above 20% globe a point behind the horizon comes out
  NaN. Screen-space sizes and directions come from projecting two points, so they hold on the
  sphere; sizes in px per metre (`pxPerUnitAt`, a train's length) keep the flat map's scale.
- **Time on the GPU** [notes/T-018.md, notes/T-040.md]: keyframe times are relative to a render
  epoch at the start of the current game hour, so the float32 time stays under 3600 s and positions
  within about 2 cm. When the hour turns the clock worker lists the next hour's trips relative to
  the new epoch (computed in float64), those that ended up to 20 minutes before it included (a late train
  is still drawn), and only that buffer is re-uploaded.

### Frame loop and the draw caches

- **Frame loop**: frames only while the clock runs; 10 fps while the window is
  visible but unfocused; nothing while hidden or paused; none while no trips run
  this hour (the clock wakes once a game minute instead). Otherwise the overlay draws on MapLibre's
  frames and once after a change to what is drawn. While the camera is still, the clock's
  frames come only as often as something visible moves half a pixel (`renderer.stillWaitMs`): trains
  from TRAINS_ZOOM, at 100 m/s of game time at the view's latitude; then each other layer drawn from game time (`GameTimeLayer`) gives its own wait
  from what its last draw showed: platform crowds, in steps of 5 game seconds; riders walking
  between platforms, the hour's fastest walker; otherwise one draw a second, which keeps the hour's
  trips and staged states current. The game minute turns on its
  own timer meanwhile, and a MapLibre frame, `invalidate` or a display change plans the next frame
  again (`Overlay.replan`), so zooming in to the trains, selection, hover and edits draw at once.
  The camera moving, the complex map's snapshot and the 10 fps unfocused rate are unchanged.
  The demand views have a canvas of their own over
  it, drawn only on MapLibre's frames and after their data changes, never by the clock; bubbles and
  a selection's far end are summed in their own worker (`workers/commuters.worker.ts`).
- **The stroke cache** [`map/strokeCache.ts`, notes/T-1618.md]: everything the renderer
  draws before the stations (car parks, bus lines, the track and line strokes, highlight and
  crossing marks) is drawn into an offscreen target with the canvas's own MSAA and stencil, resolved
  into a texture, and copied onto the canvas each frame with the strokes' premultiplied blend; the
  stations, crowds, bubbles and trains draw over it every frame as before, and so do the track tool's ghost, its marks and
  a placed segment's stand-in (a ghost that follows the pointer never redraws the network). The track through the
  station boxes is a second texture, copied through the stencil where it was drawn. Both are drawn
  again only when the key changes: the camera (matrices, zoom, pixel ratio, canvas size), the
  selected line and edge, the hovered line and edge, the colour view (height, speed), line width,
  dimming, crossing marks, the shade, the bus lines, and any GL upload or deletion made outside the
  per-frame passes (counted on the context: a network, highlight, demand view or traffic view change;
  not the ghost's). The complex map's snapshot has a cache of its own, whose buffers are freed when it closes.
  **The picture is used only if the graphics card made it whole**: its buffers are checked when made (a new
  canvas size, a new context). If they fail, it is made without antialiasing; if that fails too, track and lines are
  drawn straight onto the canvas until the size changes. An error while drawing drops the picture, so the next frame draws it again.
- **Fewer stroke instances** [`map/strokeLod.ts`, notes/T-1618.md]: when the zoom band (zoom plus log2 of the pixel ratio,
  rounded up) is below 15 the network's track and line strokes are drawn from a simplified copy per
  whole zoom band: each run of joined segments of one line or track, edge, level, flags, stretch
  and speed (within 10 km/h) is cut to the Douglas-Peucker points at 0.25 device px of the band's
  top zoom, each merged segment carrying its first segment's values (the demand widths and traffic
  marks gathered by that index). A copy is made after the first draw that needs it, in 8 ms slices
  between frames once the runs' significance is worked out (checking the deadline every eight runs), one band at a time.
  The full set supplies the strokes until then. For edits see `carryLod` above.
  From zoom 7, even the first draw uses only chunks whose box may show (48 CSS px out, the visibility test
  below), in order, so which line is drawn over which stays the same. A copy has
  its own boxes. The first draw that needs the full set's boxes builds them, reusing unchanged chunks
  before the first edit.
  Chunks are 16 instances in boxes of 8 boxes, level on level; a box wholly in the view is drawn
  without testing what is in it, and below zoom 12 the testing stops at boxes of 128 instances
  (zoom 10-12) or 1024 (below 10), since each test costs more in the globe's projection. When at most 40,000 instances
  show, they are gathered into one small buffer set
  (`map/strokeGather.ts`, from the arrays the strokes were made from) and each pass is one draw;
  drawing them range by range rebinds ten attribute buffers per range per pass, hundreds of ranges
  at zoom 15, which cost more than the strokes. More are drawn by ranges, gaps under 512 instances
  drawn through. The gathered blueprint strokes are also kept in a set of their own, so the round that draws
  blueprints over built track sends only those.
  **Track and lines in view are always painted** [`map/strokeCheck.ts`]: on some computers the copies and the
  gathered buffer come out empty, with no error. A network of at most 3,000 track and line segments (`WHOLE_MAX`) is
  drawn from its own buffers at every zoom and makes neither. For a bigger one each redraw of the map asks the graphics
  card (an occlusion query each) whether the track and the lines it drew from the second buffers painted anything. One that
  painted nothing is drawn again, once, from the network's own buffers, if the view is still the same; if that paints, it
  keeps to those in that view (zoom and centre). Once a second view fails, both use only those until the page closes, and the second
  buffers are freed. A paused map stays awake for an answer for a second at most.
- **Culled stations, bridges and trains** [`map/stationCull.ts`, `map/trainCull.ts`, notes/T-1763.md]:
  stations keep their canonical buffers and are indexed in 16-bit Hilbert order into 16-station `ChunkBoxes`
  (reusing `strokeLod.ts`'s `visibleRanges`, stopping at 128-station boxes below zoom 11). Up to 4,096 visible
  stations (capped at 75% of the network), their platform rectangles, bridges, connectors and wedges are gathered
  in ascending canonical order into small `DYNAMIC_DRAW` VAOs (`StationGather`, `PlatGather`, `BridgeGather`)
  with 0-byte static uploads while the camera is still; Pass 1 gathers only `selectedDrawn()` and selected pairs,
  and `stationAt()` queries the same index on both flat and globe cameras. Trains test only shown lines with trips,
  then the 16-sample blocks under running trains on those lines (the line box suffices for up to two blocks).
  Each answer lasts until the camera or network changes. Up to 2,048 active visible trips (75% cap) are packed
  into `TrainGather` with a per-frame `maxCars` vertex count and a 1-instance selected-train VAO.
  Stations, trains, track, lines and the beside band share one visibility test. A box is out only
  when its centre plus its full reach falls outside a single padded view edge or beyond the horizon.
  The edges blend flat and globe positions as the shader does. The horizon applies only on the full globe.
  On the sphere the reach uses the latitude nearest the equator in the box, since a projected edge can
  bow into view between two hidden corners.
- **While the camera moves** [`map/moving.ts`]: work done for each MapLibre frame that need
  not be runs at most every 100 ms (`MOVING_PLACE_MS`) and in full on the frame after the move ends:
  the DOM placers (station names, capacity tags, attraction marks), whose marks
  move as one with a flat pan in between (capacity tags and attraction marks instead follow their
  resources one by one every frame, station names too for any camera change but a flat pan; zone loading bars are placed
  on every move, so they hold their spot through a zoom); the platform crowds; the station sounds and faces sample
  half as often; the Lines tab's live counts wait.
  Intercity bubbles rebuild on input changes, a zoom change of 1/50 level, a change
  of zoom band or rounded tenth, and at move end. The rounded tenth controls dot spacing.
  Names keep their pixel offsets between placements. They settle on input or font changes,
  resize, a change of band or rounded tenth, a quarter-view pan, and at move end.
  Station and intercity names share up to 4,096 measured widths for the current font.
- **A hidden page** [notes/T-826.md]: with "Run in background" off (the default) the clock freezes while hidden, so
  the game pauses. With it on the clock runs on: it is anchored to wall time, the clock worker
  settles money and autosaves on its own timers from the last clock message, and what the main
  thread moves with frames (the shown minute and day, the render epoch with its trips and boarding
  hour, and the demand level effects that follow the minute) catches up at the first frame back.
  Hours that pass hidden pay their fares evenly within the hour (no boarding hour was worked out for
  them), with the same whole-hour totals. Station faces and sounds stop while hidden either way.
- **Editing while paused** [`workers/demandClient.ts` `pauseHolds`]: with "Recalculate trips while
  paused" off (Settings, on by default) and the game paused, the clock worker's network snapshots stop at the
  demand client, the newest kept; edits still apply, draw and cost as usual. Pressing play (or turning the
  setting back on) sends the newest one, so one solve covers every edit made meanwhile. A game's own load and a
  network demand reads the same as the one in hand are never held. Meanwhile the shown figures are from before
  the edits: edited lines keep their pending label, the status tag says "Trips recalculate when you unpause"
  with no bar, and the edit note's profit estimate (`game/profitEstimate.ts`) still shows. A save made then
  holds the edits; its demand cache is the older network's, so loading it solves afresh.

### Workers

- An edit or save calls off the blueprint and Construct prices together, and the panels keep the last prices until the worker answers again.
- **Simulation and demand**: Rust compiled to WebAssembly in Web Workers: one clock worker (track
  model, lines, money, the boarding account, autosave) and a pool of demand workers. The crate
  builds two WASM modules, the clock worker's and the demand workers', so each downloads only its
  own; the main thread loads neither. Both at opt-level 3 and with 128-bit WASM SIMD (`+simd128` in
  `sim/.cargo/config.toml`). Flat typed arrays, transferable between threads without copying.
- For the lines' places (`map/linePlace.ts`) the clock
  worker starts one more worker on its module after each change of lines' rows, which lays out where every line is
  drawn and is then ended, giving its memory back (`workers/linePlaces.ts`). Until that layout is in, a changed
  line keeps its old place wherever it runs on its old track, and slides from there over new track (`keepPlaces` in
  `workers/railPolylines.ts`). Once it is told how wide Traffic
  draws each line (`trafficWidths`), one layout gives each point a second place, Traffic's: the same bundles and
  orders, with slots as wide as the lines. Only the bundled places are stored. The app fades them out on the whole map
  at once as 4 m grows from √(4/7) of the closing width to that width on screen
  (`bandFold` and `placesClosed` in `map/rendererParts.ts`, half the smaller of 7 px and 1.24 × 0.75 times the line width), and closer in every line is
  drawn on its own track. The page sends the widths (`map/trafficHold.ts`). The runtime check for drawn gaps leaves the
  lines' joins until the layout of their rows is in or has failed (`placesFinal`).
- **Previews** [`ClockClient.preview`]: the clock worker works out one preview (a ghost) at
  a time; a newer request replaces one waiting on the main thread and marks the one in flight
  unwanted (`previewStale`, outside the worker's queue), which is answered at once if it has not
  started or is waiting for water masks; the end of a run (Esc, another tool) and of a drag drop both.
  While trips calculate, the clock worker rests between previews for twice the preview time
  (50–250 ms). Street and real network snaps keep only the usual 16 ms between starts
  when the ghost needs the answer to move.
  The router worker's route search and fit stop at their next look (every 20,000 states, every 25 ms)
  when a newer route is asked or the pointer leaves real track.
- **Edits never queue behind polling** [`ClockClient.query`]: the clock worker answers its messages one at
  a time, in order, so an edit waits behind every read sent before it and behind whatever the worker does on its own
  clock. A read a panel asks again as the clock, the network or the riders change (`POLL_READS`; anything new that
  asks on a timer or on every world joins it) waits on the page: one such repeat is in the worker at
  a time (after 10 s a missing answer counts as lost), and after each answer the next waits twice the worker's
  own time for it (at most 3 s). A panel's first ask since it opened or changed target (`fresh`, `useFirstAsk`)
  goes at once, whichever panel was open before; its later asks are repeats, answered yet or not. Reads asked as the
  pointer moves (`editPath`, `platformReach`) share one slot (`pointerRead`, `workers/oneRead.ts`): one in
  the worker, the newest waiting on the page. One works for half a second at a time and stops between two places
  (sim `track/hover.rs`); if any message waits in the queue then, it is answered `skipped`, and the page asks it again
  behind that message if the pointer is still there. It goes on from the places done, which an edit drops. An edit, a
  save or another game, and a pointer that has left, also call it off in the middle of a search, as they do the loop
  buttons' question (`loopTiers`; the pointer only where it was asked for a tag). No message reaches a worker while WASM runs,
  so the question carries an object URL, which the page revokes and the search tries to read a few times a second
  (`workers/stopSign.ts`). It leaves nothing behind but the places finished, and is answered `skipped`. The click on the very thing hovered
  calls nothing off: it takes over the hover's answer. Their answers carry the
  dry run's `line_polylines` rows for the hover ghost (`platformReach` when `path` is set). Each `platformReach`
  read checks one button. The page asks about the hovered button first (with `path`), then the others one at a time
  without rows while the pointer stays over that station's buttons. The target for
  anything new that the worker answers again and again, or runs on its own clock, is under
  about 0.2 s on the biggest saves, or split so edits can come between
  its parts. The hour turning sends only what is new, the next hour's slice, its trips and its boarding hour a task
  each, and never works out the boarding account there: an account out of date goes on in its steps. A
  `today` answer while the clock runs costs what the clock passed since the last: each line's past day is kept and moved
  along by the departures passed, and each line's fares by the hour, read whole only for a line whose accounts or
  service changed, at its local midnight or while its opening is within a day (sim boarding/day.rs).
- **The demand pool**: [split zones and the holding plan](demand-runtime.md#split-zones-and-the-holding-plan),
  [which packs a worker holds](demand-runtime.md#which-packs-a-worker-holds),
  [bare zones](demand-runtime.md#bare-zones), [the zoom threshold](zones.md#6-on-the-map), [warm-up](demand-runtime.md#warm-up-and-the-worker-pool),
  [clusters](demand-runtime.md#clusters) and [each population on its reach](demand-runtime.md#each-population-on-its-reach).
  Auto gets at most 2 solving workers with unreported memory, 1 on a phone or tablet or a device of 4 GB or less.
  Such a small device runs no focus pool, caps the pixel ratio at 2 and keeps coarse outlines only near the view.
  A device reporting 4 GB or less gets a one-time note at the bottom of the map (`ui/RetryNote.tsx`).
  A phone or tablet also has no demand cache. With intercity trips off at load no device opens market packs. Otherwise the markets follow reached zones, nearby stations and
  selections (`demandClientPacks.ts` `marketZones`). For a picked count see [Performance](ui-panels.md#performance)
  and [WASM memory](#wasm-memory).
- **Network snapshots**: service changes and changes to built stations
  (including those on no line) request a network snapshot for the page. The clock worker
  checks every 0.5 s after the last request until 0.5 s have passed without an edit and no edit,
  follow-up, rebuild or train work is pending. Stations on no line only reach zones, outside the network solved, and a changed
  network goes to every worker, which takes a newer one between populations. Messages:
  `workers/demandProtocol.ts`; results land in `game/demand.ts`. A sums worker with no WASM
  (`workers/demandSums.worker.ts`) adds up each
  published round's views of the four kinds of day, applied on the main thread in the order published,
  and a selection's commuters (dealt for the display, `game/farChunks.ts`) and longer trips and a
  station's; the main thread does the same sums itself only if that worker fails.
- **Only final results replace final results**: after an edit every figure keeps the
  last finished forecast until the new solve's last round lands; earlier rounds are shown only where
  nothing final is (startup, a whole-game load), for a zone no shown solve covers (just opened, or reached
  since and showing its bare copy's figures: its own view alone, never final and never a line's figures; after
  an edit the free-flow preview, then its periods as solved: `fillNewZones`), and for lines
  new or changed by the edit, which take the free-flow estimate's riders as soon as it lands (from a rough
  solve, which is one zone's riders, only lines with no figures at all; a whole solve's preview replaces an
  estimate shown). A cluster solved ahead
  of the rest of its solve replaces its own figures with its final as soon as it is done.
  A pack that starts opening while a solve runs (a zone reached, a market, a zone at another level)
  leaves that solve's figures shown but its network waiting, and the next solve's final is the final.
  What the player sees:
  [ui-panels.md](ui-panels.md) "Loading".

### Loading, panics and memory

Where a big game's memory lives, by process, worker and holder, and how to measure it: [memory-breakdown.md](memory-breakdown.md).

- **Loading and readiness**: input is never blocked. See [Loading](ui-panels.md#loading). The clock waits for the viewed
  zones to open and for the second crowding round of the solve or of the cluster ahead covering them
  (`HOLD_ROUND`, `holdDone`, `viewHasFinal`). When a selected zone goes first, the focus pool's final
  for the zone in view can release it too. A new game without stations opens its viewed zone bare,
  with no market solve. With nothing to solve or open the hold ends at once (`settleIdle`).
  The [cached result](#demand-cache-old-saves-and-the-account) releases the clock
  as soon as the game's network is in and the zone in view has figures (`cacheDone`). A game is
  drawn behind the card from its first state, and the zone in view's first figures from a rough solve or an
  estimate are too, without releasing it ([The zone in view first](demand-runtime.md#the-zone-in-view-first)). A city opened later (a pan,
  construction) is a load without a hold and counts as done at its first estimate (`READY_ROUND`).

- **Startup order** (main.ts): first the [start menu](ui-windows.md#start-menu), or the loading card when a URL switch
  chooses the game (`?new=1`, `?paused=1`, `?continue=1`; `choiceFromUrl` in ui/StartMenu.tsx), with the worker files
  downloading meanwhile. Once that is painted the browser prepares the network's programs on the overlay's canvas (`prepareRenderer`), seconds on a
  first visit or after an update, with the page answering. **No `NetworkRenderer` is set up before `programsReady`**; the
  map, the overlay, the UI and the menu's moving logo wait for it. A pick made by then is taken at once (the loading card, and a saved game or a
  file is remembered for a reload after lost graphics; a New game isn't), and its load starts when the page is set up. With a URL
  switch the load starts before the map is set up. `startDemand` gets `newGame` for a fresh start without a real network.
- **A save's packs open while its network is worked out**: the clock worker reads the save's built stations (`TrackApi.save_stations`) before it
  derives the track and sends them (`stationsAhead`), with the stations each line stops at
  (`save_line_stops`), which size the time left until the network is in; the pool
  downloads and opens the zones they reach and those zones' markets at once, as prefetched zones, so
  no solve covers one the network does not reach, and a market the network does not want closes.
- **The registry is split**: `game/registry.json`,
  bundled with `zone-aliases.json` in one module shared by the page and workers,
  is the index of what is needed before a zone opens (each zone's id, name, kind, country, origin,
  centre, zoom, box, place, UTC offset, `localTrips` and `interTrips` ([zones.md](zones.md) 6); the market's frame, rule and place names);
  the world market's rows, the only per-zone detail, are `game/market-rows.json` (a hashed file in
  a build, with each nearby pair kept once in its last row in registry order), downloaded once by the page beside the
  first market pack and sent with it to the
  solving workers, which cannot open a market pack before them. The regional market goes to the workers as bytes and is decoded there; each zone's
  boundary file is fetched once, shared by the reach test, the focus and the outlines
  (`game/boundaries.ts`). The clock worker is ready without any water mask: masks, outlines, place
  lists and boundaries are fetched per zone as the view, track or a search needs them ([zones.md](zones.md) 6).

- **The page's own files** (main.ts and what it imports, the stylesheet) are answered for by
  `app/page-start.js`, inline in the page ahead of its content policy (`vite.config.ts` `pageStart`), until
  `startLoadingGate` hands over to the watchdog and the failure screen. Only files under the page's own folder
  count, so another site's or an extension's changes nothing. A failed one gets one reload (the
  script's after 1 s, the stylesheet's at once, since the game's scripts don't wait for it); after a reload, or offline,
  the page shows "did not finish downloading" with a Reload page button. A start with no answer for 90 s
  shows the same without stopping the download. The next load that gets in counts it (`game/crashCount.ts`).
  The unstyled game runs on behind that message, so index.html itself holds `#map { contain: size }`: the map
  sizes its canvases from `#map`, and a `#map` sized by its canvases grows them without end.
  Until the map is made, an empty `#map` draws the favicon in the middle of the window (index.html).

- A download the game waits on gives up after 45 s with no headers or no byte of its body (the
  account's save uploads 180 s including sending time, other account calls 120 s (`workers/patientFetch.ts`)), so a
  connection that died without an error fails like any other instead of holding every solve or sync
  behind it.
- The worker scripts and WASM files are downloaded by the page (`workers/workerWarm.ts`),
  starting as the start menu comes up, and each worker is made only once they are in the browser's cache. The four share
  one silence (`workers/wholeFiles.ts`): a try ends when none of them has had a byte for 45 s. A file is given up
  after three tries in a row that got no further, the best try being the first of them and further meaning 256 KB more; the pick
  counts afresh. The clock's pair given up
  fails the load at once with "The game's files did not finish downloading"; the trips' pair alone does too, but the game
  starts behind the screen and "Play without demand" opens it. A file the server no longer has (HTTP 404) says there is
  a new version instead. A worker that still doesn't start has its file fetched again under the same rule, past the
  browser's cache, and is started once more; a second failure ends it (`WholeFiles.again`; the clients ask through
  `workers/startFiles.ts`, a worker for its own WASM file in `workers/wasmInit.ts`, where a refusal for memory is final).
  The clock worker's script has 60 s to come and its WASM 180 s to start, or twice what the page's own download of that
  file took if that is longer, since a browser that keeps no files downloads them again for the worker. Until the game
  is in, the card says "No progress for 20 s" and on once nothing has moved that long, in the time left's place until
  something moves again. An error thrown while the
  pick starts the game ends the load at once with its message.
- **Pack downloads stand in one line** (`FetchLine`,
  workers/fetchLine.ts): city packs, market packs, slices of `market-zones.bin`, the market's rows and its corridor file, for the load,
  the focus pool and replacement workers alike, 64 at a time, since a large save can ask for
  more files than the browser lets a tab have open. The order is read as each place frees: the zone in view, the
  selected zone (these two never wait), the zones beside
  the view, the other cities, then the markets. A place is held for one try at one file, and the 45 s above start there. Askers
  of a pack already asked for share its download. A pack download that fails is tried again after 0.5, 1.5 and 4 s
  (shortened by up to a quarter), and a city pack's header is
  read again after its .bin and both fetched again if it changed (a pack rewritten mid-load). A
  zone whose pack still cannot be downloaded is left out (not needed, waited for or held for),
  its failure shows on the status tag wherever the player looks, and it is tried again after 10, 30 and
  then every 60 s until it arrives, or, for a city the player has not looked at while it was failing, until nothing needs
  it; another save opening, or the city made inactive, forgets the failure (each wait shortened by up to a quarter, so packs that failed together come back
  apart; at once, but counted on, when the page is shown again or goes online); demand everywhere else carries on, and
  what runs or stands in the zone neither pays nor earns meanwhile ([track-and-service.md](track-and-service.md) "Fares and the ledgers"). A zone boundary that cannot be
  fetched counts as failed (a station near the zone counts as reaching it; the view is placed by
  the zone centres) and is fetched again after 10, 30 and then every 60 s, and the coarse outlines
  after 1, 4, 10, 30 and 60 s, so a server answering 404 for a while (a rebuild) never leaves the
  zone in view unloaded for the page's life.
- A solving worker checks each market pack's zone ID, country, landmass and zone count against its
  place's row. It checks the places and zones its commutes and outings name against the world's rows.
  The destination pack need not be open. A pack that fails these checks or cannot be parsed is
  left out on its own. The other packs in the batch still open.
  The worker answers its `open` naming the failed pack
  in `rejected`, every worker drops it, the zone is left out and flagged, and it is tried again
  once after up to 10 s. A second failure is final until the page is reloaded or another save opens. A separate aux copy or a bare copy
  alongside a full download can fail on its own (`openRejected`), retried after 10, 30 and then every 60 s.
- Only an error outside opening a pack, other than a panic (below), stops the pool ("Demand could not load" at startup, the
  "Demand stopped" alert later, the figures shown kept). A clock worker that fails
  before its first game (its init throws and posts `failed`, or its script errors) stops the pool
  too, as does an uncaught error from the game's own scripts before `setupDone()` (another script's, an in-app
  browser's say, is left alone); the loading gate's
  watchdog (ui/LoadingScreen.tsx, `markAlive` in game/loading.ts) stops a card quiet for 3 minutes,
  10 with a bar; while a demand worker is inside a period (it says nothing until the period ends), 4 times the
  longest period timed on the page, or 30 minutes before one of this solve's has ended. The track model's
  `load` posts its steps (sim/src/progress.rs) as `loadStep` (a counted one, an old save's conversion, also carries its
  unit for the converting card), which counts as alive and names the step.

#### Freeze diagnostics

`?diagnostics=1` opts this browser into a local recorder, kept on
after reload until **Stop recording** or `?diagnostics=0`. A separate worker keeps bounded edit
checkpoints and page/clock heartbeat gaps in IndexedDB, so a reload can export the lead-up from
**Download diagnostics**. Each session records the build, commit count and channel it ran (`game/buildInfo.ts`).
Nothing is uploaded. Background throttling and sleep can also produce
heartbeat gaps. `game/freezeTrace.ts`, `workers/freezeTrace.worker.ts`; use and limits in
[notes/T-3385.md](../notes/T-3385.md).

Only while recording, `game/frameTrace.ts` counts visible frame intervals over 25, 33, 50 and 100 ms,
their median and worst, and drawn train corrections (hide, back, jump) per minute. Hiding or stopping
ends a partial minute. Supported browsers also report long animation frames (at least 50 ms), blocking,
script and layout time and the five longest scripts. A visible gap over 50 ms between frames is an event
of its own, with its duration and end time, the game
minute, what the last draw sent (where the strokes came from, how many, the redraw count, bytes uploaded so
far) and the card's last time, which is from a few frames earlier. All these events capture the current activity without
place or player names. Lines count unhidden network lines and trains count trips submitted to draw,
before GPU clipping. The worker keeps up to 3,000 slow frames and minute summaries combined and
3,000 gaps separately. Each of three previous sessions exports up to 1,500 of each group alongside
its usual 800 other events.

Minutes, slow frames and gaps include the track colouring (including reach), the projection drawn,
the globe setting and window focus. At close zoom a globe setting can give a flat drawing.
`page-focus` records focus and visibility at startup, on focus or blur and on visibility changes.
It shares the budget for other events. The report totals time without focus from retained changes
and counts gaps by focus at their end.

Each gap includes `parts` by name in milliseconds and calls. These cover timed phases (including
the overlay and map frame hooks) and dispatch of move, zoom, moveend and mousemove. Only the
latest 200 completed calls are buffered. Each frame consumes calls started before its timestamp,
even for short intervals. Hiding or stopping clears the buffer. Nested calls count in both names
but only once in `partMs`. The report groups retained gap time by colouring, drawn projection and
part. Rest includes MapLibre work outside the timed calls.

`tools/diag_report.mjs` ranks minutes and script positions by activity. For each gap it shows, the report
counts time covered by retained long frames once, even when they overlap or arrive late. The rest is
unknown. Stroke redraws and uploaded bytes show the change since the previous retained gap alongside
the page total. For source locations in a release, pass
`--dist artifacts/trainworld/release-maps/<build id>` ([code-map.md "Build"](code-map.md#build)); for another
build, a folder built from that commit with `--sourcemap hidden`. A changed asset hash is reported and ambiguous matches are refused.

**Uncaught page errors** (an error, a rejected promise, a panel that fails to draw) of the game's own scripts are
counted with the other failures, the first of a page load (`game/crashCount.ts` `thrownLine`). The line names
functions and no position, so it holds no number; `tools/error_line.mjs` reads it against the release's maps.

#### Rust panics

- **A Rust panic in the track model** (a failed allocation is the next rule) leaves its wasm-bindgen borrow held, so the clock
  worker makes a new `TrackApi` and opens the network of the last load or edit in it as a load
  does (an edit's panic always goes back to before the edit; any other uses the live network when it
  can still be read). The network copy it opens (`kept`, clockPanic.ts) is taken at a quiet moment (1.5 s with no
  edit, nothing owed or waiting; the once-a-second tick) and not after every edit: the edits of
  tracks and stops since it (`replayable` in `editTraits.ts`, at most 40) are written
  down and made again in order on the new model. They name nodes, edges and lines by id and a save renumbers ids
  densely. For nodes and edges the journal is used only while no id is free below the highest in use (`save_keeps_ids`; new
  ids are handed out lowest first); otherwise, and for any non-replayable edit, the edit takes a whole copy as it ends.
  A line's id is used once until the game is reopened: a new line never takes a deleted line's (`alloc_line`), so
  what the app holds by line id is always that line's own, and an undo gives a deleted line its id back. Deleting a line
  therefore leaves a gap, and the copy goes with a table from each line's id to its id in the copy (`Kept.lineIds`): once
  the copy is open, the worker's records by line and the journal's lines go to the copy's ids together (`adoptCopy`),
  before any edit is made again. An edit that names a line the copy lacks, or that when made again is refused, waits over
  20 s for a mask, or panics (the copy is then opened again alone), is lost with the ones after it: the notice says so
  and the slot is not written until the next edit. Then the main thread logs the panic and says so in the notice area. Undo
  history and the draft are lost. Four panics in a minute or nine overall stop the model and prompt a reload from autosave.
  A preview panic counts toward neither limit and disables previews until the next edit. On the dev server, `?debug=1` has
  `tw.client.debugPanic("now" | "read" | "afterEdit" | "preview" | "memory")`. The first panic's own message comes from
  `last_panic()`, since "recursive use of an object" is only the next call on the stopped model. For a panic while opening a game see
  [When it saves, backups and versions](#when-it-saves-backups-and-versions), "No slot is written over with another game".
- **A track model out of memory is never rebuilt**: it stops at once and the player is asked to reload (a game
  that was opening goes back to the start menu, which reloads the page). The memory stays full, so a rebuild would put
  a second copy beside the first; only a new page gives it back. A failed allocation leaves no panic message, so the
  allocator notes its size and both modules give it as a plain number, which a full memory can still answer
  (`failed_alloc`, sim/src/heap.rs); the app words it ("out of memory: N bytes could not be allocated", `allocFailed`).
- **A Rust panic in a demand worker** (out of memory aborts the same way) leaves the
  objects it was in borrowed, so the worker posts `dead` with `last_panic()`'s text (the panic
  message, or the allocation that failed) and does nothing more; a pack that fails to open with a
  panic is never taken for a broken pack. The page terminates it, starts a new worker in its place,
  downloads again through `FetchLine` and reopens everything it held, then sends the newest network again under a new
  version; the shown figures stay until that final. A replacement holds nothing solved, so it solves its cities whole:
  after an edit, the edit's local figures can become whole ones before the idle refresh
  ([demand-runtime.md](demand-runtime.md)). A second panic before the replacement has seen
  a solve through, or a fifth replacement in the page, stops the pool as before. `?debug=1` on the
  dev server has `twDemand.client.debugPanic(worker, "now" | "solve")`; check `t1174-panic-recover.mjs`.
  A demand worker whose code did not download (an error with no message before the worker said
  anything) is replaced the same way once the page has fetched the script again, and counts as no panic; a
  replacement that fails so too stops the pool [`scriptFailed`, check `t2704-worker-retry.mjs`]. The clock
  worker's first message is `booted` (its script and imports have loaded); until then `ClockClient`
  holds every message, init first, with its transfers unsent, so a worker whose script did not come is
  started again with all of them; a second failure is the failure screen's "The
  train simulation could not start" [`startAgain`]. The focus pool's worker is not
  retried (a failed focus pool falls back to the main pool).

#### WASM memory

- **Growing a WASM module's memory** (`sim/src/heap.rs`): a WASM memory
  grow costs about as much as the memory already held, not the bytes added, and dlmalloc on its own
  grows by what a request lacks (64 KB for a small one). So the modules run dlmalloc over a system
  side of their own that grows by at least 32 MB (8 MB on a small device; the clock worker's module:
  or an eighth of the memory once that is more), and the small allocations after it are carved from that. The
  allocator's methods are never inlined: LLVM takes `__rust_alloc_zeroed`'s result for a fresh
  object and folded dlmalloc's inlined read of a block's header to 0.
- **32-bit browsers** (`addressLimited`: a resizable ArrayBuffer's 4 GB maximum refused) get one solving
  worker whatever Settings picks, no focus pool and a 1.5 GB budget. Only `?demandWorkers=N` overrides
  that worker count. A declared WebAssembly memory maximum
  (`demandMaxMemory`, `wasmInit.ts` `withMaxMemory`: 1,024 MB for the solving worker and 384 MB for aux,
  stepping down by 128 MB to 256 MB if the address reservation fails, then unpatched) lets 32-bit
  SpiderMonkey reserve contiguous space once instead of moving the memory on each grow.
- **Demand workers' memory** (`demandClientMemory.ts`): WASM memory never
  shrinks, so each worker reports its memory with its heap in use and its last solve's heap peak
  (`wasm_heap_bytes`, `wasm_heap_peak`; the peak is reset as each solve starts and forgotten when
  anything closes). A worker's need, what a worker started afresh reaches, is the larger of its heap
  at rest times 1.12 and that peak times 1.07, plus 64 MB. Once nothing is in flight (no solve, load,
  open, close or question, no replacement) and the network has been still for 20 s, every worker
  whose memory is at least 192 MB and 15% above its need is restarted through the panic path above,
  together and without counting as a panic; the network is solved once more, questions wait for that
  final, and a worker is not restarted again until its memory rises or its need falls by 192 MB. A replacement
  holds nothing solved, so that solve is the whole game's: such a
  restart waits until the pool is short of memory, the workers' WASM with the rest of the page (guessed
  from their needs, not their WASM) past 95% of the budget below, or the pool grows, and then until the
  player is away: the tab hidden (at once), or no click, key or pan for 3 minutes (`game/playerAway.ts`). It waits 10 minutes at most, and not at all with the page past 100% of its budget or on a
  device of one solving worker and a budget under 4 GB.
- During loading, Auto
  drops solving workers while the page outside the workers' WASM (at least 0.6 GB, and as
  the live memory reading counts it, `liveMemory.ts`), each worker's need plus 0.15 GB
  for its JS heap (or, on a cross-origin isolated page, `measureUserAgentSpecificMemory`'s measure of
  everything outside the WASM) would pass `memBudget`: 8 GB (Anita's target), the device's
  memory (`deviceGB`) x 0.75 under 8, 6 GB where it is not reported on desktop (a phone or tablet assumes 4 GB before
  the multiplier), or the 32-bit budget above; or while the solving workers
  together (need plus 0.15 GB each) would pass their share of that budget. The default split pool gets
  25% (`SPLIT_SHARE`, 2 GB on a reported 8). A count picked on Settings' Cores slider overrides both limits,
  so `capAhead`, `capPool` and `growTo` skip it. Before packs open, `capAhead` uses `memoryCheck`'s estimates
  for the solving and aux workers. As zones open between solves and before dispatch, `capPool` checks
  what the workers need. A cut redistributes the [holdings](demand-runtime.md#split-zones-and-the-holding-plan) among the remaining workers.
  Packs can open ahead of a new game's network, while the previous final is still on screen. Auto sizes
  the pool throughout that load (`inGameLoad`). When a load changes the network, only a final newer than
  `versionBeforeGame` counts. Once the workers hold that game's solved figures (`solvedHeld`), Auto keeps them even if the solve needed
  more memory than estimated. A cut would force a whole new calculation and the split pool would still
  hold the same data. A real out-of-memory failure still halves the pool and retries with fewer workers.
- The pool grows back once it is quiet, as for a restart: up to its size at
  the start, to the most solving workers that fit 95% of both limits, counting the split pool's existing workers together and 0.2 GB extra per new worker
  (`SPLIT_EXTRA`, including JS), and never within 2 minutes
  of its last change (doubled by each cut after a growth, so zones opening
  and closing near the line cannot start and stop workers in turn). A new worker opens what the pool holds as a
  replacement does and the network is solved once more.
  `?demandWorkers=N` sets the pool and keeps it (`auto`: the page's own rule, for a check whose core plan would
  add one).

### Threads, pipeline and determinism

- **Threads talk by snapshots**: a worker transfers a finished buffer with a version number; the
  main thread swaps it in.
- **Data pipeline**: [how packs are built and where they live](code-tour.md#1-the-pipeline-building-zone-packs-python).
  Locally they sit beside the page (`packs/<id>.json`, `.bin`); published, they are on R2 under
  a versioned prefix that `tools/deploy.py` writes into the page as a `tw-data` meta, never chosen by
  hostname (`game/dataBase.ts`). Every file of another host is asked for through `fileUrl` there: a page with a
  `tw-files` meta (the downloadable game's window) asks for `<folder><host>/<path>`, the website's page for the web address.
  The page shares downloads and sends packs to their [holders](demand-runtime.md#which-packs-a-worker-holds). The real-rail layer's files are
  noritetsu's: beside the page (`../noritetsu/`) first, then R2 (`data.anita.garden/noritetsu/`); a page
  with the meta asks R2 first, since nothing is beside the published page (`game/rings.ts`).
  `pipeline/glyphs.py` fills missing ranges such as Canadian syllabics from Protomaps' Noto Sans Regular.
  A glyph range left out returns 404 so MapLibre draws those letters itself. Smoke ignores those 404s.
- **Determinism**: the simulation is a pure function of (save, pack versions, game time). For the
  hour or two after an edit to a line's service the trains drawn also depend on the game time the
  edit took effect; the save carries it (the service's eras).

## 11. Saves

A save keeps the player's network and game history: track, stations, lines, schedules, fares, each line's station
note, money (cash, cars owned of each kind, the ledgers' every day and last 48 hours, for the network and for each region, which are the
Money tab's history charts: fares, costs, net and train rides), clock,
empty line drafts, custom badge symbols, the line-name counter, the player's station links, and the kept bus stops
(named or connected bus stops' places). Population, jobs and travel come from versioned packs;
trip figures are recomputed. See [the save and storage files](code-map.md#clock-worker).

### Format and compatibility

- **Drawings**. The optional header field `drawings` holds up to 50,000 points. Each line stores 24-bit RGB, longitude
  and latitude, then deltas in 0.00001° units.
  Empty drawings are omitted. Community strips drawings on upload and when opening a copy.
- **Format** [`workers/saveFile.ts`]: `TWG1`, a JSON header and the track model's network
  bytes, gzipped. Saves use the bundled gzip codec rather than browser compression streams, and
  compression must round-trip byte for byte before a slot or its backups can be replaced. Loading
  checks the complete gzip stream and its checksum. The clock worker packs and reads back a save in 64 KB
  parts, and Download puts the parts in the file without joining them: a page short of memory refuses big
  buffers first. A save, copy or download that fails for memory is tried again after 1 s, then after waits of 0.25, 0.5, 1 and 2 s once the demand
  workers are replaced or 15 s have passed (the memory they held is free until the replacements reopen it; half the solving workers go
  for the session, `roomFor` in `clockSaveOpen.ts`); an autosave has them replaced at most once in 10 minutes.
- The header keeps `city` (`HOME_CITY`, the first zone in the registry) and adds optional region and pack metadata. The
  header's per-line records (`fares.lines`, `lineDays`, `running`, `notes`, `shapes`, `madeSymbols`, `hidden`) are
  written under the line ids a load will give, as the track bytes number lines densely; a panic recovery reopens such a
  copy too, so it moves the worker's own records to the new ids before it restarts.
- **Network bytes**: TWT7. The body level (counted on its own, a higher one is a newer save),
  frame (Mercator in the game), running side, track and lines, then optional trailing blocks.
  [save.rs](../sim/src/track/save.rs) owns the body levels (`BODY_LEVEL`) and the list of blocks
  (`BLOCKS`), [encode.rs](../sim/src/track/save/encode.rs) and [decode.rs](../sim/src/track/save/decode.rs)
  the layouts. The origin fields keep the game's home origin, unused by the frame. Radii are ground metres.
  Line groups are in `LGR1`, stops and platform picks in the runs (`LRS1`).
  Without settled rates (`LRT1`) a load settles in full. A load settles weekends again for old merge holds
  (`LPC1`, or a nonzero third number for a slot in `LPD1` or `LWP1`). Legacy twin-line and share blocks
  (`LTW1` / `LTW2`) fold into plain lines. Saves below `END_GAPS_LEVEL` work out the whole-gap
  overtake end stands (`LEK1`) once on load. In saves below `ONE_CROSSOVER_LEVEL` a rail line stored on a way its check
  refuses takes another on the track that is there, once on load (`route_broken_lines`); one with none left stays stopped.
  A line's type is in `LTY1`, by number (`LHS1` for a high-speed line, nothing for Train). Saves below `LINE_MODES_LEVEL` name only the
  types a player picks, and a load gives the other lines theirs by their stops, and Tram where a line runs on tram track (`give_types`).
  While a line's trains change over after a service
  edit, the network bytes end with the service's eras and shifts, their length and the tag `ERA1`
  (`Service::encode_eras`), so the trains load where they were; the network decoder stops
  before them. Formats older than TWT4 (TWT2, TWT3) no longer open: the load says the save is from
  an older version. A line saved with no train allocation (a frequency in trains per hour) is given the whole trains
  that rate needs over its run time when
  the save loads (`TrackWorld::allocate_unallocated`), and its trains per hour follow from them
  like any other line's.
- Every zone's track, service and money is in the one
  network. The header's `ledger`, `hours` and `regions` (per zone id, "" for outside every
  zone) hold the history charts' data, loaded back as they were, so a reload keeps the charts; money
  is saved to the dollar and rides to a tenth. The header records the ids of lines with built service in `running`,
  including inactive cities, so loading can report lines that stopped. Its `lineDays` keeps each line's last 31 days
  of fares and running cost, by line id as flat `[day, fares, running]` triples to $100 (a line's panel
  plots the 30 whole days; a deleted line's go with it at the next hour; absent in older saves, which
  start empty; days after the save's clock are dropped on load, as settling pays them again). Ledger entries' `points` are whole points; the
  header's `stars` keeps each region's star, the game second it was earned; `achievements` each
  achievement step earned, by key, with its game second and what earned it
  ([Achievements](ui-windows.md#achievements)); `home` where the game opens, a zone id or `world` for all
  cities (absent for none, which opens as before; a removed zone's home follows its successor). A field a save lacks
  reads as empty: no `rides` or `points` as 0, no `hours`, `regions` or `stars` as none, no
  `fleetFast` as no high-speed cars; no `achievements` as not yet worked out, which the page does
  quietly once the loaded game's first final result is in. A header `points` block (legacy per-region totals) is
  ignored. Ledger entries after the header's clock are dropped on load
  and their net returned to the cash ([track-and-service.md](track-and-service.md) 6.4).
- The header keeps `borders` (a sandbox's border multipliers, `{"DE|FR": 0.7}`, written and read only in a sandbox; an older build
  refuses a save that has them as newer) and `typesAsked` (v0.6 train-type notice/offer done; set on new games, kept by
  `copyFromShare`). It also keeps `mode` (`normal` or `sandbox`), `start` (the start zone's id, absent for a start on the world map)
  and `opened` (the zones opened in this game, in order: the start zone at first, then each zone
  reached by a station or crossed by built track; see [zones.md](zones.md) 6). A
  save without them reads as normal with no start and takes the zone in view and the zones reached
  as its opened list. The slot's summary has `mode` too, for the saves cards. The clock worker sends
  the list (`opened`, before a game's snapshot) and the main thread sends it back whole when it
  grows.
- **Saves from a newer build**: the header's `level` is the writing build's save level
  (`LEVEL` in `sim/src/track/save.rs`, `TrackApi.save_level`; older saves can lack it).
  It goes up by one with every new trailing block (listed in `save.rs` `BLOCKS`; a Rust test checks
  the block count against the level files, so a block added without raising it fails), every new field inside
  a header field (a fares setting, a ledger figure) and every new meaning of existing bytes. The level
  is no number in the code: it is `sim/save-levels/BASE` plus one for each `*.level` file there, so a change that
  raises it adds `save-levels/<task id>.level` (first line: what the level adds; a `blocks: LXX1` line when it adds
  blocks) and two trees that do so never conflict. `sim/build.rs` counts them for `LEVEL`, `vite.config.ts` for the
  app's copy, `SAVE_LEVEL` in workers/saveFile.ts, so both threads judge a save without the track model. The levels
  of two trees that land one after the other come out in landing order; a tree's own saves are at its provisional
  count until then. TWT7's `BODY_LEVEL` is still a number in its file. The optional header list of bought
  rider hats (T-5266, field `bought`) gets a level so older Community readers and account sync
  cannot silently drop purchases. On load keep each known key once. Omit an empty list.
  For ordinary local reads a new top-level header field needs no raise:
  `headerUnread` treats a field missing from `HEADER_FIELDS` as unread in any save with a level.
  **A save from a newer build never opens**: a newer header `format`, a level above
  this build's, an unknown header field (in a save with a level), a network magic past TWT7 (builds before the
  track rework refuse TWT7 itself; `isNewerTrackFormat`, `save::is_newer_magic` in the sim), all in
  `isNewerSave`, which `decodeSave` applies to every read of a save (slot, file, backup, account
  copy, the file picker's check; a Community share is refused as "version" by `sharedSave.ts` on
  level and magic, dropping unknown header fields); and in the clock worker, before any conversion, network bytes
  `TrackApi.save_unread` finds left over (an unknown block stops the decoder) or node or edge flag
  bits it does not know. Its open fails with "This game was saved on a newer game version. Reload
  the page to update." (`clockWorker.newer`), back to the start menu (an account copy pulled in
  play: the game in hand is let go the same way, its slot unchanged). The slot stays byte for byte,
  with no aside copy and no damaged mark, and the save check calls it "other", so no good copy is
  rescued over it and nothing uploads it. So nothing this build writes can drop what a newer one
  saved. Saves without a level skip the level and unknown-field checks (they can carry retired header fields such as
  `points`), so every older save opens as
  before.
- **Never over a newer account copy**: every upload sends this build's level (the PUT's
  meta `level`, and the facts' `level`, which any build lists back). The server refuses a PUT from
  a build whose level (else its save's header level) is below that of the build that sent the
  current rev, whatever `force` says (409 `newer`; shonei-server docs/trainworld-api.md), and the
  page refuses it first when the list has shown such a level (`newerThere` in workers/cloud.ts,
  checked in `upload`, the one function that sends a save). The slot keeps the game. A fresh listing can clear the
  refusal. A fork (a new account game) still goes
  up.
- **Removed zones**: a save opens if its header names the registry's world (or none, as
  legacy New York files do); the zones it names need not all exist. The header's `cities` lists
  every zone registered when it was written, so a replan that merges or re-splits zones would
  otherwise shut out every save. As it loads (`currentZones` in `workers/saveFile.ts`), each zone id
  in `cities`, `start`, `home`, `opened`, `inactive`, `regions`, `stars`, `goals`, `demandFine`,
  `demandBuilt`, `demandCosts`, line notes, the schematic selection and
  `fares.cityScales` that the registry lacks becomes its successor from `app/src/game/zone-successors.json`
  (`zoneNow`, followed through later removals). The successor keeps its own fare multiple if set,
  otherwise it takes the lowest multiple among the zones it replaces. The schematic keeps an explicit
  selection of no cities. A removed zone's ledgers add into its successor's and its star and each goal keep the earlier
  time. An id with no successor is dropped (its ledgers go to "", outside every zone; a line
  note keeps the old id, which only counts that zone's notes). Track, stations and lines are
  positions and need nothing. The table is written by `pipeline/zone_successors.py` whenever zone
  ids leave the registry: the successor is the zone whose outline holds the removed zone's old
  centre, else the zone with an outline point nearest it within 30 km, else none; `--set id=succ`
  is a hand choice and `--spec` a plan edit's retire map (written by the retire itself). Smoke's Node check
  `removed-zone-ids.mjs` fails while an id ever shipped is lost: in
  neither the working registry nor a successor chain, and not a plan row being rebuilt (`freeze.py shipped`);
  `checks/t1053-load-check.mjs` loads saves naming
  three removed zones through a scratch registry.
- **Sandbox**: the track model's `set_unlimited` makes every money check pass (the edit
  still pays, so the cash can go below zero); the clock worker sets it from the header's mode and on
  the one-way `sandbox` message from Settings.
- **Older frames** ([world.md](world.md)): a file or slot in TWT5 (the Northeast conic) or
  TWT4 (equirectangular) is converted to Mercator as it loads (`convert_save_frame` in the
  clock worker). Cash, fleet, fares and ledger are copied as they are. Track lengths follow the
  true ground.
- **The old track model**: a slot in TWT6 loads converted the same way (the decoder reads the old body,
  `read_old_body`, into today's records). Opening a writable TWT4–TWT6 slot triggers an immediate TWT7 autosave.
  When a save with a release replaces a TWT4–TWT6 save without a release or damage flag, `writeSlot` keeps the
  outgoing record under `old-model-<slot>` in the same transaction. If both do not fit, the slot stays as it was.
  A later 0.4 original replaces the kept copy unless marked damaged. The kept copy is one of the slot's backups
  ("Backups" below): opening it converts it again, with the running build, into a new version. A file
  converts as it loads and keeps nothing, and so does a real network's start still in an older format. A release
  has none: `freeze.py build` puts the starts in the build already converted to its format (`realnet.py resave`).
  `data/packs/real/`, the freezes and 8800 hold them as they were shipped there, so a new game on 8800 can still convert one.

### When it saves, backups and versions

- **When it saves**: the clock worker builds, compresses and writes to IndexedDB itself: at the next quiet moment
  after anything paid for, else once a wall minute if something changed (the same [quiet rule](#edits-that-owe-services)), and when the page is
  hidden; a game running in the background keeps saving once a wall minute. On start the player picks a slot or New game on the start menu; `?continue=1`
  opens the slot opened last. `?new=1` starts a game that reads no slot and owns none, and
  does not autosave until Make a copy gives it one. A network viewed from Community comes as a
  `pending-load` import marked `view`: the worker loads it into no slot (`intoView`, `viewing` its
  name), nothing autosaves it, and Save (`saveView`, the copy path) gives it a slot under that name,
  as does saving a pick of inactive cities (`leave` with `inactive`).
  The page asks before anything replaces it (`leaveViewed` in `switchGame` and `leaveToMenu`).
- **No slot is written over with another game**: New game (the start menu's beside saved
  games, and the saves panel's), Open a file and a backup's Open as a copy each put the game in a
  new slot, after saving the game being played, which keeps its slot. A new game's slot is named
  after its start (`newGameName`: "Tokyo", "Tokyo sandbox", "World" for a map start, then " 2" and
  on if taken) and written once it has a drawing, node or line, or at once when it starts from a real
  network; a loaded file's is
  named after the file without `.save` and written at once; a restored backup's (this browser's or
  the account's) takes the name of the game it backs up and is a version of that game
  ("Versions of one game" below). A tab without its slot's lock must make a copy before leaving a changed
  game. On a test page the game is replaced in the page and owns no slot. **A game that fails to open goes back to the
  start menu**: a saved game (Saved games, an account game, the slot resumed at page
  load), a file, a backup or a viewed network whose load throws in the clock worker (damaged, a record the
  browser cannot read, a panic, a failed allocation). The worker lets go of every slot (`letGoSlot`, the "noLease" write block, as a start
  that failed), starts no game, and sends `openFailed`; the page records it and reloads to the menu,
  so nothing is written to any slot and nothing goes up to the account. The slot stays as it is (its bytes also
  under `unreadable-<time>:<slot>`, deleted with the slot); one that fails as damaged is marked so ("Damaged
  saves" below). The record, `localStorage` `tw-open-failures` (`game/openFailures.ts`: a count and the last
  10 failures, each with slot, name, what was opened, the reason and the build), gives the menu its notice
  (once) and the saved game's card its reason until that slot opens, and is there for feedback reports. A
  real network's new game that fails still starts empty in its new slot. The start menu's New game always takes a new slot, even with nothing
  saved; the original slot `autosave` is only ever an old one.

#### Real networks

- `pipeline/realauto.py ship` copies a country network's `regions` from `realauto.json` into
  `game/realNetworks.json` with its start region first. A city network covers its start region alone. No region is in
  two shipped networks (`write_app_list` refuses the list), so the regions picked say which networks to open
  (`partsOf`, `game/realStarts.ts`). Taipei and Kaohsiung are still built alone, but not shipped.

##### Running side and track kinds

`realside.running_side` measures the default from metro lines, then trams and light rail together, then commuter lines,
using the first group with votes. Without a majority or a stated default the build stops.
A kind differs only with at least two votes and at least two thirds in agreement.
In `realauto.json`, `left` sets all kinds as a boolean or individual stored kinds as a map. The metro setting sets
the default. A tram, light rail or commuter line whose kind isn't stated runs on the side its own tracks show, with at
least 40 samples and 90% of them on one side. Metros don't, since in a tunnel nobody can trace the two tracks apart.
`realauto` passes the default to `realsave` with `--left` for left. `--other-side` names the kinds that run opposite to
the default and the routes that run opposite to their kind. The report lists each line drawn on the other side than its kind's.
After station merging and before initial joins, every line votes once on the track connected through shared nodes,
weighted by its higher peak or midday frequency. A tie keeps the default. The builder stores opposite directions
as laid track so Automatic and extensions keep them. Switching sides turns both groups.

When building a new network, `realsave` takes each line's train and track from its stored kind
(`TrackKind::of_real_line`). Light rail covers both suburban trains and tram-like lines, so it keeps ordinary trains.

| Stored kind | Train | Track |
|---|---|---|
| `commuter` | Train | Regular |
| `commuter` with `hsr` | High speed | High speed |
| `light_rail` | Train | Regular |
| `metro` | Metro | Regular |
| `tram` | Tram | Tram |
| `monorail` | Monorail | Monorail |
| `maglev` | Maglev | Maglev |

Unused pieces and pieces shared by different compatible track kinds use regular track.
Monorail and maglev track each allow only their own kind (R109). An unknown kind, incompatible
sharing, a refused piece or track below its kind's lowest level stops the build. After reload
each running line must still have the train type in the table. Existing games keep their trains.

##### Names and source data

- `pipeline/real_names.py [city ...]` writes `packs/real/<id>.names.json` beside each finished save.
  Station rows hold the saved name, Mercator x and y in whole millimetres and names by locale.
  Line rows hold the zero-based line index, saved name and complete names by locale.
  Stations match a country stop by name within 400 m, nearest per language. A named route must
  serve at least a quarter of the line's stations. Exact names precede suffix matches, then the
  route serving more stations wins. Shipping regenerates the file. A freeze keeps it if present
  and resaving checks every row against the new save before copying it.
  A language needs names for at least 80% of the city's named stations to appear in either list.
  English and the city's own language always qualify.
- A new real network game downloads both files of every network picked, 8 files at a time, and for a country with
  regions left out its `<id>.regions.json`, whose places of those regions become `RealPart.drop`. A missing names file
  (404) leaves the saved names in place. Any other download error stops the start, a missing regions file too, since
  without it the whole country would open. Only the selected language reaches the next
  network load, which consumes the rows even on failure. After cleanup and before deriving the
  network, stations match by saved name and position, lines by index and saved name. A line
  without a symbol keeps the bullet from its old name. The results are ordinary saved names.
- `packs/real/<id>.save` for New York, London, Paris, Tokyo, Seoul,
  Toronto and Sendai, made by hand from timetables, and the cities in `pipeline/realauto.json`
  (big metros that have a pack), built automatically from noritetsu's OSM
  extract: route relations cut to the pack, intercity, high-speed and heritage trains left out (Kansai and Nagoya
  also get the lines OSM maps only as track, from N02 [`pipeline/realtracks.py`]), stations
  by name within 400 m, where a stop's name is its place's with any platform ending off (a bare number
  as in "Craigieburn 1" only where a route numbers its platforms at 2 or more places, `reallabels.place_names`), trains an
  hour from OSM's `interval` else a default by kind of line shared by the route's patterns;
  a route whose tags come to far more trains than its timetable has them stated in `realauto.json`
  `tph` and runs them on its longest pattern each way only (a suburban
  train with no line of its own every half hour; a light-rail route on main-line track with 5 or more
  stops at least 1 km apart on average, as OSM maps Berlin's S-Bahn, runs commuter trains at commuter speed on its
  own track), names in Latin letters where OSM has them (Cyrillic
  transliterated, Chinese in pinyin). The `kinds` table in `realauto.json` identifies Shanghai's and
  Changsha's maglevs by route ref or name when building the network. It keeps the mapped service,
  train length and speed. An entry without a matching route stops the build.
  In automatic cities a train number of four or more digits gives
  way to the two end names. A missing label takes the English name, then the ends. Opposite platforms
  can have different names. Equal station keys or stops within 250 m match. With matching ends either
  way round, patterns sharing at least 80% of their combined stops keep the longer pattern and pool
  trips. Count matches in both directions and use the smaller count, subtracting it once from the
  combined length. Routes of one kind and name (even reversed) with matching ends join when each
  covers at least 80% of the other's stops on their longest patterns.
  Each build cuts a fresh extract and skips the OSM route or route master IDs listed with reasons
  in the city's `leave_out`, stopping if any ID matches no route.
  For a route master with no ref, group its routes by kind and ref, excluding train numbers of
  four or more digits. A group matches another line of the same kind and ref if any route in the
  group shares a stop with that line. If at least two groups match, each matching group gets
  its own master for all its routes, even when opposite directions use different platforms.
  A country entry in `realauto.json` uses its own id for every file, its `start` zone for
  coordinates and the union of all its country's zones for the boundary. Taiwan (`tw`, Taipei frame)
  is a build target only. Country builds keep long-distance and high-speed services, high-speed track
  and wide stop spacing. Night, tourist and preserved services stay out.
  High-speed trains have separate corridors, 12 cars and one line per stopping pattern either way,
  named for the lowest number. Count numbered relations divided by two directions and 17 hours,
  or half a train an hour without numbers.
  For local coverage take noritetsu's register lines (neither service nor OSM entries), excluding
  lines with over half their mapped track high-speed, preserved or tourist. Match stops to the nearest
  station of the same mode on each line within 500 m. Ignore unmatched calls between matched ones
  only where a path on that register line connects them. Count all stations on the path, including
  those the train skips. A route calling at 80% or more of the stations
  along its stretch serves all those hops, including on other lines with the same stations. An express
  below that share covers none of them. Each continuous gap gets an all-stops line named for the
  register line, sharing the stations where local service takes over.
  Stated rates (ref or name) and mapped intervals take precedence. Otherwise mapped main-line
  locals get one train an hour, other ordinary trains half, and other modes keep city defaults.
  Added locals get one on rail and narrow gauge, two on subway, light rail, monorail and tram.
  These country rates apply at high and medium demand, a twelfth at low, shared across patterns.
  Hsinchu - Keelung has stated rates of 5, 4 and 0.5. [T-8215]
  Leave out unopened services, museum, zoo and national park operators, and routes missing all their
  listed track. A train with at most three stops inside on each run is left out above 150 km of
  mapped track on any run or with under half its listed ways present, counting each way once.
  Anything but a tram entirely within 3.3 km of one scheduled large or medium airport with an
  IATA code is an internal shuttle. An airport link with every stop inside and either end that close
  keeps running even above the usual 15 km mean stop spacing.

##### Stops, rings and track in a build

- A route calls at every station OSM lists for it, whatever role the node has (a bus platform beside
  the track is none), in the order they lie along its own track, twice where it passes twice
  [T-8194, `realstops.read_roles`, `realstops.route_line`]; a ring keeps to the ring, and a stop off a fully
  mapped track goes. Where the drawn route passes a stop more than once, each call takes the pass, among those within
  30 m of the nearest, that keeps the line's whole way shortest running along the route in one direction (`realnet.stops_along`).
  Of a line's several drawings, the one with the shortest way between the stops is taken among those that take no stop
  more than 40 m farther than the nearest drawing does (if none does, the one with the fewest metres over), and a closed one is turned to start at a ring line's first stop (`realnet.nearest_drawing`).
  A line whose own track runs on from its last stop to its first, past no other stop of its route, is stored with its
  first stop again at its end, and all rings of one route start at one stop (`realnet.closes`: a line of three stops
  or more, none outside the area, a closed drawing, and a gap no longer than the route's longest hop).
  A ring whose route has one relation runs one way, in that relation's order; the build log lists each. With two or
  more relations it runs both ways.
  A train or metro runs to the station where its track ends (an express only to one its relation names), and calls only at rail stops. An unnamed stop takes a neighbour's name
  or goes (`name_unnamed`), so no station is blank [T-8193].
  A line read from OSM takes its route master's ref, else its name, else its member relations', else its
  two end stations (`realnet.osm_line_name`); `ship` refuses a line with no name or an OSM id for one.
  A route master with no colour takes its members' commonest (a tie to the longest pattern), pure blue
  is dropped as a mapper's default only in Japan, and lines still without a colour share one palette
  colour a name.
  Where tracks lie side by side, a line keeps the one planned for it, both ways, except on the pieces where its plan turns
  it, at its ends or partway. A line that can't be laid so takes its quickest way. So does one that would turn back partway where its plan doesn't,
  if its quickest way turns back less. The build log names both kinds. Without a plan (`--resave`), a line keeps the track it has. After all turnbacks are in place, each line takes a quicker, shorter valid round trip if one is
  available on existing track within that. The detour report compares both runs between stops with the corridor
  model, flagging a hop more than 300 m longer and over 1.5 times as long. A flagged hop
  more than 2 km longer fails the city's build report.
  At each demand level, lines share room at a bottleneck in proportion to their settled rates,
  aiming for at most 90% use. A reduced rate gets whole trains rounded down at the new round trip,
  at least one (pairs on a two-way ring), with medium capped at high and low at medium. While a place is still
  over 90%, the lines there are cut again, up to 5 times in all or until no line's trains change. The report
  lists remaining capacity issues at each level. Lines with a stored symbol keep their names and
  symbols, including rings finished earlier. After colours, other repeated line names without " - "
  gain the first and last station names up to " / " (once for equal ends), keeping their original
  bullets. Among names still alike, shorter stopping lists get " express". Ties stay alike.
  For cities without build inputs, `realsave --resave` with `--finish` applies the same routing,
  train and naming rules, keeping the stored colours.
  A route whose line the track model cannot run (a terminal
  with more tracks than a node takes) is left out. A line of either kind with no room to turn back at its real last stop
  ends at the station `pipeline/realnet_ends.json` names, and a row that no longer fits its network stops the
  build (`pipeline/realauto.py ship`, which `realnet.py ship` also runs, copies them from realnet's game
  files into `data/packs/real/` and writes the app's list, and the build copies that folder).
  No rebuilt network replaces a shipped one while it has a big loss that isn't accepted by name
  (`--accept <id>="reason"`): a route or station gone, over 10% fewer trains an hour at high demand in all, or on
  one line under 60% of its trains an hour (and under 90% of what its data asks), a round trip over 25% and 5 minutes
  longer, over a fifth fewer stops, or a hop on unmapped track over 1.5 times both the shipped one and the straight way
  and over 300 m longer than shipped. Smaller moves and gains are only named, and `realauto.py compare` prints the same
  without shipping [`pipeline/realcompare.py`]. Between stations it follows the
  real track: each hop routed over the real-network graph (the track tool's router and fit,
  run when the saves are built, never in the game), off another agency's track, used or spare, where
  the line has its own [T-8641]; lines on the same real track share double-track
  pairs, as many as their trains need. One operator's main lines share whatever tracks the map shows there (networks made
  from OSM name no operator, so all their main lines do), and get a pair more only where one would be over full by the
  planner's estimate (`APART_LOAD_RAIL` in `pipeline/realcorridors.py`) [T-8573]. Where track leaves a node, the builder takes the first turn of 45° or less
  that keeps the straight cut within 80 m of every mapped point it skips, or the gentlest turn within that distance.
  A line that runs through a junction leaves it by another side than it came in,
  and reverses only where the real line does. A line whose first and last stop are one station runs through it like
  any other stop, unless it comes back within 25° of the track it left by. Where lines run between all three arms of a junction, each pair of
  arms has its own track and platforms, and double tracks side by side leave it in the order they lie [T-8240]. A junction
  stands on the track it joins, never past the other end of a piece nor past the next junction along it. So a stop whose
  junction would stand farther out than a piece beside it is long also gets a junction on each arm, and where the two ends of
  one piece have junctions under 6 m apart along it, and nearer to each other than the longer of its length and 6 m, they are
  one halfway with one heading, unless it would take more than 8 ends. A hop runs from where the line's drawing last passes
  its stop to where it first reaches the next. A station has one stop on a track, midway between the places its lines stop
  at, and a line end with under 30 m between its platform (all of it on one side there) and the next node or platform runs
  on past its stop by what is missing (the two ends of a line of two stops by half each), so trains have room to turn. If an automatic build still cannot run a line because that end alone lacks room for a crossover, it tries once more with that end another 30 m out before dropping the line. A hop with no real track near (trams, monorails, people
  movers, most of Toronto's streetcars) keeps its GTFS shape or a straight line. Trams, monorails and
  maglevs each have separate track and station nodes. Monorails and maglevs stay at +1 throughout
  because nearby mapped track often belongs to another line. Other track lies on its
  real level [`pipeline/reallevels.py`]: OSM's `layer` order, else -1 in a tunnel and +1 on a
  bridge, clamped to -3..3, with bridges and cuts under 400 m dropped where no other line crosses, and
  ramps of 200 m a level clear of platforms. Dead ends get 70 m more level track for a turnback
  crossover if the ramps fit without losing a crossed stretch. On steeper climbs a station moves
  to a neighbour's level (Brooklyn's F and G stand at +2 at 7 Av and 15 St, really
  underground). Imported track is grade-separated from other imported track whatever the levels
  (`EdgeData.sep`, bit 4 of the TWT7 bundle flags): the crossings the levels miss make no
  flat crossing, hold or price, while track the player draws crosses it by the usual rule. Every
  station where a line ends has a terminal, also where another line runs on, as real termini turn
  trains on all their platforms. A sandbox started from one loads its network and fares with the clock, cash, ledgers and stars of
  a new game. On opening, the game supplies the cars each line needs at no charge.
  Networks are built and settled in the game's Mercator frame
  and saved with their settled rates, so a start loads them without settling again
  (a converted save loses its rates and settles in full).

##### Some regions of a country network

`pipeline/real_regions.py` writes `packs/real/<id>.regions.json` beside the save of a network with `regions`: per region its
stations' Mercator x and y in whole millimetres, each station in the first listed region whose outline holds it, else the
nearest. Shipping and resaving write it again. After a build, `realcut` checks the network cut to each region and each two.

A country network opens with only some regions through `TrackApi::set_load_drop`, the places of the stations left out, read
by the next load alone, which cuts the network once it is open (`wasm/cut.rs`). No dropped station is left, each line runs
only between kept stations, and every line left can turn round at both ends:

- A line is cut where it stops at or passes a dropped station, either way. One whose trains only turned through a dropped
  station keeps its stops and turns before it, as at a new end. Each run of two or more stops left is a line. The first
  keeps the id, and the others copy its name, color, symbol, train type, cars and settings. A cut ring runs there and back.
- A new end gets a Terminal unless another kept line runs on past it. Trains turn there before the next station. Where they
  can't, the end moves in one stop at a time, as few in all as will do. A line down to one stop goes.
- Each cut line keeps its trains an hour, with at least 1 train (2 in pairs) at each level it ran. Cut lines left with the
  same stops, train type and cars become one, with the trains of all. Every other line keeps its trains and departures as a
  load does.
- Stations that lost their last line go, and track no line runs or turns on, where it was joined to a dropped station.
  Everything else stays, other networks included. Where removing any of it is refused, the network doesn't open.
- A line named after its two ends is named after the new ones.

##### Several real networks as one

A new game can open several real networks as one (`realJoin.ts`, `NetworkJoin`). Each keeps what its own file has, with an
offset on every id (`Network::append`): nothing is matched, merged, moved or renamed, and no track is drawn between them.
The first network gives the game its origin and running side; the others' tracks keep their directions. Fleets are added
up. A file below today's save level is opened and saved again on its own first, which adds its load time to the start. The
joined network then loads like any save. One network alone opens as the file downloaded.
`realsave --join <save> <save> ...` compares each line of the joined networks with its network loaded alone, and `--each`
checks that every id each save stores moves.

#### Backups and versions

- **Backups**: in the same store, the slot's record without its picture, in four
  tiers `backup:<slot>:t0` to `:t3` (`writeBackup`, `planBackups` in workers/saveFile.ts). An
  autosave at least 10 wall minutes after tier 0's backup becomes tier 0; the backup it replaces
  moves to tier 1 only if it is at least an hour newer than tier 1's (else it goes), and so on with
  a day for tier 2 and a week for tier 3. So the tiers reach back about 10 minutes, an hour (up to
  about 1 h 10 min), a day and a week of wall time, and backups only follow changes. Past 8 MB in
  all for a slot's tiers the oldest are dropped (tier 0 always stays). Before the account's copy replaces a slot
  (`writeFetched`: a newer copy taken in, after
  giving way, or the slot's side of a fork) the slot as it was goes to `backup:<slot>:pull`, unless it
  fails the save check (then it goes to `unreadable-<at>:<slot>`, never into a backup, and is deleted with the slot).
  `backup:<slot>:good` is the newest copy known to pass the check, outside the tiers and the 8 MB
  trim: each tier 0 write (or any backup write while it is missing) puts the autosave there too, and a
  pull that passes and is newer replaces it.
  `old-model-<slot>`, the 0.4 save a slot was converted from, is a backup too, also outside the tiers and the trim,
  and only in the browser that converted it (`backupSlot`).
  Older backups (`:0`, `:1`) seed the tiers at the next backup write. Opening a backup
  makes a new slot, a version of the same game. A backup keeps the slot's `origin` and `edit`. `?backupMs=`
  sets the 10-minute step for checks, the others scaled with it.
- **Each copy holds its backups** [`groupVersions` in `workers/versions.ts`]: a copy is a slot (with its account
  game, if tied to one) or an account game not in this browser, and its `backups` are what goes when it is deleted: one
  for each save time among the slot's records other than the slot's own, and one for each earlier rev the account keeps.
  The saves list, its counts, both delete questions and `deleteVersions` read those same objects. `counted` is false, and
  the questions give no number, until the slot's backups are read and, for a tied slot, the account's list is at least as
  new as the slot's last upload (so always while signed out). A backup with no slot is never listed or deleted.
- **Old backups go** [`dropOldBackups` in `workers/saveFile.ts`]: those saved over 30 days ago, all of a slot's
  together, once a newer save of that slot is a day old, so a player who comes back after months keeps the ones from
  before for a day. The clock worker goes through the slots once a day a page, at most one game after each autosave: the
  full check of a big game stops the clock. Never on the start menu, whose check does not read
  the network and would call some damaged slots whole. A 0.4 original always stays, and so do the backups of a slot that
  does not pass the full check. The delete reads the slot and each backup again in its own transaction and leaves any
  that changed.
- **Damaged saves** [`checkSave` in workers/saveFile.ts]: the check unpacks the gzip to its end
  with its checksum, reads the header and, in the clock worker only (the main thread has no track
  model), decodes the network (`TrackApi.save_stations`). A gzip that fails, a header cut short or a
  network that does not decode is damaged ("This save is damaged."); no save at all, or one from a newer or
  retired version, is not, and is left as it is. A check that itself fails (the codec worker does not load,
  memory runs out) is "unchecked": nothing is marked, kept aside or uploaded, the slot is backed up as before,
  and a later check tries again; a file opened that way says the load failed (or ran out of memory). A slot found
  damaged (its load failed so, or the account
  refused it) is marked `damaged` on its record, bytes unchanged, until it is next written; its newest
  backup that passes becomes its good copy (`rescueGood`). A damaged slot is never uploaded. The [card](ui-windows.md#card-actions)
  offers the newer of its good copy and the account's pinned copy (`GET .../pinned`, shonei-server's
  docs/trainworld-api.md) as a new version. With neither, the card says no undamaged copy is left,
  except for an account game whose current rev has no `check` (stored before the server's check,
  so its missing pin says nothing yet) or a slot the browser cannot read with other copies or backups
  beside it (`groupVersions` in `workers/versions.ts`).
- **A save the browser cannot read** (Chrome's "Failed to read large IndexedDB value", a
  record whose file is gone; a read is tried four times) is listed as a damaged one of which only the key is
  known. Its record is never written, and deleted only with its whole card: it may read again. **A copy opens
  from its own record alone**: the page sends the game's name and origin with the backup's key
  (`pending-load`), so the slot it backs up is not read. **It never holds the account's game**: settling
  (`settleSlot`) gives its `sync:` record a new game id with the old game's origin, when that game is on the
  account and one this channel shows, so the account's copy is listed and opened as any game not in this
  browser. If the record reads again, it goes up as one more version of the game.
- **Versions of one game** [`workers/versions.ts`]: every slot record carries
  `origin`, the id of the game it descends from, and `edit`, the wall time of the latest player
  change in its bytes (an edit, a list order, sandbox: wherever the clock worker marks `edited`; the
  clock's own saves and a save by hand leave it). A new game, Open a file and a file loaded from the
  start menu start an origin of their own (a new game id); Make a copy, a backup or account backup
  opened, a conflict's split and a game downloaded from the account keep their parent's. The origin
  is slot metadata and account facts only, never in the save file, so a downloaded file opened again
  is a game of its own. All saves of one origin, this browser's slots, the account's games not in
  this browser (their facts' `origin`) and the backups of each, are versions of one game shown as one
  card; the card's game is the version with the latest `edit` (a save without one counts its `at`),
  and in the saves panel the slot being played. **Saves from before T-2037** get an origin at start
  (`stampAll`: the start menu's settle with the account's list, the clock worker's start without):
  a name with no ending is a game of its own (its account id, else its slot key); a name ending in a
  fork's or restore's time (" at 6:17 PM") or " copy" takes the origin of the save named as the name
  without its endings, the one with an origin already or else the lowest id, and with none of that
  name the saves sharing the base name go together under the lowest id among them
  (`assignOrigins`). **A save with no origin only joins a save from before origins** (no origin, or
  one that is its account id or a slot key), so a new game takes in no old game's versions. A fork's
  or restore's time comes off the name as the origin is stamped (forks
  and restores now keep the game's name), " copy" stays. Account games listed but not in this browser get the same rule at listing, so
  every device groups them alike; a game downloaded from the account is stamped with the list in
  hand. A rename leaves the origin.
- **Saving by hand over another tab**: a tab that takes the slot's lock with Save first
  looks at the slot: if another tab wrote a player change there that this tab never read (`edit`
  above the one it last read or wrote), that version moves to a new slot, the same game, still tied
  to the account game it went up as, and this slot is tied to a new account game (`keepOtherTabs`).

### Storage, slots and writers

- **Deleting is for good**: deleting a slot (saves panel, start menu, or a
  deletion from the account taking off an unchanged copy, `settleSlot`) deletes it, its backups,
  sync record and demand cache. A card's delete deletes every slot and account game of its origin; one copy, with its
  backups, is deleted from the card's list of other versions. `sweepDeleted` clears legacy deleted slots at every start. On the account,
  the server contract (shonei-server's `docs/trainworld-api.md`) keeps a deleted game 7 days for an admin restore under
  a new id; the browser never sees it.
- **Copied selections** [`Clip` in `workers/saveFile.ts`, `game/clips.ts`, `sim/src/track/wasm/copy.rs`;
  notes/T-1447.md]: Copy here keeps the pick as `clip:<time>:<origin>` in the same store: the game it came from, the
  save level and the network bytes the save writer wrote of it (`TrackApi::clip`: the picked pieces and stations, the
  lines wholly on them and the links between them, put through the checked edit into an empty track model, every piece
  blueprint, with no build days, fare zones, line groups or imported grade separation (`sep`); a planned branch is a
  real junction in the copy where its track is picked and leaves no trace where it is not; a station none of whose
  track is picked is left out; a line keeps the periods and hours it runs by, as its own where the game it is pasted
  into has others). A game of that origin opening in a tab that holds its slot pastes each clip, oldest
  first, as one undoable edit (`pasteClip`, `TrackApi::paste`) once the masks under it are in: what the checks refuse
  is left out by name and the rest tried again, and a line name or symbol the game uses already is stepped as Copy
  line's. The clip is deleted once an autosave holding the paste is written (`takeClips` in slots.ts), at once when
  nothing went in or it does not read; one above this build's level, with a newer network magic or bytes this build
  does not read (`clip_check`) waits. No other slot is written by a copy, clips are never uploaded, and a card's delete
  of a whole game deletes its clips.
- **Storage full or cleared while open**: a connection the browser closes (site data
  cleared, the database deleted from another page: `close` and `versionchange`) is forgotten, and
  every call that fails to open a transaction drops the connection and tries once more, so the
  database is opened again, made afresh if it went. Autosaves, copies, account downloads and pending
  loads use `withRoom`. After a write fails it drops the connection and retries once,
  except when another tab took the slot. For `QuotaExceededError` or `UnknownError` it first clears
  only `demand:` and `ahead:` entries across the save databases, which share a quota. A copy or download
  writes its sync record in the slot transaction. A slot this page had written found gone at the next write is
  written whole under the name last listed (`writeSlot`'s `lastName`) and its sync record put back
  from the last one seen (`lastSync`), so it stays the same account game; backups and other slots
  in a cleared database are gone.
- **Leave page?**: while the player has changed the game (an edit, a list order, sandbox;
  not the clock's own money) and nothing can write it (autosave off for any reason above, or a
  failed write), the clock worker tells the page (`unsaved`) and the page holds a `beforeunload`
  handler, so closing or reloading it asks first (game/saveSafety.ts). A tab whose autosave is on
  never asks: the hidden-page save covers it.
- **Outside the browser's storage**: a full disk can cost the site its IndexedDB. Once a slot is written the page asks
  `navigator.storage.persist()`. A `copy-folder`
  handle left in the store by folder copies is deleted at start.
- **Switching games reloads the page**: Open, Open a file, Open as a copy and New game
  post `leave` (the game in hand saved, its lock let go; a file, backup or new game's spec kept as
  `pending-load:<id>` in the same store), then reload with `?slot=<key>` or `?load=<kind>&p=<id>`; the
  new page's clock worker reads that pending as it starts, and holds no slot until the file or backup has
  opened in its new one. The page drops it once the game no longer
  lives only there: the worker's start ending (`openEnded`, after a file's or backup's new slot is
  written; `openFailed`), a viewed network saved or left, or the player gone elsewhere. Until then the
  page keeps the address that opens it again (clockSaves.ts `opening`), which `reloadIntoGame` reloads
  to. Each tab touches only its own id; a pending a closed tab left is swept a day later, as
  the next is written. Two loads stay in the worker and replace the game in place: a newer copy of the
  game from the account, and the checks' and tools' `import`.
- **Named browser slots**: save the current game as a new copy, open another, rename,
  delete an inactive slot after confirmation. The selected slot is remembered; the original autosave
  stays at its key ("Original game"). Each slot write stores a `SlotSummary` beside the bytes: when available, a 480
  x 320 PNG of the track and line routes drawn in the worker on an OffscreenCanvas, the stations'
  cities, line and station counts, cash. Its `earned` field holds achievement keys and the highest
  goal percentage per region, empty for sandboxes, modded games and copies of shared networks.
  When the list has missing summaries, opening Achievements starts a worker pass that unpacks
  only the header and four track version bytes of each eligible save, one at a time. It adds
  only that field if the save is still current, preserving the bytes and save and edit times.
  Switching waits for the current game's save transaction to
  commit. The panel: [Saved games](ui-windows.md#saved-games).
- **One writer per slot**: a worker-held browser lock lets one tab autosave each slot. Another tab
  can play, read and export that game but shows a persistent Autosave off notice; different slots
  save concurrently. **Saving by hand** [`saveByHand`]: the saves panel's Save or Ctrl+S
  writes the slot at once (an empty new game too). In a tab without the lock it takes it
  (`navigator.locks` `steal`): that tab then autosaves, and the tab it was taken from sees its lock's
  request reject (`SlotLease.lost`), stops autosaving and gives notice; a save by hand there takes it back. Unsaved
  changes in a blocked tab must go to a new slot before switching (or be
  exported). Rename and delete refuse slots owned by another tab. Storage failures keep the dirty
  state and a persistent notice, with file export still available; browsers without locks disable
  browser writes.

### Demand cache, old saves and the account

- **Demand cache** [`workers/demandCache.ts`]: a writable active slot can keep a result in IndexedDB
  (`demand:<slot>:<network hash>`, one per slot; a deleted slot takes its cache along).
  This needs WebCrypto, with intercity trips on and the device neither phone nor tablet.
  A lookup by network takes the slot's own result first, then another slot's. It holds what
  the page shows from a final solve (every kind of day's lines, stations, purposes, each solved
  zone's split, the market's trips, and the viewed zone's bubbles of every purpose for the day shown
  when they were on show), not worker state; lines and stations by their place in the network, since a load
  renumbers ids. The storage hash is a SHA-256 of the network demand
  reads (`canonical`). A full match also checks the cache format, demand code's version, worker count,
  perfOff flags and the packs and levels the solve covered, including the market.
- **A stand-in** (`noStandIn`, `keptModes`): with that network, format and flags, a result can stand in
  even if the code, worker count, market, zones, city packs or levels differ. Only zones the new solve
  covers keep their figures, and bubbles need the same city pack and level because they follow cell order.
  The fresh final replaces the stand-in. Market places are never
  renumbered (the pipeline appends them), so a kept corridor book names this build's places; places added since
  read none, and a changed market's workers have no rows for the kept book, so only the rows kept with it show
  until the fresh final.
- The demand code's version (`vite.config.ts` `demandKey`) is a SHA-256, made
  at build time, of the source of every module in the bundler's graph from `demandClient.ts` (static and dynamic
  imports, and every file loaded by `new URL`: the demand, sums and cache-write workers' whole graphs, the demand
  WASM, market-rows.json), so every build of the same demand code has the same one and a release that changes none
  of it keeps every cached result. Left out by name only: the translations, and the clock worker with the track
  WASM, whose output reaches a solve only as the network, which the key holds in the form demand reads (every
  field of the service a solve reads, the way back's stations, boat size, busway and bus catchment included). The
  dev server's version is new at each start. A load's network is worked out from the save alone (it waits for the
  bus routes' street speeds, [track-and-service.md](track-and-service.md) 6.7; the clock worker sends no state
  or snapshot between a load's start and the loaded game's), so a reload
  of an unchanged game finds the result its last final wrote. When a whole game loads and the key matches, the result shows at once
  (the bubbles once the zone's cells are open), and once the network is in the loading card goes
  and the clock runs. The workers solve the
  same network as on any load, under the load's barrier (`cacheSolve`), their estimates not shown;
  until that final the levels of detail stay as they are (as under a load's card), and an
  edit meanwhile is an edit like any other, its solve replacing that one. Other purposes' or days' bubbles wait for the workers.
  See [Status and busy tags](ui-panels.md#status-and-busy-tags). For questions and missing zones see
  [The zone in view first](demand-runtime.md#the-zone-in-view-first), "With a cached result shown".
  The write runs in a worker of its own (`workers/cacheWrite.worker.ts`), the
  market's corridor book (shared by the days) copied once and transferred to it, with the corridor rows the page
  holds of the zone in view and up to 15 more zones.
- **After an edit** (`writeStandIn` in `demandClientCache.ts`): after 20 s or when the tab is hidden,
  the page can keep the previous final under the edited network, marked provisional, at most once a minute.
  It leaves out missing lines and stations and lines whose stop counts no longer fit. A provisional
  result always counts as a stand-in.
- **Ahead of the network**: a result whose network is the one a load worked out from its
  save also holds that network snapshot and the key of the save's network inputs (a SHA-256 of the
  save's track bytes, which a save numbers densely, without their eras tail (the trains changing over
  after an edit, drawn only and pruned as the clock runs), the header fields the snapshot
  reads, including a sandbox's border multipliers and inactive zones; `saveNetKey`), with a small pointer `ahead:<slot>`
  to it. The clock worker sends that key as a
  load starts (`netAhead`), before it works the network out, and the
  page shows the result through the same key checks, on the stored network; the network that
  arrives is compared with it: the same one takes its place with no second look, a different one
  takes the result down and is looked up as on any load. Only the same build holds pack work back
  (`holdsAhead`). A save after an edit can attach its snapshot to a matching final too.
- **Old saves convert on load** and their lines keep running (goal Saves 1 in `GOALS.md`).
- **Saves from the 0.6 preview** have `rules: "next"` in the header. They open like any other; nothing writes the field
  now, and builds before 0.6 refuse it as a newer save.
- **The beta's saves** [`game/trackBuild.ts`, `workers/saveFile.ts` `betaSavesMoved`]: a beta series keeps its
  games under a name of its own (`BETA_CHANNEL`: its database, its localStorage prefix and the mark on its account games), so
  the main game never lists them. Once the series is released, `MERGED_BETA` names it and the main game takes its games in: the page moves each slot,
  with the records beside it, into the main database before the first list. The transaction that writes a slot also
  writes `from-beta:<beta slot>` with the copy's `at`: a beta slot the mark names is a spare and is deleted, any other
  comes in, as a new slot when its key is taken and a new version when its account game is here already. No main save is
  written over, and a beta slot is deleted only once its copy has been read back whole. A slot open in a beta tab (its
  Web Lock) or without room stays for a later visit, its account card hidden.
- **Games on the account** [`workers/cloud.ts`, `game/accountGames.ts`; the server's routes
  in shonei-server's `docs/trainworld-api.md`; notes/T-988.md]: while signed in (and only where the
  server's `/noritetsu/config` says `trainworldGames`), each slot is also kept on the account, the
  browser staying the working copy. A slot's tie is its record `sync:<slot>` in the same store
  (deleted with the slot): the game id (the leaderboards' id too, folded in from
  `trainworld.score-games.v1`), the account, the rev it last uploaded or downloaded and the slot's
  `at` then (the slot has changed here when its `at` differs), the last upload's time, and the
  given-way and kept-here-only marks. A slot first written while signed in is tied to that
  account; one made signed out is tied to none until the [sign-in question](ui-windows.md#account-and-leaderboards). The
  device is one browser profile, a random id in localStorage
  (`trainworld.device.v1`). The main thread posts `{kind: "account", ctx}` to the clock worker on
  every session change, and again when the clock client is made, which is after the start menu (`tellPage`);
  a 401 there posts `accountGone` back and the page signs out.
  - **Uploads** (the clock worker, after `writeSlot`): the save bytes as Download
    as a file writes them, the name, the card's facts (with `origin` and `edit`) and
    picture. A save by hand goes at once with `force`; a rename at once; an autosave only when it
    holds a player change the account lacks (`editedHere`: the slot's `edit` above the record's), at most every 2 wall
    minutes (`GAP_MS`), a timer sending what the gap held back; the
    page hiding sends at once (best effort) on the same terms. The clock's own saves go up with the
    next player change. The game uploads compressed saves up to 6 MiB to the account.
    Every upload checks the slot's bytes first (`checkSave`, once per written copy; in the clock worker with
    the network decode), whatever the server: a damaged copy is marked and never sent, with the note "This
    copy is damaged, so your account kept the last good one"; one that could not be checked waits for the
    next try. A 422 `damaged` (a server with `trainworldSaveCheck`, for damage only its check sees, such as
    a network that does not start `TWT`, sent from the main thread) leaves the slot as it is: its record keeps
    the refused copy's `at` (`refused`) and the same note, that copy is never sent again, and the slot is
    checked here.
  - **On load**: the start menu settles every slot it can lock before the worker starts
    (`settleOnStart`), and the worker again on start and on `online` (`settleSlot`): a slot with a
    player change here goes up; one without (the clock's saves at most) takes a newer account copy
    (slot record from the server's facts and picture; its bytes pass the check first, else the slot is
    left as it is and the game is listed as damaged; what it held goes to its `pull` backup); one the account deleted (a
    tombstone) is deleted if it has no player change
    here, else kept as a new account game; one the browser cannot read gives its account game up ("A save the
    browser cannot read" above); deletions made here while offline are sent. The game
    opened is claimed (`claim`); a slot with no player change here behind the account is replaced
    in place (`loadGame` through the game's message queue).
  - **Conflicts**: a slot with a player change here whose account game moved on, or
    which another device opened from the same rev, keeps its version. If the account's copy has no
    player change this slot's last sync lacked (its facts' `edit`; `editedThere`), the clock alone
    moved it on, or this slot's own upload did and a reload cut its answer off (the record's `sent`), and this slot is
    saved over it with `force` (the server keeps the copy written over
    as a backup). Otherwise this slot is split off (`splitOff`): tied to a new account game of the
    same origin and name and uploaded, while the account's copy stays under the old id; both are
    versions of the one card, the later player change on top. A game being played carries on in
    its slot, nothing swapped.
  - **Two devices** work as two tabs do: the last device to open a game is its writer; another
    device's upload hears 409 "elsewhere". If the writer's copy has no player change this device
    lacks (an idle tab that opened the game and only ran its clock), this device saves over
    it with `force` and carries on; otherwise it stops autosaving the game, locally too, and says
    "Autosave is off here because this game was opened on another device."; its save by hand then
    splits its version off as above rather than write over the other device's change. Its slot is
    marked given way.
  - **Deleting** a tied slot deletes its account game (queued as `cloud-deletes` while offline);
    a game the account deleted, under a tombstone, never comes back under its id (410): a kept
    copy gets a new id. A game opened unchanged after another device deleted it is kept in this
    browser only.
  - **The account's backups** (up to three a game, made by the server) are listed under the
    game's copy and opened as a new version of the game through Open a file's path, the origin
    passed with it (`filePending`); the route names a
    backup by place, so the page checks its `X-Rev`.
  - A page whose `/noritetsu/config` did not answer asks again on `online` and every 2 minutes.
  - `?new=1` syncs nothing; localhost syncs only with `?acct=local` or
    `?acct=live` given once. `checks/t988-cloud.mjs` runs it against a local server.
- **Plays and playtime** [`game/playtime.ts`; the server's `docs/trainworld-api.md` "Plays and
  playtime"]: once `/noritetsu/config` says `trainworldPing`, a page with a game open (not the start menu)
  and its tab visible POSTs `trainworld/ping` to the account server at once and then every 60 s: a random
  id made per page load and held in memory only, a second random id kept in localStorage
  (`trainworld.browser`, never tied to the account) so the server counts distinct browsers and each one's
  days and minutes (Anita, 2026-11-06; forgotten after 13 months unseen), the zone the game began in
  (`gameStartZone`), the focused zone now (`activeCity`; the server counts minutes per city by it), sandbox or not, the
  build and browser language; signed in, the session rides along like every call, so the server counts minutes per
  account. The server keeps per-UTC-day aggregates, never the IP; `GET /trainworld/stats` needs the admin key.
  Nothing is sent with `notrack` in localStorage (the website's owner opt-out; `?notrack` sets it,
  `?track` clears it), on localhost or from an automated browser (smoke, screenshots) unless the address
  has `?track`, and a localhost page also needs `?acct=local` or `?acct=live` selected to have a server. Failures are silent.

### Taking turns on a shared map

`workers/turn.ts` (the rule), `workers/turnInHand.ts` (the map being played) and `workers/sharedSlot.ts` (its slot); the server's `docs/trainworld-api.md` "Shared
maps". Asking for the turn and handing over have no buttons yet: `askForTurn` and `handOver` in `game/turnCheck.ts`.

A page changes a shared map only while it has the turn, on the newest version, and a change that isn't on the server when the
turn is gone becomes a game of that player's own before anything replaces it. `decide` takes the facts (what the page wants, and
for the memory and the slot the version each is built on and what is unsent) and the server's answer, and gives one step. It
remembers nothing, so a page that reloads decides the same.

- **The facts stand in the slot's record** (`SharedTie`): the turn id, picked and stored before it is asked for; each save sent, with
  the last edit time in its bytes, so a lost answer confirms those edits and no later one; and a random write id that the slot's
  bytes carry too. Bytes without it came from an older build's tab: what they are built on isn't known, and they are never sent.
- **Such a slot isn't `tiedTo` the account**, so nothing of "Games on the account" that compares edit times or uses `force`
  touches it. A refused save (`saveShared`) is never sent again on the version the server names: a check follows, and the rule.
  Its upload id is kept all the same, as the browser may have sent the save twice and the first is in.
- **A turn id that is over goes with `done` in every check** until a new one is picked: a single `done` can be lost, and the
  request would wait on for a page that no longer asks.
- **Unsent means "not the time the server has"**, never "later", as a computer's clock can be set back. So an edit's time never
  repeats or goes back (`editTime` in `slots.ts`), every message that changes the map takes one (`markEdited`), and a save's record has the time of the last edit in its bytes, read at the moment
  the network is, as edits go on while the card's picture is drawn.
- **The record says only what the server is known to have.** Which tab settles the rest follows from the slot's lock: a tab without
  it leaves the slot's changes to the one that has it (`Facts.theirs`), and a tab that gets it reads the record again.
- **The own copy** (`ownCopy`) and the settled old record are written in one transaction.
- **`saves.turn` is what the rest of the game reads**: null (this page may change the map), "handing" (its last save is on the way)
  or "watching". The edit gate, autosave, uploads and the texts go by it, and nothing else says whose turn it is.
- **The main thread sends the checks** (`game/turnCheck.ts`), every 20 s and every 5 s while the turn is asked for, as a long edit
  blocks the worker. The worker says what the next one carries. A hidden tab's timers slow to one a minute; the server gives a
  silent page's turn away after 3 minutes, so a check must never wait on the worker.
- **Opening a shared map** shows the slot's game at once and changes nothing in it until the first answer. The checks start before the
  game has loaded, so the turn this page had isn't given away while a big save loads.
- **Giving the turn back is one way** (`giveBack`): no more edits, what is half done is finished, the slot is written, and the save
  takes the turn with it. It is used when the player hands over, when the server says someone gets the turn in 40 s, when
  someone waits and nothing was changed for 10 minutes, and when the page leaves the map (`mapLeaving`: to the menu, closing, or a
  friend's slot deleted), which waits up to 5 s for it. A closing page may not get its save out. With nothing left to save, its main
  thread gives the turn back in one request that outlives the page (`alone` in the worker's `turn` message).
- **A shared map nobody plays here is settled by the same rule** (`settleShared` in `cloud.ts`), wanting nothing: on the start menu, and
  by the clock worker for every slot but its own. What is unsent goes into the newest version or an own copy, the turn goes
  back, and what can't be sent now waits in the slot. These slots are settled before the account's other games, as own copies and
  games no longer shared are among those afterwards.
- **A map that is closed to a player ends one way** (`ended` for the map in hand, `closeShared` for the others). The owner's slot is an
  ordinary game again in place, on the version it was built on (`unshareSlot`), and the account's own rules settle what is unsent and
  who built last: with nobody since, it goes up as the same game, which this device claims first. A friend's slot goes, once they have
  left it, with what is unsent in an own copy, also when they delete it themselves (`removeSlot`). A deleted account ends its maps the
  same way, and what stays is tied to no account (`accountLeft`).
- **Signed out, a player builds on**, and the slot keeps what is unsent for when they are back. If another account signs in, the slot is
  written and the page only watches: nothing of the map goes to that account.
- **The name is the owner's to change, with the turn**, as it goes up with a save.
- **The account's own game becomes the shared map in place** (`becomeShared`) when the account's list says it is shared, in the
  account's upload queue, so no upload of it as an ordinary game is under way. Shared again under another id, the old map ends first.
- **The page moves into its own copy** (`copyOut`) inside the game's edit queue, so no change falls between the copy's bytes and the
  move. If storage refuses the copy, the slot stays as it is and it is tried again after 5 s. The notice says why, in the bar under the
  top bar, until the player closes it: the page may be hidden when it happens.
- **A save that didn't go through is tried again** after 20 s, or 2 minutes if the server refused it, and after 5 s only while the
  latest answer says that someone gets the turn in 40 s (`againAt`). Once nobody does, the player builds on. Why the server refused
  it stands in the record's `error`, and the player is told on a refused hand-over and on each manual save while it stands.
- **Two players' clocks don't agree**: a fetched version's `edit` is by this browser's clock at the latest, and `editedThere` is always
  true of a newer copy that a friend saved or that was shared until now.
