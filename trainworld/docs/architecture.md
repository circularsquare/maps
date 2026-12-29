[Back to the spec](../SPEC.md)

# Architecture: performance ideas, technology and saves

Sections 2, 7 and 11 of the spec in detail. Where files live: `docs/code-map.md`.

## 2. The core performance idea

**Trains are cheap; passengers are expensive.** Passenger work is what has to stay cheap and
never come in bursts (the evidence: notes/architecture-history.md).

- **Trains are a function of time, not things that get stepped.** A line has a route, a run-time
  profile (accelerate, cruise at the curve-limited speed, brake, dwell, plus junction delays,
  [track-and-service.md](track-and-service.md) 6.2) and trains per period. A train's position is
  `profile(t - departure)`; trains outside the view cost nothing.
- **Passengers are flows, not agents.** Demand is trips per period between places. Route and mode
  choice run on that in workers when the network changes, producing loads per line segment per
  period. The clock worker turns those into the boarding account [T-164,
  [track-and-service.md](track-and-service.md) 6.6]: each train's load and each platform's crowd,
  worked out a day at a time when service or demand changes, never stepped per frame. Demand's
  crowding rounds run the same rule per period, so a line that leaves riders behind loses some
  [T-188].
- **Recompute only what changed**: demand is solved only when service changes.
- **Optional flavour agents**: if the screen wants little people, sample a few from the flows for
  display; they never drive the simulation.

Techniques taken from other simulations (`research/performance-big-sims.md`):

- Sleep what is idle; wake on timed events, never poll (FFF-148, FFF-421).
- Cosmetics are a pure function of the clock, evaluated only when drawn (FFF-204, FFF-421).
- Merge many things into one solved unit: riders are counts per bucket (FFF-176, FFF-416).
- Flat structure-of-arrays memory (FFF-204, FFF-209).
- Thread only independent, mostly-read work, each worker owning its memory (FFF-215, FFF-421).
- Deterministic simulation: save = inputs, replays and bug repro for free (FFF-76).
- Snapshot-then-compress saving off the main thread (FFF-201).

Comparison with how another game does it: notes/architecture-history.md.

### 2.1 No signals, with the door left open

Running times never depend on another train's position; the map holds a train back on screen only (`map/trainGuard.ts`). Tangles are
discouraged by capacity and junction delays computed from scheduled frequencies
([track-and-service.md](track-and-service.md) 6.2), and by the price of junctions and crossings.
If blocking trains are wanted later:

- The track is already a graph of directed segments between nodes, the shape a block system needs.
- The renderer and the passenger model never assume `position = f(t)`. They consume **keyframes**:
  constant-acceleration phases (time, offset, speed, acceleration) along a path of `(edge,
  direction)` segments. Today every trip of one line, direction and demand level shares one phase
  table and carries only its departure time (format in notes/T-040.md); an event-driven block
  simulator could give each train its own phases without touching renderer or demand code.
- The simulation is deterministic and event-driven, so "wait for block" is a new event type.

## 7. Technology

Web first, so it can be shared as a link.

### App, map and basemap

- **App and UI**: TypeScript, Vite, Preact with signals. No game engine: the map is the game. The
  main thread holds UI state and read-only snapshots from the workers (the `WorldView`: the save's
  inputs plus worker results) and changes the game only by sending edit operations to the clock
  worker ([track-and-service.md](track-and-service.md) 6.5).
- **Map**: MapLibre GL 6 for the basemap, flat or as its globe (a Settings choice, T-033). Track, stations and trains are drawn by our own WebGL2 renderer on a **separate canvas
  over the map**, neither GeoJSON sources nor a drawing custom layer (why:
  notes/architecture-history.md). Track buffers are built in the clock
  worker on each edit, made from per-edge, per-line and per-station pieces (with each line's train
  speeds and samples) the worker keeps and rebuilds only when their inputs change (`NetCache` in
  map/network.ts, T-496, T-1029). An edit's network is posted as changes to the last (`NetPatch`:
  stroke runs found by identity of the reused pieces, arrays as last posted left out; each stroke set
  is posted whole, as the last network's with no arrays, or as only its new segments, which the page
  writes over the ones they replace in the arrays it has (a segment that moves, because one was
  inserted or removed before it, makes the set whole again; `map/strokePost.ts`, T-1381). The renderer
  keeps each network stroke set in its own buffers, its segments in draw order with a quarter more slots
  spread between and after them (`map/strokeSlots.ts`, T-4262): the runs kept stay in their slots, an
  edit's new segments are written into the room where they belong and the slots they free are marked as
  holes, which the stroke shader skips; where the room there is too small a nearby stretch is laid out
  again, and only when that stretch would pass 64 times the new segments is the set laid out afresh
  (in its buffers while they have room, else in larger ones). A set's zoomed-out simplified copies are
  carried through an edit (T-4274, `carryLod`): the significance of the runs it kept is copied from a run
  start of both sets to the last one inside them and worked out only between; the copy the view shows
  takes its merged segments over those ranges from the last copy, makes the rest and writes them into
  its own slots (a sixteenth of room); the other copies are made again from the carried significance
  when drawn. An edit that made more than a quarter of a set (and 20,000 segments) has its copies made
  afresh between frames, as a new set's.
  The trains' tables sit in slots of their own (`map/trainSlots.ts`, T-4274): each line's run holds a
  slot in the per-sample tables (samples, bend codes, stretches, lanes, fill, levels) and one in the bend
  points, each line one in the phase tables (with an eighth of room: a stop more changes a line's phase
  count). A slot keeps its place while its line fits, a deleted line's goes to the next line it fits best,
  and a line that outgrows its slot moves to the free room that fits it best or past the last; only the
  index tables (a line row's first sample, a profile's first phase, a sample's first bend point) are
  rewritten, so an edit writes only the lines it moved and those the clock worker names as changed (T-4280):
  `ClockState.touched.paths` for samples and bends (named where a line is sampled again into other values),
  `touched.phases` for the phase tables (since the last state that carried them, a network's or a train
  count's), `NetPatch.stretches` and `lanes` for stretches and lanes (named where the build made a line's samples
  again to other values, or moved its passing places). The renderer compares nothing then; a table last written
  from other arrays than a list is about (the Traffic view's bands, the demand views' fill, hidden levels)
  is compared line by line with them instead. The tables keep an eighth of room past the last slot, and
  at least the largest line's; past that, or 2^19 bend points, they are laid out afresh. The network's
  arrays stay packed for every reader on the CPU.
  Other network textures are kept, written only in the rows whose data changed (T-4262); the pick grids are
  carried over through the same runs instead of built again (T-1030), their old items renumbered by the runs
  themselves and each edit's new segments put in a small grid of their own (the small grids merged into one past
  eight, T-4284), so a carry costs the runs and that edit's segments, never a pass over every segment.
  A level is carried when a pick first asks for it. One not asked for before the next edit is built anew, since
  the older network's arrays are rewritten by then. Whole pick levels build in timer slices sharing about 4 ms per task. After a load or re-anchor the previous
  levels warm first, or the coarsest on a fresh load. Until the requested level is ready, picks use the nearest
  completed coarser level or scan the segments. Snap grids build synchronously because some readers need
  immediate candidates for every mark. The snap grids (`map/snapIndex.ts`) are the
  last ones with the edges and nodes an edit changed laid over them, found from the network's changed edges
  (`mergeNet`'s `edgeStep`, a patch's edges) and the worlds' diffs; past 4096 laid over, built whole [T-4284].
  Anything that cannot be taken as changes (a load, a new draw anchor, a mismatch) goes whole;
  `?patch=check` compares the changes with whole builds
  (notes/T-1029.md). Trains are instanced and positioned on the GPU from keyframes
  and the clock. World coordinates and the moving draw anchor: [world.md](world.md). A lost WebGL
  context (phones drop them) is taken on both our canvases; on restore the renderer and the demand
  canvas compile again and upload what they last drew, and the camera layer is added back to
  MapLibre's restored style (T-953). Shaders are written to WebGL2's guaranteed limits and highp
  floats in every fragment shader that measures px (notes/T-953.md), highp whole numbers in every
  fragment shader (`compile` in map/gl.ts adds the line), and each program's varyings to
  8 vectors, what Firefox with fingerprinting resistance allows (`checks/shader-varyings.mjs`). A
  decorative layer's program the browser refuses is logged and the layer left out (`compileOptional`
  in map/gl.ts); a view wider than the context's largest renderbuffer draws its strokes every frame
  without the stroke cache (T-3192).
- **A state and its trips land together** [T-648]: the clock worker posts each state, then its
  trips, before anything else. The client holds the state until those trips (at most 250 ms), so
  the world, the network and the trips are taken in one task and no frame draws old trips on new run
  profiles; a state built at another draw anchor, or one with no trips to wait for (`noTrips`), is
  taken at once. **Previews go before an edit's follow-up** [T-1407]: after applying an edit the
  worker answers the track previews and station checks asked meanwhile, then builds and posts its
  state, trips and boarding hour and answers it (`later` in the clock worker). The station tool asks
  for a track hover check after the input that came with the move and waits until its last queued
  or active click finishes, even on refusal [T-6763]. A station check goes
  behind a waiting edit. If the edit changed the world, the worker answers the outdated check
  without running it. A refused edit still gets the full check [T-4442]. Follow-up timers yield
  to queued edits unless the first edit itself needs that state [T-6713]. **A service edit's loads
  can follow** [T-3655]: a count or headway edit takes one step of the boarding account (3 lines)
  first; with lines it changed still to redo (T-4240: lines out of date for new riders alone never hold an edit), its state, its trips without loads and its answer go, the steps go
  on (8 ms of them a task), and the last sends the hour's trips with loads, which the page waits for. These steps, and
  any edit's before its state, make only the kind of day this hour and the next read (T-3550, `boarding_step_hours`);
  the other kinds of day follow in the steps after, whose last sends the hours again; the page waits for the first
  before drawing the staged state (`loadsFollow`; a state a newer one replaced goes in with that one;
  past 2 s it is drawn without loads until they come). A full state is built
  in pieces outside the message queue when a network is posted and the anchor is steady.
  As with boarding, each task runs pieces until it reaches 8 ms of work or finishes the state.
  The rows take four pieces (the complete row read, run tables, marks and track, then the remaining
  state). The network follows in pieces, with its post and trips kept together (`stateSteps`, `networkSteps`).
  On a first build that reaches `BUSY_MS` by the station step, the worker sends `trackAhead`.
  The first build reads run tables and station complexes after the station step, just before drawing lines.
  A page with no world or no stations draws it until the first full state replaces it.
  Previews and eligible edits can go between tasks. Any other message, or a full state sent when fetched ground or streets reprice the
  blueprint, runs what is left first (for that state, begun again on the new model; a held one stays held), so nothing
  else sees the model ahead of its state and an edit's answer comes with the first world holding it (the page splits a
  paid edit's charge by it). **Every message kind has its answer to a waiting follow-up** [T-4272, T-4281]: the page's
  money figures (income, points, region shares, a charge's split) and the clock pass it; demand's riders and transfers,
  the page's new hour (`epoch`, whose trips follow that state), and every question but the previews' and the delete
  question's (a panel's figures, a quote: the page reads them against the world it holds), wait, in order, until no
  follow-up waits (`keepUntilState`; a question from a game no
  longer in hand is answered empty, riders are dropped); trips from a timer (the boarding account's last step, the
  next hour) go after its state (`whenNoneWaits`); a held follow-up keeps its own passes and the rest end it; anything
  else runs it first, as above (a state sent from outside, an edit past the hold limit below, a question that is
  no pass under a hold). Each edit's answer names the blocks run
  whole since the edit before it and what ran each (`ms["forced:…"]`). **An edit goes ahead** [T-3803]: one of
  the main path that changes no service, coming before or between the pieces of a follow-up that
  builds the network (`goesAhead`, `standAside`). An edit in that follow-up still waiting for a world
  holding it (its answer, or the page's split of an early answer's money) gets the rows built so far,
  or new ones, as a rows state and then its answer; the rest of the follow-up joins the new edit's
  (one state for both, not held), or goes on its own when the new edit makes none. So in a run of quick
  clicks the redrawn network, new trips and autosave wait for a pause [T-7575], up to a limit
  (`holdLimitMs`): an edit half a game hour or more after the follow-up's first edit (30 s at 1x, 7.5 s at 4x) runs it
  whole first, since the page holds trips only for this game hour and the next. A clock paused or slower than 1x counts
  as 1x, so the edits held stay few. The network cache
  is written only at the end of a build, so one dropped part way leaves it as the last finished build
  did. The track tool's blueprint segment that changes no line for demand asks `early`: it is
  answered before its state, the tool asks the next ghost from the answer's node, and the ghost
  just placed is drawn as the stand-in for the new blueprint until the next network is set
  (`Renderer.keepPreviewAsPlaced`). Its follow-up starts as soon as that ghost is answered (or after
  `EARLY_WAIT_MS`, 30 ms, when none comes; T-4463 removed T-2404's 220 ms pointer-rest hold, since follow-ups build in
  pieces a later edit goes ahead of). The client takes the state after the next paint (`ghostFirst`). **A stop click's rows go
  first** [T-2766]: the line tool's stop clicks ask `rows`; the worker applies the edit, posts a state
  of the rows alone (`rows`: world and money, no network, no trips; the renderer keeps its network)
  and then answers, so a refusal for money comes at its click. The rows go a task after the edit through the message
  queue, so queued clicks share one rows state and each gets an answer after it [T-4114]. While train work is owed, a
  rows state reads only the lines edits changed [T-7575]: the lines that work moved keep their last whole rows until the
  next full state reads them. Consecutive plain stop
  clicks waiting on the same line in the same game with the same automatic speed setting go to the sim together.
  It places them in one undo step, skips a group that cancels out, or asks the worker to retry each click in order
  [T-6426]. A click already being placed cannot join a group. Its
  network, trips and boarding follow at once in pieces (T-4463 removed T-2766's 500 ms stop-click hold).
  Panel stop edits answer from the rows of the first network build before its drawing steps. Crossover
  finalization waits in queue order while the follow-up finishes in pieces, so a later undo cannot pass it.
  **Every edit's word goes first of all** [T-4145, T-4114]: right after an edit is applied, before anything else it
  sends, the worker posts `applied` (workers/clockWord.ts, one file per kind of edit: a line's new edges, edges and
  stations hidden or with a new look, station boxes, colours, the charge). The page shows edits ahead of the network
  from one list (game/pending.ts). **One path** [T-4170]: an edit's entry is made in one place, as it is sent
  (`pendingSent`, which every edit passes once), so no edit has two. Its guess is read from the op there
  (game/editGuess.ts, one part per kind of edit as the word has; an undo's from the network before the edit it takes
  back), joined with what the caller drew at the click with `ahead()` (only what the op cannot say: the station tool's
  ghost, a drag's preview, a price the panel quoted). The worker's word arms the entry and replaces the parts it
  supplies. When the word says no network follows, as for a service edit, the map part is done. A refusal drops
  the entry in the same frame. Each entry keeps the draw anchor of its positions and shifts them to the current
  anchor before drawing or merging new parts [T-6773].
  An undo is not drawn ahead across a move of
  the draw anchor, nor after an edit an undo would not take back whole (a construct, a new line or copy: the word says
  `noUndo`). **Money at the click** [T-4181]: a price is shown only when it is the charge exactly (a worker quote for
  the world drawn, with no other edit out: Construct all, line and piece from their quotes, Rebuild, upgrades and
  passages from the panel's), else the cash moves with the word's charge (0 for a free edit); an edit the cash cannot
  pay shows nothing. Without a quote, the track estimate can suppress a likely refusal on the map but never changes the cash. **The worker numbers edits and outside changes** [T-6766].
  Each state keeps the number at the start of its row read, even if more changes happen before it goes out.
  Through that number, the network clears each entry's map part, rows clear its panel part and money clears its cost.
  **The map the tools click on is patched right after each edit** [T-4214 stage C]: with an edit's word the worker
  sends the records the edits since its last state read touched (`peek_touched`), read as that state will read them:
  edge and node rows, each live edge's points and the ids gone, and any other node whose flags, upgrade upkeep or complex
  they moved (`peek_flag_nodes`) or whose shown name they moved (T-4271) (workers/clockPatch.ts; a few ms, at most
  `PATCH_MAX` 2,000 records). When those flagged nodes don't fit, or a water mask landed since the last state (every
  node's flags count as moved), only the touched records go: an untouched station may show its old upkeep or complex until the state. Each patch lives on its waiting entry in game/pending.ts. In map/clickMap.ts, `clickWorld`
  starts with the last state's rows and applies the patches newer than those rows in change order. It reuses
  that view until the state or waiting rows change. `clickNet` takes points and their snap grid from the same
  entries over the drawn network, whose strokes, stations and marks stay as drawn. Rows and points stop using
  a patch independently as each catches up to its number. The panels, layers and money follow `world`, which
  waits for the state so they run only once per edit.
  The patch compares the fields it sends against the page for each line noted since the
  last read, consulting line stamps only when services are owed and a line has return stops.
  A line whose path the edits moved with its stops as they were (a station on its track,
  track it runs over gone) comes with its paths, laid on its row so the edges say what runs on them [T-4214 stage A].
  None is sent when a line is new, gone, starts or stops running or stops elsewhere, for a service edit or a rename, when
  everything was touched (a load), past the cap, or with the draw anchor moving. Ground that lands outside an edit (a
  road tile, a terrain block, a water mask) and re-prices an edge a patch laid since the last state posted sends the
  patch again with those edges, with the station names' message ("outside"), so the patches and the state after them
  agree [T-4506] (clockPatch.ts `patchOutside`). Each state read makes the same test first, since a road tile prices
  track as it lands while its burst's patch waits for the burst's end [T-4534]; since the last state posted, not the
  last read, as a read whose state was dropped for an edit between its pieces leaves the page its patches [T-4363].
  A station or delete clicked on the map, a platform side change and a blueprint level change can answer with the patch.
  Paid edits need rail records for the money split. The panel gets the station picture or the picked levels and the undo
  controls with the patch. A patch touching any station in the open picture, including undo or redo, brings a new
  picture. The inspector keeps the latest picture from a patch or query until it closes. Replies for a closed inspector
  expire with it. The blueprint price waits for a pause after the state arrives [T-7738].
  **Blueprint track, stations, track deletes, line deletes and line copies are applied from what they touch** [T-4272, T-6559, T-6567, T-7238]. Each click is applied and checked where it lands (the edit, its geometry, crossings and platforms), charged no
  construction (it builds nothing: a split's or a join's re-pricing is no purchase) and never refused for money; it goes
  on the undo history and is answered at once (`commit_local`). Services follow the answer. When nothing running trains
  read changed, trips and boarding stay as they were; the undo and redo of such an edit are answered the same way
  (`step_local`) [T-6560], never joined by a click. Track under a running line's end platform counts even in
  blueprint because the train must stand on built track. Rail stop and route edits can owe services the same way. A copy includes the badge and schedule defaults in the line edit. Its word and panel rows can go before its services, without forcing a map patch for the new line.
  When train work can move running trains, only a follow-up with a stop click posts the network without trips first
  [T-6462, T-6675]. Station and delete clicks show their map patches and wait for train work before the full update.
  Patches and rows share each owed line's stored stop service for that click. The stop list, directions, loop and path reflect
  the edit. Stop times stay blank while the old trains and round trip remain visible. Only a state with trips requires
  services to be ready (`?patch=check`). The follow-up works them out in four pieces
  (`settle_owed_step`: the weekdays' services rebuilt, their weekend copy, the settle and placing, the timing), so a click
  can come between them [T-4442], with the run keeping the pre-run line pointers, moves and flat rate tables and reading old
  trains at the end only for lines that changed [T-7316] (every field of `Network` and `Service` is named as kept for them
  or not, in `line_tables` and `line_state`, or the crate doesn't build [T-7343]); then the
  trains the services need bought whatever the cash, which may go below zero as a loan payment
  can (Anita 11-25), with any the running lines lacked before the click (the click raises no fleet), booked by the
  lines whose trains rose and told to the page for its notice (`trainsBought`); then the drawn lines they moved are
  dropped and the boarding account's lines they moved stepped before the final state and trips (`StateAsk.board`). Any
  other edit, any other undo or redo, a trial with services and a reload for the water work them out first in the track model
  (`TrackApi::pay_owed`), a save does, and autosave waits for them and for the cars so bought to be booked
  (`owed_left`), and for a quiet moment (1.5 s with no edit, nothing waiting; 3 minutes after the game first went unsaved
  it goes anyway; a paid edit's save waits for it too; never while a panic's rebuild runs, T-4457). Clicks are owed together, those that can move a running line's trains too (Anita 11-27): one that comes
  before the work of those before it ends joins it, and the work begins again over all of them (after the settle, with
  every line's rates, trains and departures put back as before the run, `put_back_run`; where that settle
  dropped the weekend service it began from, the work is finished before the click instead), so a quick run is worked
  out as the whole path's one edit making all of it, with its trains noted and bought once. Lie: on shared track a settle depends on where it starts, so a line
  there can end a train up or down from the same clicks made slowly. The run's first click's undo puts back exactly
  what was there before the run once its later clicks are undone, unless a line they did not move moved since; a later
  click's undo settles as an edit does. **A click undone before its train work ends leaves the run** [T-7966], which begins
  again with one click fewer; with none left it puts the rates back and settles nothing. Its redo is the click again
  (`take_back_local`, `redo_click`). A click that sets a line's service, and a run whose weekend service was dropped, are worked out first.
  A stop click, an undo or a redo also calls off the settle of the work before it, once (`signForEdit` in
  `workers/stopSign.ts`), with the rates put back in the same call. The run captures pre-apply line pointers, moves and flat rate tables before its
  first click (`Owed::snap`), so deleting or setting a line settles identically to the whole path while its undo stays whole [T-6567, T-7316];
  one that sets schedules or weekend rows still goes the whole way at the click, unrefused too. The patch leaves out a
  line whose owed services could say otherwise of it (mended, planned or running, its return run's
  stops); a line an edit breaks runs nothing from the click, its row, junction moves and track in use included
  (`svc_any`, `capacity::line_active_rail`). The client's rows the worker's changes are posted against are never patched. **Clicks wait for the
  map** [T-4214]: a click on the map with a tool (a tap, the touch bar's confirm) made while an edit sent before it is not
  yet in the map the tools pick on waits, the tool's tag showing the spinner after 0.3 s, and is carried out at the same
  map spot once every such edit's patch is laid on or its network set (game/pending.ts
  `editsOut`, map/toolWait.ts). The wait is read from the same entries, including edits with no drawing.
  Waiting clicks go in order, each after the edits the one before sent. Edits from panels, drags and keys also
  hold up clicks, though they never wait themselves. A click counts from the moment
  it is made until its tool has sent (a delete's question). A refusal, a word saying no network follows or an
  abandoned network build ends the wait for that edit. If the model cannot recover, all waiting clicks are dropped.
  **A track run's next segment never waits** [T-4214 stage D]: it is sent at its
  own click from the end of the one before, named by that edit (`RouteEnd` "endOf"), which the worker reads at the apply
  as the node that edit's route ended at (workers/clockRunEnds.ts; edits apply in arrival order); a segment from the end
  of an edit refused or never applied is refused with nothing to say, and the page draws the run on from the refused
  segment's start. A click (a tap, the touch bar's confirm) on the run's own track the map lacks yet (a segment still
  unanswered) waits as any other [T-4311] (`Tools.ownTrackOut`). An undo or redo the run did not
  send (Backspace's is its own) ends the run at its send, since it may take away the node the run goes on from, and so
  does a panic's rebuild (game/pending.ts `breakRun`). Stop clicks never count. A tool switch the player makes
  meanwhile (the toolbar, its keys, a panel's tool button, leaving a tool) waits its turn behind the waiting clicks, as
  do Enter, the touch bar's stop ending a run and a station kind pick, so each click goes with the tool and station kind
  it was made with (game/ui.ts `inClickOrder`). A waiting click is dropped when its spot has left the
  screen, on Escape or a load. Undo and redo wait for it as
  for stop clicks. Every edit carries the game stamp, so one made before a load or a restart is refused. **A station is
  sent at its click** [T-4214 stage A]: with no name and a ticket, its name (the page's lookup, after the next paint) as
  "stationName" once found; the worker gives it to the station edit if that is still queued, else names the stations
  that edit placed outside the undo history, in the state its follow-up sends (workers/clockNames.ts). The tools' map
  takes that name immediately in a patch of the nodes touched since the last read. This keeps complex names current
  without rebuilding lines or rails ahead of the next click [T-6675]. Undo and redo
  wait for names still being looked up. The station tool's check and the delete question's trial of a removal leave
  the services as they are (`trial_light`), and the removal's trial goes ahead of a follow-up as previews do.
  **Drawing and picking share the pending edits** [T-4214 stage E, T-6781]. Each edit keeps its patch in
  game/pending.ts. Outside changes such as re-pricing have their own entries. At the drawn anchor, later patches
  replace earlier ones by edge id. The tools use their points and rails. The map hides removed edges and draws new
  or reshaped track from the patch's own points, row and rails. Lines on reshaped track wait for the network.
  Where the points match, the word restyles the drawn track and its lines together. A station's ghost box gives
  way to the box on the patched node (map/stationTool.ts `placedBox`). The renderer draws the list (map/lineAhead.ts): a line drawn ahead on its own segments it keeps and
  the track's in its colour on the edges it gained, its network strokes off by a per-line texture; edges off by a
  per-edge texture, or redrawn with their new look; station boxes by a second draw of the station shader; a deleted
  line's colour transparent (a new line's colour drawn opaque past the network's ones). **Pieces** [T-4148]: a track type
  change or a rebuild gives an edge the new type's flags (`kind`); one way gives it a way (`oneWay`) and the one-way
  chevrons are drawn again without those on the edges it names, with the new ones laid on the strokes of those it sets; a
  switched off station is drawn from its flags changed. A guess sent waits for its
  answer however long its ground takes. Only an unsent guess expires after 15 s. Drawing a rail line's changed
  path ahead of the calculated network (both at a stop click and from the worker's word) is off behind `LINE_PATH_AHEAD`
  (`map/lineAhead.ts`, T-6075), so stop clicks and stop removals wait for the calculated network; `editPath` (a dry run
  of the very edit a click under the pointer would send, asked while the pointer is there [T-7781], and for a station again
  behind each click, since the worker answers in message order [T-4147, T-4097]) feeds the hover tag's reversal, refusal and
  warning and the ghost band over the path. The line panel's Delete
  line still hides the line at the click (`edges: null`). For a stop click the network follows in pieces, ahead of train work that can
  move running trains. A click arriving between pieces goes ahead and shares the final state and trips [T-4463, T-6462].
  While a stop click is unanswered, the client holds reads other than the line tool's
  (`STOP_READS`) and releases them as soon as it is answered. The clicked marker is drawn
  in its new tier at the click (`StopMarkers.guessClick`, settled when the edit is answered) and a rows world
  rebuilds no demand layers (`worldIsRows`) [T-3159]. **A name edit's rows go first too** (`nameOnly`: a station,
  complex or line renamed, a station bound): rows, then the answer, then a state at once, unheld, with no trips and
  the renderer's network left as it is (a train count's kind, the schematic's graph sent again for its names), since
  the network drawn has no names and no train's run changed [T-3793, T-3803]. Line colours and badges follow the same
  rule. The diagram takes the new line rows. The worker and page both apply colours from edit words to the last posted
  network, including the changed colours on undo and redo.
  The clicks wait in the page in order (`queueStopEdit` in
  game/world.ts), each holding its line and game stamp from the click; a plain click goes at once by station
  (`toggleStop`, `sendStopEdit`: the worker takes the station out when it is a stop, else puts it in where
  `TrackApi::add_stop` fits it), still counted with the queue so what waits for clicks waits for it [T-4114]: stop editing ending sends them all (the busy
  tag says "Saving stops" meanwhile) and only a game loaded since drops one, on the page or, for one sent before the
  page heard of the load, in the worker (T-3734); an undo or redo, a save, leaving the game
  and a reload wait for them (closing the tab does not: Anita, 2026-11-18) [T-3731]. The line panel's own
  stop edits (a row's remove, a dot click, Add, Shift-click end) join the same queue, each naming its
  stops by station and visit and resolving them against the list the one before left [T-3732]. A state carries only the edges,
  nodes and lines that differ from the last one posted, with the ids in order when they changed
  (`delta`, T-1029); the client rebuilds the full lists from its last ones before anything reads it.
  `toWorld` keeps each record's view (station, line, line figures, edge, node) the same object while its row is (a row
  posted again whole that equals the one held keeps the held object), so the page reads what an edit changed off identity:
  `game/worldDiff.ts` `worldDiff` gives the records that differ between any two worlds. Each world the page builds notes
  the edges and nodes its states' deltas named (and the edges whose lines changed); between a world and one built from it
  within 32 states, the diff looks up only those ids, and between any other two it walks both lists. A per-line reader
  redoes only the lines the diff `reading` names (lines whose row or figures changed, and lines stopping at a station that
  changed: `PerLine`, or `lineGeo`'s kept geos); `PerRecord` keeps a value per record while its inputs are the same
  objects. A reader of `world` that works per record or patches a total goes through these and checks against a whole
  build under `?patch=check` [T-4150]. `toWorld` lays a world's stations and nodes on the last kept world's by the node
  ids its rows changed, and the tools' click world (`clickMap.ts`) is noted as built from its state's world with the
  patches' ids (`noteSide`), so its diff and grids go by those ids too. The demand layers keep each line's numbers per
  demand view, and the trains' fill per line table row from the last layers where its line's numbers and samples'
  stretches are the same; only the changed rows are written to the GPU [T-4284].
  The money record goes with each state and "money" message the same way: its non-ledger fields as changes from the last
  one posted (`moneyPatch`, `workers/valuePatch.ts`: key by key, entry by entry; a patch made against a record the page
  does not hold asks for a whole state) [T-3803], and the network and per-region day/hour ledgers alongside them as
  keyed changes (`put` / `drop` by day or hour) from `workers/ledgerStore.ts` (whole lists only on the first post, load,
  or whole-state recovery), so hourly and edit posts send only the ledger entries written, folded or dropped since the
  last post [T-7129]. The waiting rooms and car parks are placed again only for the complexes whose stations, the
  segments in the grid cells their search read, the station buildings, or a room or lot placed before them near their
  tries changed (`map/facilityPlace.ts` `FacilityCache`, in the network cache) [T-3803].
  The worker itself reads from the track model only the rows an edit changed: it keeps the last
  rows, the track model lists the lines whose service or net was touched and the stations whose name
  was set since the last read, and a station's name is kept by node (`stateRows.ts`, T-1382). Edges and
  nodes are read (`edges_info_of`, `nodes_info_of`) only where an edit touched them (`take_touched`, which lists every
  record whose numbers an edit or the model's own working out moved: an edge's ends, a run of single track's ways and their
  ends), at the ends of track whose lines moved (a path entry, or a move on through a node, that came or went; a line that
  starts or stops counting, running, or running back), where a list the rows read whole changed (one way, joins, limits and
  the like), and in the regions those lie in: the world split into regions of at most 64 stations
  (`workers/regions.ts`, a quadtree that is a function of the station set). No other record is visited [T-4291]. A rows
  state with many regions dirty does those of the edit and the view first and leaves the rest for the next read. A noted
  line whose stamp (everything the worker reads of it) is unchanged is left off the list (T-4113).
  An interruptible full state stamps noted lines in slices before reading rows so a queued edit can go first.
  Peeks and the read reuse those stamps and drawn rows while the kept money's generation and the noted list
  still match, finishing any lines left [T-6760]. A load and a water mask
  that moves a price still look at every record; a terrain block or road tile names the edges it re-prices
  (`Network::priced`), and only those are read again [T-7737]. Each read goes in a numbered log of the ids whose rows
  changed or went (`workers/rowLog.ts`): the post sends the rows the reads since the page's last state changed, and the
  lists, the platforms' tracks and line counts (`platformLines.ts`), the line ends and each edge's drawn points kept beside
  the edges' list are patched by those ids; a whole read among them, or a state built before a later read, compares every
  row [T-4291]. The simulation gives each station its complex and distance group on its row, numbered
  by the lowest node id in each group [T-7310]. `Kept` retests near pairs for touched stations and groups
  them with the current links, shared stops and buildings. The page patches
  two `GroupIndex` maps from `worldDiff`, with `complexChanges` naming affected members for labels and achievements.
  The demand snapshot keeps consecutive numbers. A line's drawn runs are sampled again only where the
  model says they lie anywhere new on the track (`take_moved_lines`: their entries, offsets or length
  moved, or an edge under either run was touched); a settle's new timing, or a rebuild onto the same track, keeps
  them, ways back included. Where a run (its own way back too) moved only in a stretch (`take_moved_spans`: the entries from the first unlike one to the
  last before the alike end, the edges an edit touched counted unlike), only the samples and bends there are taken
  again (`run_samples`, including both adjoining bend intervals) and the rest kept, after the stretch moved along the track by the
  run's length change (a few mm for a station on its track); a run is sampled whole once those changes add up
  past 5 cm (`DRIFT_MAX_M`), when the count of samples changes, or with no stretch known [T-4281, T-4149]. Each rail line's drawn rows (`line_polylines`) are kept per line in the worker and read again only for the lines whose row changed in the reads since. That includes every noted line whose rows moved, because a line's stamp hashes them; a line the sim does not note is caught only by the dev sweep's compare. Both whole and incremental reads reuse the drawn rows just stamped for the lines they need [T-6750, T-6596]. The dev invariant sweep compares them with a fresh read [T-5853]. Each state names what it holds that the last one posted did not (`ClockState.touched`: the rows
  changed or gone, the lines whose run samples or bends differ from the last network's, compared only for
  the lines sampled again, and those whose phase tables differ from the last posted, T-4280), the one list a
  reader patches by (T-4149). The
  run profiles' phase tables are kept per line the same way and laid end to end only when a line's
  differ; what the track model prices (the cost sums, the construct-all quote) asks the water mask
  once for a node while the node and the mask stay as they are (T-1540). The money and the lists a state reads whole
  (upkeep, the cost sums, fleet needs, each line's upkeep share, the station upgrades' upkeep, the junction
  conflicts, crossings, busy stations, `profile_meta` and the 15 flag lists) are kept per record in the track model
  (`wasm/kept.rs`): a record's old part comes off and its new one goes on, summed exactly (steps of 2^-64), so a
  fresh build gives the same bits and the old float sums agree to a part in 1e9. Player edits charge from these kept
  sums (subtracting in the exact `i128` totals before converting to float), rather than re-summing the whole network
  before and after each edit [T-7738]. Parts move for the records an edit names (applied edits, the ends of
  their edges, re-priced edges, the lines the service noted) and the
  passages and buildings (set outside an edit). A station with platform faces follows nearby track before and after
  the edit, changed spread pushes and both its old and current spread groups. Built stations with held sides and
  their partners need fresh prices after any edge or node change because planned curves can reach farther.
  Fleet needs follow service notes and changes to line money. A load, a reload or a water mask
  change builds everything whole. Each state's
  first read also compares every line's money key and the passages and buildings, a net for a namer missing. The worker patches its flag lists from the
  model's log of records whose flags moved (`take_flag_changes`). The track limits, markers, full track and turn limits
  are still worked out whole when requested, at most once per change. `?patch=check` compares all of it, as the reads between states read it,
  with a whole build (`kept_check`), and reports anything that net caught [T-4299]. The construct-all quote and
  a planned line's price each run a trial construction, so they are no part of a state: the Build
  tab and the line panel ask for them (T-1171).
- **Staying in step with the basemap** [T-075; notes/T-015.md, notes/T-075.md]: an empty MapLibre
  custom layer hands over the camera matrix on every frame MapLibre draws, and the overlay is drawn
  right there with the same matrix; our own frame loop drives the overlay only for the clock and
  skips duplicate draws when MapLibre has a frame queued.
- **Flat map or globe** [T-033; [ui-map.md](ui-map.md) "Globe"]: the camera handed over is
  `map/gl.ts` `Camera`, from the custom layer's `defaultProjectionData`: the flat map's matrix
  (Mercator 0..1 to clip space) and, while MapLibre draws its globe (out to zoom 12), the globe's
  matrix (unit sphere to clip space), the horizon's plane and how far the view has blended to flat.
  Every vertex shader of ours (the renderer's, the crossing marks', the transfer bubbles', the demand
  canvas's and the shade's) places points with `project()` (`PROJECT_GLSL`): on the flat map
  exactly `u_matrix * p`, on the globe MapLibre's own sphere, horizon depth and blend (its
  `_projection_globe.vertex.glsl`), computed from the anchor's Mercator position plus the local
  offset in float32, which holds to a few metres where the globe is drawn (zoom 12 and out; closer in
  it is the flat map with its centimetre precision). The CPU twin is `mercToCss`, behind
  `overlay.toScreen`, the one call from local units to screen px; a point behind the horizon comes out
  NaN. Screen-space sizes and directions come from projecting two points, so they hold on the
  sphere; sizes in px per metre (`pxPerUnitAt`, a train's length) keep the flat map's scale.
- **Time on the GPU** [notes/T-018.md, notes/T-040.md]: keyframe times are relative to a render
  epoch at the start of the current game hour, so the float32 time stays under 3600 s and positions
  within about 2 cm. When the hour turns the clock worker lists the next hour's trips relative to
  the new epoch (computed in float64), those that ended up to 20 minutes before it included (a late train
  is still drawn), and only that buffer is re-uploaded.

### Frame loop and the draw caches

- **Frame loop** [T-073, T-084, T-097]: frames only while the clock runs; 10 fps while the window is
  visible but unfocused; nothing while hidden or paused; none while no trips run
  this hour (the clock wakes once a game minute instead). Otherwise the overlay draws on MapLibre's
  frames and once after a change to what is drawn. [T-1640] While the camera is still, the clock's
  frames come only as often as something visible moves half a pixel (`renderer.stillWaitMs`): trains
  from TRAINS_ZOOM, at 100 m/s of game time at the view's latitude (full rate at every speed from
  zoom 10); then each other layer drawn from game time (`GameTimeLayer`, T-6165) gives its own wait
  from what its last draw showed: platform crowds, in steps of 5 game seconds; riders walking
  between platforms, the hour's fastest walker; otherwise one draw a second, which keeps the hour's
  trips and staged states current. The game minute turns on its
  own timer meanwhile, and a MapLibre frame, `invalidate` or a display change plans the next frame
  again (`Overlay.replan`), so zooming in to the trains, selection, hover and edits draw at once.
  The camera moving, the complex map's snapshot and the 10 fps unfocused rate are unchanged.
  The demand views have a canvas of their own over
  it, drawn only on MapLibre's frames and after their data changes, never by the clock; bubbles and
  a selection's far end are summed in their own worker (`workers/commuters.worker.ts`).
- **The stroke cache** [T-1638; `map/strokeCache.ts`, notes/T-1618.md]: everything the renderer
  draws before the stations (car parks, bus lines, the track and line strokes, highlight and
  crossing marks) is drawn into an offscreen target with the canvas's own MSAA and stencil, resolved
  into a texture, and copied onto the canvas each frame with the strokes' premultiplied blend; the
  stations, crowds, bubbles and trains draw over it every frame as before, and so do the track tool's ghost, its marks and
  a placed segment's stand-in (T-4136: a ghost that follows the pointer never redraws the network). The track through the
  station boxes is a second texture, copied through the stencil where it was drawn. Both are drawn
  again only when the key changes: the camera (matrices, zoom, pixel ratio, canvas size), the
  selected line and edge, the hovered line and edge, the colour view (height, speed), line width,
  dimming, crossing marks, the shade, the bus lines, and any GL upload or deletion made outside the
  per-frame passes (counted on the context: a network, highlight, demand view or traffic view change;
  not the ghost's). The complex map's snapshot has a cache of its own, whose buffers are freed when it closes.
  **The picture is used only if the graphics card made it whole** [T-7650]: its buffers are checked when made (a new
  canvas size, a new context). If they fail, it is made without antialiasing; if that fails too, track and lines are
  drawn straight onto the canvas until the size changes. An error while drawing drops the picture, so the next frame draws it again.
- **Fewer stroke instances** [T-1639; `map/strokeLod.ts`, notes/T-1618.md]: below zoom 15 (plus log2
  of the pixel ratio) the network's track and line strokes are drawn from a simplified copy per
  whole zoom band: each run of joined segments of one line or track, edge, level, flags, stretch
  and speed (within 10 km/h) is cut to the Douglas-Peucker points at 0.25 device px of the band's
  top zoom, each merged segment carrying its first segment's values (the demand widths and traffic
  marks gathered by that index). A copy is made after the first draw that needs it, in 8 ms slices
  between frames once the runs' significance is worked out (likewise in slices), one band at a time;
  the full set supplies the strokes until then. Copies are dropped with the network (T-2403).
  From zoom 7, even the first draw uses only chunks whose box may show (all four corners not off one side
  of the view, 48 CSS px out), in order, so which line is drawn over which stays the same. A copy has
  its own boxes. The first draw that needs the full set's boxes builds them, reusing unchanged chunks
  before the first edit [T-8206].
  Chunks are 16 instances in boxes of 8 boxes, level on level; a box wholly in the view is drawn
  without testing what is in it, and below zoom 12 the testing stops at boxes of 128 instances
  (zoom 10-12) or 1024 (below 10), since each test costs more in the globe's projection.
  [T-1644] When at most 40,000 instances show, they are gathered into one small buffer set
  (`map/strokeGather.ts`, from the arrays the strokes were made from) and each pass is one draw;
  drawing them range by range rebinds ten attribute buffers per range per pass, hundreds of ranges
  at zoom 15, which cost more than the strokes. More are drawn by ranges, gaps under 512 instances
  drawn through. The gathered blueprint strokes are also kept in a set of their own, so the round that draws
  blueprints over built track sends only those.
  **Track and lines in view are always painted** [T-7650; `map/strokeCheck.ts`]: on some computers the copies and the
  gathered buffer come out empty, with no error. A network of at most 3,000 track and line segments (`WHOLE_MAX`) is
  drawn from its own buffers at every zoom and makes neither. For a bigger one each redraw of the map asks the graphics
  card (an occlusion query each) whether the track and the lines it drew from the second buffers painted anything. One that
  painted nothing is drawn again, once, from the network's own buffers, if the view is still the same; if that paints, it
  keeps to those in that view (zoom and centre). Once a second view fails, both use only those until the page closes, and the second
  buffers are freed. A paused map stays awake for an answer for a second at most.
- **Culled stations, bridges and trains** [T-1763; `map/stationCull.ts`, `map/trainCull.ts`, notes/T-1763.md]:
  stations keep their canonical buffers and are indexed in 16-bit Hilbert order into 16-station `ChunkBoxes`
  (reusing `strokeLod.ts`'s `visibleRanges`, stopping at 128-station boxes below zoom 11). Up to 4,096 visible
  stations (capped at 75% of the network), their platform rectangles, bridges, connectors and wedges are gathered
  in ascending canonical order into small `DYNAMIC_DRAW` VAOs (`StationGather`, `PlatGather`, `BridgeGather`)
  with 0-byte static uploads while the camera is still; Pass 1 gathers only `selectedDrawn()` and selected pairs,
  and `stationAt()` queries the same index on both flat and globe cameras. Trains test only shown lines with trips,
  then the 16-sample blocks under running trains on those lines (the line box suffices for up to two blocks).
  Each answer lasts until the camera or network changes. Up to 2,048 active visible trips (75% cap) are packed
  into `TrainGather` with a per-frame `maxCars` vertex count and a 1-instance selected-train VAO.
  Stations, trains, track, lines and the beside band share one visibility test [T-7817]. A box is out only
  when its centre plus its full reach falls outside a single padded view edge or beyond the horizon.
  The edges blend flat and globe positions as the shader does. The horizon applies only on the full globe.
  On the sphere the reach uses the latitude nearest the equator in the box, since a projected edge can
  bow into view between two hidden corners.
- **While the camera moves** [T-1207; `map/moving.ts`]: work done for each MapLibre frame that need
  not be runs at most every 100 ms (`MOVING_PLACE_MS`) and in full on the frame after the move ends:
  the DOM placers (station names, capacity tags, attraction marks), whose marks
  move as one with a flat pan in between (capacity tags and attraction marks instead follow their
  resources one by one every frame, station names too for any camera change but a flat pan,
  T-1614, T-1657, T-1621; zone loading bars are placed on every move, so they hold their spot through a zoom, T-1804); the platform crowds; the station sounds and faces sample
  half as often; the Lines tab's live counts wait.
  Intercity bubbles [T-7817] rebuild on input changes, a zoom change of 1/50 level, a change
  of zoom band or rounded tenth, and at move end. The rounded tenth controls dot spacing.
  Names keep their pixel offsets between placements. They settle on input or font changes,
  resize, a change of band or rounded tenth, a quarter-view pan, and at move end.
  Station and intercity names share up to 4,096 measured widths for the current font.
- **A hidden page** [T-826; notes/T-826.md]: the browser stops animation frames and slows the main
  thread's timers to once a second (once a minute after five hidden minutes); worker timers run on
  at nearly full rate. With "Run in background" off (the default) the clock freezes while hidden, so
  the game pauses. With it on the clock runs on: it is anchored to wall time, the clock worker
  settles money and autosaves on its own timers from the last clock message, and what the main
  thread moves with frames (the shown minute and day, the render epoch with its trips and boarding
  hour, and the demand level effects that follow the minute) catches up at the first frame back.
  Hours that pass hidden pay their fares evenly within the hour (no boarding hour was worked out for
  them), with the same whole-hour totals. Station faces and sounds stop while hidden either way.
- **Editing while paused** [T-3427; `workers/demandClient.ts` `pauseHolds`]: with "Recalculate trips while
  paused" off (Settings, on by default) and the game paused, the clock worker's network snapshots stop at the
  demand client, the newest kept; edits still apply, draw and cost as usual. Pressing play (or turning the
  setting back on) sends the newest one, so one solve covers every edit made meanwhile. A game's own load and a
  network demand reads the same as the one in hand are never held. Meanwhile the shown figures are from before
  the edits: edited lines keep their pending label, the status tag says "Trips recalculate when you unpause"
  with no bar, and the edit note's profit estimate (`game/profitEstimate.ts`) still shows. A save made then
  holds the edits; its demand cache is the older network's, so loading it solves afresh.

### Workers

- **Simulation and demand**: Rust compiled to WebAssembly in Web Workers: one clock worker (track
  model, lines, money, the boarding account, autosave) and a pool of demand workers. The crate
  builds two WASM modules, the clock worker's and the demand workers', so each downloads only its
  own; the main thread loads neither. Both at opt-level 3 (the pair loop is the recompute;
  notes/T-051.md) and with 128-bit WASM SIMD (`+simd128`, set for the wasm target in
  `sim/.cargo/config.toml`, so both wasm-pack builds take it; Chrome 91, Firefox 89, Safari 16.4
  and later; T-036). Flat typed arrays, transferable between threads without copying. For the lines' places (`map/linePlace.ts`) the clock
  worker starts one more worker on its module after each change of lines' rows, which lays out where every line is
  drawn and is then ended, giving its memory back (`workers/linePlaces.ts`, T-7373). Until that layout is in, a changed
  line keeps its old place wherever it runs on its old track, and slides from there over new track (`keepPlaces` in
  `workers/railPolylines.ts`). Once it is told how wide Traffic
  draws each line (`trafficWidths`), one layout gives each point a second place, Traffic's: the same bundles and
  orders, with slots as wide as the lines. Only the bundled places are stored. The app fades them out on the whole map
  at once as 4 m grows from 5.3 to 7 px on screen (`placesClosed` in `map/rendererParts.ts`), and closer in every line is
  drawn on its own track. The page sends the widths (`map/trafficHold.ts`). The runtime check for drawn gaps leaves the
  lines' joins until the layout of their rows is in or has failed (`placesFinal`).
- **Previews** [T-1039, `ClockClient.preview`]: the clock worker works out one preview (a ghost) at
  a time; a newer request replaces one waiting on the main thread and marks the one in flight
  unwanted (`previewStale`, outside the worker's queue), which is answered at once if it has not
  started or is waiting for water masks; the end of a run (Esc, another tool) and of a drag drop both.
  While trips calculate, the clock worker rests between previews for twice the preview time
  (50–250 ms, T-4142). Street and real network snaps keep only the usual 16 ms between starts
  when the ghost needs the answer to move.
  The router worker's route search and fit stop at their next look (every 20,000 states, every 25 ms)
  when a newer route is asked or the pointer leaves real track.
- **Edits never queue behind polling** [T-3801, `ClockClient.query`]: the clock worker answers its messages one at
  a time, in order, so an edit waits behind every read sent before it and behind whatever the worker does on its own
  clock. A read a panel asks again as the clock, the network or the riders change (`POLL_READS`; anything new that
  asks on a timer or on every world joins it) waits on the page: one such repeat is in the worker at
  a time, and after each answer the next waits twice the worker's own time for it (at most 3 s), so repeats take at
  most a third of the worker. A panel's first ask since it opened or changed target (`fresh`, `useFirstAsk`, T-5631)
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
  about 0.2 s on the biggest saves (the 2,647-station save in notes/T-3801.md), or split so edits can come between
  its parts. The hour turning sends only what is new, the next hour's slice, its trips and its boarding hour a task
  each, and never works out the boarding account there: an account out of date goes on in its steps (T-3804). A
  `today` answer while the clock runs costs what the clock passed since the last: each line's past day is kept and moved
  along by the departures passed, and each line's fares by the hour, read whole only for a line whose accounts or
  service changed, at its local midnight or while its opening is within a day (sim boarding/day.rs, T-4281). Known to
  miss it there: one boarding step of three big lines (up to 0.3 s), and for a message that is neither an edit nor a
  question the rest of an edit's full state (edits come between its pieces, T-3803; questions wait for it, T-4281).
- **The demand pool** [T-149, T-173, `workers/demandClient.ts`][T-381]: 3 solving workers on 12 or more
  logical threads, 2 on 6 to 11, 1 on fewer; then a phone or tablet (by its user agent), or a device
  of 4 GB or less, gets 1 (T-2794 adds the same check's lean ways: pixel ratio at most 2, coarse outlines held only near the view; notes/T-2794.md; T-2802: the WASM memories grow 8 MB at a time, not 32, notes/T-2802.md; a phone or tablet by user agent, not a 4 GB desktop, also has no demand cache; no device opens market packs (trips between zones) while "Calculate intercity trips" is off, which is its default on a phone or tablet only, T-2833, T-2838, T-3630; a device reporting 4 GB or less gets a note at the bottom of the map, T-2839, `ui/RetryNote.tsx`) (`workers/deviceMemory.ts` `smallDevice`, T-2122: a phone's tab holds far
  less than the phone, an iPhone's killed near 2 GB), and unreported memory (desktop Firefox, Safari)
  at most 2; a big game may then drop some by memory [T-1205, below]. Such a small device runs no
  focus pool ([demand-runtime.md](demand-runtime.md) "The focus pool"). A count picked on Settings' Cores slider (T-3932: 1 to half the threads,
  at most 5, one per period) replaces that rule at the next load, the pool keeping the pick it started with until then;
  `?demandWorkers=N` overrides both. A 32-bit browser gets 1 whatever the setting, no focus pool (`addressLimited`, T-2867: a resizable ArrayBuffer's 4 GB maximum refused; its user agent cannot tell), and a declared WebAssembly memory maximum on the demand module (`demandMaxMemory`, `wasmInit.ts` `withMaxMemory`, T-2868: 1,024 MB for the solving worker and 384 MB for aux, stepping down by 128 MB to 256 MB if the address reservation fails, then unpatched) so 32-bit SpiderMonkey reserves contiguous space once instead of moving the memory on each grow. A worker that cannot get memory halves the solving workers, `memoryShort`, and the rest solve again; with one left it is replaced as after a panic (a game in a slot that runs out of memory opens again in a fresh page one step lighter, T-7765, ui-panels.md "A game that stops"). Plus one auxiliary worker with no periods
  that answers at once what needs no period's result (a city's cells, each bubble's commuters by
  mode). Each zone and the market opens in the workers that hold it, any of which may solve any period
  ([demand-runtime.md](demand-runtime.md)), and only the packs the game needs open: the viewed zone first (only above zoom 7.5, docs/zones.md, T-871), and every zone with a built station inside its footprint or
  within 4.5 km of it, since only those can put a rider on a line (`workers/cityReach.ts`); a zone
  viewed or on screen, or crossed by built track [T-1047], that no station reaches opens bare in the
  auxiliary worker alone [T-325, [demand-runtime.md](demand-runtime.md) "Bare zones"], the viewed zone of a new game from the start [T-351]. Solving
  workers also open the regional market once a market zone is viewed or reached or a station lies
  within its reach [T-396]. A solve waits until every pack it needs is open in
  its holders, so a published result never leaves out a constructed city; a pack that starts opening
  while a solve runs (a zone reached, a market, a zone at another level) leaves that solve's figures
  shown but its network waiting, and the next solve's final is the final [T-4055]. Each worker solves the
  network's clusters (populations and the lines they reach, sharing no rider) apart, and after an
  edit only those it touched [T-326, [demand-runtime.md](demand-runtime.md) "Clusters"]; within a
  cluster each city's layers solve on the stations within its reach, the market on the whole
  cluster [T-756, "Each population on its reach"]. Worker 0 first opens a
  small synthetic everyday layer (`warm.rs`) and the others get packs only once it is ready, so
  every worker opens on optimised code [T-173]. Service changes and changes to built stations
  (including those on no line) [T-1368] request a network snapshot for the page. The clock worker
  checks every 0.5 s after the last request until 0.5 s have passed without an edit and no edit,
  follow-up, rebuild or train work is pending. Stations on no line only reach zones, outside the network solved [T-2410], and a changed
  network goes to every worker, which takes a newer one between populations. Messages:
  `workers/demandProtocol.ts`; results land in `game/demand.ts`. A sums worker with no WASM
  (`workers/demandSums.worker.ts`) adds up what the main thread used to [T-1208, T-1210]: each
  published round's views of the four kinds of day, applied on the main thread in the order published,
  and a selection's commuters (dealt for the display, `game/farChunks.ts`) and longer trips and a
  station's; the main thread does the same sums itself only if that worker fails. Timings:
  notes/demand-measurements.md, notes/demand-kernel-history.md.
- **Only final results replace final results** [T-232, T-324]: after an edit every figure keeps the
  last finished forecast until the new solve's last round lands; earlier rounds are shown only where
  nothing final is (startup, a whole-game load), for a zone no shown solve covers (just opened, or reached
  since and showing its bare copy's figures: its own view alone, never final and never a line's figures; after
  an edit the free-flow preview, then its periods as solved: `fillNewZones`, T-2793, T-4614), and for lines
  new or changed by the edit, which take the free-flow estimate's riders as soon as it lands (from a rough
  solve, which is one zone's riders, only lines with no figures at all; a whole solve's preview replaces an
  estimate shown, T-4614). A cluster solved ahead
  of the rest of its solve replaces its own figures with its final as soon as it is done [T-392].
  What the player sees:
  [ui-panels.md](ui-panels.md) "Loading".

### Loading, panics and memory

Where a big game's memory lives, by process, worker and holder, and how to measure it: [memory-breakdown.md](memory-breakdown.md).

- **Loading and readiness** [T-149, T-172, T-180, T-243, T-347, T-351, T-2560]: input is never blocked. A
  loaded game holds only the clock until every needed city is open and the fresh solve's final
  round has landed (`HOLD_ROUND`, `holdDone`; Anita, T-347). A viewed zone open bare is final from
  its opening: a new game (no station) opens its viewed zone bare, its solve covers the market
  alone, and the card goes when the bare figures arrive (T-351). The cached result
  (section 11) releases it as soon as the game's network is in and the zone in view has figures
  (`cacheDone`, T-2560): it is the final of that very network. A game is
  drawn behind the card from its first state (T-7914), and the zone in view's first figures from a rough solve or an
  estimate are too, without releasing it (T-1533,
  [demand-runtime.md](demand-runtime.md) "The zone in view first"). A city opened later (a pan,
  construction) is a load without a hold and counts as done at its first estimate (`READY_ROUND`).
  **Startup order** (main.ts) [T-677]: the page sets up the map, overlay and UI, then waits on the
  start menu ([ui-panels.md](ui-panels.md) "Start menu"); the pick starts the demand pool, then the
  clock worker (`ClockClient.start`, which queues anything posted before it), so nothing but the
  map loads under the menu and a load from the pick runs on a map already drawn. A URL switch that
  chooses the game (`?new=1`, `?paused=1`, `?continue=1`;
  `choiceFromUrl` in ui/StartMenu.tsx) skips the menu, and the pool then starts before the map is
  set up. A new game, from the menu or `?new=1`, opens its viewed zone
  bare (`startDemand`'s `newGame`). **A save's packs open while its network is worked out**
  [T-889]: the clock worker reads the save's built stations (`TrackApi.save_stations`) before it
  derives the track and sends them (`stationsAhead`), with the stations each line stops at
  (`save_line_stops`), which size the time left until the network is in [T-7916]; the pool
  downloads and opens the zones they reach and those zones' markets at once, as prefetched zones, so
  no solve covers one the network does not reach, and a market the network does not want closes. **The registry is split** [T-776]: `game/registry.json`,
  bundled with `zone-aliases.json` in one module shared by the page and workers,
  is the index of what is needed before a zone opens (each zone's id, name, kind, country, origin,
  centre, zoom, box, place, UTC offset and `localTrips`; the market's frame, rule and place names);
  the world market's rows, the only per-zone detail, are `game/market-rows.json` (a hashed file in
  a build, with each nearby pair kept once in its last row in registry order), downloaded once by the page beside the first market pack and sent with it to the
  solving workers, which cannot open a market pack before them. The regional market goes to the workers as bytes and is decoded there; each zone's
  boundary file is fetched once, shared by the reach test, the focus and the outlines
  (`game/boundaries.ts`). The clock worker is ready without any water mask: masks, outlines, place
  lists and boundaries are fetched per zone as the view, track or a search needs them (T-302,
  T-400, T-404; docs/zones.md 6).
  **The page's own files** [T-8049] (main.ts and what it imports, the stylesheet) are answered for by
  `app/page-start.js`, inline in the page ahead of its content policy (`vite.config.ts` `pageStart`), until
  `startLoadingGate` hands over to the watchdog and the failure screen. Only files under the page's own folder
  count, so another site's or an extension's changes nothing. A failed one gets one reload (the
  script's after 1 s, the stylesheet's at once, since the game's scripts don't wait for it); after a reload, or offline,
  the page shows "did not finish downloading" with a Reload page button. A start with no answer for 90 s
  shows the same without stopping the download. The next load that gets in counts it (`game/crashCount.ts`).
  The unstyled game runs on behind that message, so index.html itself holds `#map { contain: size }`: the map
  sizes its canvases from `#map`, and a `#map` sized by its canvases grows them without end.
  Until the map is made, an empty `#map` draws the favicon in the middle of the window (index.html, T-8088).
  A download the game waits on gives up after 45 s with no headers or no byte of its body (the
  account's calls 120 s, an upload counting toward the wait; `workers/patientFetch.ts`, T-3313), so a
  connection that died without an error fails like any other instead of holding every solve or sync
  behind it. The worker scripts and WASM files are downloaded by the page (`workers/workerWarm.ts`, T-4725),
  starting as the start menu comes up, and each worker is made only once they are in the browser's cache. The four share
  one silence (`workers/wholeFiles.ts`, T-7937): a try ends when none of them has had a byte for 45 s. A file is given up
  after three tries in a row that got no further, the best try being the first of them and further meaning 256 KB more; the pick
  counts afresh. So a dead line gives up after about 140 s, inside the loading card's 3 minutes. The clock's pair given up
  fails the load at once with "The game's files did not finish downloading"; the trips' pair alone does too, but the game
  starts behind the screen and "Play without demand" opens it. A file the server no longer has (HTTP 404) says there is
  a new version instead. A worker that still doesn't start has its file fetched again under the same rule, past the
  browser's cache, and is started once more; a second failure ends it (`WholeFiles.again`; the clients ask through
  `workers/startFiles.ts`, a worker for its own WASM file in `workers/wasmInit.ts`, where a refusal for memory is final).
  The clock worker's script has 60 s to come and its WASM 180 s to start, or twice what the page's own download of that
  file took if that is longer, since a browser that keeps no files downloads them again for the worker. Until the game is in, the card says "No progress for 20 s" and on once nothing has moved that long, in the time left's place until something moves again. An error thrown while the
  pick starts the game ends the load at once with its message. **Pack downloads stand in one line** (`FetchLine`,
  workers/fetchLine.ts, T-7989): city packs, market packs, slices of `market-zones.bin`, the market's rows and its corridor file, for the load,
  the focus pool and replacement workers alike, 64 at a time, since Chrome refuses requests once a tab has some 1,700
  open and a save reaching 300 cities asks for as many. The order is read as each place frees: the zone in view, the selected zone (these two never wait), the zones beside
  the view, the other cities, then the markets. A place is held for one try at one file, and the 45 s above start there. Askers
  of a pack already asked for share its download. A pack download that fails is tried again after 0.5, 1.5 and 4 s, and a city pack's header is
  read again after its .bin and both fetched again if it changed (a pack rewritten mid-load). A
  zone whose pack still cannot be downloaded is left out (not needed, waited for or held for),
  its failure shows on the status tag while it is in view, and it is tried again after 10, 30 and
  then every 60 s until it arrives or nothing needs it (each wait shortened by up to a quarter, so packs that failed together come back
  apart; at once, but counted on, when the page is shown again or goes online); demand everywhere else carries on (T-484). A zone boundary that cannot be
  fetched counts as failed (a station near the zone counts as reaching it; the view is placed by
  the zone centres) and is fetched again after 10, 30 and then every 60 s, and the coarse outlines
  after 1, 4, 10, 30 and 60 s, so a server answering 404 for a while (a rebuild) never leaves the
  zone in view unloaded for the page's life (T-2478). A pack that downloads whole and
  does not open in a worker (a parse or WASM error, or a market pack whose zone count disagrees
  with its market row) is treated the same way: the worker answers its `open` naming the pack
  in `rejected`, every worker drops it, the zone is left out and flagged, and it is tried again
  once after 10 s; a second failure is final until the page is reloaded (T-492). Only an error outside opening a pack, other than a panic (below), stops the pool ("Demand could not load" at startup, the
  "Demand stopped" alert later, the figures shown kept [T-757]). T-950: a clock worker that fails
  before its first game (its init throws and posts `failed`, or its script errors) stops the pool
  too, as does an uncaught error from the game's own scripts before `setupDone()` (another script's, an in-app
  browser's say, is left alone, T-8062); the loading gate's
  watchdog (ui/LoadingScreen.tsx, `markAlive` in game/loading.ts) stops a card quiet for 3 minutes,
  10 with a bar; while a demand worker is inside a period (it says nothing until the period ends), 4 times the
  longest period timed on the page, or 30 minutes before one of this solve's has ended [T-4343]. The track model's
  `load` posts its steps (sim/src/progress.rs) as `loadStep` (a counted one, an old save's conversion, also carries its unit for the converting card, T-6244), which counts as alive and names the step [T-6179].
  `checks/every-pack-opens.mjs --broken` serves a broken city pack and market pack.
  `game/loading.ts`; timings in notes/T-172.md, frame times in notes/T-180.md.
- **Freeze diagnostics** [T-3385]: `?diagnostics=1` opts this browser into a local recorder, kept on
  after reload until **Stop recording** or `?diagnostics=0`. A separate worker keeps bounded edit
  checkpoints and page/clock heartbeat gaps in IndexedDB, so a reload can export the lead-up from
  **Download diagnostics**. Each session records the build, commit count and channel it ran (`game/buildInfo.ts`)
  [T-6178]. Nothing is uploaded. Background throttling and sleep can also produce
  heartbeat gaps. `game/freezeTrace.ts`, `workers/freezeTrace.worker.ts`; use and limits in
  [notes/T-3385.md](../notes/T-3385.md).

#### Rust panics

- **A Rust panic in the track model** [T-1007] (a failed allocation is the next rule) leaves its wasm-bindgen borrow held, so the clock
  worker makes a new `TrackApi` and opens the network of the last load or edit in it as a load
  does (an edit's panic always goes back to before the edit; any other uses the live network when it
  can still be read). The network copy it opens (`kept`, clockPanic.ts) is taken at a quiet moment (1.5 s with no
  edit, nothing owed or waiting; the once-a-second tick) and not after every edit [T-4457]: the edits of
  tracks and stops since it (route, station, remove, stop clicks without a line type change; at most 40) are written
  down and made again in order on the new model. They name nodes, edges and lines by id and a save renumbers ids
  densely. For nodes and edges the journal is used only while no id is free below the highest in use (`save_keeps_ids`; new
  ids are handed out lowest first); otherwise, and for any other or paid edit, the edit takes a whole copy as it ends.
  A line's id is used once until the game is reopened [T-7578]: a new line never takes a deleted line's (`alloc_line`), so
  what the app holds by line id is always that line's own, and an undo gives a deleted line its id back. Deleting a line
  therefore leaves a gap, and the copy goes with a table from each line's id to its id in the copy (`Kept.lineIds`): once
  the copy is open, the worker's records by line and the journal's lines go to the copy's ids together (`adoptCopy`),
  before any edit is made again. An edit that names a line the copy lacks, or that when made again is refused, waits over
  20 s for a mask, or panics (the copy is then opened again alone), is lost with the ones after it: the notice says so and the slot is not written until the next edit. Then the main thread logs the panic and says so in the notice area. Undo
  history and the draft are lost. Four panics in a minute or nine overall stop the model and prompt a reload from autosave.
  A preview panic counts toward neither limit and disables previews until the next edit. On the dev server, `?debug=1` has
  `tw.client.debugPanic("now" | "read" | "afterEdit" | "preview" | "memory")`. The first panic's own message comes from
  `last_panic()` (T-2820), since "recursive use of an object" is only the next call on the stopped model. A panic while
  a game opens replaces the model before anything else runs: the player gets `clockWorker.savePanic` with
  that message, and the game they had, or a new one, goes on.
- **A track model out of memory is never rebuilt** [T-7599]: it stops at once and the player is asked to reload (a game
  that was opening goes back to the start menu, which reloads the page). The memory stays full, so a rebuild would put
  a second copy beside the first; only a new page gives it back. A failed allocation leaves no panic message, so the
  allocator notes its size and both modules give it as a plain number, which a full memory can still answer
  (`failed_alloc`, sim/src/heap.rs); the app words it ("out of memory: N bytes could not be allocated", `allocFailed`).
- **A Rust panic in a demand worker** [T-1174] (out of memory aborts the same way) leaves the
  objects it was in borrowed, so the worker posts `dead` with `last_panic()`'s text (the panic
  message, or the allocation that failed) and does nothing more; a pack that fails to open with a
  panic is never taken for a broken pack. The page terminates it, starts a new worker in its place,
  downloads again (all replacements together keep 6 downloads going) and reopens everything it held, then sends the newest network again under a new
  version; the shown figures stay until that final. A replacement holds nothing solved, so it solves its cities whole:
  after an edit, the edit's local figures can become whole ones before the idle refresh
  ([demand-runtime.md](demand-runtime.md)). A second panic before the replacement has seen
  a solve through, or a fifth replacement in the page, stops the pool as before. `?debug=1` on the
  dev server has `twDemand.client.debugPanic(worker, "now" | "solve")`; check `t1174-panic-recover.mjs`.
  A demand worker whose code did not download (an error with no message before the worker said
  anything) is replaced the same way once the page has fetched the script again, and counts as no panic; a
  replacement that fails so too stops the pool [T-2704; `scriptFailed`, check `t2704-worker-retry.mjs`]. The clock
  worker's first message is `booted` (its script and imports have loaded); until then `ClockClient`
  holds every message, init first, with its transfers unsent, so a worker whose script did not come is
  started again with all of them; a second failure is the failure screen's "The
  train simulation could not start" [T-2710; `startAgain`]. The focus pool's workers are not
  retried (a failed focus pool falls back to the main pool).

#### WASM memory

- **Growing a WASM module's memory** [T-1594, T-2699, T-2716] (`sim/src/heap.rs`): a WASM memory
  grow costs about as much as the memory already held, not the bytes added, and dlmalloc on its own
  grows by what a request lacks (64 KB for a small one). So the modules run dlmalloc over a system
  side of their own that grows by at least 32 MB (the clock worker's module: or an eighth of the
  memory once that is more), and the small allocations after it are carved from that. A worker's
  memory ends at most one step above what it needed; the heap figures below do not count it. The
  allocator's methods are never inlined: LLVM takes `__rust_alloc_zeroed`'s result for a fresh
  object and folded dlmalloc's inlined read of a block's header to 0 (T-2716).
- **Demand workers' memory** [T-1205] (`demandClient.ts` "T-1205: memory"): WASM memory never
  shrinks, so each worker reports its memory with its heap in use and its last solve's heap peak
  (`wasm_heap_bytes`, `wasm_heap_peak`; the peak is reset as each solve starts and forgotten when
  anything closes). A worker's need, what a worker started afresh reaches, is the larger of its heap
  at rest times 1.12 and that peak times 1.07, plus 64 MB. Once nothing is in flight (no solve, load,
  open, close or question, no replacement) and the network has been still for 20 s, every worker
  whose memory is at least 192 MB and 15% above its need is restarted through the panic path above,
  together and without counting as a panic; the network is solved once more, questions wait for that
  final, and a worker is not restarted again until its memory or need has moved by 192 MB. A replacement
  holds nothing solved, so that solve is the whole game's (4-6 minutes on a 140-zone Asia save): such a
  restart waits until the pool is short of memory, the workers' WASM with the rest of the page (guessed
  from their needs, not their WASM) past 95% of the budget below, or the pool grows (T-4204), and then until the
  player is away: the tab hidden (at once), or no click, key or pan for 3 minutes (T-2757, `game/playerAway.ts`,
  `?awayMs=N` for checks). It waits 10 minutes at most, and not at all with the page past 100% of its budget or on a
  device of one solving worker and a budget under 4 GB. A player who never
  stops keeps the workers' slack, which a solve does not grow. During loading, Auto
  drops solving workers while the page outside the workers' WASM (at least 0.6 GB, and as
  the live memory reading counts it, `liveMemory.ts`: about 5 GB on a 7,000-station game, T-3757), each worker's need plus 0.15 GB
  for its JS heap (or, on a cross-origin isolated page, `measureUserAgentSpecificMemory`'s measure of
  everything outside the WASM) would pass `memBudget`: 8 GB (Anita's target, T-1199), the device's
  memory (`deviceGB`) x 0.75 under 8, 6 GB where it is not reported; or while the solving workers
  together (need plus 0.15 GB each) would pass their share of that budget. The default split pool gets
  25% (`SPLIT_SHARE`, 2 GB on a reported 8). A count picked on Settings' Cores slider overrides both limits,
  so `capAhead`, `capPool` and `growTo` skip it. Before packs open, `capAhead` uses `memoryCheck`'s estimates
  for the solving and aux workers. As zones open between solves and before dispatch, `capPool` checks
  what the workers need. A cut redistributes periods among the remaining workers.
  Packs can open ahead of a new game's network, while the previous final is still on screen. Auto sizes
  the pool throughout that load (`inGameLoad`). When a load changes the network, only a final newer than
  `versionBeforeGame` counts. Once the workers hold that game's solved figures (`solvedHeld`), Auto keeps them even if the solve needed
  more memory than estimated. A cut would force a whole new calculation and the split pool would still
  hold the same data. A real out-of-memory failure still halves the pool and retries with fewer workers.
  The pool grows back (T-1366) once it is quiet, as for a restart: up to its size at
  the start, to the most solving workers that fit 95% of both limits, each counted at the most any of them holds
  or needs, and never within 2 minutes of its last change (doubled by each cut after a growth, so zones opening
  and closing near the line cannot start and stop workers in turn). A new worker opens what the pool holds as a
  replacement does and the network is solved once more.
  `?demandWorkers=N` sets the pool and keeps it (`auto`: the page's own rule, for a check whose core plan would
  add one).

### Threads, pipeline and determinism

- **Threads talk by snapshots**: a worker transfers a finished buffer with a version number; the
  main thread swaps it in. Works on any host. SharedArrayBuffer is a later option; it needs
  cross-origin isolation headers, which GitHub Pages (Anita's website) cannot send and Cloudflare
  Pages can.
- **Data pipeline**: Python in the maps venv, offline, calling the sim crate natively where the game
  needs the same computation (the zone gravity, the regional market's all-pairs figures). One **pack**
  per zone (boundary, cells with population, jobs and attractor weights, the solved gravity, road
  speeds per period, fitted constants, sources; format in notes/T-004.md) and the regional market
  pack (sites, commute list, trip parameters, the `derived` block). Binary arrays with a small JSON
  header. Locally they sit beside the page (`packs/<id>.json`, `.bin`);
  published, they are on R2 under a versioned prefix that `tools/deploy.py` writes into the page as
  a `tw-data` meta, never chosen by hostname (`game/dataBase.ts`, T-924; T-060, notes/T-026.md).
  The main thread fetches each once and hands each worker a copy. The real-rail layer's files are
  noritetsu's: beside the page (`../noritetsu/`) first, then R2 (`data.anita.garden/noritetsu/`); a page
  with the meta asks R2 first, since nothing is beside the published page (`game/rings.ts`, T-941).
  Two glyph ranges are left out on purpose (Canadian syllabics, `pipeline/glyphs.py`): their 404s make
  MapLibre draw those letters itself, and smoke ignores them on any host.
- **Determinism**: the simulation is a pure function of (save, pack versions, game time). For the
  hour or two after an edit to a line's service the trains drawn also depend on the game time the
  edit took effect; the save carries it (the service's eras, T-206, T-1071).

## 11. Saves

A save is the player's inputs only: track, stations, lines, schedules, fares, each line's station
note [T-706], money (cash, cars owned of each kind, the ledgers' every day [T-2143] and last 48 hours, for the network and for each region, which are the
Money tab's history charts: fares, costs, net and train rides; T-447, T-531, T-565, T-567), clock,
empty line drafts, custom badge symbols, the line-name counter, the player's station links, and the kept bus stops
(named or connected bus stops' places, T-4080). Population, jobs and travel come from versioned packs;
all results are recomputed. Sizes: notes/T-040.md, notes/T-567.md.

### Format and compatibility

- **Drawings** [T-3654]. The optional header field `drawings` holds up to 50,000 points. Each line stores 24-bit RGB, longitude and latitude, then deltas in 0.00001° units.
  Empty drawings are omitted. Community strips drawings on upload and when opening a copy.
- **Format** [T-029, `workers/saveFile.ts`]: `TWG1`, a JSON header and the track model's network
  bytes, gzipped. Saves use the bundled gzip codec rather than browser compression streams, and
  compression must round-trip byte for byte before a slot or its backups can be replaced. Loading
  checks the complete gzip stream and its checksum. The clock worker packs and reads back a save in 64 KB
  parts, and Download puts the parts in the file without joining them [T-3869]: a page short of memory refuses big
  buffers first. A save, copy or download that fails for memory is tried again after 1 s, then just after every demand
  worker is replaced (the memory they held is free until the replacements reopen it; half the solving workers go
  for the session, as at T-2867); an autosave has them replaced at most once in 10 minutes. The header keeps `city: nyc` and adds optional region and pack metadata. The header's per-line records (`fares.lines`, `lineDays`, `running`, `notes`, `shapes`, `madeSymbols`, `hidden`) are written under the line ids a load will give, as the track bytes number lines densely [T-4713]; a panic recovery reopens such a copy too, so it moves the worker's own records to the new ids before it restarts [T-4764]. The
  network bytes are TWT7 [T-3953, level 44; notes/T-3444-design/07-saves.md]: the magic and origin as TWT6's, then
  a body level (its layout, counted on its own, every level at `BODY_LEVEL` in `sim/src/track/save.rs`; a higher one is a newer save), the frame (Mercator in the game,
  T-306) and the running side, then nodes, stations naming their node, from body level 3 [T-3959] the
  stations' platforms (each its station, the track beside it by the node's axis when it has no track, or its track on a
  bundle at an end or chainage [T-5862], and its length; before that a
  station held its platform length and one-track way), line sets, and one bundle per piece with
  each track's way and partner (any number of tracks, any ways and pairs, T-4033), and from body level 4 [T-4031]
  its joins of its own (single track's left or right, or loose; before, single track's two joins were in the
  bundle's flags), and from body level 5 [T-4085] whether it is still in the blueprint on a constructed bundle, and from body level 6 [T-4520]
  whether a constructed track runs both ways until then; from body level 10 [T-4754, save level 54] every node's and vertex's level
  is in fifths of a level (before, whole levels, read x5); from body level 18 [T-7959] a piece's corners have no level and
  its ramps follow them, each its start, length and the level it reaches (before, they are placed once on load); from body level 12 [T-4727, save level 58] single track's
  base offset, cm, in a track's offset profile (fields the track rework's later
  stages fill, a node's joins, line sets, a track's
  purpose or offset profile's spread zones, a platform's place, width or faces, are written absent and read as unread when set),
  then the lines as before but that,
  from body level 2 [T-3954], each path entry also names its track's slot in its bundle (a span of that track; the
  varint is slot + 1, plus 17 times the part of the track where a station off the track cuts it [T-4037]), and
  a line whose return run is routed keeps it (its stops and spans; body level 1 saves route it on load), and from
  body level 3 each stop has its stored picks [T-3960]: 1 plus their count. A save since T-5678 writes 1 (none), its
  stand-ins being in the runs (`LRS1`); older saves' picks are read into the load table (0 also reads as none). TWT6 (TWT5
  byte for byte but for the magic, the Mercator frame) and older are the model from before the rework; its origin
  fields keep the game's home origin, unused by the frame, and its radii are ground metres. After the lines come optional trailing blocks (all in `BLOCKS`, `sim/src/track/save.rs`), among them `LUI1` (custom
  badge symbols and the line-name counter, T-110/T-111), then, each only when there are any, `LNK1`
  links [T-197], `LAU1` lines kept by headway [T-625] and `LHS1` lines running high-speed trains
  [T-817], then `LRT1`, the settled rates of the lines with trains to the bit and the lines the
  settle left circling [T-1787], without which a load settles in full, and `LGR1` line groups
  (each grouped line's index and group number, then each named group's number and name) [T-1791],
  `LGL1` group bullets set by hand (group number, text, colour + 1 or 0) and `LOR1` the Lines and
  Stations tabs' hand order (line indices, then node indices, first first) [T-1813], `LPH1` the
  lines' departure phases [T-1925], `LSP1` the share of a headway line's spare time stood at its last
  stop where not half (count, then per line its index and three f32 bits) [T-2972], `BLD1` the station buildings (count, then per building
  its name, corner count and corners as mm deltas from the previous) [T-2217] and last `LBD1` the
  build day of each constructed station, edge and line in dense order, as deltas (0 is never
  written: 1 is before recording began, otherwise the game day + 2), written only when some day is
  known [T-2871], then `LBP1` the bus lines' own stop spacings [T-2885] and in older saves `LHO1` the lines whose
  stop order the player set (count, then line indices, now ignored) [T-2895, T-6283] and `LBH1` the stops placed by hand on bus lines (count, then per line its index, stop count and stops) [T-2891], and, read from older saves only, `LPC1` the count lines held to another line's headway at a merge (count, then per line its index and three f32 bits), whose weekends a load settles again, as it does for a line with a nonzero third number for a slot in `LPD1` or `LWP1` [T-7654], and `LTW1` / `LTW2` legacy twin-line and share blocks (folded into plain lines on load, T-5476), and last `LGN1` the line groups that sit in another group (each such group's number, the number of the group around it and that one's name, bullet text and colour) [T-3423, level 30], and `LEK1` the whole-gap overtake end stands for headway and count lines (`Network::line_end_k`: count, then per entry line index, slot, k0, k1, written always; saves below `save::END_GAPS_LEVEL` work it out once on load) [T-7192, T-7202], and when any piece's line ends beside its node, `LES1` those pieces (count, then per piece its index and both ends' shifts in 0.1 mm) [T-7617], and last `LTY1` the lines picked Metro or Intercity (count, then per line its index and 1 or 2) [T-7929]; a save without one loads with none. While a line's trains change over after a service
  edit, the network bytes end with the service's eras and shifts, their length and the tag `ERA1`
  (`Service::encode_eras`, T-1071), so the trains load where they were; the network decoder stops
  before them. Formats older than TWT4 (TWT2, TWT3) no longer open: the load says the save is from
  an older version (T-1146). A line saved with no train allocation (a frequency in trains per hour,
  as every line was before T-104) is given the whole trains that rate needs over its run time when
  the save loads (`TrackWorld::allocate_unallocated`), and its trains per hour follow from them
  like any other line's. Every zone's track, service and money is in the one
  network [T-116]. The header's `ledger`, `hours` and `regions` (per zone id, "" for outside every
  zone) hold the history charts' data, loaded back as they were, so a reload keeps the charts; money
  is saved to the dollar and rides to a tenth. The header records the ids of lines with built service in `running`, including inactive cities, so loading can report lines that stopped [T-7469]. Its `lineDays` [T-2787] keeps each line's last 31 days
  of fares and running cost, by line id as flat `[day, fares, running]` triples to $100 (a line's panel
  plots the 30 whole days; a deleted line's go with it at the next hour; absent in older saves, which
  start empty; days after the save's clock are dropped on load, as settling pays them again). Ledger entries' `points` are whole points; the
  header's `stars` keeps each region's star, the game second it was earned; `achievements` each
  achievement step earned, by key, with its game second and what earned it (T-2124,
  [ui-panels.md](ui-panels.md) "Achievements"); `home` where the game opens, a zone id or `world` for all
  cities (T-2395, absent for none, which opens as before; a removed zone's home follows its successor). A field a save lacks
  reads as empty: no `rides` or `points` as 0, no `hours`, `regions` or `stars` as none, no
  `fleetFast` as no high-speed cars; no `achievements` as not yet worked out, which the page does
  quietly once the loaded game's first final result is in. A header `points` block (per region totals, written by builds
  between T-684 and T-694) is ignored. Ledger entries after the header's clock are dropped on load
  and their net returned to the cash ([track-and-service.md](track-and-service.md) 6.4, T-715).
  `borders` (T-4617: a sandbox's border multipliers, `{"DE|FR": 0.7}`, written and read only in a sandbox; an older build
  refuses a save that has them as newer), `typesAsked` (T-7985: v0.6 train-type notice/offer done; set on new games, kept by `copyFromShare`). `mode` (`normal` or `sandbox`), `start` (the start zone's id, absent for a start on the world map)
  and `opened` (the zones opened in this game, in order: the start zone at first, then each zone
  reached by a station or crossed by built track; T-729, T-1047, read only for the zoomed-out dots,
  T-976, docs/zones.md 6) come from T-728; a
  save without them reads as normal with no start and takes the zone in view and the zones reached
  as its opened list. The slot's summary has `mode` too, for the saves cards. The clock worker sends
  the list (`opened`, before a game's snapshot) and the main thread sends it back whole when it
  grows.
- **Saves from a newer build** [T-1826]: the header's `level` is the writing build's save level
  (`LEVEL` in `sim/src/track/save.rs`, `TrackApi.save_level`; absent before T-1826, read as 0).
  It goes up by one with every new trailing block (listed in `save.rs` `BLOCKS`; a Rust test checks
  the block count against the level files, so a block added without raising it fails), every new field inside
  a header field (a fares setting, a ledger figure) and every new meaning of existing bytes. [T-5044] The level
  is no number in the code: it is `sim/save-levels/BASE` plus one for each `*.level` file there, so a change that
  raises it adds `save-levels/<task id>.level` (first line: what the level adds; a `blocks: LXX1` line when it adds
  blocks) and two trees that do so never conflict. `sim/build.rs` counts them for `LEVEL`, `vite.config.ts` for the
  app's copy, `SAVE_LEVEL` in workers/saveFile.ts, so both threads judge a save without the track model. The levels
  of two trees that land one after the other come out in landing order; a tree's own saves are at its provisional
  count until then. TWT7's `BODY_LEVEL` is still a number in its file. A new top-level header field needs no raise:
  `headerUnread` treats a field missing from `HEADER_FIELDS` as unread in any save with a level.
  **A save from a newer build never opens** [T-3948, T-4014]: a newer header `format`, a level above
  this build's, an unknown header field (in a save with a level), a network magic past TWT7 (builds before the
  track rework refuse TWT7 itself; `isNewerTrackFormat`, `save::is_newer_magic` in the sim), all in
  `isNewerSave`, which `decodeSave` applies to every read of a save (slot, file, backup, account
  copy, the file picker's check; a Community share is refused as "version" by `sharedSave.ts` on
  the same level and magic); and in the clock worker, before any conversion, network bytes
  `TrackApi.save_unread` finds left over (an unknown block stops the decoder) or node or edge flag
  bits it does not know. Its open fails with "This game was saved on a newer game version. Reload
  the page to update." (`clockWorker.newer`), back to the start menu (an account copy pulled in
  play: the game in hand is let go the same way, its slot unchanged). The slot stays byte for byte,
  with no aside copy and no damaged mark, and the save check calls it "other", so no good copy is
  rescued over it and nothing uploads it. So nothing this build writes can drop what a newer one
  saved (busways read as rail, T-4014). Saves without a level are judged by their network bytes
  alone (they can carry retired header fields such as `points`), so every older save opens as
  before.
- **Never over a newer account copy** [T-4014]: every upload sends this build's level (the PUT's
  meta `level`, and the facts' `level`, which any build lists back). The server refuses a PUT from
  a build whose level (else its save's header level) is below that of the build that sent the
  current rev, whatever `force` says (409 `newer`; shonei-server docs/trainworld-api.md), and the
  page refuses it first when the list has shown such a level (`newerThere` in workers/cloud.ts,
  checked in `upload`, the one function that sends a save). The slot keeps the game and its card
  and the account mark say "This game was saved on a newer game version. Reload the page to
  update."; nothing is tried again until the page reloads. A fork (a new account game) still goes
  up.
- **Removed zones** [T-1053]: a save opens if its header names the registry's world (or none, as
  legacy New York files do); the zones it names need not all exist. The header's `cities` lists
  every zone registered when it was written, so a replan that merges or re-splits zones would
  otherwise shut out every save. As it loads (`currentZones` in `workers/saveFile.ts`), each zone id
  in `cities`, `start`, `opened`, `regions`, `stars`, line notes, the schematic selection and
  `fares.cityScales` that the registry lacks becomes its successor from `app/src/game/zone-successors.json`
  (`zoneNow`, followed through later removals). The successor keeps its own fare multiple if set,
  otherwise it takes the lowest multiple among the zones it replaces. The schematic keeps an explicit
  selection of no cities. A removed zone's ledgers add into its successor's and its star keeps the earlier
  time. An id with no successor is dropped (its ledgers go to "", outside every zone; a line
  note keeps the old id, which only counts that zone's notes). Track, stations and lines are
  positions and need nothing. The table is written by `pipeline/zone_successors.py` whenever zone
  ids leave the registry: the successor is the zone whose outline holds the removed zone's old
  centre, else the zone with an outline point nearest it within 30 km, else none; `--set id=succ`
  is a hand choice and `--spec` a plan edit's retire map (written by the retire itself, T-4686). Smoke's Node check `removed-zone-ids.mjs` fails while an id ever shipped is lost: in
  neither the working registry nor a successor chain, and not a plan row being rebuilt (`freeze.py shipped`, T-5705); `checks/t1053-load-check.mjs` loads saves naming
  three removed zones through a scratch registry.
- **Sandbox** [T-728]: the track model's `set_unlimited` makes every money check pass (the edit
  still pays, so the cash can go below zero); the clock worker sets it from the header's mode and on
  the one-way `sandbox` message from Settings.
- **Older frames** [T-308; [world.md](world.md)]: a file or slot in TWT5 (the Northeast conic) or
  TWT4 (equirectangular) is converted to Mercator as it loads (`convert_save_frame` in the
  clock worker). Cash, fleet, fares and ledger are copied as they are. Track lengths follow the
  true ground.
- **The old track model** [T-3953]: a slot in TWT6 loads converted the same way (the decoder reads the old body,
  `read_old_body`, into today's records). Opening a writable TWT4–TWT6 slot triggers an immediate TWT7 autosave.
  When a save with a release replaces a TWT4–TWT6 save without a release or damage flag, `writeSlot` keeps the
  outgoing record under `old-model-<slot>` in the same transaction. If both do not fit, the slot stays as it was.
  A later 0.4 original replaces the kept copy unless marked damaged. The kept copy is one of the slot's backups
  ("Backups" below) [T-7593]: opening it converts it again, with the running build, into a new version. A file
  converts as it loads and keeps nothing, and so does a real network's start still in an older format. A release
  has none: `freeze.py build` puts the starts in the build already converted to its format (`realnet.py resave`, T-6338).
  `data/packs/real/`, the freezes and 8800 hold them as they were shipped there, so a new game on 8800 can still convert one.

### When it saves, backups and versions

- **When it saves**: the clock worker builds, compresses and writes to IndexedDB itself: at once
  after anything paid for, else once a wall minute if something changed, and when the page is
  hidden; a game running in the background keeps saving once a wall minute [T-826]. On start the player picks a slot or New game on the start menu [T-677]; `?continue=1`
  opens the slot opened last. `?new=1` starts a game that reads no slot and owns none, and
  does not autosave until Make a copy gives it one [T-320]. A network viewed from Community (T-3257) comes as a
  `pending-load` import marked `view`: the worker loads it into no slot (`intoView`, `viewing` its
  name), nothing autosaves it, and Save (`saveView`, the copy path) gives it a slot under that name,
  as does saving a pick of inactive cities (`leave` with `inactive`) [T-7740].
  The page asks before anything replaces it (`leaveViewed` in `switchGame` and `leaveToMenu`).
- **No slot is written over with another game** [T-743]: New game (the start menu's beside saved
  games, and the saves panel's), Open a file and a backup's Open as a copy each put the game in a
  new slot, after saving the game being played, which keeps its slot. A new game's slot is named
  after its start (`newGameName`: "Tokyo", "Tokyo sandbox", "World" for a map start, then " 2" and
  on if taken; T-728) and written once it has a drawing, node or line, or at once when it starts from a real
  network; a loaded file's is
  named after the file without `.save` and written at once; a restored backup's (this browser's or
  the account's) takes the name of the game it backs up and is a version of that game (T-2037,
  "Versions of one game" below). A tab without its slot's lock must make a copy before leaving a changed
  game. On a test page the game is replaced in the page and owns no slot. **A game that fails to open goes
  back to the start menu** [T-3773]: a saved game (Saved games, an account game, the slot resumed at page
  load), a file, a backup or a viewed network whose load throws in the clock worker (damaged, a record the
  browser cannot read [T-6420], a panic, a failed allocation). The worker lets go of every slot (`letGoSlot`, the "noLease" write block, as a start
  that failed, T-2703), starts no game, and sends `openFailed`; the page records it and reloads to the menu,
  so nothing is written to any slot and nothing goes up to the account. The slot stays as it is (its bytes also
  under `unreadable-<time>:<slot>`, deleted with the slot); one that fails as damaged is marked so ("Damaged
  saves" below). The record, `localStorage` `tw-open-failures` (`game/openFailures.ts`: a count and the last
  10 failures, each with slot, name, what was opened, the reason and the build), gives the menu its notice
  (once) and the saved game's card its reason until that slot opens, and is there for feedback reports (T-3774). A
  real network's new game that fails still starts empty in its new slot. The start menu's New game always takes a new slot, even with nothing
  saved (T-728); the original slot `autosave` is only ever an old one.

#### Real networks

- [T-731] `packs/real/<id>.save` for New York, London, Paris, Tokyo, Seoul,
  Toronto and Sendai, made by hand from timetables, and [T-3225] the cities in `pipeline/realauto.json`
  (big metros that have a pack), made with no hand work from noritetsu's OSM
  extract: route relations cut to the pack, intercity, high-speed and heritage trains left out (Kansai and Nagoya
  also get the lines OSM maps only as track, from N02 [T-3935, `pipeline/realtracks.py`]), stations
  by name within 400 m, where a stop's name is its place's with any platform ending off (a bare number
  as in "Craigieburn 1" only where a route numbers its platforms at 2 or more places, `realauto.place_names`), trains an hour from OSM's `interval` else a default by kind of line shared by the route's patterns;
  a route whose tags come to far more trains than its timetable has them stated in `realauto.json`
  `tph` and runs them on its longest pattern each way only [T-8101] (a suburban
  train with no line of its own every half hour; a light-rail route on main-line track with 5 or more
  stops at least 1 km apart, as OSM maps Berlin's S-Bahn, runs commuter trains at commuter speed on its
  own track [T-3265]), names in Latin letters where OSM has them (Cyrillic
  transliterated, Chinese in pinyin). In automatic cities a train number of four or more digits gives
  way to the two end names. A missing label takes the English name, then the ends. Opposite platforms
  can have different names. Equal station keys or stops within 250 m match. With matching ends either
  way round, patterns sharing at least 80% of their combined stops keep the longer pattern and pool
  trips. Count matches in both directions and use the smaller count, subtracting it once from the
  combined length. Routes of one kind and name (even reversed) with matching ends join when each
  covers at least 80% of the other's stops on their longest patterns.
  Leave out unopened services, museum, zoo and national park operators, and routes missing all their
  listed track. A train with at most three stops inside on each run is left out above 150 km of
  mapped track on any run or with under half its listed ways present, counting each way once.
  Light rail and monorails entirely within 3.3 km of one scheduled large or medium airport with an
  IATA code are internal shuttles. An airport link with every stop inside and either end that close
  keeps running even above the usual 15 km mean stop spacing [T-8145].
  A route master with no colour takes its members' commonest (a tie to the longest pattern), pure blue
  is dropped as a mapper's default only in Japan, and lines still without a colour share one palette
  colour a name. An automatic city keeps to the side its metro's two directions are mapped on (without
  a metro, its trams', then its trains'; `realauto.running_side`); `left` in `realauto.json` wins, and a
  city whose tracks give no majority does not build until it has one [T-8146].
  A route whose line the track model cannot run (a terminal
  with more tracks than a node takes) is left out. A line of either kind with no room to turn back at its real last stop
  ends at the station `pipeline/realnet_ends.json` names, and a row that no longer fits its network stops the
  build (`pipeline/realnet.py ship` copies them from realnet's game
  files into `data/packs/real/`, `realauto.py ship` writes the app's list, and the build copies that folder). Between stations it follows the
  real track [T-1303]: each hop routed over the real-network graph (the track tool's router and fit,
  run when the saves are built, never in the game); lines on the same real track share double-track
  pairs, as many as their trains need [T-1305]; a station has one stop on a track, midway between the places
  its lines stop at, and a line end with under 30 m between its platform (all of it on one side there) and the
  next node or platform runs on past its stop by what is missing (the two ends of a line of two stops by half each), so trains have
  room to turn [T-8102, T-8135]; a hop with no real track near (trams, monorails, people
  movers, most of Toronto's streetcars) keeps its GTFS shape or a straight line. Track lies on its
  real level [T-1773, `pipeline/reallevels.py`]: OSM's `layer` order, else -1 in a tunnel and +1 on a
  bridge, clamped to -3..3, with bridges and cuts under 400 m dropped where no other line crosses, and
  ramps of 200 m a level placed clear of platforms; where a real line climbs faster than that, a
  station moves to a neighbour's level (Brooklyn's F and G stand at +2 at 7 Av and 15 St, really
  underground). Imported track is grade-separated from other imported track whatever the levels
  (`EdgeData.sep`, bit 7 of the edge flags in the save; T-1751): the crossings the levels miss make no
  flat crossing, hold or price, while track the player draws crosses it by the usual rule. Every
  dead-end station has a terminal, as real termini turn trains on all their platforms [T-3233]. A
  sandbox started from one loads it as a new game: its network, fleet and fares, with the clock,
  cash, ledgers and stars of a new game. They are built and settled in the game's Mercator frame
  and saved with their settled rates, so a start loads them without settling again
  (a converted save loses its rates and settles in full, 40 s and more for London) [T-3233].

#### Backups and versions

- **Backups** [T-744, T-1826]: in the same store, the slot's record without its picture, in four
  tiers `backup:<slot>:t0` to `:t3` (`writeBackup`, `planBackups` in workers/saveFile.ts). An
  autosave at least 10 wall minutes after tier 0's backup becomes tier 0; the backup it replaces
  moves to tier 1 only if it is at least an hour newer than tier 1's (else it goes), and so on with
  a day for tier 2 and a week for tier 3. So the tiers reach back about 10 minutes, an hour (up to
  about 1 h 10 min), a day and a week of wall time, and backups only follow changes. Past 8 MB in
  all for a slot's tiers the oldest are dropped (tier 0 always stays; a save is usually about
  100 KB). Before the account's copy replaces a slot (`writeFetched`: a newer copy taken in, after
  giving way, or the slot's side of a fork) the slot as it was goes to `backup:<slot>:pull`, unless it
  fails the save check (then it goes to `unreadable-<at>:<slot>`, never into a backup, and is deleted with the slot) [T-3395].
  `backup:<slot>:good` is the newest copy known to pass the check, outside the tiers and the 8 MB
  trim: each tier 0 write (or any backup write while it is missing) puts the autosave there too, and a
  pull that passes and is newer replaces it.
  `old-model-<slot>`, the 0.4 save a slot was converted from, is a backup too, also outside the tiers and the trim,
  and only in the browser that converted it (`backupSlot`) [T-7593].
  Backups from before T-1826 (`:0`, `:1`) seed the tiers at the next backup write. Opening a backup
  makes a new slot, a version of the same game. A backup keeps the slot's `origin` and `edit`. `?backupMs=`
  sets the 10-minute step for checks, the others scaled with it.
- **Each copy holds its backups** [T-7596; `groupVersions` in `workers/versions.ts`]: a copy is a slot (with its account
  game, if tied to one) or an account game not in this browser, and its `backups` are what goes when it is deleted: one
  for each save time among the slot's records other than the slot's own, and one for each earlier rev the account keeps.
  The saves list, its counts, both delete questions and `deleteVersions` read those same objects. `counted` is false, and
  the questions give no number, until the slot's backups are read and, for a tied slot, the account's list is at least as
  new as the slot's last upload (so always while signed out). A backup with no slot is never listed or deleted.
- **Old backups go** [T-7596; `dropOldBackups` in `workers/saveFile.ts`]: those saved over 30 days ago, all of a slot's
  together, once a newer save of that slot is a day old, so a player who comes back after months keeps the ones from
  before for a day. The clock worker goes through the slots once a day a page, at most one game after each autosave: the
  full check of a big game stops the clock for half a second or so. Never on the start menu, whose check does not read
  the network and would call some damaged slots whole. A 0.4 original always stays, and so do the backups of a slot that
  does not pass the full check. The delete reads the slot and each backup again in its own transaction and leaves any
  that changed.
- **Damaged saves** [T-3395; `checkSave` in workers/saveFile.ts]: the check unpacks the gzip to its end
  with its checksum, reads the header and, in the clock worker only (the main thread has no track
  model), decodes the network (`TrackApi.save_stations`). A gzip that fails, a header cut short or a
  network that does not decode is damaged ("This save is damaged."); no save at all, or one from a newer or
  retired version, is not, and is left as it is. A check that itself fails (the codec worker does not load,
  memory runs out) is "unchecked": nothing is marked, kept aside or uploaded, the slot is backed up as before,
  and a later check tries again; a file opened that way says the load failed (or ran out of memory). A slot found damaged (its load failed so, or the account
  refused it) is marked `damaged` on its record, bytes unchanged, until it is next written; its newest
  backup that passes becomes its good copy (`rescueGood`). A damaged slot is never uploaded. Its card
  says it is damaged, and its versions list starts open with the last undamaged copy first: the newer of
  its good copy and the account's pinned copy (`GET .../pinned`, shonei-server's docs/trainworld-api.md),
  opened as a new version of the game ("Open a copy") like a backup, the damaged slot kept. With
  neither, the card says "No undamaged copy of this game is left", except for an account game whose
  current rev has no `check` (stored before the server's check: its missing pin says nothing yet).
- **A save the browser cannot read** [T-3610, T-6420] (Chrome's "Failed to read large IndexedDB value", a
  record whose file is gone; a read is tried four times) is listed as a damaged one of which only the key is
  known. Its record is never written, and deleted only with its whole card: it may read again. **A copy opens
  from its own record alone**: the page sends the game's name and origin with the backup's key
  (`pending-load`), so the slot it backs up is not read. **It never holds the account's game**: settling
  (`settleSlot`) gives its `sync:` record a new game id with the old game's origin, when that game is on the
  account and one this channel shows, so the account's copy is listed and opened as any game not in this
  browser. If the record reads again, it goes up as one more version of the game.
- **Versions of one game** [T-2037, T-2030; `workers/versions.ts`]: every slot record carries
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
  (`assignOrigins`); a fork's or restore's time comes off the name as the origin is stamped (forks
  and restores now keep the game's name), " copy" stays. Account games listed but not in this browser get the same rule at listing, so
  every device groups them alike; a game downloaded from the account is stamped with the list in
  hand. A rename leaves the origin.
- **Saving by hand over another tab** [T-2037]: a tab that takes the slot's lock with Save first
  looks at the slot: if another tab wrote a player change there that this tab never read (`edit`
  above the one it last read or wrote), that version moves to a new slot, the same game, still tied
  to the account game it went up as, and this slot is tied to a new account game (`keepOtherTabs`).

### Storage, slots and writers

- **Deleting is for good** [T-1827 removed]: deleting a slot (saves panel, start menu, or a
  deletion from the account taking off an unchanged copy, `settleSlot`) deletes it, its backups,
  sync record and demand cache. A card's delete deletes every slot and account game of its origin
  (T-2037); one copy, with its backups, is deleted from the card's list of other versions. T-1827 had kept deleted slots 30 days under `deleted:<ms>-<id>`;
  Anita removed it the same day, and `sweepDeleted` clears any such keys at every start. On the account,
  the server keeps a deleted game 7 days for an admin restore under a new id (T-3789); the browser never sees it.
- **Copied selections** [T-1447; `Clip` in `workers/saveFile.ts`, `game/clips.ts`, `sim/src/track/wasm/copy.rs`;
  notes/T-1447.md]: Copy here keeps the pick as `clip:<time>:<origin>` in the same store: the game it came from, the
  save level and the network bytes the save writer wrote of it (`TrackApi::clip`: the picked pieces and stations, the
  lines wholly on them and the links between them, put through the checked edit into an empty track model, every piece
  blueprint, with no build days, fare zones, line groups or imported grade separation (`sep`); a station none of whose
  track is picked is left out; a line keeps the periods and hours it runs by, as its own where the game it is pasted into has others, T-7430). A game of that origin opening in a tab that holds its slot pastes each clip, oldest
  first, as one undoable edit (`pasteClip`, `TrackApi::paste`) once the masks under it are in: what the checks refuse
  is left out by name and the rest tried again, and a line name or symbol the game uses already is stepped as Copy
  line's. The clip is deleted once an autosave holding the paste is written (`takeClips` in slots.ts), at once when
  nothing went in or it does not read; one above this build's level, with a newer network magic or bytes this build
  does not read (`clip_check`) waits. No other slot is written by a copy, clips are never uploaded, and a card's delete
  of a whole game deletes its clips.
- **Storage full or cleared while open** [T-1829]: a connection the browser closes (site data
  cleared, the database deleted from another page: `close` and `versionchange`) is forgotten, and
  every call that fails to open a transaction drops the connection and tries once more, so the
  database is opened again, made afresh if it went. Autosaves, copies, account downloads and pending
  loads use `withRoom` [T-7332]. After a write fails it drops the connection and retries once,
  except when another tab took the slot. For `QuotaExceededError` or `UnknownError` it first clears
  only `demand:` and `ahead:` entries in both channels, which share a quota. A copy or download
  writes its sync record in the slot transaction. A slot this page had written found gone at the next write is
  written whole under the name last listed (`writeSlot`'s `lastName`) and its sync record put back
  from the last one seen (`lastSync`), so it stays the same account game; backups and other slots
  in a cleared database are gone.
- **Leave page?** [T-1826]: while the player has changed the game (an edit, a list order, sandbox;
  not the clock's own money) and nothing can write it (autosave off for any reason above, or a
  failed write), the clock worker tells the page (`unsaved`) and the page holds a `beforeunload`
  handler, so closing or reloading it asks first (game/saveSafety.ts). A tab whose autosave is on
  never asks: the hidden-page save covers it.
- **Outside the browser's storage** [T-1214]: a full disk let Chrome empty the site's IndexedDB
  (2026-10-24). Once a slot is written the page asks `navigator.storage.persist()`. A `copy-folder`
  handle left in the store by T-1214's folder copies (dropped in T-1395) is deleted at start.
- **Switching games reloads the page** [T-1196]: Open, Open a file, Open as a copy and New game
  post `leave` (the game in hand saved, its lock let go; a file, backup or new game's spec kept as
  `pending-load:<id>` in the same store), then reload with `?slot=<key>` or `?load=<kind>&p=<id>`; the
  new page's clock worker reads that pending as it starts, and holds no slot until the file or backup has
  opened in its new one [T-6420]. The page drops it once the game no longer
  lives only there: the worker's start ending (`openEnded`, after a file's or backup's new slot is
  written; `openFailed`), a viewed network saved or left, or the player gone elsewhere. Until then the
  page keeps the address that opens it again (clockSaves.ts `opening`), which `reloadIntoGame` reloads
  to [T-6180]. Each tab touches only its own id; a pending a closed tab left is swept a day later, as
  the next is written. Loads posted straight to the worker still replace the game in place.
- **Named browser slots** [T-068, T-241]: save the current game as a new copy, open another, rename,
  delete an inactive slot after confirmation. The selected slot is remembered; the original autosave
  stays at its key ("Original game"). Each slot write stores a `SlotSummary` beside the bytes: a 384
  x 256 PNG of the track and line routes drawn in the worker on an OffscreenCanvas, the stations'
  cities, line and station counts, cash. Switching waits for the current game's save transaction to
  commit. The panel: [ui-panels.md](ui-panels.md) "Saved games".
- **One writer per slot**: a worker-held browser lock lets one tab autosave each slot. Another tab
  can play, read and export that game but shows a persistent Autosave off notice; different slots
  save concurrently. **Saving by hand** [T-1251, `saveByHand`]: the saves panel's Save or Ctrl+S
  writes the slot at once (an empty new game too). In a tab without the lock it takes it
  (`navigator.locks` `steal`): that tab then autosaves, and the tab it was taken from sees its lock's
  request reject (`SlotLease.lost`), stops autosaving and says "Autosave is off here because this
  game was saved in another tab."; a save by hand there takes it back. Unsaved changes in a blocked tab must go to a new slot before switching (or be
  exported). Rename and delete refuse slots owned by another tab. Storage failures keep the dirty
  state and a persistent notice, with file export still available; browsers without locks disable
  browser writes. notes/T-029.md, notes/T-068.md.

### Demand cache, old saves and the account

- **Demand cache** [T-328, `workers/demandCache.ts`]: each final demand result is kept beside its
  slot in the same IndexedDB store (`demand:<slot>:<network hash>`, one per slot; a deleted slot
  takes its cache along; sizes and timings in notes/T-328.md). It holds what
  the page shows from a final solve (every kind of day's lines, stations, purposes, each solved
  zone's split, the market's trips, and the viewed zone's bubbles of every purpose for the day shown
  when they were on show, T-1904), not worker state; lines and stations by their place in the network, since a load
  renumbers ids. Its key is a SHA-256 of the network demand reads, of every pack the solve covered
  (the packs open as it was sent, one closed while it ran included, T-2579) and of the market, the demand code's
  version, the worker count, the split mode (when not default) and the perfOff flags; the zones must be the
  ones the new solve covers. **A stand-in** (T-4202, Anita 2026-11-24; T-4586, Anita 2026-11-28): a result whose key
  differs only in the demand code's version, the worker count or the market (an update or a country run: which
  zones' market packs are open, their bytes and the routed drives their hashes carry; the same network, zones, city
  packs and levels of detail) is shown and ends the load exactly as a matching one does, its figures the kept ones
  until the fresh final replaces them; that final is written over it (the same key, so one result per slot still),
  and a stand-in is never written itself (a write takes only a solve's own final). Market places are never
  renumbered (the pipeline appends them), so a kept corridor book names this build's places; places added since
  read none, and a changed market's workers have no rows for the kept book, so only the rows kept with it show
  until the fresh final. City packs that differ, a changed network form (`canonical`) or `CACHE_FORMAT` mean no
  stand-in: a full load. The demand code's version (T-3926, `vite.config.ts` `demandKey`) is a SHA-256, made
  at build time, of the source of every module in the bundler's graph from `demandClient.ts` (static and dynamic
  imports, and every file loaded by `new URL`: the demand, sums and cache-write workers' whole graphs, the demand
  WASM, market-rows.json), so every build of the same demand code has the same one and a release that changes none
  of it keeps every cached result. Left out by name only: the translations, and the clock worker with the track
  WASM, whose output reaches a solve only as the network, which the key holds in the form demand reads (every
  field of the service a solve reads, the way back's stations, boat size, busway and bus catchment included). The
  dev server's version is new at each start. A load's network is worked out from the save alone (it waits for the
  bus routes' street speeds, [track-and-service.md](track-and-service.md) 6.7, T-2499; the clock worker sends no state
  or snapshot between a load's start and the loaded game's, T-3686), so a reload
  of an unchanged game finds the result its last final wrote. When a whole game loads and the key matches, the result shows at once
  (the bubbles once the zone's cells are open), and once the network is in the loading card goes
  and the clock runs (T-2560). The workers solve the
  same network as on any load, under the load's barrier (`cacheSolve`), their estimates not shown;
  until that final the levels of detail stay as they are (as under a load's card, T-1223), and an
  edit meanwhile is an edit like any other, its solve replacing that one. The status tag says
  "Calculating trips in 81 cities…" until the zone in view's cluster has its final (ui-panels.md
  "Status and busy tags"); other purposes' or days' bubbles wait for the workers. A question about the zone in
  view (a station's riders, a bubble's far end) can go to the focus pool. For a zone covered by
  the cache it answers from round 0 until the main pool has a round of the zone. For a missing
  zone it also supplies the figures through its last round ([demand-runtime.md](demand-runtime.md)
  "The focus pool"),
  and the fresh final replaces the cache in one step (bit for bit the same, a stand-in's aside). A test page, `?new=1` and a tab without the slot never
  write it. The write runs in a worker of its own (`workers/cacheWrite.worker.ts`, T-789), the
  market's corridor book (shared by the days) copied once and transferred to it, with the corridor rows the page
  holds of the zone in view and up to 15 more zones (T-2136: no worker has them at the next load until it holds
  the market, about 20 s on the New York save; any other zone's rows wait that long).
  **Ahead of the network** (T-1539): a result whose network is the one a load worked out from its
  save also holds that network snapshot and the key of the save's network inputs (a SHA-256 of the
  save's track bytes, which a save numbers densely, without their eras tail (the trains changing over
  after an edit, drawn only and pruned as the clock runs, T-2588), the header fields the snapshot
  reads, a sandbox's border multipliers (T-4617), and the app build, since the clock worker that works the snapshot out is not in the demand code's
  version (T-3926; after a release the result shows once the network is in): `saveNetKey`), with a small pointer `ahead:<slot>` to it. The clock worker sends that key as a
  load starts (`netAhead`), before it works the network out (17-42 s on the China save), and the
  page shows the result through the same key checks, on the stored network; the network that
  arrives is compared with it: the same one takes its place with no second look, a different one
  takes the result down and is looked up as on any load.
- **Old saves convert on load** and their lines keep running (goal Saves 1 in `GOALS.md`).
- **Saves from the 0.6 preview** [T-7694, T-7795] have `rules: "next"` in the header. They open like any other; nothing writes the field now, and builds before 0.6 refuse it as a newer save.
- **The beta's saves** [T-5215, T-7482; `game/trackBuild.ts`, `workers/saveFile.ts` `betaSavesMoved`]: a beta series keeps its
  games under a name of its own (`BETA_CHANNEL`: its database, its localStorage prefix and the mark on its account games), so
  the main game never lists them. Once the series is released, `MERGED_BETA` names it and the main game takes its games in: the page moves each slot,
  with the records beside it, into the main database before the first list. The transaction that writes a slot also
  writes `from-beta:<beta slot>` with the copy's `at`: a beta slot the mark names is a spare and is deleted, any other
  comes in, as a new slot when its key is taken and a new version when its account game is here already. No main save is
  written over, and a beta slot is deleted only once its copy has been read back whole. A slot open in a beta tab (its
  Web Lock) or without room stays for a later visit, its account card hidden.
- **Games on the account** [T-988; `workers/cloud.ts`, `game/accountGames.ts`; the server's routes
  in shonei-server's `docs/trainworld-api.md`; notes/T-988.md]: while signed in (and only where the
  server's `/noritetsu/config` says `trainworldGames`), each slot is also kept on the account, the
  browser staying the working copy. A slot's tie is its record `sync:<slot>` in the same store
  (deleted with the slot): the game id (the leaderboards' id too, folded in from
  `trainworld.score-games.v1`), the account, the rev it last uploaded or downloaded and the slot's
  `at` then (the slot has changed here when its `at` differs), the last upload's time, and the
  given-way and kept-here-only marks. A slot first written while signed in is tied to that
  account; one made signed out is tied to none until the sign-in question (ui-panels.md "Account
  and leaderboards"). The device is one browser profile, a random id in localStorage
  (`trainworld.device.v1`). The main thread posts `{kind: "account", ctx}` to the clock worker on
  every session change; a 401 there posts `accountGone` back and the page signs out.
  - **Uploads** (the clock worker, after `writeSlot`): the save bytes as Download
    as a file writes them, the name, the card's facts (with `origin` and `edit`, T-2037) and
    picture. A save by hand goes at once with `force`; a rename at once; an autosave only when it
    holds a player change the account lacks (`editedHere`: the slot's `edit` above the record's,
    T-2030), at most every 2 wall minutes (`GAP_MS`), a timer sending what the gap held back; the
    page hiding sends at once (best effort) on the same terms. The clock's own saves go up with the
    next player change. A save over 4 MB is never sent (the server closes the connection past 4.6 MB).
    Every upload checks the slot's bytes first (`checkSave`, once per written copy; in the clock worker with
    the network decode), whatever the server: a damaged copy is marked and never sent, with the note "This
    copy is damaged, so your account kept the last good one"; one that could not be checked waits for the
    next try. A 422 `damaged` (a server with `trainworldSaveCheck`, for damage only its check sees, such as
    a network that does not start `TWT`, sent from the main thread) leaves the slot as it is: its record keeps
    the refused copy's `at` (`refused`) and the same note, that copy is never sent again, and the slot is
    checked here [T-3395].
  - **On load**: the start menu settles every slot it can lock before the worker starts
    (`settleOnStart`), and the worker again on start and on `online` (`settleSlot`): a slot with a
    player change here goes up; one without (the clock's saves at most) takes a newer account copy
    (slot record from the server's facts and picture; its bytes pass the check first, else the slot is
    left as it is and the game is listed as damaged, T-3395; what it held goes to its `pull` backup); one the account deleted (a tombstone) is deleted if it has no player change
    here, else kept as a new account game; one the browser cannot read gives its account game up ("A save the
    browser cannot read" above); deletions made here while offline are sent. The game
    opened is claimed (`claim`); a slot with no player change here behind the account is replaced
    in place (`loadGame` through the game's message queue).
  - **Conflicts** [T-2037, T-2030]: a slot with a player change here whose account game moved on, or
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
    lacks (an idle tab that opened the game and only ran its clock, T-2030), this device saves over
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
  - **Signing out with Remove** marks the account in sessionStorage (`trainworld.signout-remove`),
    goes to the start menu if a game is open, and there settles, deletes every slot of the account
    not changed since its last sync (never from the account; its score entry is forgotten here so
    its figures stay), then signs out (`removeOnStart`).
  - A page whose `/noritetsu/config` did not answer asks again on `online` and every 2 minutes.
  - `?new=1` syncs nothing; localhost syncs only with `?acct=local` or
    `?acct=live` given once. `checks/t988-cloud.mjs` runs it against a local server.
- **Plays and playtime** [T-1771; `game/playtime.ts`; the server's `docs/trainworld-api.md` "Plays and
  playtime"]: once `/noritetsu/config` says `trainworldPing`, a page with a game open (not the start menu)
  and its tab visible POSTs `trainworld/ping` to the account server at once and then every 60 s: a random
  id made per page load and held in memory only, a second random id kept in localStorage
  (`trainworld.browser`, never tied to the account) so the server counts distinct browsers and each one's
  days and minutes (Anita, 2026-11-06; forgotten after 13 months unseen), the zone the game began in
  (`gameStartZone`), the focused zone now (`activeCity`; the server counts minutes per city by it, T-3382), sandbox or not, the build; signed in, the session rides along like every call, so the server counts minutes per
  account. The server keeps per-UTC-day aggregates, never the IP; `GET /trainworld/stats` needs the admin key.
  Nothing is sent with `notrack` in localStorage (the website's owner opt-out; `?notrack` sets it,
  `?track` clears it), on localhost or from an automated browser (smoke, screenshots) unless the address
  has `?track`, and a localhost page also needs `?acct=local` to have a server. Failures are silent.
