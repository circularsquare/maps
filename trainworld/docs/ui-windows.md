[Back to the spec](../SPEC.md) · Interface: [panels](ui-panels.md) · **windows** · [inspectors](ui-inspectors.md) ·
[the network on the map](ui-map.md) · [demand views](ui-demand-views.md) · [building](ui-building.md)

# 8. Interface: achievements, saves, account, community, schedule, crowding and the start menu

The look and the hovers follow [ui-panels.md](ui-panels.md) "Look" and "Hover tags"; the words are in the messages
(`app/src/i18n/messages/en.json`).

## Achievements

[`game/achievements.ts`, `ui/Achievements.tsx`, `ui/inspector/AchievementsView.tsx`; design and
reasons in notes/T-2124.md] Goals for the whole game, each step kept once earned with the game second
it landed and never taken back (undo, a closed line or a fall in riders leaves it); the rings show the
figure now, so a fallen figure can sit beside a medal it no longer meets. A sandbox earns none, and a game made a sandbox
keeps what it had and earns no more.

- **Running** means status running with service set at some level. Only rail lines count unless the step
  includes other modes. Steps that rest on trips, riders or money are earned only on figures made
  once trips are calculated for the network as it stands: none while the status tag says trips are being calculated, while
  an edited line's riders are still to come, nor while edits made in a paused game wait for it to run. Steps that rest on what is built
  (borders, crossings, lengths, speeds, circles, corridors) and on hours played are earned at once. **Demand figures** use the average
  day of the latest whole final for the current network, including coarse zones. The Day choice changes nothing. A zone or
  cluster preview, a local edit result and cached figures cannot earn a step. The rings and Transfers hover keep the
  last calculated figures while trips are calculated after an edit. Network figures are checked as the
  world changes, profits on each final and as each game hour turns. Outside a sandbox, each final result
  updates the rings and checks unearned demand steps once. Renaming, recoloring and adding blueprints
  leave these figures alone. If the attractions or drawn track arrive later, the missing input triggers a
  new check for that result.
- **Tiered** (each tier a step): **Cities served** 2, 10, 25, 100 (regions, the Cities tab's rows, with a
  built station where a running line stops and at least 1,000 transit trips a day of any kind of line; so known once demand is final);
  **Trips per day** 1M, 10M, 100M, 300M, 1B (the All cities row's
  transit trips a day); **Busiest station** 500k, 1M, 2M, 5M boardings a day at one station complex;
  **Busiest line** 500k, 1M, 3M, 10M riders a day on one line. A jump over several tiers records each
  and toasts the highest.
- **Firsts**, in this order: **Over the border** (a line with stops in two countries, each stop's zone's
  country), **Bicontinental** (two continents, `game/continents.ts`: UN M49, the Americas split at
  Panama, Russia at 60°E, Kazakhstan at 51.5°E, Egypt at Suez, Turkey at the Bosporus and Dardanelles),
  **Sea crossing** (a line whose path crosses 10 km of unbroken water at any level, bridge or tunnel),
  **Longest road** (a line 5,000 km long), **String of pearls** (a line 3,000 km long whose profit over the
  past 24 hours, as for Money train, is above zero), **Money train** (a line's profit over the past 24 hours, the
  Lines tab's Money figure, of $200M), **Yacht** (a ferry line's profit over the same 24 hours, $5M), **Bullet train** (a train reaching
  300 km/h), **City circles**
  (a whole circle line of 10 stops: it closes on its first stop, turns back nowhere partway and stops
  at no station twice; a stem or a loop-back partway does not count), **Transfers world** (transfers per trip at least 1, over at least
  100k trips a day, including transfers at roadside bus stops. Its hover while unearned adds the figure now),
  **Transit city** and **Transit paradise** (a region whose trips within it are 20% by transit, its 20% goal, and 50%;
  `CITY_STEPS`), then **Bus city**, **Tram city** and **Water city**
  (a city where boardings a day at its stops on bus lines make 10% of its trips a day, on tram lines 10%, on ferry
  lines 2%: the demand figures hold no riders per kind of line, so a trip that changes lines counts at each boarding; a
  bus or ferry stop belongs to the zone it stands in; the best city's share is the figure),
  **Grounded** (a region whose trips to and from other places, both ways as the city view's "To other
  places", are 20% by transit, over at least 100k such trips a day), **Sleeper** (riders who stay 12
  hours on one train: of the riders on a stretch, all but those who boarded since an earlier stop were
  aboard there, and at least 1 a day must be sure to ride that long),
  **Money pit** (a loss of at least $50M over the past 24 hours on any running line, including buses and
  ferries, with paid days starting at least two days ago. As for Money train, fares minus running costs
  and upkeep exclude construction and new vehicles), **Scenic route** (a running rail line without a loop,
  at least three times the straight distance between its first and last built stops, at least 20 km apart),
  **Tourist** (100 distinct attractions within 500 m of served stations), **Equator** (a running rail line
  reaches both sides of latitude zero), **Trains town** (a region with fewer than 1M trips a day and at least 20% by transit),
  **One seat ride** (under 0.2 transfers per transit trip on at least 10M transit trips a day, counted as
  for Transfers world), **Everything station** (running train, tram, bus, ferry and cable car lines at one
  complex. All other rail modes count as trains), **Octuple tracks** (eight tracks used by running lines
  side by side on one piece or in one snapped bundle, counting only constructed tracks at their chosen spacing),
  **Cable car city** (6% by cable car, as for Water city),
  **Stairs world** (built stations on five levels in one complex, rounded to whole levels),
  **One line wonder** (3M transit trips a day with just one running line of any kind),
  **Stations world** (1,000 served stations in one region), **Grand central** (ten distinct running lines
  of any kind stopping at one complex). Tourist and Stations world count built stations served by a
  running line other than a bus, including ferry ports. These station and track counts use final trip results.
  **trainsfan** (100 hours played in
  this browser: `game/hoursPlayed.ts` counts the seconds a game is open and the tab visible, as the plays ping
  does, in localStorage `trainworld.played`, across saves; each save earns the step
  itself; its hover while unearned adds the hours so far).
  **An earned step stays earned** (Anita, 2026-11-10): the save's record is only added to, so a rule made
  stricter later takes nothing from a game that already has the step.
- **Other games** [T-8346]. A step missing here but earned in another game saved in this browser
  has a pale medal, even for a hidden first. Hover for the name of the most recently saved game
  with that step. Sandboxes, modded games and copies of shared networks contribute none. Deleting
  a save removes its contribution. Only steps earned here count toward n/N, points and notices.
- **Hidden firsts** count in "n/N" only once earned here, then appear
  like the others (no rule hover, since none was shown). A grey button under the list adds
  the ones still missing in every game, muted like the other unearned firsts, after the rest, and takes them out again (the
  list is closed again each time the view opens, and the "n/N" stays as it was). Gold medal, name, and a hover of what earned
  it. Three kinds. **Corridors** (`CORRIDORS` in `game/achievements.ts`): one network of running lines, joined
  where two lines share a station or a complex (the places a rider changes), has a built station at each
  end, worked out when the running lines or stations change. All Japan (Hokkaido to Shikoku by position
  inside Japan), Orient Express (the Paris zone to the Istanbul zone), Transcontinental (New York to San
  Francisco zones), Trans-Siberian (a station in western Europe, a list of countries, to one in Russia at
  or east of 104E), Trans-Andean (Santiago to Buenos Aires zones), Cape to Cairo (Cape Town to Cairo zones),
  The Ghan (Adelaide to Darwin zones), Silk Road (Istanbul to Xi'an zones). **Shares** (`NATIONS`,
  `EUROPE_SHARE`): the transit rides a day in the built zones of a region (final results, the average day) over
  its people times 3 rides each (the world share's rule): Grand Tour is 5% of Europe (by zone,
  `continentOf`: Russia west of 60E, Istanbul's zone counts), and one per country with the most play,
  each at its own share and named for its national rail agency (the list is `NATIONS`; how the shares were set: notes/T-3037.md).
  **Named crossings** (`CROSSINGS` in `game/crossings.ts`): straits, Alpine passes and the Darién
  Gap, each a gate polyline along its water channel, crest or border; marked when a running rail line's path crosses it. The Bering
  Strait waits until a line can cross 180° longitude.
- **Achievement shop** [T-5266]: each step pays once, including each tier and hidden step.
  Achievement point counts have a star after the number, including prices and awards in hovers.
  Hover a medal or its empty place for the award. Total beside the medal count sums the
  current awards for recorded steps (104 steps worth 1,255 points in all, by key in `game/shop.ts`)
  and each region's saved goals. At 10%, 20%, 30%, 40% and 50% transit they add 1, 2, 3, 5 and
  10 achievement points respectively, 21 in all (`game/goalRules.ts`), twice that in a region with over 10M
  local trips a day and three times over 30M (the fixed list `game/big-regions.json`, which only moves a region
  up). Old goals count immediately.
  Click the square shop button beside Total to see Unspent, the total minus current prices of distinct
  purchases, floored at zero. A price change never takes a hat away. Buy requires enough unspent
  points. Return removes the item and its cost. Neither affects cash, network undo or leaderboard
  scores. Click a picture to preview the hat on three smiling riders.
  Cat ears cost 10 points, Flower crown and Bunny ears 15 each, Conductor's hat 20, Cowboy hat 25,
  Frog hat 30, Wizard hat 40 and Gold crown 50. Modded games use the same local awards and prices.
  In a sandbox “Sandbox games don’t earn achievements.” replaces the totals and shop under the title.
  The medal count and progress rings still show. Copies keep awards and purchases independently. A fresh game from a network
  starts with neither.
- **Medals**: a disc in the tier's metal on a ribbon in the achievement's colour. Tiers take
  bronze, silver, gold, platinum and emerald in order (four-tier ones stop at platinum); every first is
  gold. Colours (`achievements.css`, a light and a dark value each): Cities served blue, Trips per day
  red, Busiest station orange, Busiest line green, the firsts purple.
- **Players' share**: the hover of every listed step ends with the percent of players who have it once the
  server (shonei-server `/trainworld/achievements`) has answered with at least 20 players; none before.
  The game sends each key once per browser (`game/achievementCounts.ts`; design in notes/T-3038.md).
- **The view** (selection `achievements`): each tiered one a row with its
  name at the top left, under it a place per tier holding the tier's medal once earned or blank space
  where it would go, no outline, so the earned medals keep their places (hover the tier, and once earned when, on the game clock), and at
  the right a ring in the achievement's colour on a pale
  track of it, filling clockwise from the top from zero toward the next tier, the figure now in its
  middle and the next tier small under it; past the top tier the ring is full and the figure
  alone (hover, for the busiest station or line, which). Then, after a gap, the firsts, earned ones first and the rest after them, each
  group in the list's order: a gold medal once earned, else an outline in its place, the name, the day at the right; one not earned is
  muted with its rule in the hover, an earned one's hover says what earned it and when.
- **Region achievements** opens from the globe button beside the title. Each region has a colour for its highest
  transit share goal in this game. A region with no goal yet keeps the land colour. Higher goals have
  darker shades in the light theme (pale green through teal and blue to violet) and lighter shades in the
  dark theme (blue through teal and green to pale yellow). A sandbox contributes none. Include other games
  starts off and appears only when another eligible game saved in this browser has a goal. Tick it for the
  best across games, with the same exclusions as pale medals. Hover or tap for the name, best goal and the achievement points its goals give.
  A dot marks a region until its outline loads or while it spans less than four pixels. Drag to pan and
  use the wheel or pinch to zoom. Reopening starts at the whole world. This map and the real network
  picker draw water from the game's coarse world water mask (`world.water`) over the region colours
  and borders, under the markers. The regions work while the mask loads.
- **The toast**: at the map's bottom left, above the tool notes (`#tools`): the step's medal (the highest tier's, or gold for a first;
  the folded one the accent's medal icon), the name in bold, one muted line of what was reached. Held 10 s (the pointer over it holds
  it), then a fade, in real seconds. Up to three stacked, newest at the bottom, the next shown at least 1 s after the
  last. A region reaching goals gets one accent star with its name and highest new share. A click
  opens that city for a goal, the achievements view for a medal. More than three waiting awards fold
  into one count naming achievements, goals or both. Goals alone open the Cities list, any medal opens
  achievements. The first notice in a batch plays a short sound, quieter for goals alone. Other
  visible awards suppress repeats. Notices and sound wait
  while the start menu, the saved games, a confirmation, the leaderboards or the account panel is up, or
  the tab is hidden, and go with F2. A phone held upright shows one at a time, its line cut to one.
  Sandboxes get no award notices. Opening a game with running lines records goals quietly on the
  first final result, including the new 50% goal for regions then at or above it.
- **Saves**: the header's `achievements`, by key (`cities:10`, `trips:1000000`, `border`), each with
  `at` and what earned it (`of` a name, `v` the figure, `in` the countries or continents; a corridor's
  `of` and `in[0]` its two stations, a share's `of` the country code). Starting or opening any game
  records steps quietly through the first complete trip and profit figures, then announces new steps.

## Saved games

[`ui/SavesPanel.tsx`, `ui/saveRun.tsx`; save format and slot rules in
[architecture.md](architecture.md) "Saves"]

### The panel and its cards

- The panel stays open through the checks. Here, on the start menu and in Community,
  a spinner shows under the choice after 150 ms, then the reason
  if it fails. Closing the panel or
  Community, or going Back in Community, cancels the choice. Only the newest choice
  can begin a write or open a game. Writes queue, so a copy already being written can finish
  without opening. Messages during play avoid advising a reload that could lose edits.
- The floppy disk button left of the gear, or the top bar's Autosave off notice, opens a centred
  panel over a dimmed page, closed by Esc, its close button or a click outside.
- **The head**: the title, one icon, then Close. Where accounts are on, signed out a
  crossed cloud that opens Sign in, signed in a cloud that opens the account
  panel over this one. Where they are not (a localhost page, or no answer), no icon, except a
  crossed cloud that says these saves can be lost if the disk fills up while the browser
  refuses to keep the site's storage (`navigator.storage.persist`, asked once a slot is written,
  which Chrome grants or refuses without a prompt; `game/saveSafety.ts`).
- **Above the cards**, two buttons: New game (accent border) shows the new game
  sheet (below) in the panel; its Start closes the panel and opens the new game,
  its Back returns to the cards. Open a file asks
  nothing: it closes the panel and opens the file's game in a new slot, the game being played saved
  first (the slot rules in architecture.md). While a game is open, a door-and-arrow button at the row's right saves it, lets it go and
  reloads to the start page (`leaveToMenu`). On a test page, whose game has no card, a copy
  icon follows them. Each of these, and Open and Open as a copy, reloads the
  page into its game ([ui-panels.md](ui-panels.md#loading) "Loading").
- **One card per game** (architecture.md "Versions of one game"): every slot of one origin,
  the account's games of it not in this browser and their backups are one card, showing the slot
  being played if it is one of them, else the version with the latest player change; the card is
  that version's (its name, picture, facts and buttons). Cards are ordered by their latest save,
  newest first.
- **A card's picture** is of its network, drawn by the clock worker when the
  slot is saved, on the land colour of the theme it was saved in. The card
  shows it in the theme now set, whichever it was saved in: the page recolours the picture's land,
  rule and grey track to the other theme's and leaves the lines' colours, and the names over it use
  the current theme's ink and land (`ui/thumbShade.ts`).
  It is one panel per city with stations (each station in its zone by the coarse outlines,
  [zones.md](zones.md) "A place's zone"), the most stations first, at most four, leaving
  out a city with under 8% of the biggest one's stations (a fringe of its network). With more than three cities to show, the fourth
  panel is the whole network instead, framed on everything built and named so, with all its stations. Each panel
  frames its city's stations (at least 3 km across, room left at the top for the name) and draws
  all track in grey and each line in its colour that falls in it, so a line to another city runs
  off the edge; stations are not drawn. The city's name is text over the panel's top
  left in that theme's ink with a land-coloured halo, and with two or more panels its station
  count under it; the hover gives both. A network with no station in a city is one unnamed panel
  over all of it. A slot with no stored picture says so until it is next
  saved; a card of an account game whose picture is still being fetched says it is loading.
- **Its facts**: the name, when it was saved (the game being played says it was autosaved, or just saved after a save by hand while that
  is the last write; exact time on hover), the game version it was saved in (slightly red
  when older than the running game, blue when newer, each with a hover saying so), the game day, the cities its
  stations are in, lines, stations and cash. A save records the version that wrote it (newest entry of the update
  list); one saved before 0.5 reads the newest version published by its save time.
- **Buttons** sit at the card's bottom right, icons first, each icon with its hover, on the row of the versions line when there is one:
  - **The Playing card**: a pencil after the name, the Playing mark, then copy, download
    (`trainsworld-nyc-day-12.save`),
    bin (asked first as below, adding that the game ends and goes back to the start menu) and Save.
    Deleting the game being played removes the slot, its backups and the account's copy, stops
    autosave writing it again, and reloads the page to the start menu as a page opened with no game
    chosen (`ClockClient.leave`, worker `deletePlaying`).
  - **Every other card in this browser**: download (its last save in this browser, read from
    storage as it is, so also one that is damaged or from a newer version) and bin (asked first), then Open (accent border; closes the
    panel and loads it).
  - **A card's bin deletes the game**: every copy with its backups, after a question that names the game, only what other versions
    and backups there are, and where they go from (this browser, the account; both when a slot is tied to an
    account, signed in or not, as the account's goes at the next sign-in), with Delete (in the red of negative
    money) and Keep; deleting a game of 100 or more stations asks for its station count typed first (`DeleteAsk`). The game being
    played goes last (`deleteVersions` in `game/accountGames.ts`, shared with the start menu). The account's
    copies are recorded as owed before anything is deleted here and leave the card at once; until the
    server takes a deletion, the account's list read in this browser leaves that game out, so a
    deleted version never comes back as a game only on the account. When the server cannot be
    reached, the panel (or the start menu, after the Playing card's delete) says the game is still on the account
    until it can be, and the deletion is sent at the next load.

**Memory a game takes** (`game/memoryEstimate.ts`): a line under the facts of every card with stations, from the
station count (1.64 GB plus 0.8 GB per 1,000 stations plus, per solving worker past the first, 0.1 GB and 0.3 GB per 1,000
stations, as many as the pool's memory rule lets run and, past the first, only while they fit in the budget; within about 20%). Where the
browser reports the device's memory (Chrome, Edge) or is 32-bit, a game over the budget
shows it in red and its Open (saves panel and start menu, not the versions list) first asks, saying what the game needs and what the
device has, with Open anyway and Cancel. On a phone or tablet whose browser reports no
memory (every iPhone and iPad browser, iPadOS Safari told by its Mac user agent with touch; Firefox on Android) a game of 1,600
stations or more is red and asks (why 1,600: notes/T-3940.md). Elsewhere (desktop
Safari and Firefox) the line is plain and nothing asks. On the start menu the saved game whose load last died in this browser
asks too, whatever its size (until it loads with its trips).
This is separate from the refusal, which judges a save by its zones and still blocks a game no worker can hold
([ui-panels.md](ui-panels.md#when-it-fails) "A game too big for the device is refused").

### Card actions

- **Rename**: the pencil or a double click on a card's name (any card) puts a box in its
  place with the name selected; Enter or leaving the box renames, Escape puts the name back.
- **Make a copy**: the copy is made at once, named after the game, and becomes the Playing
  card with its name box open and selected; Enter or leaving keeps what is typed, Escape keeps
  the given name. The page does not reload.
- **Save**: the Playing card's Save, or Ctrl+S anywhere in the game, writes the slot now,
  autosave on or off; then the facts line and the tool notes say it is saved. In a tab whose autosave is off because the slot is open
  in another, Save takes the slot over: this tab autosaves from then on, and the other says
  autosave is off there until a save by hand there
  takes it back (architecture.md "One writer per slot").
- **Games on the account** (architecture.md 11 "Games on the account"), only while signed
  in to a server that keeps games: after the Playing card's save time a small cloud, its hover the time the account's copy was saved,
  or a crossed cloud in the warn colour whose hover gives the reason it isn't there (offline, server not reached, the account full, the
  game too big); nothing while another device
  has the game (the panel's callout and the top bar say autosave is off here because of it,
  and Save takes it back, its hover saying autosave stops on the
  other device). Another card whose game another device opened or saved in the last 10 minutes
  says it is open on another device (the time on hover). A game not tied to the account (kept here
  only, made signed out, or another account's) has a crossed cloud after its name; on one tied to no account it is a button that adds the
  game, which goes up at once (the start
  menu's cloud is not a button). A game whose versions are all on the account and none in this
  browser is a card of the server's picture and facts, a cloud after the name, download (the account's copy as stored, also one
  that does not open), bin (asked first) and Open (downloads it into a new slot and opens it as Open does).
- **Other versions and backups** (`VersionsLine`): a card with more than its own save ends in a line
  that counts them, with a chevron
  before it; a click opens or shuts the list under it (kept per game for the visit, in the panel
  and the start menu alike). The list has a row for each other copy of the game, newest save first, and under each copy,
  indented, its backups, newest first; the backups of the card's own copy come before the other copies.
  - **A copy's row**: when it was saved, the day and stations where the version
    knows them, the version coloured as on the card, a bin, and Open. The copies are the game's other slots in this
    browser (Open opens that slot, which stays as it was until changed) and its account games not in this browser (a cloud
    after the text; Open downloads it into a new slot). The bin asks
    in the row, naming the version's backups and where they go from, as for the whole game, with Delete version (red) and Keep.
  - **A backup's row**: the same, marked a backup, with Open and no bin: it goes with its copy. In this browser: up to four
    tiers reaching back about 10 minutes, an hour, a day and a week, and the one from
    before the account's copy last replaced the slot; the hover says which.
    Signed in, also the account's (time only; a cloud). Two records of one save are one
    row, and the copy's own save is none. A game converted from 0.4 lists its original here, always with a version ("v0.4"
    when the exact one isn't known). Backups over 30 days old are deleted (architecture.md "Old backups go").
  Opening a backup makes a new slot under the game's name, another version of it. Nothing opened
  writes over another version. A failed download, and one whose copy is damaged, each says so.
- **A damaged game** (architecture.md "Damaged saves"): its card's facts end in a red line that says the save is damaged, or that the
  account kept the last good copy when the account refused it (also the playing card's crossed-cloud hover for that one). Its list
  starts open, the first of its backups marked the last undamaged copy, with a button that opens it (a new slot, as a backup opens);
  with none, a muted line under the card's foot says so.
- **A save the browser cannot read** (architecture.md, the same name): signed out, or never on the account, its
  card has a stand-in name (its own was only in that record) with the damaged line and its copies in this browser
  listed open. Signed in with the game on the account, the card is the account's copy, and the broken save is the list's
  last row with no Open and no bin (the bin would take the copies kept under it). The list
  starts open when a copy in this browser has a later change than the card's version.
- **A game that failed to open** (architecture.md "No slot is written over"): the page is back on the
  start menu, whose grey line names the game that could not be opened, once (a file, a
  backup or a viewed network: the reason alone), and the card's red line gives the reason until the game opens:
  damaged, could not be opened (with the panic), or the device's out-of-memory line.
- **A game saved by a newer version** (architecture.md "Saves from a newer build"): it does not
  open; the card's red line (and the start menu's line) says to reload the page to update. The same line is the card's red line and the
  account mark's hover when the account holds the game
  from a newer version, so this build does not upload over it.
- **Copy to another game** (`CopyTo` in `ui/SavesPanel.tsx`): the selection bar's Copy opens the panel under
  that title, with no head icons, New game or Open a file: a muted line saying the selection is added as blueprint the next
  time that game opens in this browser, then the card of every other game (the one being played left out, account
  games included) with its picture and facts and one button, **Copy here**. Once copied the card says so (with how many pieces could not
  be copied) and has Open, which opens the game as Open does. Deleting a whole game (a card's bin) deletes what waits for it.
- **Leave page?**: closing or reloading the page asks first (the browser's own question)
  only while a change the player made could not be saved: autosave off in this tab for any reason
  above, or a failed write.
- A page opened with `?new=1` does not autosave: the top bar says so, and that a copy keeps the game (the only place it is said);
  it marks no card Playing, and the copy icon above the cards gives the game
  a slot of its own, which autosaves from then on.

### A new game

**A new game** starts on day 1 at 07:00 with $10B, empty or (a sandbox) from a real network, on its
start city's registry centre and zoom, or on the world map (centre 20° E 30° N, zoom 1.8: the
Americas, Europe and East Asia) with no start city; a start from the player's location is centred on
it (below). Opening the page shows the start menu (below), with the commit count of the build muted first in its foot
(`__TW_VERSION__`, vite.config.ts; "dev" on a dev server).
The address bar never carries the map position. The tab remembers its last view (sessionStorage), and
a reload starts the map at the registry centre and zoom of the city or zone that view is in, or over
New York with none. An incoming link with a `#zoom/lat/lng` hash starts the same way and the hash is
then removed from the address bar; other URL parameters are untouched.

**The new game sheet** (`ui/NewGame.tsx`), the start menu's and the saves panel's:

- **Mode**: Normal (lit to begin with) or Sandbox, two buttons, each with a hover saying what it
  means. A sandbox is the normal game with nothing refused for money and the cash hidden; demand,
  fares, running costs, line money, the Money tab, points and stars are worked out as in normal, but for the
  border multipliers a sandbox can change in the country view.
- **Start in**, three ways separated by a small muted "or". First five suggested cities (`startCities`,
  `game/startCities.ts`) and Current location, one lit at most; New York is lit to begin with. The five are New
  York, London and Tokyo, then the two biggest cities of the player's country (`homeCountry`, below) that aren't
  among those, then Paris and Guangzhou as needed to make five. The two are written down for the countries in
  `NAMED`; any other country's are its biggest by the size the search ranks by. A click on a lit city keeps it
  (Choose on map is the way to no city); a second click on Current location unlights it. Current location shows only where the browser can
  give a location (a secure
  page with geolocation); the browser asks the player itself. While it waits the button says
  so; a refusal, an error or no answer in 15 s leaves the sheet as it was with the button
  saying the location is unavailable (a click asks again; an answer after the 15 s still counts). A
  location starts in the zone whose coarse outline holds it, else the zone with the nearest centre
  among those whose box comes within 40 km (`ZONE_REACH_M`), the camera on the location at the zone's
  registry zoom; farther from every zone it is a start on the map centred on the location at zoom 4
  (`zoneForLocation`). Then "Find a city", which lists up to eight of
  the registry's cities and zones whose name has a word starting with the text (case and accents
  ignored, so "hague" finds Rotterdam [The Hague]), biggest by local trips first, each with its
  start tier (easy, medium or hard) in light text after the name, whose hover says
  whether many, some or few trips begin and end within 10 km of the centre (`game/startDifficulty.ts`;
  zones.md "Start tiers"), and its
  country (the registry's code, named by the browser). Up and down move, Enter or a click picks;
  a pick of one of the five lights its button. Then Choose on map, lit while nothing else
  is picked: the game starts on the world map (its tutorial card begins with zooming into a city) with Homes on and every realm shown
  (zones.md "Realms"), so the zones' zoomed-out bubbles show and take a click as anywhere (ui-demand-views.md
  "Zoomed far out").
- **Real world network** (a sandbox only) opens a map of the shipped networks. On a computer its window is
  60% of the region goals window's width and height (at least 560 × 420 px); on a phone it fills the
  screen. Drag to pan and use the wheel or pinch to zoom in to individual cities. The background shows land and water as on the region
  goals map. It opens on the world or fits the picked regions when reopened. In a window taller than it is wide
  the world view fills the height, centred on the middle marker. Regions with
  a network have a marker, filled when picked, whose name has the room before an unpicked neighbour's. Tab visits
  markers in name order. Enter or Space picks one.
  A click takes the closest marker within 12 px (20 on touch), then the region underneath. Pale regions
  and the sea leave the pick alone.
  The pick is a list of regions in the order clicked, with no limit. A click adds a region, and a second click on it
  or its cross in the list above the map takes it out. **All of Taiwan**, shown while part of the country is picked,
  adds the rest of it. **Clear** empties the pick and keeps the start city. The two stand before the list,
  outside its scrolling box. The first picked region is the start: the game opens there and is named after it.
  **Done**, at the window's top right, has the focus on opening and takes it back when the focused button
  disappears. Done, Escape or a click outside closes just the picker and keeps the pick.
  When a whole country and nothing else is picked, the list, Start button
  and slot use the country name and the city search stays blank.
  Picking another place clears the pick. Switching to Normal from a whole country
  keeps its start city and clears the pick.
- **No running side control** (`game/runningSide.ts`): the sheet never asks. The game's running side, for
  trains, trams and buses alike but for the buses of some real networks (world.md "Running side"), comes from the shipped save for a real network. An empty start uses the
  side the start country's railways keep to. On the world map (and at a location outside every zone), the sheet
  uses the player's own country from the browser's time zone, then its language's region (`homeCountry`, no
  permission prompt), else Right. Settings' "Trains run on" changes it later.
- **Start**, naming the network or zone picked or located, bigger than the other buttons and centred in the sheet's last row, with Back at its
  left. It starts once however often it is clicked. While real networks download, the choices above it can't be changed,
  and closing the sheet gives the start up. If one cannot be downloaded, a line names it (its one picked region, or the
  country where several are picked), nothing starts and the sheet stays.
- The slot is named after the start ("Tokyo", "Tokyo sandbox", "World", then " 2" and on).

## Account and leaderboards

[`game/account.ts`, `game/accountGames.ts`, `ui/AccountPanel.tsx`,
`ui/Leaderboard.tsx`; server routes in shonei-server's `trainworld.go`, `trainworld_games.go` and
`docs/trainworld-api.md`; notes/T-972.md, notes/T-988.md]

- **Optional.** Signing in is never needed to play. The account is noritetsu's (Google, or a
  username and password with an optional recovery email), kept under noritetsu's storage key, so on
  anita.garden one sign-in serves both pages. The server is market.anita.garden on anita.garden; on
  localhost none unless `?acct=local` (a shonei-server on 127.0.0.1:8083) or `?acct=live` was given
  once (remembered per browser, `?acct=off` forgets it). The icons show only once
  `/noritetsu/config` answers with `trainworld`; with no server, or an older one, there is no icon
  and no other request. Google's script loads when the account panel first opens.
- **Account panel**: the account button (top of Settings, start menu; not in the tab bar), or Settings' Account row, opens a centred
  modal like the saves panel. Signed out: Google's button, then username and password with Sign in, Create
  account and Forgot password; Privacy and Terms (`public/privacy.html`, `terms.html`). Signed in:
  the account's name; under it, while the server keeps games, how many games and how much of its space it holds (hovers: the 50 games it
  keeps at most, and that backups count too); then, when the games list carries `played` (seconds), the time played and, when
  `/trainworld/me` says `nameHidden`, a red line asking for another name; then the **flag and display name** (when `/noritetsu/config`
  says `trainworldFlags`): the flag, or an empty 4:3
  outline while there is none, then the leaderboard name and, once the account has a name and the server says
  `trainworldRename`, **Change name** at the row's end: a field with the name in its place, Save and Back;
  the server allows two changes a day (a first name, set by Join or Share, is not one), and past that the row says when to try again, as
  Join and Share do when they would change it. The flag opens a picker over the page (under the flag or above it when there is more room,
  free to reach past the panel): No flag (only while
  one is picked), the country the player is probably in, then every country, then other places (the EU, Amsterdam,
  Chicago, Washington, D.C., New York City and Japan's 47 prefectures, each with its country in grey), then the game's
  own few last (Train, Earth, Pride, Transgender, the UN, Pirate, Checkered); a gap between groups, each by name in the
  player's language. Typing filters (start of any word of the name or of a place's country, or the code); a pick is
  saved at once; Esc or a click outside closes it. The probable country is the browser's time zone's
  (`game/tzCountry.json`), else its first language's region. Codes from a newer flag list than the server's
  (`flags.json` `set` against config `trainworldFlagSet`, 1 when absent) are left out of the picker. The list is
  `game/flags.json`; the pictures `public/flags/`, all 4:3, and the server's list are written by `tools/flags.mjs`
  (sources in notes/T-3269.md). For a password account the recovery email (red when there is none) with Save email, Remove and Change
  password, then Sign out and
  Delete account (asked first: its games, leaderboard entries and noritetsu rides go too, games in the browser stay; the browser's slots
  are then tied to no account). Saving or removing the recovery email and deleting ask for the current password, and a
  Google account deletes through Google's button instead.
- **Signing out** signs out at once; the account's games stay in the browser,
  tied to it, and sync again at the next sign-in. Signing out or changing account (not renewing the session) empties
  what the page holds for the account (`accountId`, game/account.ts): its games list, leaderboard name and board
  rows, shares and Share dialog, feedback threads and friends; bookmarks stay with the browser. An answer to the last
  account's request is dropped with no message (`api`, and the games list in game/accountGames.ts), and a share still
  being prepared is not sent.
- **The sign-in question**: signing in, or a load already signed in, with slots tied to no
  account (made signed out, never answered) opens the account panel on a question whether to add them, with Add (lit) and Don't add;
  Don't add asks once more, saying games kept only in this browser are lost if its storage is
  cleared. Added
  games go up at once; kept ones are never asked about again and carry the crossed cloud.
- **Scores**: while signed in, each normal game in a browser slot sends its points (the forecast weekday's, the All cities row's figure),
  its best 64 cities' points and its weekday profit in US$ (`dayProfit`: the weekday's fares minus running costs and upkeep, the edit
  note's profit figure; no new trains, construction or loan), with the same for each of those cities (`dayProfitByRegion`), when they
  change and at
  most every 2 wall minutes (at once on the first send and when the page is hidden), joined or not.
  A `?new=1` page or one whose slot is open elsewhere sends nothing. Each slot has a random game id
  in localStorage (`trainworld.score-games.v1`), or the id of its game on the account when it has
  one, so one id names a game's save and its figures. A game that turns sandbox sends that once and is
  never listed again; one that was always a sandbox sends nothing. A slot deleted in this browser
  takes its figures off (on the next signed-in load if signed out then).
- **Modded games** (`game/modded.ts`): a game played in a page that is not the published game is marked
  modded in its save (`modded`: the reasons, never removed) and never ranks: the page sends the server's latch once
  (`{mode: "sandbox", modded: true}`, even with no figures sent before, so an older build can't list it either).
  **Load a mod** (the puzzle piece beside Settings on the main menu or after Back in a running game's New game sheet)
  opens New game with a preview of a local [settings file](modding.md). Starting marks just that game
  and its copies. The active card in Saved games lists the reasons, including in a sandbox.
  The button is off in 0.6 (`MODS_SHOWN` in `ui/NewGame.tsx`).
  [Web page mods](modding.md#mods-that-are-a-web-page) in Settings never mark a game. Names and colors they change stay in the save.
  The page itself is marked when a mod calls `trainsworld.markModded("<name>")` (always defined; the page's own mark goes on every
  game it plays after, the open one and any loaded or started), when the page is served from a site other than
  anita.garden or a local or home-network address, or when the build came from the public repo
  (`unofficial-build.txt`, which tools/opensource adds). A build stamp is never compared page side: 8800 and dev
  servers carry unpublished ones. The mark survives a file, Make a copy, a backup, the account and a share's copy.
- **Only the published game's scores**: each normal send carries the build's stamp (`build`,
  `__TW_BUILD__`). The server keeps them only from anita.garden with a stamp on the site's `builds.json`, which
  `tools/deploy.py` writes at each publish; a refusal (426 `unpublished`) stops this page's sends for 10 minutes.
- **Leaderboards**: the trophy opens a centred modal. Against a server whose config says `trainworldProfit`, a
  Points / Profit switch sits at the top: Profit ranks weekday profit on the same places as points
  (the shown currency, short, exact in the hover), and only a figure above 0 has a row; a
  city's is the game's profit split as the region ledgers split money, a country's, region's or continent's its cities' summed, losses
  included. The switch keeps the place picked. Then a picker (World, then up to two continents, two countries and two regions in
  this game, then its cities by points; typing searches continents, countries, regions and cities, continents and countries by their name
  in the player's language or in English; continent and region boards show once the server config says `trainworldRegionBoards` or
  `/trainworld/boards` lists them), the top 50 (rank, name, points short, the
  exact figure in the hover; the person's flag after the name, its name in the hover; a long name is cut, the flag never), the player's own
  row under them when lower. At the bottom: Sign in to be listed (opens the account panel), a name (at most 24
  characters, the map games' name filter on the server) with Join, or Leave the leaderboards (the
  name is kept); a line says why a sandbox game, a modded one or a refused version is not listed. Each person shows once per
  board. A game counts at the figures it last sent, not its best, sent only from a whole final solve of the
  network as it is (every accepted edit has reached the trip calculation, no solve running or held, never the past
  24 hours' stand-in; the score on screen takes the same finals,
  `scoreSettled`); on each board the person's
  row is their best game there. Anita's feedback inbox has a Leaderboards tab that sets a cutoff date:
  games last sent before it count on no board until played again. Country (`country_<cc>`), region (`region_<realm>`, multi-country or
  split-country realms) and continent (`continent_<id>`) boards rank a game by its points or profit summed over that place's
  cities (the same per-city figures the city boards use; the server maps city to country, region and continent with tables
  made by `tools/country_table.mjs`).

## Community

[`game/community.ts`, `game/sharedSave.ts`, `ui/Community.tsx`, `diagram/shared.ts`;
server `trainworld_community.go`, its `docs/trainworld-api.md` "Community"; notes/T-2887.md]

- **Shown only when the server says so**: `/noritetsu/config`'s `trainworldCommunity`, or in preview its
  `trainworldCommunityPreview` on a page opened with `?community`. Otherwise no button, and a share link opens nothing.
- **Community** (people icon in the head of the saves panel and of the leaderboards, and in Settings between Help
  and the account button), with the upload icon in its head to share the game
  being played. Tabs, then the place: Random is a shuffle (Shuffle for another); Newest (shown only when the server config says
  `trainworldCommunityNewest`) is the newest network first, one per person, paged like Random; Biggest is
  by points in the place, one per person, never a sandbox game (a note under the list says so), top 50 ranked as the leaderboards are;
  Most liked is
  by likes, equals in random order (the panel's seed, kept while it is open), one per person, top 50; Bookmarked has no place or search
  (each card and opened network has a bookmark button, kept in the browser and, signed in, on the account, merged once per account; a
  hidden or deleted network drops out of the list). The place is the world, a city, a country (as
  the country leaderboards have it) or a region: a realm (`game/realms.ts`, the names the map's realm buttons use)
  that is more than one country or part of one ("Benelux", "US west"). Typed, the picker finds every city, country
  and region; empty, it offers the world and the playing game's countries, regions and cities. A share is in a place
  when its game has points there, valued at their sum there. Twelve cards a page, each a shared schematic painted
  small with its title in bold and the player's name after it in grey, their flag after the name (a share from before titles shows the
  name alone, in bold),
  its biggest city in the place, points, lines and stations (the game's own counts,
  bus and ferry included, as the saves list shows them), then the release the network was shared from: plain grey on
  the card, the saves menu's version tag (colored when older or newer) once opened. For shares without a recorded release,
  the date last shared gives the series (v0.3 or v0.4). A card opens the drawing to pan and zoom, with the
  **Calculate trips** tick and View (both when the sharer let others open a copy), Copy link, Report and the heart.
- **Search**: a box at the right end of the tabs' row (on a phone, beside the place picker),
  shown only when `/noritetsu/config` says `trainworldCommunitySearch`. Sent as the list's `q` once typing
  pauses 350 ms; matches the title or the sharer's display name, any case, accents folded, in the chosen tab and
  place. A search lists every matching share, not one per person, so a name finds all of that player's networks; a
  rank is still the share's place on the whole board, so only a player's best has one. Clearing it (or Escape)
  returns to the normal page. Works signed out.
- **Likes**: every share starts with one, its player's own, which they cannot take back; on their own share the
  heart shows filled and disabled.
- **Friends** [T-3850, `game/friends.ts`, `ui/Friends.tsx`, server `trainworld_friends.go`] is the last tab
  when Community and `trainworldFriends` are on. Off by default. Turning it on takes a display name and 60 minutes
  played with an account. Players who opt in can find one another by whole name (case and accents ignored).
  Enter or a 600 ms pause searches, and what it finds shows in place of the lists. Signing in from here closes the
  account window. A request lasts 30 days. Declining quietly leaves Request sent on the other side.
  Accepting shows each other's public networks, newest first, 12 per page. Gray dots on a friend or an incoming
  request hold Remove friend (friends only), Block and Report. **Turn off friends** is only in Settings, under
  Account, while friends are on, and asks first. It removes friends and requests,
  preserving blocks and declines. Blocking ends the friendship and prevents discovery and requests.
  Reports on an incoming request or friend go privately to the Community inbox for review and expire after 90 days.
  A dot on Community and Friends marks incoming requests. The count comes with account settings at sign-in and load,
  on opening Community and hourly while visible if opted in, and with each full Friends response.
- **Sharing a game with friends** [T-5138, `game/withFriends.ts`, `ui/WithFriends.tsx`, server `trainworld_shared.go`]:
  off except against a local test server until friends can take turns. Needs friends and `trainworldShared`. Who shares
  what with whom comes with the account's games (`shared`) and is replaced whole by each answer.
  A card of a game on the account has a button (a person and a plus, pink once shared, its hover who has it). Its
  window asks for the games as it opens: two lines on what friends get, up to 5 friends to tick, Share or Save, Stop
  sharing. With friends off or none yet it holds the Friends tab's content. Taking someone off, stopping and leaving
  each ask first. **Shared with me** (Saved games and the start menu) lists friends' games with Leave and Open,
  this build's channel only. Open makes a slot for the game in this browser the first time and opens that slot after
  (turns: `architecture.md` "Taking turns on a shared map"). A dot on the Saved games button and on the row marks one newly shared, per account in this
  browser. Deleting a shared game adds a line to the question, and a shared game never says it is open on another
  device.
- **Share again from Community**: an opened share of the player's own has Share again. For the game being played
  it opens the Share dialog; for another game in this browser it opens that game, then the dialog once it plays
  (the wish rides the reload in sessionStorage); for one not in this browser it says to open it in Saved games.
- **Share network** (people icon on the playing game's card and beside Save picture on the schematic, upload icon in
  Community's head; pink once shared, its hover when), signed in: a line that says anyone can see the network, the
  player's name and its points, when it was last shared, how many shares are left
  today (from the server's count), a name field when the
  account has no display name, a title field (starts as the game's name, 40 characters at most; blank sends the game's
  name; the server refuses a title or display name its word filter blocks), the **Let others open a copy** tick (on by default; a share
  again keeps the tick as it was last sent), the **Update once a day while the game is open** tick, Share network or Share again, Stop sharing,
  Copy link once shared, and the people icon to
  Community. The window can be closed while a share or Stop sharing runs (`shareJob`): opened again it shows it still running or how
  it ended, and one that ends with the window closed is told by a notice at the map's bottom left, once no panel covers it.
- **Daily update** (`game/dailyShare.ts`): an automatic update only ever replaces the share it was turned on for, as the
  server lists it just before sending. It never makes a share. The upload names that share and its rev, and the server
  keeps its place in Newest or refuses it; a share by the button names none and goes to the top. The tick is kept in this browser, by game and share: on for
  a new share, off for one shared before, and off on another device. Ticked on a shared game, it sends at the next chance.
  Once a minute the playing game is updated when all of these hold: the player changed it since the last send; they are
  away (tab hidden, or 3 minutes without a click, key or pan); trips are final; no share or stop is running; the share is
  24 hours old or more, not hidden, and at least 2 shares are left today, so one is always the player's. It goes under the
  share's title and copy tick as they are, with nothing shown. It stops as soon as any of that changes; a Share or Stop
  sharing pressed meanwhile wins (it waits only for an upload already sent). After a stop or failure it looks again in an hour.
- **The link**: on anita.garden `anita.garden/trainsworld/s/<id>` (Copy link), a path of its own that a Cloudflare Worker
  answers with the share's picture, title and counts for link previews and a redirect to `<the game's address>?share=<id>`;
  elsewhere (local, preview hosts) the link is that `?share=<id>` address itself. Both open the game (start menu or not)
  with Community on that share; works with no account. The switch leaves the address bar at once. A hidden, banned or deleted share's
  link says the network isn't shared anymore over the Random page, the same for each.
- **View** downloads the share's save, checks it (`game/sharedSave.ts`: sizes capped before and while
  unpacking, the header walked with limits and each field's type checked, unknown fields dropped, the file
  re-encoded from what passed) and loads it as a **viewed game**, named after its title and its sharer; the game in hand is saved first,
  and none of the viewer's games is written. A
  viewed game is in no slot: it plays and edits as any game, but nothing autosaves it, it is not on the account, and
  the saves panel shows it as its own card at the top (below). Save (the card's, the top bar notice's, or Ctrl+S)
  makes it a saved game under that name, the Playing card from then on. Until then, anything that would replace it
  (another game opened, a file, a backup, New game, View on another share, the main menu door) first asks,
  with Leave without saving (red) and Stay; closing or reloading the
  tab asks (the browser's own question) only once the player has changed something, as for any unsaved change. A
  save this build cannot open (another world, a retired
  or newer format) and a damaged one each say so; a load that fails after that is reported as any
  loaded file's is, and the page falls back to the game it had.
- **A light view**: with the Calculate trips tick off (the default; the tick is remembered in this
  browser), View opens the network without its trips: the page reloads with `?trips=off`, no demand worker starts
  and no city pack is opened (only the clock worker's water masks and terrain come, as in any load), and the load
  ends once the network is in.
  There is no memory check, since the demand workers are what a big game's memory goes to. Track, stations, lines
  and trains show and run (empty; money is frozen: no fares, running costs, upkeep or loan payments, so cash stays as
  saved, and stays so in a game saved from there; edits cost as usual; the date runs on and is saved as in any
  game), the heart under the day and night picture
  works, and the saved figures (the ledger, the Cities tab's profit) show as saved; riders, trips and points stay
  empty, with no loading rings or waiting text, and the map's demand
  bubble and station rows are hidden. The top bar says the network isn't saved and its trips aren't calculated, with Calculate trips and
  Save; saved from there, only the trips, with Calculate trips. That opens the same game again with its trips, the memory check
  first: a viewed network goes along with any edits (still viewed, its heart kept), a saved game is saved and
  reopened.
- **The viewed game's card** (saves panel, above the others): its picture and facts as any card, marked not saved where
  the others say when they were saved, the mark Viewing where the game being played says Playing, then only
  Download and Save. The top bar says it isn't saved, with Save. Its play time counts from its Save, as a slot's does.
- **A copy never ranks**: its header carries `copy` (the share's id), the saves list marks it Copy,
  it sends no figures and no achievement counts, and sharing it tells the server it is a
  sandbox, with the reason (copy), so it shows tagged Copy and only in Random (a real sandbox shows Sandbox). It plays as a normal game
  otherwise.
- **What goes up with the tick**: the save as the game writes it, minus the Tutorial card's progress and
  each region's money days older than the last 120 (the network's own ledger stays whole), up to 4 MB gzipped, 128 MB
  unpacked and a 32 MB header (the server's caps are the same as for a saved game's; a viewer's header is parsed
  only up to 32 MB); the game checks what it made as a viewer's copy would, and a refusal on size says so. With it goes the game's name
  beside it (through the server's name filter on upload and on read, blanked if it fails; it names the
  copy and is shown nowhere else). Account and device ids, playtime and settings are never in a save. Line and group names are, and
  only there (the drawing has none): Anita's inbox can download a reported share's save to read them.

## Edit notices

In Schedule, Line crowding and Advanced fares, edit notices use the free space in the frontmost
window's heading. Long messages fit on one line with the full text on hover. On narrow screens
the notice wraps along the bottom of the window. This includes reasons for refused edits, undo and redo,
and why auto-space moved no trains. The same notice lasts seven seconds across opening and closing
windows. With no editing window open it appears at the bottom left of the map, where it can also
offer a button to locate the problem. Input errors stay beside the field.

## Schedule panel

[`ui/inspector/SchedulePanel.tsx`, `TrainTable.tsx`, sim `TrackApi.station_departures`; notes/T-3346.md, notes/T-3521.md,
notes/T-3817.md]

- **A line's**: opened from the bigger icon by a running line's schedule heading (a station timetable); a centred modal in the saved
  games panel's frame; closed by its close button, Esc or a click outside it (Esc in a box cancels only the box). Heading: the
  line's bullet and name, "schedule" in grey, then on a rail or tram line the Simple / Exact choice. On an Exact line
  the line panel has no steppers and no Trains / Headway switch: under its Schedule heading and buttons is
  the count of daily trains for today's kind of day, one number or both counts in timetable tab order if they differ
  (`dailyCount`). The window has a typed count with - and + for each direction, in the same order and with the same
  names as the tabs. A one-way line has one box. The fleet needed is for the whole line (track-and-service.md "Exact daily trains").
  The departures board, timetable and chart show each Exact line's stored departures, including past hours. With Add armed, the pointer shows the departure time on a 15-second grid, with a vertical line through both views.
  Click in the time area of the table or chart to place a departure. A refused edit gives its reason. Only a change plays the success sound.
- **Left**: the line panel's schedule table, its steppers, dots and hovers, under a "Set by" Trains / Headway
  switch; an edit here is the line panel's edit.
- **Periods** (a bus or ferry line's window too): under Set by,
  "Periods" 3 / 4 / 5 sets every line's rows for the whole game (lines with their own setting aside); a button at the end of that row
  gives the line its own (at the rows it has), shown as a second 3 / 4 / 5 under the game's with one that goes back to the game's
  at the end of its row. A change of periods shows its rows before the trains and riders catch up. Three rows are High, Medium, Low under
  "Demand"; four are
  Rush (06:00-10:00 and 16:00-20:00), Midday, Evening, Night and five Morning, Midday, Afternoon, Evening, Night,
  under "Period", each name's hover its hours. On every line, a row over more than
  one stretch the game works out (High on three rows in a game where some line has five, or a row whose hours reach
  into another stretch) shows the longest round trip, the most trains and delay and the fewest trains an hour of those
  stretches, weekdays and weekends, and takes the tightest shortest-headway limit (sim `line_rows`, `line_row_held`).
- **Hours**: a column
  after the names in the Weekdays rows, each row's hours in a box ("6-10", rush "6-10, 16-20", an evening
  past midnight "20-1"), typed in whole hours; the game's, or the line's own once it has its own periods. Hours that
  leave a row under two hours (high on three rows under six) are refused: the box shakes with the refusal's knock
  and a red line under the row says the fewest hours it needs, for five seconds. The row now (bold) and the names' hovers
  follow the hours.
- **Offset**: a rail line's last column, a stepper in each Weekdays and Weekends row, hidden until the icon button (two opposite arrows)
  in the "Set by" header turns it on (kept per player in `display.scheduleOffsets`, off by default); grey while the
  row is not held; clicking the value opens a box for typing an offset in seconds, `m:ss`, or `1m30s`/`4 min`; a step is 1 min, with
  Shift 15 s, with Ctrl 10 min (track-and-service.md 6.3 "Nudges"); past half the row's headway it is refused with the
  knock and a shake (typing past it clamps to half the headway and shakes); the value's hover on a line timed with others names the lines
  that move with it. A weekend row's offset is its own; a row with no trains
  is empty. Each click is one undoable edit; clicks while one is out go as the next.
- **Fewer rows** (the game's, this line's, or back to the game's) first asks, with the rows it joins and what they run: trains, the most
  of the rows joined; headways, the shortest (the game's: the same on every line without its own periods). The line panel shows the
  line's rows (weekdays only) and nothing else of periods.
- **Weekdays and Weekends**, the table's two sections: **Weekdays**, the line panel's rows, and **Weekends** (public holidays too), a row
  for each weekday row with the same steppers on the line's weekend counts (under headways a headway
  stepper, the count beside it; the headway stepped to is kept with the counts and the weekends run it),
  which on full track is the one the line runs, as on weekdays. Beside the Weekends heading the
  line's percent of its weekdays in a stepper (5% a click, typed 10-200), greyed once a weekend count is stepped (its hover says so), and
  a button that sets every line to it, which asks first (new lines start on that percent, `SaveHeader.newWeekendShare`). The level in
  force is bold in today's section only; each section's dots are its
  own kind of day's (today's, else a weekday's or a Saturday's). A stepper's hover counts the fleet over both
  kinds of day.
- **Headways for new lines**, under the table once the line has a stop (the heading names its mode): the
  headways every new line of that kind starts with, not set until the player sets one (a new game has none, so a first rail line runs on
  train counts, which give no fixed headway to show; a bus or ferry line shows its tool's headways until one is set, 8, 15 and 30 min for
  a bus, 20, 30 and 60 for a boat, `NEW_LINE`). Set as default makes this line's headways the default for its kind (a line on counts is
  switched to Headway first at the headways its trains give, so it runs the same service; off while they already are); Use default
  gives the line its kind's default (off while there is none or the line already runs it). The list has one headway per row of the
  selected line; a default set from a line of three rows is high, medium and low, and read at four or five rows runs high's in the
  morning, at midday and in the afternoon; one set from a line of four or five rows keeps a headway per period, and a line of fewer rows
  reads each row as the shortest of its periods'; a new line takes one for each of the game's rows. Saved with the game
  (`SaveHeader.newHeadway`, one key per mode). At a first stop, zero counts, zero headways and any saved default take the mode's default.
  Without one, zero headways stay on Headway and other inherited defaults revert to zero counts. Later mode changes replace only the old default. Manual schedules stay,
  as do counts if the trains cost too much. Bus and ferry lines start with their headways and the same weekend
  percent as rail. Then the departures board.
- **A bus or ferry line's**: the same two-column layout in buses or boats: on the left the
  periods, the table with its Weekdays and Weekends sections and its hours, the default headways, and the departures
  board (for every stop, street stops included); on the right the timetable over the chart, with no track limits,
  offsets, auto-space or individual trip moves.
### Departures, timetable and chart

- **Right**: the timetable over the chart.
- **Departures**: headed with a station picker (the line's stops in order, each station once). Until the player picks a station,
  it shows the first stop, or in Exact the first stop other than either end if there is one. In Exact the picker reads "Set stop time for".
  Type a duration for each visit or step by 5 seconds (Shift for 15 seconds, Ctrl for a minute). Clicks made while an edit is
  out add to the time last asked for; the panel keeps its height and a picked train stays picked. At an end where trains turn back
  one row says how long they stand there, from when a train arrives to its next departure (shortest to longest over the
  board's 24 hours where it differs, trains that go out of service left out), and a sentence says it can't be set.
  Below it is the board: one row per local hour of the line, from 4:00 through to 3:00, kept to the hours from the first train to
  the last, each direction's minutes in its own column. The headings, waits, train counts, tabs and stop time controls
  name each direction by the same stop at every station. It's the terminus on an open line, the second stop that
  way around a ring or the first stop on the loop that way around an end loop. When a train visits a station twice
  in one direction, each box adds the station timetable's departure label after ` · ` if it differs.
  The hours are the next 24 from the start of this
  one, so each row is the line's timetable as it stands now; the hour now is tinted and scrolled to the top. Only a
  run's leaving times count (a run's last stop is no departure). Times come from the sim, each trip's own (`station_departures`: its `draw`
  plus its profile's `dep` at the stop), using the same trips as the chart. A station the line keeps to boarding only or
  disembarking only in a direction shows its icon on that direction's column heading; its departures
  stay, since trains still leave it. Where other lines run the same stretch from the station (the track side's shared
  stretches, `span::gaps`, in the period the line is in now), a muted line under the picker gives the average wait for
  any of them (their bullets, each with a hover naming the line; the line's hover the wait if their trains were evenly spaced, left out
  when the two read the same); a direction that differs gets its own line (`station_wait`).
- **Timetable**, as a printed one: one direction at a time (the way the chart reads
  top to bottom first), with the other lines toggle right after that switch; stations down
  the side (a boarding-only or disembarking-only stop with the line panel's icon after its name, hover naming it), one column per train
  under its line's bullet (a bullet too wide for a column becomes its letters down a
  strip of the line's colour), times in the line's colour (`legibleOn`), the
  departure at each stop and the arrival at the last, "|" where a group's train runs through a station; a rule every
  5 rows, time marks along the top, a past train faded, the time now an accent line. It covers the hour before this
  one and the day after, opening with now (6:00 on the other kind of day) a quarter of the way in, or the next of the
  line's own trains there where none would be in that view (the first, if none is later). A line with no trains in the
  direction shown is placed, and zoomed, when its first ones come, unless the player has zoomed. Each column stands at its train's first time.
  Where the trains of the direction shown carry on into the other direction without turning back, a muted line under the
  table says where they go; a loop, whose trains carry on into the same direction, and a group have none.
- **Zoom**: the wheel over the table or chart zooms both about the pointer (1.25 times a notch, coalesced to
  one step a frame), from the whole day across to a quarter hour; over the station names it scrolls the rows. A
  sideways wheel or Shift-wheel, a drag (mouse) or a swipe (touch) moves the view. It opens at the coarsest zoom
  level that draws at least 95% of the day's columns (no closer than an hour across); from then on only the player changes
  the zoom while the panel shows the same line, whatever is edited or shown. **Columns that fit**: only the columns that fit side by side
  at the zoom are drawn; the rest are left out. The choice is made over the whole day in zoom levels (columns at
  least 10 s x 1.41^n apart, n the finest level whose gap is a column's width): each level keeps the coarser one's
  columns and adds, left to right, each that clears them, so scrolling never changes the set and zooming in only
  adds columns. **Bullets**: every train's bullet is drawn, overlapping where they must, each with a rim in the
  panel's background so a pile reads as many; the drawn columns' bullets lie in
  front. Hovering a bullet (the nearest within 9 px, so one under others is reached too) or a column lights that
  train over a veil: its bullet in front and its column, covering the drawn columns it lands on, whether or not it
  is drawn at the zoom; its path on the chart too.
- **Related lines**: while the other lines toggle is on (it shows whenever the line has any), the trains of
  each line the line panel's related lines draw beside it (`lineRelated`, kind beside; not a
  group's own lines) that runs on the line's track at any point, or shares at least 3 stops with it (a complex counted
  once) that are at least 40% of either line's stops, get columns too, at the rows where both stop (a station's complex counts), "|" only
  within a stretch it runs beside. They never take a column from the line's own trains: at each zoom level they fill only
  the gaps the line's own columns leave, and the opening zoom counts the line's own columns alone. Their bullets sit
  a little lower and behind the line's own; their bullets and times are paler, paler still once gone, and stronger when lit. Hovering a
  bullet of another line names the line where its letters don't already. On the chart they are drawn as other lines, stop
  to stop where they have no shared track.
- **Moving a train** (`TrainTable.tsx`, `TrainMove.tsx`, `trainPick.ts`, `game/trainMove.ts`;
  track-and-service.md 6.3 "Moved trains"): a click (a press let go within 4 px, or a tap) on a train's column or bullet in the
  timetable, or on its line in the chart, picks it: its column is tinted in its line's ink, its chart line drawn lit as on a
  hover, and a band opens over the hour marks (the table steps down) with a stepper over its column (1 min a
  click, Shift 15 s, Ctrl 10 min, or click the value to type in seconds, `m:ss`, or `1m30s`; the arrows' hovers say how far it can still
  go, and with no room left, what stops it). On Exact the value is a local time. Each move wraps within the departure's original local day.
  Another step, a drag or Remove uses the last accepted second even before the new column is drawn.
  The window shows the timetable as it is set now, in past hours too, and the arrows move the picked train in it at once, one
  that has left included; on the map that train finishes its trip as it left, and its departure is at the new time from the next
  day (`line_trips`, `line_trips_stored`). The arrows' room is the tightest range of the train and those timed with it (`move_room`). Another line's
  train can stop it sooner. A click elsewhere in the table or
  chart, a switch of direction or day, or Esc lets it go (Esc closes the window on the second press). A press on the arrows
  neither drags the table nor lets it go. The pick is kept by its line, run and departure in the line's pattern (`lineTrips`' `at`),
  else the nearest departure within half the gap to its neighbour, so a move of any size keeps it. Clicks while an edit is out go as
  the next. With no room left an arrow's hover is the reason before any click; a click past a limit knocks and shakes. A reason found
  only by trying the step (another line's train that can't move aside, a circle line) shows from that click on. The reasons: its train
  has to leave a station again at a time, or only gets to it then; too close to another train (another line's under 90 s that can't move
  aside, or a timed partner's neighbour); 12 h at most; not past midnight; trains on a circle never stand at an end,
  so one can't move alone. A step past a limit goes to the limit and the knock comes on the next click. The value's hover names the
  lines timed with the train. A train the player moved (or that moved
  with another) has a dot over its bullet, and every moved train's bullet hover adds how far it moved,
  and for a train the game moved why, with no dot. The table's tools, before the other lines toggle, hold the **auto-space** checkbox
  (shown for a rail line with related lines or a shared stretch on the chart, not a circle) and, while the line has any moved
  train, a reset: one undoable edit that puts the player's moves back to 0 (partners too) and clears the ones
  waiting for their train. Over the table, a **Weekdays / Weekends** switch shows the next day of that kind within a week from
  its local midnight, in the table, the chart and the Departures board (no "now" row or line there); a move belongs to the kind
  it was made on. The train view's schedule icon opens the window with that train picked. Ctrl+Z and Ctrl+Y work in
  the window (`undoKeys`, `keyIsTheirs`). Bus and ferry lines show their timetable and chart, with no moves.
- **Chart**: the timetable chart ([ui-inspectors.md](ui-inspectors.md) "The timetable chart") under the timetable,
  its stops scaled by distance, on the table's time axis: it zooms and scrolls with it. It draws the
  table's direction in front and the other direction dimmed behind, every line of a group alike (another line's way
  by most of the track it shares). Hovering a train, its column or its path, lights it in both and fades the rest
  but the picked train.
- **A group's**: from the group view's timetable icon (the line panel's), for a group with two or more running rail lines. Heading the
  group's pill and name, then "schedule"; the body is the timetable and chart at the panel's width. The table's rows
  are every station its lines stop at, each once (a station's complex counting as the station), in the group view's
  order (`groupRows`): the longest line's (by length) stops, each other line's own stations a block where it
  leaves and rejoins them (a branch), a line sharing none below. Every train of the group is a column under its
  line's bullet, its times in its colour. A train shows "|" at a station it passes, or where another line stopping
  at both its stops either side stops (an express beside a local), and nothing on another branch. The chart draws the
  longest line, the others at full strength in their colours where they share its track; the
  other lines toggle adds lines outside the group on the longest line's rows, as the line chart does.

## Line crowding and upgrades panel

[`ui/inspector/CrowdingPanel.tsx`, `CrowdingUpgrades.tsx`, `game/upgradeEligibility.ts`, sim `TrackApi.line_crowding_detail`,
`TrackApi.line_follow_segments`; notes/T-3456.md]

- **Opening**: from the crowding icon beside the line panel's Schedule heading (rail, tram, bus, BRT, and ferry lines
  with at least two stops and not broken), from the crowding icon button in the schedule panel header (with a
  schedule icon button back), from any schedule row's crowding dot (pre-filtered to that row's day and period), or from
  a crowding alert in the trouble list. A centred modal in the saved games panel's frame; Esc, the
  close button, or an outside click closes it, and Ctrl+Z / Ctrl+Y undo inside it.
- **Day and time**: Day (`Current`, today's local day kind; `Weekday`; `Weekend`) and Time (`Current`, the line's
  current local hour; `All`, one row per demand interval; the 5 demand intervals). Day starts on `Current`.
  The panel remembers the last day picked until the page closes. Time starts on `All` each time the panel opens.
  A crowding dot opens its own day and period for that opening only. The right side shows what `Current` resolves to while
  both are on it, and the vehicle rated/maximum capacity.
- **Horizontally scrollable schematic** (sticky left column for row labels and bulk buttons):
  - **Segment crowding bars**: two stacked bars for two-way lines (`→` and `←`), one bar for one-way lines and one-way
    loops, coloured by `crowdColour` with the load `%`. Hover shows direction, riders / rated capacity (`%`), peak hour
    or day, maximum (crush) capacity, riders left behind, and (rail/tram) time lost behind a slower line on that
    segment (`line_follow_segments`, also marked with an amber bottom accent and pip).
  - **Stations, waiting riders, and other lines**: clickable station/stop names (select and pan), live currently waiting
    riders (`platformsAt`, refreshed each minute and second while running, red when riders are left behind), and other
    lines stopping there (parallel lines underlined and listed first, up to 4 chips plus `+N`; clicking a chip switches
    the panel to that line).
  - **Per-station eligible upgrades and bulk actions**: one row per upgrade type (`Terminal`, `Parking lot`, `Waiting
    room`, `Passing tracks`) with at least one eligible or existing station on the line, sharing `upgradeEligibility.ts`
    with `StationUpgrades.tsx` (plain bus stops render no button and plain bus lines omit the section; ferry ports show
    `Waiting room` only; bus stations show built-in `Waiting room` and legacy removable `Parking lot` only; one-track,
    non-double-track, and two-platforms-a-way passing restrictions match the station panel; loop closing stops are
    blank and deduplicated). Each row's sticky left cell holds **Build all** (**Build at ends** for `Terminal`, building at the line's end
    stations; showing immediate total price when built
    stations are included) and **Remove all** buttons; both confirm via `ask.value` by default (`Shift+click` skips
    confirmation) and execute as one `stationUpgrade` edit (one payment or one blueprint undo step).

## Start menu

[`ui/StartMenu.tsx`; the startup order in [architecture.md](architecture.md) "Loading and readiness"]

- Every page load opens on the logo (below) over a card on the bare map, in the loading card's look:
  no tagline, New game at the top with, at the right of its row, the account button when accounts are on
  and Community; the new game sheet has the account button at the right of its heading; then the saved games, one card per game as in the
  saves panel (the version with the latest player change on top, the latest save first), each a button with the
  saves panel's picture and facts, and under it, joined to it, the saves panel's versions line and list (above).
  Signed in, the slots are first settled against the account (a click on a card waits for
  that, 10 s at most), and a game only on the account is a card with a cloud; a click downloads it into a new slot and opens it. A backup
  opened from the list waits as a file does (`pending-load`) and opens in a new slot.
  If listing takes over three seconds, the menu shows a spinner, with no text, until the cards arrive
  or storage reports an error. It stays on the menu even if the list arrives empty.
  With no saved game and no game played here before (a first visit) it opens straight on the new
  game sheet. When browser storage keeps failing to list the saved games (four tries
  over about two seconds, as a slot's read at startup), the menu opens on New game with a grey line saying so in place of
  the cards, never on the sheet as for a first visit. The dock and top bar are taken out of the page and the
  map controls hidden, so the map fills the page; it is centred around 10° E, 20° N one zoom closer
  than the zoom at which the world from 60° S to 75° N covers the page (`worldCover`), with the zone outlines, outside shade and every
  basemap name hidden until the pick. The menu takes every key outside itself, and nothing loads behind it but the map, which comes some
  seconds after the menu on a first visit.
- Over the card (and the new game sheet) the logo (`ui/StartLogo.tsx`,
  `map/logoNetwork.ts`), after Anita's sketch: "trains" over "world!" in joined-up script slanted
  forward, each stroke a line with stations at its ends and joins (boxes overlapping where lines join or
  cross, as a complex's do), and one train a line, a white pill, running with stops (the two dots and
  the t's bar are bare lines, no stations or train), drawn by the game's own
  network renderer at zoom 15 in a canvas of its own straight over the map, scaled to the screen; the
  menu's dialog is named "trainsworld". The trains are the only motion. Until the network renderer is ready the loading
  page's picture of its first frame stands there, the same size.
- **Foot**: one line at the bottom left, on the menu and
  the new game sheet alike, muted: the build, About this game, Submit feedback (opens the feedback form, as
  in Settings), the language picker (the Settings row's globe and select; here only, so a new player who lands on
  the sheet finds it in the same place) and a gear that opens a small panel over the line
  with the settings that matter before a game loads: Calculate intercity trips, Calculate trips in less detail, Cores (the slider and Auto,
  no lines: no game runs yet, so the pick applies to the game opened) and Panel and text size, the same controls as in Settings; a press
  outside it or Esc closes it. The line wraps on a narrow screen;
  it and the update row stand in one column at the bottom, the row above, so neither covers the other.
- **Update row** (`ui/updates.ts` is the one list of updates, newest first): at the screen's bottom right above the foot (and so above the
  map attribution), a compact row framed in the theme colour, the newest update's one line, a Changelog button and an x that hides it for
  good in this browser. The changelog is a modal listing each update's version, date and changes; each change has its area's icon in the
  area's colour, the list sorted by area with an area's bug fixes after its other changes and a little lighter, and a group such as
  "track bug fixes" lists its changes indented under it; one page per x.y version, picked with buttons under the title, the newest open.
  The row shows for 2 days from the update's `at` (bumped at publish), on the menu and the new game sheet alike (a first visit lands on
  the sheet). An entry marked `channel: "beta"` is the beta's own: the beta build's row shows it for the whole beta (no 2-day limit, the x
  still hides it), and the live build never sees it, neither in the row nor in the changelog's pages nor as the running release on save
  cards (`visibleUpdates()` is the one filter). The mark comes off a series' entries when its beta becomes the main game. On narrow
  screens it can cover the saves; its close button stays visible.
- **Beta saves**: the saved games of a beta that has been released are in the main game's own list, with their
  names, pictures, backups and account game; how they get there is in [architecture.md](architecture.md) "The beta's
  saves". One that could not come in yet has a muted line above the cards with the reason (open in the beta, no room, not readable) and
  what to do. In a beta, the menu and the saves panel list the main game's saves
  apart under their own heading: opening one plays a copy.
- A click on a save opens that slot (a sandbox's name has the Sandbox mark). New game shows the
  new game sheet (above) in the card, with Back to the menu; its Start starts the
  game in a new slot, so no saved game is replaced. The slot is first written once the network has
  something in it (a real network at once): a new game left empty leaves no card.
- **Delete and Load from file** (the same code as the saves panel's: `deleteVersions`,
  `DeleteAsk`, `pickSaveFile`). Every card has the panel's download and bin at its bottom right. Download saves the card's top version as
  stored, from this browser or the account, also one that does not open (damaged, or from a newer version), for a player to send in. The
  bin asks under the card, as the saves panel does, and the card goes at once with every version, the account's copies with
  it (now, or at the next chance, as in the saves panel). A slot open in another tab says so and stays. Load from file (beside New game) is
  always shown, saved games or not; on a first visit it is behind the new game sheet's Back. A visitor whose browser has
  played a game before (the remembered last slot, even once every save is deleted) opens on the menu, not the sheet. A .save file goes to a
  new slot named after the file and opens with its stations in view, as Open a file does in the saves
  panel; one that is not a save, or too big for the device, says why over the cards and nothing
  opens.
- A saved game with a home (set by the home button of a city view or the all cities view,
  [ui-inspectors.md](ui-inspectors.md#the-city-view); kept in the save) opens there: a zone's registry
  centre and zoom, or for all cities every built station (all stations if none is built; the world map with
  none) fitted in view, no closer than zoom 6.75, just under where the top bar turns to a city.
  A saved game with no home (older saves too) opens on the city view (its registry centre and zoom, as picking it in the Cities
  tab) of the zone with the most built stations (of all stations if none is built; the stations'
  zones by `placeAt`), as soon as the clock worker has read them from the save (`stationsAhead`),
  and again at its first state (the same view), before its demand; stations in no
  zone are fitted in view instead (no closer than zoom 12). A save with no stations opens on the zone it started in, else
  the world map. The view is not saved. A pick from this menu, a slot opened in the saves panel and
  an imported file fit; `?continue=1` and a raw `import` message (checks) keep the camera
  (`startOpenFit` in `ui/locate.ts`, `fitNextGame` in `workers/clockClient.ts`). Once the
  player has moved the camera since the pick (a drag, the wheel, a pinch, a rotation, the arrow keys, a
  search pick or a Cities tab double click), the game being entered fits it no more, so the player can
  look around while it loads (`enterGame` in `ui/locate.ts`).
- URL switches that already say which game skip it: `?new=1` (a new game owning no slot; normal
  in New York, or `&mode=sandbox` and `&city=<zone id>`),
  `?paused=1` and `?continue=1` (the game opened last).
