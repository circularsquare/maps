# Mods for trainsworld: a design to react to (January 1, 2027)

**Anita's answers, 01-01:** mods that only read, draw, rename or build at normal prices keep the game on the leaderboards, without much effort on a perfect line. Mods start as a file the player opens; she may make a Discord channel for sharing them. Internet: "idk. some people want to like replace the satellite maps with google maps or something ... should we even support that sort of thing". Orchestrator: no internet for mods in the first version. Other map pictures are a setting of their own, not a mod's right to the internet: the player enters the address of a map tile source, the game loads it. Google's terms don't allow its tiles outside its own map code, so the game offers none itself. Look at it after the first step.

**My pick: a mod is one small web page that runs in a locked box inside the game.** An AI writes the page, the player
pastes it in, and it gets a switch in Settings. It can read the network, rename and recolor things, and show its own panel.
It can't reach the player's sign-in or saves. The reading and renaming half is already on anita.garden today.
Only you can decide three things. They are at the end.

## 1. How other games do it

"Memory" marks what I know but found no page for today.

| Game | What a mod is | Find it, turn it on and off | The save | When the game updates | Safety |
|---|---|---|---|---|---|
| **Subway Builder** | A folder with a name card and [one JavaScript file](https://www.subwaybuilder.com/docs/getting-started/first-mod). It can change money, rules, trains, cities, map layers and panels ([list](https://www.subwaybuilder.com/docs/v1.0.0/api-reference)) | [A switch per mod in Settings, new ones start off](https://www.subwaybuilder.com/docs/v1.0.0/getting-started), then a reload. Desktop app only. Players made [Railyard](https://github.com/Subway-Builder-Modded/monorepo), an app to browse and install mods and maps | Docs don't say | The mod's "works with version" is [shown and never checked](https://www.subwaybuilder.com/docs). The [changelog](https://www.subwaybuilder.com/changelog) has mod fixes in many releases; one folder change broke mods and was undone | The code runs inside the game. Since 1.8.0 (November) mods [can't contact outside sites](https://www.subwaybuilder.com/changelog). Railyard's list [scans files for bad patterns](https://github.com/Subway-Builder-Modded/registry) |
| **Factorio** | A zip: tables of things, plus [Lua script](https://lua-api.factorio.com/latest/auxiliary/mod-structure.html) | [Mods menu in the game](https://wiki.factorio.com/Mods) with browse, install, on and off | It remembers its mods and [offers to fetch them](https://wiki.factorio.com/Mods) | A mod names [one big version](https://lua-api.factorio.com/latest/auxiliary/mod-structure.html), so each big update needs a new release | The script language has [files and system access removed](https://lua-api.factorio.com/latest/auxiliary/libraries.html) |
| **RimWorld** | Data files, or compiled code (memory) | Steam Workshop, then a mod list (memory) | Taking a mod out of a running game [often breaks it](https://steamcommunity.com/app/294100/discussions/0/1743390208992890230) | A [warning](https://www.rimworldwiki.com/wiki/About.xml) for a version the mod doesn't list, and it still loads | None, code mods run as the player (memory) |
| **Minecraft data packs** | [A folder of data files](https://minecraft.wiki/w/Data_pack), no outside code | Picked per world | The list is kept in the world. A broken pack offers [a safe mode](https://minecraft.wiki/w/Data_pack) | A pack names the versions it fits | Data only. Minecraft's code mods (a different kind) once [stole sign-ins](https://www.bitdefender.com/en-us/blog/labs/infected-minecraft-mods-lead-to-multi-stage-multi-platform-infostealer-malware) |
| **Cities: Skylines** | Code (memory) | Steam Workshop, switches in the game (memory) | Bad mods [break saves](https://steamcommunity.com/workshop/filedetails/discussion/2952968348/3819655463299119323) | Players keep [lists of broken mods](https://docs.google.com/spreadsheets/d/1mVFkj_7ij4FLzKs2QJaONNmb9Z-SRqUeG6xFGqEX1ew/htmlview) | In 2022 a popular mod [hid an updater](https://threatpost.com/cities-skylines-modder-banned-over-hidden-malware/178403/) and its author was banned |
| **Cookie Clicker** | JavaScript [loaded into the page](https://github.com/domoddball/CookieMonster) | A bookmark, or a player-made [browser add-on with a list](https://addons.mozilla.org/en-CA/firefox/addon/cookie-clicker-mod-manager) | A mod can keep its own bit of data in the save (memory) | Breaks, author fixes it (memory) | None. On Steam, mods [block achievements](https://orteil.dashnet.org/cookieclickerworkshop.html) by default |
| **Userscripts** | A script that a browser add-on puts on [chosen sites](https://violentmonkey.github.io/api/metadata-block/) | Script sites; a switch per script in the add-on | The game doesn't know | Breaks whenever the page changes | The player trusts the author. It can do anything the page can |

**trainsworld.org** has a [mods page](https://trainsworld.org/mods/) that lists nothing today. Its [form](https://trainsworld.org/mods/submit/)
takes a link to a public repo and, if there is one, a userscript to install. A public repo goes live without review. Our notes say
peanutmow hosts a mod there; I found none on the site or on their public GitHub, so how it works is unknown. Ask them.

**What I take from this.** A list with switches is what everyone ends up with. Mods that only add data or panels are
safe to remove; mods that put new things into a save often aren't. Running strangers' code freely has gone badly before (Cities: Skylines,
Minecraft), and Subway Builder added limits later. Figma is the closest web example: plugin panels run in [a locked frame](https://www.figma.com/blog/how-we-built-the-figma-plugin-system/).

## 2. What in our game could open up

**Already open, on anita.garden now.** A set of 8 calls made for AI helpers (`trainsworld.bridge`, about 830 lines, in use by our own checks):
- Read: cash, the clock, every station (name, place, riders), every line (color, trains, riders, crowding), timetables and departures.
- Change: rename stations, lines and groups, and recolor lines. Undo works on all of it.

The settings file for starting timetables and fares is also built, but never released. Its button is hidden for 0.6.

**Could open with a small door each:**
- "A day passed" and "a line changed", so a mod can react.
- Dots, lines and labels on the map. The mod sends a list and the game draws it.
- Panel and map colors, and the building sounds. They are tables and sound files today.
- Profit by line and by day, and trips between cities.
- Building and schedules. Every player action, over 100 kinds, goes through one function with the same price and undo.

**What the workers take as data.** Fares and starting timetables, yes. Cities too, but one is five matching files from our
pipeline, so that is its own project. Prices, speeds and train sizes, no: they are compiled into the simulation and
copied to the page, and both must agree. They would need to become a table saved with each game.

**Too fragile to promise:** names inside the page's code (they change every build), the track and train drawing, the save file's
layout, the messages between workers, and how riders choose.

## 3. Three sizes

### A. Small: more settings in a file
Anything in a table: timetables, fares, starting cash, map colors, lists of names.
- **Could make:** ferries that only run from midnight to 6. Buses that are free forever. A 1920s sepia map. New stations all named after soups. A start with almost no cash.
- **Player sees:** a file picked in New game. The author writes a few lines like `{"version":1,"name":"Ghost ferry", ...}`.
- **Bad mod:** can't reach the sign-in, saves or leaderboard. No code runs, and the game checks every number.
- **Cost:** low, but each new table is a promise to keep. **Risk:** people can't make anything really weird.

### B. Medium: a page in a locked box (my pick)
- **Could make:** a daily gossip paper about your late lines. A pet that eats riders and sulks when trains are empty. A radio that plays
  a note each time a train leaves. A rival mouse company that writes rude letters when your cash drops. A button that renames every station after a cheese.
- **Player sees:** Settings gets a **Mods** section: a list with a switch for each, "Add a mod" (paste or open a file), "Remove", and a line
  saying what it may do ("Reads your network. Renames stations and lines."). New mods start off. Each open mod is a small panel with its name on top. No
  button on the map or the start screen.
- **Author writes** one file. This is a whole mod (calls are the real ones, except `game.on`, which is new):

```html
<!-- mod: Lonely station | about: finds the station nobody uses | asks: read -->
<p id="who">waiting for midnight</p>
<script>
  game.on("day", async () => {
    const { stations } = await game.listStations();
    const s = stations.filter(s => s.boardingsPerDay !== null)
      .sort((a, b) => a.boardingsPerDay - b.boardingsPerDay)[0];
    if (s) who.textContent = `${s.name}: ${s.boardingsPerDay} riders a day. go say hi`;
  });
</script>
```
- **The page to paste into an AI** (a "Copy instructions for an AI" button): what the game is in five lines; "answer with one HTML file, no outside links or libraries";
  the top line's format; every call with a sample answer; units (game seconds, riders per day, meters); limits (no internet, ask at most once a second, big
  networks have thousands of stations); our panel colors; two whole examples; common mistakes; then "My idea is:".
- **Bad mod:** it can't read the sign-in, other saves or the page, because the browser treats the box as [a different site](https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/iframe)
  and the game answers only the listed calls. So it can't send scores either. It can rename everything (undo fixes it), show rude or fake text in its own panel, or waste
  computer time. The box gets no internet. Two small leaks need testing or closing: a box can try to move itself to another address, and [calls between browsers](https://developer.chrome.com/blog/connection-allowlist-announcement)
  slip past the usual rule. What could leak is the network it was shown, or something typed into its panel.
- **Save:** holds only normal renames and colors, so it opens fine without the mod. The mod's own notes stay in the browser.
- **Cost:** we promise the list of calls and nothing else. New calls get added, old ones keep answering. Three example mods run in our checks, so we
  notice before players do. It also works in the download. **Risk:** a mod stuck in a loop might freeze the game. The game should start with mods off after a crash.

### C. Big: code inside the game's page
How Subway Builder and Cookie Clicker do it.
- **Could make:** trains drawn as snakes. Zombies that only ride at night. Snow that slows trains. A view from the driver's seat. A whole new toolbar.
- **Player sees** the same list, with a serious warning. The author writes JavaScript against our insides, and the AI needs our whole code to do it.
- **Bad mod:** can copy the sign-in token, which also works for noritetsu. With it, it can read and overwrite every saved game, post scores and act as the player with friends.
  Deleting the account still needs the password. Nothing technical stops it, only review, and one bad update gets past a review.
- **Cost:** high. Most updates would break some mods, and people would blame the game. **I wouldn't offer this on anita.garden.** People who want it can run their own copy of the
  code on their own site, which already works, is cut off from accounts here and is marked modded.

## 4. What I'd do

**B, in steps.** The first is useful alone:
1. The Mods section with switches, paste or open a file, the locked box, today's 8 calls plus "a day passed", the AI page, and three examples (gossip paper,
   station renamer, departure radio). After 0.6. Before building the rest, one test: does a stuck mod freeze the game, and do the two leaks close?
2. Drawing on the map, then panel and map colors.
3. Building, cash and rules. The settings file moves into the same list here, so there is one kind of mod.

**Only you can decide:**
1. **Which mods take a game off the leaderboards?** Your rule today is all of them, for good. I'd keep games ranked when a mod only reads, draws or renames, and
   take them off when it gives cash or changes rules. For mods that build for you: you said on December 26 that games an AI plays can stay ranked, so I'd allow those too.
2. **May a mod use the internet?** I'd say no. Yes would allow live weather or a shared chat, and would also let a mod send a player's network anywhere.
3. **Where do players find mods?** I'd start with paste and files, shared on Discord or trainsworld.org, then add a short list you or a helper pick by hand.
   Open posting in Community would grow faster and needs someone to watch it.
