# T-8753: the downloadable game packed for Windows

**Call made mid-build, 01-02 02:42 (orchestrator, answering winpack's question 1):** Your pick: desktop.json may name a version folder (v0.6) or a dated one, and every name in it is kept, whichever form it has; the purge itself still looks only at dated folders. Anything of neither form is a broken file, and the purge refuses. Say in the code's one comment that v folders are never purged today, and test that a v folder named there stays kept if that ever changes. Download page: https://anita.garden/trainsworld/download/ as one constant in main.cjs. The page doesn't exist yet and Anita hasn't settled the address, so put that on a line of its own in your report and in notes/T-8753-plan.md. Question: "T-8753: website/trainsworld/index.html names v0.6 in tw-data, not DATED. Should I allow version folders as well as dates in desktop.json while still purging only dated folders (my pick as v0.6 is already immune), or keep strict DATED and allow v0.6 only for --allow-dirty without a manifest? Also what download page URL should the fixed button open? I suggest https://anita.garden/trainsworld/download/."

**Call made mid-build, 01-02 02:54 (orchestrator, to winpack):** You were right to stop. The hidden trial stays out of this run: starting it needs a permission of Anita's, and she is asked in the morning. Don't try it in any form, and start no packed program. Finish everything else: the packer runs without the trial inside your sandbox (the trial is its own later step, node trainworld/desktop/trial.mjs on a packed folder, so desktop_pack.py itself need not claim cores or start it: take that out of the packer if it is in there), the Python tests, files.test.mjs, gates, the Vite configuration check, Ruff, docs/code-map.md rows, notes/T-8753.md with exactly what the trial must still show and the one command for it, and cleaning up what you packed. In the report: what is in the 396 MB by part, which licence texts are in and which are missing on this PC, and the two files outside the plan's list (withFriends.ts, turnInHand.ts) with the reason.

**Call made mid-build, 01-02 03:05 (orchestrator, to winpack):** Very good work. Two answers first: the packed folder in your scratch stays, the trial needs it, so no cleanup is needed and nothing was lost there. Opus reviewed it: artifacts/trainworld/review/winpack-T-8753-final-20270102030229180490-opus.md. Its three findings, please fix: (1) The packer must take only what the current build put on the website. If trainsworld/build-files.json there lists the build's files, pack by that list and refuse when one is missing; otherwise skip download/ as beta/ is skipped and name sounds/track.wav as a left-over that is skipped with a printed line. Nothing in the website repo is changed by you. A test with an unknown neighbour folder. (2) The two notes in context.json. (3) Both missing texts are now here: artifacts/trainworld/scratch/winpack/fetched/positron-licence.md and terrain-tiles-attribution.md, from their projects' own repositories; they go in desktop/licences/ and are named in the test. Also: last-update is compared for equality, so a damaged file asks once more; the program's company name becomes trainsworld, not Anita's name; and the test name that claims more than it proves. Then pack once more into the same folder, without starting it, check the zip file by file as before, and finish: Python tests, node tests, i18n.mjs --no-scan (15 known faults on tripInspector.noRail are master's), typecheck, gates, Ruff. Write the review's list 'What the trial must still show' into notes/T-8753.md.

Planned 2027-01-01, reading only. Nothing built, packed, downloaded or run. **[measured]** on files here, **[read]** in code or on the page named, **[guess]**.
Revised the same day after its check ([T-8753-check.md](T-8753-check.md), pass with fixes): all six fixes are in, and two points from its extra questions.
Comes after T-8736 (the window; being built in `.tw-trees/desktop`) and needs a published page that names its data on the web, so 0.6 or later.

**Differs from the request:** it makes an installer and also the plain folder as a zip. The zip costs nothing extra, and it is what itch and Steam take.

## Model

**Invariant: one folder is the game. The zip, the installer and later Steam each carry that same folder, and nothing outside it is ever written by an install, changed by an update or removed with it, except shortcuts.**

Saves are outside it already: `%APPDATA%\trainsworld`, set by `main.cjs` whatever folder the program runs from [read]. So an update is "the folder is replaced" and can't reach a save.

Simpler, and why not:
- **Only a zip.** People run programs from inside the zip, get no Start menu entry, and keep old copies. Fine for Anita's own try, poor for players.
- **Load the website's newest page each time, so the app never needs updating.** A game saved by a new version, then opened offline by the older page in the folder, may not load.
- **electron-builder.** It makes the same installer, but brings a few hundred npm packages and fetches more tools while it runs. Our folder is a copy and a rename.

## What is packed

| Part | From | Unpacked |
|---|---|---:|
| Electron 45.8.3 | `artifacts/trainworld/electron/v45.8.3-win32-x64`, checked | 358 MB [measured] |
| of which its own menus' languages (55 files) | all but English left out: the game has its own texts | 49 MB, about 48 saved |
| The window | `trainworld/desktop/main.cjs`, `files.cjs`, `package.json`. Not the trial or the test | under 0.1 MB |
| The published page | the website repo's `trainsworld/`, without `beta/`: scripts 52, fonts 13, flags 3 MB | about 70 MB [measured on v0.6-page] |
| Licences | below | 6 MB |

About **385 MB on disk**. The zip should be about 185 MB and the installer about 130 MB, since it packs tighter [both guesses; the first build measures them].

**Not in it**: trip data and ground (`packs/`, 7.6 GB; it plays from the web), `.map` files, downloaded places.

The packer refuses: any `.map` in the folder (T-8743's plan leaves this check to us); a page without `tw-data`, or with a `packs/`; an Electron whose version differs from `package.json`; a missing licence file; changes in `trainworld/desktop/` that aren't committed, unless told `--allow-dirty`. That is for tests and the trial: it marks the version `-dirty` and writes no `desktop.json`.

**Licences**, in a `licences` folder inside:
- Electron's `LICENSE` (MIT) and `LICENSES.chromium.html` (Chrome's parts, its video library included). Both come with Electron [measured].
- The game's AGPL text and `NOTICE`, the address of its source, the window's code included.
- Everything in [T-3853-credits.md](T-3853-credits.md) section 4, checked on this PC today:
  - 36 npm packages, texts in `app/node_modules`. Two exceptions: pmtiles ships none (BSD-3, copied once from its repository into `trainworld/desktop/licences/`), and murmurhash-js has its text in its README.
  - 26 Rust crates, texts in the cargo registry, and Rust's own `COPYRIGHT-library.html` from the toolchain.
  - The text plugin for right-to-left scripts, in `app/public/rtl`.
- The six fonts' texts, `app/public/fonts/OFL-*.txt`, all there, Parastoo's too. Only its credit line is missing, from the about page and `NOTICE.md`.
- The data credits, the same file's section 3.
- The data questions in T-3853-plan.md section 9 (China's population grid, the three real starts, `snap.wav` and others) have to be settled **before players get it**, not before it is built. So do EOX's satellite pictures if the game is ever sold; for a free game they are as on the website.

## The installer

Made with Inno Setup. Installs for this Windows user only, so Windows asks for no administrator. Start menu entry, a tick for a desktop icon, an entry under Installed apps. Same program id for ever, so a newer one replaces the older in place.

- If the game is open, it asks the player to close it and waits. It never closes the game itself: closing is where the last save is written.
- Files of the old version that the new one lacks are removed, inside the program folder only.
- **Uninstalling keeps the saves** and says so, with the folder's name. Once places can be downloaded (T-8735), uninstalling removes those, `%APPDATA%\trainsworld\files` and nothing beside it: they can be gigabytes and can be fetched again.

## Updates: the game says there is a newer one

- The website gets one small file, `trainsworld/desktop.json`: every download still supported, newest first. `{ "downloads": [{ "version": "0.7", "dataVersion": "2027-01-20", "files": [{ "url", "size", "sha256" }] }] }`.
  `dataVersion` is the bare folder name `r2_purge.py` compares (its `DATED`), taken from the page's `tw-data`, never an address. The packer writes the file; it goes live with the website commit, like `builds.json`, **before** the download itself is offered.
- When the window opens with internet, `main.cjs` reads it: one plain request with `credentials: 'omit'` and the User-Agent `trainsworld`, so it says nothing about the player or the version they have.
  `mayAsk` lets that one exact address through; it is not added to `WEB_FILES`, so the page can't reach it through the app's own address. If its first version is newer than this one, it asks once per version, after the menu has drawn. "Open download page" opens the page in the browser. Nothing is downloaded or installed by itself. No internet, or an unreadable file: nothing is shown.
- **Old versions keep playing** only while their trip data is still on our storage. `r2_purge.py` keeps just the versions the live and beta pages read and the 3 newest [read], so it would cut off every older download. It must also keep each `dataVersion` in `desktop.json`, from the website repo's copy and the live one together. About 3 GB each, roughly 5 cents a month.
- No updater that replaces the program by itself. Steam and the itch app do that already.

## Unsigned programs, and signing

What a player sees, by Microsoft's own page (https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/smartscreen-reputation):
- Unsigned: "Windows protected your PC". They must choose "Run anyway". Every new version starts over.
- Signed: still a warning at first, with the publisher's name, until enough people have installed it ("several weeks and hundreds of clean installs"). Later versions can inherit the trust.
- On Windows 11 computers with Smart App Control on, an unsigned program that isn't well known **is blocked**. How many players have it on is unknown.

| Way | Cost | Needs from Anita | Name shown |
|---|---|---|---|
| Unsigned | 0 | nothing | "Unknown publisher" |
| Microsoft's Artifact Signing (https://learn.microsoft.com/en-us/azure/artifact-signing/quickstart) | from $9.99 a month | to live in the US or Canada, an Azure account, a photo ID check | her legal name, city, state, country |
| SignPath, free for open-source projects (https://signpath.org/terms) | 0 | an application; every release built by a public build service from public source. We build on this PC, so that is real work | "SignPath Foundation" |
| Steam | part of Steam | T-3853-plan.md | no such warning [guess] |

**Pick: unsigned at first**, with two plain lines on the download page on what Windows will say, and the SHA-256. Look at signing again if players write that they are blocked. The installer has one place for it, so it can be added without a rebuild of the rest.

## Linux

Same folder from Electron's Linux zip (124 MB), packed as `.tar.gz` by the same tool. Differences:
- Saves in `~/.config/trainsworld`. No installer, no warning, no signing.
- The packer runs on Windows, so it has to mark the program files as runnable itself.
- Electron's sandbox needs a helper file owned by root, or a Linux that lets ordinary programs make sandboxes. Newer Ubuntu restricts that [from memory], so it may not start there from a plain folder. Don't switch the sandbox off: try it on a real Ubuntu and a Steam Deck first.

A separate task, once someone can try it. Downloading Electron for Linux needs Anita's yes then.

## Steam later: what not to build twice

- Steam takes the same folder. Keep one packer, one program name, one saves folder.
- A file `store` in the folder turns our newer-version question off, since Steam updates by itself. Only the packer writes it.
- Don't build: an updater, our own copying of saves between computers, copy protection (the map's licence forbids it, T-3853-credits.md).
- Saves as normal files (T-3853-plan.md, landing 9) is what Steam's save copying needs. It belongs there.

## Split

| | What | Time [guess] | Waits for |
|---|---|---|---|
| **1** | The folder, the zip, licences, `desktop.json`, the newer-version question, the purge guard, the newer-save wording | 90 min | T-8736, 0.6 published, the yes for rcedit |
| **2** | The installer | 45 min | 1, the yes for Inno Setup |
| 3 | Linux | 45 min | a Linux to try it on |

2 and 3 should be their own tasks. The download page, and putting files up, wait for Anita's word like any publish.

## Landing 1

- **`tools/desktop_pack.py`** (new): builds the folder, then the zip and its SHA-256, in `--out`, by default `artifacts/trainworld/desktop-release/<version>/`. It sits in `tools/` itself because a worker may run scripts there and not in `tools/release/`. A worker may write only to its tree, its scratch folder and the temp folder, so it always passes `--out`; the default is the orchestrator's. `electron.exe` becomes `trainsworld.exe` and `electron_wer.dll` becomes `trainsworld_wer.dll`, which Electron's guide asks for (https://www.electronjs.org/docs/latest/tutorial/application-distribution). Our files go in `resources/app/`, with the release's version written into the packed `package.json` (0.0.0 in the source), so `app.getVersion()` is what `desktop.json` is compared with.
  rcedit gives the program our icon (made from `icon-512.png`), name and version. `--installer` is landing 2's. It writes `desktop.json` beside its output and never touches the website or R2.
- **`desktop/main.cjs`**: `newerVersion`, as above. A file `store` beside the program turns it off. It remembers the last version it asked about in a small file in the saves folder. The trial answers it as it answers the closing question.
- **`desktop/files.cjs`**: `isNewer` (versions compared as numbers, 0.10 after 0.9) and the one extra address the request list passes.
- **`tools/r2_purge.py#live_versions`**: also every `dataVersion` in `desktop.json`, here and on the live site. Only a 404 means there is none. No answer, another error, a file that isn't the shape above or a `dataVersion` that isn't `DATED`: it refuses to purge anything.
- **A save from a newer version**: today's message ends "Reload the page to update", which does nothing in the app. `saveFile.ts` gets `newerKey`, which picks the app's wording when the page's address starts with `app:`. `loadText.ts`, `clockSaves.ts` and `cloud.ts` use it, and `clips.ts` does the same for a copied blueprint.

**Done when**
1. `test_desktop_pack.py`: each refusal above on a made-up folder; no trial, test, beta or `packs/` in the result; the renamed program and its dll; every licence there.
2. `files.test.mjs`: 0.10 is newer than 0.9, the same version is not, a broken file means no.
3. `test_r2_purge.py`: a data version named only in `desktop.json` is refused, in either copy; a broken file and a failed request refuse everything; a 404 doesn't.
4. `trial.mjs` on the packed program (`--allow-dirty --out <scratch>`), not the loose files: opens, plays, closes, and the save is there after the folder is deleted and unpacked again elsewhere.
5. Same trial with a made-up newer version: asked once, "Later" is remembered, no internet or a `store` file means no question, and the request carries no cookie.
6. A unit test for `newerKey`: the app's wording under `app:`, today's on the website.

Both Python tests name `docs/code-map.md`, "Benches, deploy and tables", where the packer's row goes; the window's files get a row there too.

## Landing 2

- **`desktop/installer.iss`** (new), run by `desktop_pack.py --installer`.
- Done when, run silently into a scratch folder: installs without administrator; the trial plays; installing a newer one over it keeps the save and drops a file the new one lacks; with the game open it stops and the game is still running; uninstalling leaves `%APPDATA%\trainsworld` byte for byte. **This uses a scratch data folder, never Anita's own.**

## Downloads needed (asked 01-01, 19:04)

| What | For | Size | Where |
|---|---|---:|---|
| rcedit 2.0.0 (MIT) | our icon and name on the program | 1.4 MB [measured] | https://github.com/electron/rcedit/releases/download/v2.0.0/rcedit-x64.exe |
| Inno Setup 7.1.1 (free, also for paid programs, by its licence text https://jrsoftware.org/files/is/license.txt; its site also sells licences) | the installer | 14.3 MB [measured] | https://github.com/jrsoftware/issrc/releases/download/is-7_1_1/innosetup-7.1.1-x64.exe |

Inno Setup is itself an installer, so it puts a program on her PC.

## Production files

- trainworld/tools/desktop_pack.py (new)
- trainworld/tools/test_desktop_pack.py (new)
- trainworld/tools/r2_purge.py
- trainworld/tools/test_r2_purge.py (new)
- trainworld/desktop/main.cjs
- trainworld/desktop/files.cjs
- trainworld/desktop/files.test.mjs
- trainworld/desktop/trial.mjs
- trainworld/desktop/licences/pmtiles.txt (new)
- trainworld/app/src/workers/saveFile.ts#newerKey (new)
- trainworld/app/src/workers/clockSaves.ts
- trainworld/app/src/workers/cloud.ts
- trainworld/app/src/game/loadText.ts#loadFailKey
- trainworld/app/src/game/clips.ts
- trainworld/app/src/i18n/messages/en.json
- trainworld/docs/code-map.md

Landing 2 adds `trainworld/desktop/installer.iss` (new) and the packer with its test.

## Deletes

None. Nothing packs the game today.

## What the player will see

They download one file, run it, and get past Windows' warning once per version. trainsworld is in the Start menu and opens on the same menu as the website. When a newer version is out, the game says so once and opens the download page if they want. Updating or uninstalling leaves their games alone.

Strings (drafts, new; they wait for the wording pass):
- "trainsworld 0.7 is out! Your downloads are for 0.6." (Anita's words, 01-01; with nothing downloaded: "trainsworld 0.7 is out! You have 0.6.") Buttons "Open download page", "Later"
- A game from a newer version, in the app: "This game was saved on a newer game version. Download the new version to open it." The same last sentence for a copied blueprint, with "use" for "open".
- Uninstaller: "Your saved games are kept in" and the folder's path
- Installer, game open: "Close trainsworld to continue."
- Download page: "Windows will say it protected your PC, because the game isn't signed. Click More info, then Run anyway."

## Not asked for

None built. Idea: the licences folder opened from Settings, next to the credits link. It belongs to T-3853-plan.md's credits landing.

Track rules: none. Edit time: none, only message wording changes in the game. Derived state: `desktop.json`, written by the packer alone. Builder: Sonnet or Opus through `builder.py`, since it runs the trial.

**Not checked**: sizes of the zip and installer. Whether rcedit 2.0.0 is its newest. Whether an Inno installer can run silently without showing a window here.

VERDICT: simplest
