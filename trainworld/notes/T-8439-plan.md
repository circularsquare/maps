# T-8439 plan: the first loading screen is just the big logo

**Call made mid-build, 12-30 08:39 (orchestrator, answering t8439's question 1):** Leave the menu as it is; my 'same place' asked too much. Same size as on the menu, centered across, and up and down where it sits on the menu of a player without saves; a small shift for others is fine. No animation, nothing remembered. Question: "T-8439 layout choice: StartMenu centers the logo above a variable-height panel (saves, new game sheet, footer unknown at first paint). To align the logo exactly I would share a responsive CSS position and size between splash and menu, letting tall menu contents scroll within the remaining space. Alternative: leave menu untouched and accept a vertical shift depending on contents. Which do you prefer?"

**Call made mid-build, 12-30 08:51 (orchestrator, to t8439):** From the orchestrator: checks/t8439-probe.mjs is a one-off: put it in your scratch folder (artifacts/trainworld/scratch/t8439/) and leave nothing of it in checks/. The pictures for Anita: the first screen in the light and in the dark theme, and the moment right after it in the dark theme.

**Call made mid-build, 12-30 09:43 (orchestrator, to t8439):** Pictures and review are in: the screen looks right. Four mends. (1) The logo jumps 42 px up when the menu appears at 1400x900 (first screen 1-first-light.png against 3-menu-light.png in C:/Users/anita/projects/maps/artifacts/trainworld/scratch/looks133), about 20 px down on a phone. General rule instead of a tuned number: the logo stands at one place that depends only on the window's size, on the first screen and on every page of the start menu (saves list, New game, settings), with the sheet below it, one shared CSS value for both. Choose it so the New game sheet looks centered with the logo at 1400x900; on a low window the page scrolls as now. The sheet loses its Load a mod row in T-8442 (tree t8442, landing now), so touch as little of StartMenu.tsx and style-main.css as you can. (2) Dark theme: error text and buttons under the logo read --shade, --muted and --rule from the dark theme: set them for .opening too, or better give it the light theme's whole set by the attribute the app already uses, if that is one line. (3) stroke-linecap butt on the logo's svg, since the app's global svg rule rounds the station boxes. (4) pageAppearance.ts has one caller: fold it back into ui.ts. Typecheck, gates, the tests you touch; no game, the look agent checks the position. Then report.

**Call made mid-build, 12-30 10:06 (orchestrator, to t8439):** The logo now stands on the same pixel on every page: exactly right. One new fault, seen by the look agent: on a phone with a few saves the fixed row at the bottom (build, About, feedback, language, gear) is printed across the save cards (C:/Users/anita/projects/maps/artifacts/trainworld/scratch/looks133/n-phone-3list.png), since .start-box lost its max-height. General rule: the sheet never reaches under that row. Bring back what master did: the sheet ends above the row and its list scrolls inside, with the height now counted from the logo's fixed place; only where that leaves too little room (a low window) the page scrolls, and then the row comes after the sheet in the page instead of lying on it. If one CSS rule does both (the row always after the sheet, pushed to the bottom when there is room), take that. Master has T-8442 now (Load a mod beside Settings, baa0abdba): merge master in first, that row has one button more. Typecheck, gates. Then report.

**Call made mid-build, 12-30 10:09 (orchestrator, answering t8439's question 1):** Right to ask: no rebase, my note was wrong there. Make the mend on the tree as it is; the landing does the rebase. Read master's version of the bottom row (git show master:trainworld/app/src/ui/StartMenu.tsx and style-main.css) so that your rule holds with its extra button (Load a mod beside the gear), and keep off the lines T-8442 changed where you can. Question: "T-8439: this tree still has uncommitted changes on 685fe04c4. agent-tree.mjs rebase t8439 commits dirty work as WIP, and worker rules prohibit commits and only list continue/restore. Please rebase t8439 from the orchestrator now or confirm the rebase command is authorized and available to me. I prefer you rebase it before I edit the footer."

Hers, 12-30, with a picture of today's screen (a dark card with the pink tram, "Loading..." and an empty bar on a light page) and one of the big trains world! logo from the main menu: "could we switch to just showing this big trainsworld logo? also it should look white so that the big logo doesn't stand out weirdly against the light background."

**What she gets.** From the first paint until the main menu is there: a white page and the big logo in its own colors (ui/StartLogo.tsx, map/logoNetwork.ts), in the same place and size as on the main menu, so nothing jumps when the menu appears. No card, no box, no tram, no word, no bar. The logo's white stops must still be seen on white: they have their dark or colored edge on the menu already; if one disappears, give it the edge the menu has, nothing new.

**Only the screen before the main menu.** The card on the map while a game loads ("Loading network", percent) stays. A page that opens straight into a game or a shared link: say in the report what it shows today, and use the logo there too up to the point where the map's own card takes over.

**Steps**
1. Read app/index.html, app/page-start.js, ui/LoadingScreen.tsx, game/pageAppearance.ts and T-8323's notes: what is drawn before any script has loaded, what after, who takes it away.
2. The logo has to be there at the first paint: an inline SVG in index.html, made from the same letter paths as logoNetwork.ts at build time or by one shared source, never a second hand copy. Keep it small: say the bytes added.
3. White in light and dark theme alike. If in the dark theme the step from white to the dark menu is a flash, don't solve it: make both pictures and say so, she decides.
4. What the old card also did must live on: the message when a file can't be loaded, an old browser, no WebGL, a slow start. They appear below the logo in readable dark text. A reader's label for the loading state stays (aria).
5. Remove what nothing uses after this: the tram on that card, its styles, its bar, strings that are left over (check the map's card first).

**Pictures** at 1400 x 900 and on a phone's width: loading and then the menu, light and dark theme, and one with an error message. Network throttled in the page tools so that the first paint is seen. In scratch/T-8439/.

**Docs.** The sentence on the loading screen in docs/ (ui or architecture), rewritten. Changelog: one item, "the first loading screen is now just the logo".

Budget: logic

## Production files

- `trainworld/app/index.html`
- `trainworld/app/page-start.js`
- `trainworld/app/src/ui/LoadingScreen.tsx`
- `trainworld/app/src/ui/StartLogo.tsx`
- `trainworld/app/src/map/logoNetwork.ts`
