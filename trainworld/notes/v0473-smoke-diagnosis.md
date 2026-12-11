# v0.4.7.3 smoke: the 4 FAILs (read-only diagnosis, 2026-12-11)

Run: the t5900 tree's `checks/smoke.mjs` against `checks/static-serve.mjs` on 6198, dist built with `TW_LINK_PACKS=1`
(artifacts/trainworld/scratch/t5900/smoke2.log; smoke.log the same). 4 of 30 fail. What changed since v0.4.7.2
(`git diff v0.4.7.2 HEAD --stat`, commits 55a870da1 and e0c047bfa): sim track (lines.rs, stations.rs, tests), app
accountGames.ts, cloud.ts, SettingsTab.tsx (new `BetaTry`), StartMenu.tsx (`BetaTry` in the start foot), updates.ts
(v0.4.7.3 entry, `checkBetaActive`), i18n, changelog, docs. No game json: `market-rows.json` and `registry.json` last
changed 2026-11-23 (522862ffe), the same files 0.4.7.1 and 0.4.7.2 shipped with, before R2's 2026-11-25 data.

## Earlier hotfix smokes

- 0.4.7.0 (notes/T-4275.md) and 0.4.7.1 (notes/T-4367.md, tree smoke on static-serve 6183): FAILs were mcu
  "no page errors" (one 404) and "no console errors" (two 404s), both the known `../noritetsu/regions.json` 404 of a
  page not served by 8800 (T-941; regionsJson.ts fetches it). Start menu passed (0 workers), packs opened.
- 0.4.7.2 (artifacts/trainworld/smoke-v0472-light.log, -dark.log, on 8800/trainworld-hotfix/, Node and gate checks
  skipped): FAIL start menu "(2 workers before the pick ...)" and FAIL market packs nyc, nhv, hfd "invalid commute
  between zones", word for word as now. No console errors there, since 8800 serves regions.json.

## Verdicts

1. **gate browser check on mcu, "no page errors": (a).** `%TEMP%\tw-smoke-zone\mcu.browser.json` (18:36, this run):
   every other mcu check passes (opens, final solve, 299,233 riders); the one error is a single
   "Failed to load resource: 404". Same shape and count as 0.4.7.1's mcu FAIL (the regions.json 404 on static-serve).
   The gate page is a `?new=1` load with no start menu, so the new `BetaTry` does not run there.
2. **start menu, 2 workers before the pick: (a).** The check counts resource entries matching
   `clock.worker|demand.worker` before New game (smoke.mjs line 108). Since 0.4.7.2, `warmWorkerFiles()` (main.ts:927,
   T-4725) downloads both worker files while the menu is up, so the count is 2 by design: files fetched, no worker
   started. The rest of the check passes (0 stations, Homes on). Identical in 0.4.7.2's smoke; the check was not
   updated for T-4725 (master's smoke.mjs line 143 still counts the same way).
3. **market and city packs open, nyc/nhv/hfd: (b), also seen in (a) 0.4.7.2.** The demand worker refuses this
   machine's newer market packs against the build's 11-23 market-rows.json/registry.json. Neither file changed in the
   two commits, and live 0.4.7.2 runs the same files on R2's 2026-11-25 data; 0.4.7.1's smoke (same files, older
   local packs) had packs open.
4. **no console errors, three 404s: (a) for two, very likely a new harmless (c) for the third.** 0.4.7.1 had two
   (regions.json). The third fits `checkBetaActive` (updates.ts), which fetches `beta/beta.json` from the new
   start-menu `BetaTry`; the dist has no beta/ folder, so it 404s once on the start-menu load (3 page loads, 1 with a
   menu; the mcu gate page has no menu and kept its 1). The code catches it and hides the button, but Chrome still
   logs the 404. On live this repeats on every start-menu load until `deploy.py --channel beta` writes
   trainsworld/beta/beta.json. No player-visible effect.
   Not seen directly: the log has no URLs. Settled by one start-menu load of the dist with request logging
   (`serveStatic(dir, { reqlog })` in static-serve.mjs), listing 404 paths.

## What would settle (b) for good

One `deploy.py --dry-run --skip-data --version 2026-11-25` (already the plan's next step) checks every registry zone's
files exist on R2; it does not open market packs. To see nyc/nhv/hfd open on R2's data, open the dist with the
tw-data meta pointing at R2 2026-11-25 (as `deploy.py --stage` would serve it), or open the nyc market on live
0.4.7.2, which uses the same json.

VERDICT: safe to dry-run. The beta.json console 404 on live is cosmetic; to avoid it, publish the beta (which writes
beta.json) soon after, or accept it.
