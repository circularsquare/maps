# T-6401 diagnosis: why Expand knocked (read-only, from code)

Premise the check assumed: the knock meant the tree's new setLineCars path failed; but the knock is the platform-edit button's refusal shake, which fires before any car code runs.

Every way the click can knock (LineInspector.tsx LongerPlatforms.go, then sim set_station_props in sim/src/track/wasm/stations.rs):
1. Cash precheck in go(): need = platform quote + carsPrice (565M) > liveMoney cash. Shakes the button, say() shows a "Money" notice, nothing sent. Fits (cash unknown; the cars-only $100M was just spent, a day-3 save may well hold under 565M). Most likely.
2. Sim commit refused for cash: set_station_props -> run_charged_with -> apply_priced uses spendable() cash and also charges trains_to_buy (the line follows its platforms, so the edit may buy the extra cars) plus replacement_charge(moved). If the quote omits or differs from this, the edit fails on cash although go() passed. Fits; the UI then returns silently (`if (!a.ok) return`), with the game's own refusal notice.
3. T-6340 refusal (lengthen_op: Issue::TurnbackNeeded when a line that ran would lose its turnback, landed 12-13 in stations.rs). Fits only if a line-1 end platform has a built automatic crossover within reach of 300 m. Possible on Sydney; the quote still shows (the quote is a separate platformCost query).
4. Other sim refusals from resize_op / sketch (blocked neighbour or junction within reach, unjoin_near, loop-extend failing) come back as the first issue. Fits, less likely. Platform max (PLATFORM_MAX_M 400 m, UI offers only up to floor(400/20)=20 cars) does not apply at 300 m.
5. busy.current stuck true from an earlier click: silent, no knock. Does not fit.

Tree vs master: the platform edit sent is identical (edit stationProps, same args). Differences: carsPrice now comes from carsCost (needed+more-owned, no k.spare) so the cash precheck number can differ from master's; and the post-edit step is setLineCars(.., to, false) instead of stepLineCars(+1). Neither can cause a refusal before the edit; the tree cannot be blamed for a knock with no change in cash or platforms. Check one thing: carsCost uses st.cars while the shown length is the pending one; if st.cars is stale it can overquote, tipping #1.

Tell them apart: read cash (liveMoney.cash) just before the click and the notice text via play.mjs / the message log after it. "Money:need:have" in the notice means #1 or #2 (the numbers show which); a turnback text means #3; another issue name means #4. A short-cash result is not a bug in the tree.

Next for the worker: repeat on the same save, read cash and the notice; if cash is under 565M, give the save the cash (sandbox or a cash edit), click again and confirm platforms go to 300 m and trains to 15 cars, and that cash drops once by about 565M. If the notice is TurnbackNeeded, pick a line without a built crossover at its ends. Also compare the quote's cars part against what the sim charges (#2) and report any gap.
