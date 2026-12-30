# T-8447 plan: quieter bus and cable car arrivals; monorail and maglev colors

**Call made mid-build, 12-30 09:21 (orchestrator, to t8447):** Sounds and monorail are right. Maglev is not: #8582b9 lost a third of its strength (chroma 12.8 to 8.2), so it reads grayer, and Anita asked for 'a tad redder'. Take #8b79d0: same lightness and strength, 16 degrees toward red. In the trips bar that is 11.6 from the bus (13.8 before): accepted, she asked for it; put the true numbers in the comment over TRANSIT_COLOURS and in your note. Merge or rebase nothing. No picture: my look agent takes it. Then report done.

Hers, 12-30, with a picture of the track tool's mode buttons: "also i'd like the cable car sound to be like 35% as loud and the bus soudn to be like 60% as loud. also i feel like we have room to make the monorail mode color a little lighter in color, it curently feels quite similar to rubber tyred. and maybe it sits a little high rn and can be shifted down like a px. also maglev can be a tad redder".

**Steps**
1. Arrival sounds (dryMarimba and mutedString in map/buildVoices.ts, called from map/stationSound.ts): the bus's level times 0.6, the cable car's times 0.35, as plain multiplications of the amplitude at the one place each recording has its level. Ferry, tram and train stay. BRT follows the bus.
2. MODE_ICON_COLOURS.monorail (#2f9a8f) lighter, same teal: about 10 more in OKLab lightness (x100), for instance #45b5a8. Rubber-tired (#2d7f96) stays. Say the OKLab distance between the two before and after, and to tram and ferry.
3. MODE_ICON_COLOURS.maglev (#7481d6) a tad redder: 10 to 15 degrees of hue toward violet at the same lightness, for instance #8580d6. It must stay apart from the bus (#7c55b0) and intercity (#5c62c6), and in the trips bar (TRANSIT_COLOURS takes it) from the bus's #9145d2: at least 15 there, as the comment asks; name any that falls below.
4. The icon's 1 px shift is done in T-8442, which holds map/icons.tsx: leave it.
5. Nothing else reads another value: lines, track on the map and the other pages follow from the same tables. Look at docs that quote one of the two colors or levels.

**Pictures,** cut and enlarged, before and after, light and dark: the row of mode buttons; the trips bar with maglev, bus and monorail in it.

Strings none. Changelog: "quieter bus and cable car arrivals". Docs: only where a value is quoted.

Budget: ui

## Production files

- `trainworld/app/src/map/buildVoices.ts`
- `trainworld/app/src/map/stationSound.ts`
- `trainworld/app/src/game/palette.ts`
