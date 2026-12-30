# T-8447 plan: quieter bus and cable car arrivals; monorail and maglev colors

Hers, 12-30, with a picture of the track tool's mode buttons: "also i'd like the cable car sound to be like 35% as loud and the bus soudn to be like 60% as loud. also i feel like we have room to make the monorail mode color a little lighter in color, it curently feels quite similar to rubber tyred. and maybe it sits a little high rn and can be shifted down like a px. also maglev can be a tad redder".

**Steps**
1. Arrival sounds (dryMarimba and mutedString in map/buildVoices.ts, called from map/stationSound.ts): the bus's level times 0.6, the cable car's times 0.35, as plain multiplications of the amplitude at the one place each recording has its level. Ferry, tram and train stay. BRT follows the bus.
2. MODE_ICON_COLOURS.monorail (#2f9a8f) lighter, same teal: about 10 more in OKLab lightness (x100), for instance #45b5a8. Rubber-tired (#2d7f96) stays. Say the OKLab distance between the two before and after, and to tram and ferry.
3. MODE_ICON_COLOURS.maglev (#7481d6) a tad redder: 10 to 15 degrees of hue toward violet at the same lightness, for instance #8580d6. It must stay apart from the bus (#7c55b0) and intercity (#5c62c6), and in the trips bar (TRANSIT_COLOURS takes it) from the bus's #9145d2: at least 15 there, as the comment asks; name any that falls below.
4. map/icons.tsx monorail: the whole drawing 1 px lower at the size the buttons show it (20 units wide drawn at about 18 px: about 1 unit). Its foot then ends at 18.25 plus half a line: check that nothing is cut off, and shorten the legs by what is needed.
5. Nothing else reads another value: lines, track on the map and the other pages follow from the same tables. Look at docs that quote one of the two colors or levels.

**Pictures,** cut and enlarged, before and after, light and dark: the row of mode buttons; the trips bar with maglev, bus and monorail in it.

Strings none. Changelog: "quieter bus and cable car arrivals". Docs: only where a value is quoted.

Budget: ui

## Production files

- `trainworld/app/src/map/buildVoices.ts`
- `trainworld/app/src/map/stationSound.ts`
- `trainworld/app/src/game/palette.ts`
- `trainworld/app/src/map/icons.tsx#monorail`
