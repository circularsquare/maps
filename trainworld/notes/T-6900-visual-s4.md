**Verdict: FAIL.** The sheet looks right at the three zooms it shows. But the change at 4 CSS px that the worker mentions is a large jump in line width, and it happens around zoom 15.5, just further out than the sheet goes. It's the same jarring change she reported, now bigger.

**1. Does After match her third picture?** Yes, at all three zooms. Orange and blue each show as two lines with a white gap, with no third sliver and no solid band. At 16.9, Before and After are identical. At 16.2 the two lines of a double are thin and close together, but you can still tell them apart. Within the sheet, this part passes.

**2. Does a line's width jump?** Not between the zooms on the sheet. From 16.2 to 16.9 the green single track gets wider smoothly, because each track's width now grows with the zoom like the ground does (about 1.6x over 0.7 zoom levels). The difference you noticed between 16.5 and 16.9 is that growth, and it would look smooth while zooming.

The jump is further out. I worked these numbers out from the code (`rendererDraw.ts:227`, `:246`, `:218`; `rendererShaders.ts:427`, `:443`, `:455`; `rendererParts.ts:64`, `:98`; `strokeWidth.ts:14`, `:19`). The switch happens when the 4 m between a double's tracks is 4 CSS px on screen. That's about zoom 15.54 in Berlin and 15.5 in Leeds.

| | Zoom 15.4 (one stroke) | Zoom 15.6 (track by track) |
|---|---|---|
| Single-track line | 10.6 px | 2.4 px |
| Double-track line | one solid band, 14.6 px, no white | two 2.4 px lines, 6.4 px across, 1.6 px white between |

What a player sees zooming out: lines thin out smoothly to about 2.4 px, then one notch further they become about 4 times wider. Doubles turn into the solid band from her second picture. Zooming in from 15 to about 18, a single-track line drops from 10.6 px to 2.4 px at the switch and doesn't get back to 10.6 px until about zoom 18. Below the switch, a line's width also depends on whether it runs on single or double track, which goes against her Lines 1 goal ("A line's width depends only on how many lines run beside it"). The worker's line "discrete and also affects single tracks" describes exactly this.

**3. Other things a player could see:**
- **Lines sharing track (not on the sheet).** Lines that share track are drawn side by side in slots. Between gaps of 4 and 7 px (about zoom 15.5 to 16.35 in Berlin) those slots still fade out gradually (`rendererParts.ts:90-91`). In that range, 2.4 px per-track strokes are still pushed partway toward slots sized for full line width. That could look like scattered slivers. I didn't verify this, but it needs a shot of shared double track at about zoom 15.6 and 16.0.
- **Bare track switches earlier than lines.** Track parts when the gap passes about 2.1 px; lines part at 4 px. In Line view the lines cover the track, so this is probably hidden there, but it's a second switch point.

**Simpler model:** use one line width by zoom for every track. A double is drawn as one stroke until its two tracks stop touching, then as two strokes at their true spacing. That's the rule bare track already uses (`rendererDraw.ts:218`, parts when the gap exceeds the track's width). At the moment of parting, one stroke and two strokes cover exactly the same pixels, so nothing jumps and the white gap simply opens from zero. The catch: with today's line width (10.6 px), doubles would stay one solid band until about zoom 17. If that band is too heavy, the fix is a thinner line width overall (one smooth change by zoom). That's a look decision for her, not a second switching rule.

Review only, nothing edited. The plan file couldn't be written because the Write tool is disabled in this session.

VERDICT: FAIL — line width jumps 4x at the 4 CSS px switch (about zoom 15.5): single 10.6 px to 2.4 px, double solid 14.6 px band to two 2.4 px lines; redo simpler: one line width by zoom for all tracks, and a double splits only once its tracks stop touching, as bare track already does.

**For you**

Questions
- Relay to Anita: if lines keep today's width, doubles stay one solid band until about zoom 17 and then open smoothly into two lines. Is that OK, or should lines get thinner overall near station zooms?

Check
- Ask the worker for a shot of the same Berlin spot at zoom 15.4 and 15.6 (where I expect the 4x jump), plus shared double track at 15.6 and 16.0.
