# Japan: sources and choices

The register is MLIT's 国土数値情報 N02 (`data/raw/N02-24_GML.zip`, read by `n02.py`); OSM gives
the track, the operating patterns and the named trains. The build story is in `HISTORY.md`
("2026-09-30: Japan and Switzerland") and `spec.md` 12c. This file holds the Japan-only choices
made since.

## Track ownership (2026-12-07, user reports; TASKS N-019)

Two reports from a Japanese user: a Nozomi ride Hakata - Tokyo left the Tokaido Shinkansen's
Odawara - Atami unridden, and a Saikyo ride Shinjuku - Omiya left the Yamanote Line's
Shin-Okubo - Shinjuku unridden. Findings: `artifacts/noritetsu/user-reports-2026-12-07/japan.md`;
audit: `artifacts/noritetsu/gemini/user-reports-japan-audit.md`.

**Shinkansen tunnels N02 draws off the track.** In long tunnels N02's line lies 50-106 m from
OSM's bores (Odawara - Atami 70-75 m, Mihara - Higashi-Hiroshima 81-86 m, Kyushu 80-96 m,
Hokuriku near Fukui 54-58 m, the Hokkaido Shinkansen's approach to Seikan 50-104 m), outside
the 40 m test that gives a way its register line, and only named trains (のぞみ, みずほ, かがやき)
run there, which own nothing. So 118 km of way had no owner and a Nozomi ride left five
Shinkansen sections at 67-88%. `ownership.py` now gives such a way to the register line it lies
along (150 m, 60% of it, high-speed flag agreeing, every named train on it mostly on register
track) when the way's own name names that line or the line owns a way touching it. Japan: 107
ways, 97.8 km placed; 23 km left with no owner. The largest: the Kanmon Tunnel (7.3 km, two
bores), whose only route is a local Shimonoseki - Kokura relation flagged a named train; it runs
62% on register-owned track in all and less on track owned by geometry, which is what the guard
counts, so it falls under PATTERN_REG_SHARE. Also the Chitose Line's 5.7 km way under the
Hokuto, 2.4 km of the Ou Line under the Tsugaru, the Nakamura Line's 1.9 km tunnel, the park
railway at Izu (ロムニー鉄道, rightly), and the two Shinkansen platform tracks at Tokyo.

**Freight-line names.** JR's freight lines are part of the register line they are named for:
the 山手貨物線 (the tracks the Saikyo and Shonan-Shinjuku trains use) is legally 山手線, the
東海道貨物線 東海道線. `rules/jp.py` `way_name_aliases` makes a way named X貨物線 (or
X本線貨物支線) also name X線, which lets the way's name decide among the register lines its
geometry allows. Through Shinjuku N02's 中央線 lies 2-14 m from the freight tracks and its
山手線 24-40 m, so by distance the Chuo Line had them. South of Shinjuku, where N02's 山手線 is
40-60 m off, a freight-named way of the same operator also goes to the named line within 65 m
(`ownership.py` step 1b, Japan only). Tried for every way's own name, that wider test moved
228 km (the Tohoku Shinkansen's station tracks to the Tohoku Line among them), so it is kept to
the freight names. Checked way by way: the 東海道貨物線 ways that moved (one at Ofuna from the
Negishi Line, one near Hazawa from the Sotetsu Shin-Yokohama Line, neither on any OSM route) are
the freight line itself; the 3.1 km of 山手貨物線 near Kami-Nakazato stays with the Tohoku Line
(N02's 山手線 is nowhere near; OSM's name tag there is loose); 1.4 km of 東海道貨物線 beside the
Nambu Line's Hama-Kawasaki branch stays with the Nambu Line (東海道線 is not within reach, and no
OSM route runs on it).

Left as it is: three unnamed ways south of Shinjuku (0.32 km, only the Nikko and Sotetsu through
trains on them) went to the Chuo Line, which owns the ways they touch; a Shonan-Shinjuku ride
Ikebukuro - Shibuya still credits the Chuo Line 0.47 km there and leaves the Yamanote Line's
Shinjuku - Yoyogi at 42%.
