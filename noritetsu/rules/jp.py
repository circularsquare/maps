"""Japan's rules for build_model.py (build_model.country_rules lists what it reads)."""
import re

# 山手貨物線, 東海道貨物線, 東北貨物線, 信越本線貨物支線 (after norm_line_name: 信越線貨物支線).
FREIGHT_NAME = re.compile(r"^(.+?)(?:本?線)?貨物支?線$")


def way_name_aliases(names):
    """Extra register-line names a way's own name tags give it, beside the names themselves.

    JR's freight lines are part of the register line they are named for: the 山手貨物線, the
    Yamanote freight tracks the Saikyo and Shonan-Shinjuku trains use, is legally 山手線. Through
    Shinjuku N02 draws 中央線 2-14 m from those tracks and 山手線 24-40 m off, so by distance the
    Chuo Line owned them and a Saikyo ride left the Yamanote Line's Shin-Okubo - Shinjuku at 48%
    (user report 2026-12-07, jp_sources.md). With X線 added, the way's name settles it among the
    register lines its geometry already allows (register_way_lines, ownership.run step 1); it
    never widens the distance test. Added, not replacing: X貨物線 still matches itself.
    `names` are already through norm_line_name."""
    out = set()
    for n in names:
        m = FREIGHT_NAME.match(n)
        if m:
            out.add(m.group(1) + "線")
    return out


def looks_like_service(tags, name, name_en):
    # OpenStreetMap in Japan maps lines and named trains alike, as route relations, with no
    # tag that separates them: 東海道本線 (a line) and のぞみ (a train that runs over the
    # Tokaido Shinkansen) are the same kind of object. So Japan's lines totalled 49,500 km
    # against a real passenger network of about 27,500.
    #
    # The rule is deliberately crude: a Japanese line name almost always ends in 線, and a
    # train's does not. It misfires on operators whose line is named without 線 --
    # 嵯峨野観光鉄道 is a railway, not a train -- which is acceptable because it only sets a
    # flag and drops nothing. Operating patterns (京浜東北線, 中央線快速) are named with 線
    # and are lines to a rider, so they stay lines.
    #
    # 線 is the usual suffix, but an operating pattern introduced since the war is as
    # likely to be ライン: 上野東京ライン and 湘南新宿ライン are lines a rider rides, not
    # trains, and were being flagged as trains and sorted to the bottom of every list.
    if "線" in name or "ライン" in name:
        return False
    return "line" not in name_en.lower()
