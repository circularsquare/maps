"""Read-only border touching and classification report from Natural Earth admin-0 polygons.

    python pipeline/border_table.py --touching

Reads land borders directly from `data/raw/world_field/ne_10m_admin_0_countries.zip` (free of
pack sea buffers and join order). Maps Natural Earth `-99` codes via `ISO_A2_EH` + `realms.NE_FIX`
+ `country_rules.PACK_COUNTRY`, and clips `FR`/`NL` to their European metropolitan boxes so
overseas territories (French Guiana, Caribbean Netherlands) do not create false land borders.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geom import overlay, unite
import borders
import country_rules
import realms


# Metropolitan clipping boxes for countries with distant overseas land in Natural Earth.
METRO_BOXES = {cc: realms.UNITS[cc][0][1] for cc in ("FR", "NL")}


def normalize_ne_code(iso_a2_eh, adm0_a3):
    """Resolve a Natural Earth row's ISO-2 code using `ISO_A2_EH`, `NE_FIX`, and `PACK_COUNTRY`."""
    raw = realms.NE_FIX.get(adm0_a3, iso_a2_eh)
    cc = country_rules.PACK_COUNTRY.get(raw, raw)
    if not cc or cc == "-99":
        return None
    return cc.upper()


def clip_overseas(cc, geom):
    """Clip `FR`/`NL` polygons to their metropolitan box so overseas land is excluded."""
    box = METRO_BOXES.get(cc)
    if box is None:
        return geom
    import shapely
    clipped = overlay(geom, "intersection", shapely.box(*box))
    return None if clipped.is_empty else clipped


def land_pairs_from_records(records):
    """Compute sorted canonical `"A|B"` land-touching country pairs from `(iso_a2_eh, adm0_a3, geom)`."""
    import shapely
    by_cc = {}
    for a2, a3, g in records:
        cc = normalize_ne_code(a2, a3)
        if not cc or g is None or g.is_empty:
            continue
        g = clip_overseas(cc, g)
        if g is None or g.is_empty:
            continue
        by_cc.setdefault(cc, []).append(g)
    codes = sorted(by_cc)
    geoms = [unite(by_cc[c]) for c in codes]
    tree = shapely.STRtree(geoms)
    left, right = tree.query(geoms, predicate="intersects")
    pairs = set()
    for i, j in zip(left, right):
        if i < j:
            pairs.add(borders.pair_key(codes[i], codes[j]))
    return sorted(pairs)


def ne_land_pairs(ne_path=None):
    """All land-touching country pairs from Natural Earth admin-0."""
    import pyogrio
    p = Path(ne_path or realms.NE)
    df = pyogrio.read_dataframe(f"zip://{p}!ne_10m_admin_0_countries.shp", columns=["ISO_A2_EH", "ADM0_A3"])
    return land_pairs_from_records(zip(df["ISO_A2_EH"], df["ADM0_A3"], df.geometry))


# Fixed road or rail links across water count as land borders (her 12-17: "count bridges / tunnels as land borders"),
# for pairs whose outlines do not touch. Macau's is a plain land border, listed because the two outlines miss each other.
FIXED_LINKS = {
    "BH|SA": "King Fahd Causeway",
    "CN|MO": "Portas do Cerco",
    "DK|SE": "Oresund Bridge",
    "FR|GB": "Channel Tunnel",
    "HK|MO": "Hong Kong-Zhuhai-Macau Bridge",
    "MY|SG": "Johor-Singapore Causeway and the Second Link",
}


def land_pairs(ne_path=None):
    """Land borders: touching outlines, plus the fixed links."""
    return sorted(set(ne_land_pairs(ne_path)) | set(FIXED_LINKS))


def classify_open_area(land_pairs, rule=None):
    """Split open-area country pairs into `(land, sea)` sorted canonical pair lists."""
    r = borders.load_longhaul() if rule is None else rule
    land_set = set(land_pairs)
    codes = sorted({c.upper() for c in r.get("open_area", ())})
    land, sea = [], []
    for i, a in enumerate(codes):
        for b in codes[i + 1:]:
            k = borders.pair_key(a, b)
            (land if k in land_set else sea).append(k)
    return land, sea


def main(argv):
    if "--touching" not in argv:
        sys.exit(__doc__)
    land = land_pairs()
    rule = borders.load_longhaul()
    bdata = borders.load()
    oa_land, oa_sea = classify_open_area(land, rule)
    closed_pairs = borders.closed(bdata)
    print(f"Land borders (Natural Earth touching, plus {len(FIXED_LINKS)} fixed links): {len(land)}")
    print(f"Open-area ({len(rule.get('open_area', []))} countries): {len(oa_land)} land pairs, {len(oa_sea)} sea/non-touching pairs")
    print("Open-area land pairs:")
    print("  " + ", ".join(oa_land))
    print(f"Closed borders ({len(closed_pairs)}): " + ", ".join(closed_pairs))


if __name__ == "__main__":
    main(sys.argv[1:])
