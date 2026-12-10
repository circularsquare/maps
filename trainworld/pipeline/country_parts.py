"""T-5998: each registered pack's 6 km zones' two normalisers split by the world field's countries, for
trip_bands to split a place's trips to unzoned cells ("elsewhere") by destination country.

    python pipeline/country_parts.py <id ...> [--out DIR]     default data/work/country_parts

Writes `<DIR>/<id>.json`: `zone`, `countries` (the field's iso2 codes), and per zone in the zone file's order
`ng` and `nt` as [country index, part] pairs (-1 for the field's cells with no country, which trip_bands counts
as unknown), the parts at the 7 digits the zone file keeps (`zone_ng`), exact zeros left out. The parts add up to the zone file's normalisers while it is current; trip_bands
(`--country-parts`) checks them against each zone's departures and refuses a file that has drifted."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import market_zones as MZ  # noqa: E402

OUT = MZ.ROOT / "data/work/country_parts"


def parts_doc(cid, countries, ng_parts, nt_parts):
    """The parts file of pack `cid`: `ng_parts`, `nt_parts` per zone, each an array over `countries` and then
    the field's cells with no country, whose parts are written at index -1 (the world field's own mark)."""
    n = len(countries)
    pairs = lambda v: [[int(k) if k < n else -1, float(f"{x:.7g}")] for k, x in enumerate(v) if x != 0]
    return {"zone": cid, "countries": list(countries), "ng": [pairs(v) for v in ng_parts], "nt": [pairs(v) for v in nt_parts]}


def parts_of(cid, reg, F):
    zc = MZ.zone_centres(cid, reg, F)
    ng, nt = [], []
    for z in range(len(zc.keys)):
        _, _, g, t = F.normalisers(zc.zlon[z], zc.zlat[z], zc.country, zc.inc, by_country=True)
        ng.append(g)
        nt.append(t)
    return parts_doc(cid, [c["iso2"] for c in F.wf.countries], ng, nt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    reg = json.loads(MZ.REG.read_text(encoding="utf-8"))
    known = {c["id"] for c in reg["cities"] if "place" in c}
    missing = [i for i in a.ids if i not in known]
    if missing:
        sys.exit(f"not market places in {MZ.REG}: {' '.join(missing)}")
    F = MZ.Field()
    a.out.mkdir(parents=True, exist_ok=True)
    for cid in a.ids:
        doc = parts_of(cid, reg, F)
        MZ.write(a.out / f"{cid}.json", doc)
        print(f"{cid}: {len(doc['ng'])} zones, {len({k for z in doc['ng'] + doc['nt'] for k, _ in z})} countries", flush=True)


if __name__ == "__main__":
    main()
