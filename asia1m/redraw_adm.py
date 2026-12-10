"""Swap one area's lines in asia1m's 'adm' layer for helper1m's units (and add the level below to 'adm2').

The adm layer was drawn by generateAsia.py's plotShapefile (matplotlib, 1x, non-antialiased 0.004
lines), one shapefile per country. Rendering a shapefile again the same way reproduces the layer's
pixels exactly, so an area's old lines can be found pixel for pixel and only those removed. Pixels
the old lines share with lines that stay (other units of the same source, the target's `protect`
sources and PNGs) are kept, and so is any removed pixel that bridged two pieces of a line still in
the layer. The new units' lines are then drawn in, plus their outer edge where no line is within
2 px of it.

Targets:
  india     One Indian state (--state, default 01 = Jammu & Kashmir) from helper1m India level 3,
            replacing geoBoundaries IND ADM3 units whose centre is in the state's claim (SHRUG
            state.shp). The state's units lose the land Pakistan's tehsils (pak_admin3) or China's
            townships (xiangzhen) cover, so the new lines stop at the Pakistani and Chinese lines.
            New lines are the edges of the rasterized units. (First run 2026-11-22, J&K.)
  pakistan  Pakistan from helper1m Pakistan level 3 (542 units), replacing OCHA COD-AB v01
            districts (pak_admin2; 99.8% of its re-rendered pixels inside Pakistan are in the
            layer, against 56% for pak_admin3), and geoBoundaries India claim lines left inside
            Azad Kashmir and Gilgit-Baltistan. helper1m's outline is COD's outline (the two render
            to the same pixels), so the old outline stays exactly as it is and only internal lines
            are swapped; the new lines are rendered with matplotlib like the rest of the layer.
            The whole outline is drawn too, which puts back stretches of it missing from the layer
            (503 px of the Line of Control on 2026-11-29). Claim lines are removed only inside
            Pakistan, not on its border. Lines of the J&K redraw (jk_new.png) are protected.
  tajikistan, turkmenistan
            Each country's regions (helper1m level 1, OSM: viloyat, velayat) in adm in place of
            geoBoundaries ADM1, and its districts (level 2: nohiya, etrap) added to adm2, which
            had nothing there (her ask; first run 2026-11-30). The districts are rasterized once
            and the regions taken from them through each district's `parent`, so every region
            line is a district line too. adm2 is drawn the way the rest of that layer is, as whole
            outlines: district lines plus the region lines and the country outline under the red
            ones (the website's adm2 toggle can show it alone). The old outline stays: helper1m's
            OSM outline differs from geoBoundaries' by a few px along most borders, so the
            districts are fitted to the old one (pixels outside dropped, pixels inside that no
            district covers given to the nearest one) and the new lines are the 4-neighbour edges
            between the fitted labels, which end on the old outline. Before that the labels are
            tidied (min_piece): 1 px arms and nubs, and pieces under 30 px apart from their
            district's main body, go to the district around them, since they drew as specks
            and stubs (a dotted canal corridor in Ahal, a sliver beside Dushanbe). Districts
            under 30 px are left whole (Khorugh, Guliston, Istiqlol draw as dots). Larger
            exclaves stay, and the log names them. Both in one run (about 5 minutes):
                python asia1m/redraw_adm.py tajikistan turkmenistan --prefix asia1m/tjtm

Writes full-canvas (9500x8000) PNGs, same size and position as asia1m.ase:
    <prefix>_new.png    the new adm lines only, in the adm red
    <prefix>_adm.png    the whole adm layer with the old lines swapped for the new (paste over adm)
  and for targets that fill adm2 (tajikistan, turkmenistan):
    <prefix>_new2.png   the new adm2 lines only, in the adm2 green
    <prefix>_adm2.png   the whole adm2 layer with them added (paste over adm2)

Run from maps/ with C:\\Python39\\python.exe (the venv's geo stack is broken), a few minutes each:
    python asia1m/redraw_adm.py pakistan                          -> asia1m/pk_new.png, pk_adm.png
    python asia1m/redraw_adm.py india --state 01 --prefix asia1m/jk
  Several targets in one run go one after another over the same layers (--prefix needed).
  --units PATH  another helper1m units file (a level 4, say) in place of the target's default
  --adm PNG     an already exported adm layer instead of a copy of asia1m.ase (never opened itself)
  --adm2 PNG    the same for adm2
"""
import argparse, os, shutil, subprocess, tempfile
import numpy as np
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cartopy import crs as ccrs
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
MAPS = os.path.dirname(HERE)
ASE = os.path.join(HERE, "asia1m.ase")
ASEPRITE = os.environ.get("ASEPRITE", r"C:/Program Files/Aseprite/Aseprite.exe")


def data(rel):
    return os.path.join(MAPS, "data", "asia1m", rel)


TARGETS = {
    "india": dict(
        units=os.path.join(MAPS, "helper1m/data/india/level3.gpkg"),
        # filled in from --state: units filter and claim area
        old=[data("india/geoBoundaries-IND-ADM3.shp")],
        clip=[data("pakistan/pak_admin3.shp"), data("china/xiangzhen.shp")],
        protect=[data("pakistan/pak_admin3.shp"), data("china/xiangzhen.shp")],
        protect_png=[], keep_outline=False, draw="labels", rim="near", restrict=False,
        prefix=os.path.join(HERE, "jk")),
    "pakistan": dict(
        units=os.path.join(MAPS, "helper1m/data/pakistan/boundaries/adm3.gpkg"),
        old=[data("pakistan/pak_admin2.shp"), data("india/geoBoundaries-IND-ADM3.shp")],
        clip=[],
        protect=[data("afghanistan/afg_admin2.shp"), data("afghanistan/afg_admin1.shp"),
                 data("iran/irn_admin2.shp"), data("iran/irn_admin1.shp"),
                 data("china/xiangzhen.shp"), data("tajikistan/geoBoundaries-TJK-ADM1.shp")],
        protect_png=[os.path.join(HERE, "jk_new.png")], keep_outline=True, draw="lines",
        rim="full", restrict=True, prefix=os.path.join(HERE, "pk")),
    # nest: the units are districts; adm gets the regions named in this column, adm2 the districts
    "tajikistan": dict(
        units=os.path.join(MAPS, "helper1m/data/tajikistan/boundaries/adm2.gpkg"), nest="parent",
        old=[data("tajikistan/geoBoundaries-TJK-ADM1.shp")],
        clip=[],
        protect=[data("uzbekistan/uzb_admbnda_adm2_2018b.shp"), data("kyrgyzstan/kgz_admin1.shp"),
                 data("afghanistan/afg_admin2.shp"), data("afghanistan/afg_admin1.shp"),
                 data("china/xiangzhen.shp")],
        protect_png=[os.path.join(HERE, "pk_new.png"), os.path.join(HERE, "jk_new.png")],
        keep_outline=True, fit=True, min_piece=30, draw="labels", rim="near", restrict=True,
        prefix=os.path.join(HERE, "tj")),
    "turkmenistan": dict(
        units=os.path.join(MAPS, "helper1m/data/turkmenistan/boundaries/adm2.gpkg"), nest="parent",
        old=[data("turkmenistan/geoBoundaries-TKM-ADM1.shp")],
        clip=[],
        protect=[data("uzbekistan/uzb_admbnda_adm2_2018b.shp"),
                 data("kazakhstan/kaz_admbnda_adm2_unhcr_2023.shp"),
                 data("afghanistan/afg_admin2.shp"), data("afghanistan/afg_admin1.shp"),
                 data("iran/irn_admin2.shp"), data("iran/irn_admin1.shp")],
        protect_png=[], keep_outline=True, fit=True, min_piece=30, draw="labels", rim="near",
        restrict=True, prefix=os.path.join(HERE, "tm")),
}

# Projection - identical to generateAsia.py (1x canvas)
CRS = ccrs.AlbersEqualArea(95, 0, 0, 0, (6, 42))
EXTENT = [47.7, 129.2, -9, 65]
W, H = 9500, 8000
RED = (241, 86, 86, 255)      # the adm layer's colour
GREEN = (175, 227, 100, 255)  # the adm2 layer's (Sri Lanka alone has a darker 74,140,63)

LUA = r'''
local spr = app.activeSprite
local function walk(layers)
  for _, l in ipairs(layers) do
    if l.isGroup then walk(l.layers)
    elseif l.name == app.params["layer"] then
      local img = Image(spr.width, spr.height, spr.colorMode)
      local cel = l:cel(1)
      if cel then img:drawImage(cel.image, cel.position) end
      img:saveAs(app.params["out"])
    end
  end
end
walk(spr.layers)
'''


def export_layer(tmp, layer="adm"):
    """One layer of a copy of asia1m.ase, full canvas (the .ase itself is never opened)."""
    copy = os.path.join(tmp, "copy.ase")
    if not os.path.exists(copy):
        shutil.copyfile(ASE, copy)
    lua = os.path.join(tmp, "layer.lua")
    with open(lua, "w") as f:
        f.write(LUA)
    out = os.path.join(tmp, layer + ".png")
    subprocess.run([ASEPRITE, "-b", copy, "--script-param", f"out={out}", "--script-param",
                    f"layer={layer}", "--script", lua], check=True)
    if not os.path.exists(out):
        raise SystemExit(f"no layer named {layer!r} in asia1m.ase")
    return np.array(Image.open(out).convert("RGBA"))


def new_axes():
    fig, ax = plt.subplots(subplot_kw={"projection": CRS}, figsize=(95, 80))
    ax.set_extent(EXTENT, crs=ccrs.PlateCarree())
    plt.tight_layout()
    fig.canvas.draw()
    return fig, ax


def pixel_transform():
    """Affine from pixel (col, row) to projected metres, read off the same figure layout."""
    fig, ax = new_axes()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    (p0, b0) = ax.transData.transform((x0, y0))
    (p1, b1) = ax.transData.transform((x1, y1))
    plt.close(fig)
    q0, q1 = H - b1, H - b0                     # top / bottom rows
    sx, sy = (x1 - x0) / (p1 - p0), (y1 - y0) / (q1 - q0)
    return Affine(sx, 0, x0 - p0 * sx, 0, -sy, y1 + q0 * sy)


def mpl_lines(gdf, tmp, name):
    """Render outlines exactly as generateAsia.py's plotShapefile; returns a bool mask.
    (The mask also holds the map frame, which only matters if a caller doesn't restrict it.)"""
    fig, ax = new_axes()
    gdf.to_crs(CRS).plot(ax=ax, edgecolor="#63538d", facecolor="none", zorder=10,
                         rasterized=True, antialiased=False, linewidth=0.004)
    path = os.path.join(tmp, name + ".png")
    plt.savefig(path, transparent=True)
    plt.close(fig)
    return np.asarray(Image.open(path))[..., 3] > 0


def read(path, bb):
    o = gpd.read_file(path, bbox=bb)
    return o.set_crs("EPSG:4326") if o.crs is None else o


def dissolved(gdf):
    return gpd.GeoDataFrame(geometry=[gdf.geometry.union_all()], crs=gdf.crs)


def endpoints(mask):
    """Line pixels with exactly one 8-neighbour: where a line stops."""
    n = ndimage.convolve(mask.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - mask
    return mask & (n == 1)


def label_edges(labels, inside):
    """A 1 px line between differing labels: the left / upper pixel of each differing pair."""
    edge = np.zeros((H, W), bool)
    edge[:, :-1] |= (labels[:, :-1] != labels[:, 1:]) & inside[:, :-1] & inside[:, 1:]
    edge[:-1, :] |= (labels[:-1, :] != labels[1:, :]) & inside[:-1, :] & inside[1:, :]
    return edge


def line_ends(before, after, near_area, what):
    b = endpoints(before) & near_area
    a = endpoints(after) & near_area
    fresh = a & ~ndimage.binary_dilation(b, structure=np.ones((3, 3)), iterations=2)
    print(f"  {what} line ends near the area: {b.sum()} before, {a.sum()} after, {fresh.sum()} new")
    for r, c in list(zip(*np.nonzero(fresh)))[:20]:
        print(f"    new line end at row {r} col {c}")


def run(cfg, units_path, adm, adm2, tmp):
    """One target over the layers; returns (adm, adm2, new adm lines, new adm2 lines or None)."""
    T = pixel_transform()
    aea = CRS.proj4_init

    # --- the area whose old lines go, and the new units
    if cfg.get("area") is not None:
        area = cfg["area"]()
        minx, miny, maxx, maxy = area.total_bounds
        bb = (minx - 1, miny - 1, maxx + 1, maxy + 1)
        units = gpd.read_file(units_path, bbox=bb)
        if cfg.get("units_filter"):
            units = cfg["units_filter"](units)
        units = units.reset_index(drop=True)
    else:
        units = gpd.read_file(units_path)
        if cfg.get("units_filter"):
            units = cfg["units_filter"](units)
        units = units.reset_index(drop=True)
        area = dissolved(units)
        minx, miny, maxx, maxy = area.to_crs("EPSG:4326").total_bounds
        bb = (minx - 1, miny - 1, maxx + 1, maxy + 1)
    print(f"  {len(units)} new units from {os.path.relpath(units_path, MAPS)}")

    labels = rasterize([(g, i + 1) for i, g in enumerate(units.to_crs(aea).geometry)],
                       out_shape=(H, W), transform=T, fill=0, dtype="int32")
    # minus land other countries' own units cover (india: Pakistan's and China's)
    for path in cfg["clip"]:
        o = read(path, bb).to_crs(aea)
        cover = rasterize([(g, 1) for g in o.geometry], out_shape=(H, W), transform=T, fill=0,
                          dtype="uint8").astype(bool)
        print(f"  {os.path.basename(path)} covers {(cover & (labels > 0)).sum()} px of the units")
        labels[cover] = 0
    if cfg["clip"]:
        # keep the main body; drop slivers left between the other countries' outlines
        comp, n = ndimage.label(labels > 0)
        sizes = ndimage.sum(np.ones_like(comp), comp, range(1, n + 1))
        keep = np.isin(comp, 1 + np.nonzero(sizes >= 0.01 * sizes.max())[0])
        print(f"  pieces kept {keep.sum()} px, dropped {(labels > 0).sum() - keep.sum()} px in "
              f"{n - (sizes >= 0.01 * sizes.max()).sum()} slivers")
        labels[~keep] = 0
    if cfg.get("fit"):
        # the units are fitted to the old outline, which stays: pixels outside it are dropped,
        # pixels inside it that no unit covers go to the nearest unit (helper1m's OSM outline
        # and geoBoundaries' differ by a few px along most borders)
        old0 = read(cfg["old"][0], bb)
        old0 = old0[old0.representative_point().within(
            area.to_crs(old0.crs).geometry.union_all())].to_crs(aea)
        oa = rasterize([(g, 1) for g in old0.geometry], out_shape=(H, W), transform=T,
                       fill=0, dtype="uint8").astype(bool)
        print(f"  fit to the old outline: {(~oa & (labels > 0)).sum()} px dropped, "
              f"{(oa & (labels == 0)).sum()} px filled")
        labels[~oa] = 0
        rr, cc = np.nonzero(oa)
        r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
        sub = labels[r0:r1, c0:c1]
        _, (ri, ci) = ndimage.distance_transform_edt(sub == 0, return_indices=True)
        filled = sub[ri, ci]
        gap = oa[r0:r1, c0:c1] & (sub == 0)
        sub[gap] = filled[gap]
    if cfg.get("min_piece"):
        # stray bits of a unit apart from its main body (an OSM sliver, a thin arm cut by the
        # pixel grid) would draw as specks or stubs: pieces under min_piece px go to the unit
        # around them; pieces by the sea or the outline, with nothing around them, stay
        rr, cc = np.nonzero(labels)
        r0, r1, c0, c1 = max(rr.min() - 1, 0), rr.max() + 2, max(cc.min() - 1, 0), cc.max() + 2
        sub = labels[r0:r1, c0:c1]
        # first 1 px arms and nubs: a pixel with 3 or 4 of its 4 neighbours in one other unit
        # joins that unit, repeated until nothing changes (an arm is eaten from its tip); units
        # smaller than min_piece are left whole, so a small town stays a dot
        npx = np.bincount(sub.ravel())
        tiny = np.isin(sub, np.nonzero((npx > 0) & (npx < cfg["min_piece"]))[0]) & (sub > 0)
        changed = 0
        for _ in range(50):
            p = np.pad(sub, 1)
            nbs = [p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]
            own = sum((n == sub).astype(np.int8) for n in nbs)
            best, bestc = np.zeros_like(sub), np.zeros(sub.shape, np.int8)
            for n in nbs:
                cnt = sum((m == n).astype(np.int8) for m in nbs)
                better = (n > 0) & (n != sub) & (cnt > bestc)
                best[better], bestc[better] = n[better], cnt[better]
            flip = (sub > 0) & (own <= 1) & (bestc >= 3) & ~tiny
            if not flip.any():
                break
            sub[flip] = best[flip]
            changed += int(flip.sum())
        print(f"  {changed} px of 1 px arms and nubs given to the unit beside them")
        moved = pieces = 0
        kept = []
        for u in np.unique(sub[sub > 0]):
            comp, n = ndimage.label(sub == u)
            if n < 2:
                continue
            sizes = np.bincount(comp.ravel())[1:]
            for k in range(n):
                if k == sizes.argmax():
                    continue
                piece = comp == k + 1
                ring = sub[ndimage.binary_dilation(piece) & ~piece]
                ring = ring[(ring > 0) & (ring != u)]
                if sizes[k] < cfg["min_piece"] and len(ring):
                    sub[piece] = np.bincount(ring).argmax()
                    moved += sizes[k]
                    pieces += 1
                else:
                    rr, cc = np.nonzero(piece)
                    kept.append(f"{units.loc[u - 1, 'name']} {sizes[k]} px at row {r0 + rr.mean():.0f} "
                                f"col {c0 + cc.mean():.0f}")
        print(f"  {pieces} stray pieces under {cfg['min_piece']} px given to the unit around them ({moved} px)")
        for k in kept:
            print(f"    piece kept apart from its unit: {k}")
    inside = labels > 0
    district = None
    if cfg.get("nest"):
        # the units are districts: adm gets their regions, through each one's parent, so the
        # region lines are exactly the district lines between districts of different regions
        district = labels
        parents = units[cfg["nest"]].tolist()
        ids = {p: i + 1 for i, p in enumerate(sorted(set(parents)))}
        lut = np.zeros(len(units) + 1, np.int32)
        lut[1:] = [ids[p] for p in parents]
        labels = lut[district]
        npx = np.bincount(district.ravel(), minlength=len(units) + 1)[1:]
        small = units.loc[npx < 6, "name"].tolist()
        print(f"  {len(ids)} regions; districts under 6 px: "
              + (", ".join(f"{n} ({p})" for n, p in zip(small, npx[npx < 6])) or "none"))

    # --- new lines (edge) and the units' outer edge (rim, drawn later where no line is near)
    if cfg["draw"] == "labels":
        edge = label_edges(labels, inside)
        rim = inside & ndimage.binary_dilation(~inside)          # 4-neighbours: a 1 px line
    else:
        assert not cfg["clip"], "draw='lines' renders whole units; it cannot clip them"
        zone = ndimage.binary_dilation(inside, structure=np.ones((3, 3)), iterations=3)
        outline = mpl_lines(dissolved(units), tmp, "new_outline") & zone
        edge = mpl_lines(units, tmp, "new_units") & zone & ~outline
        rim = outline

    # --- old lines: units of each old source whose centre is in the area
    # (restrict: the first source's lines go within 2 px of the area, so its outline too; the
    # others' only inside it, so a line that crosses the border is not cut short at it)
    near2 = ndimage.binary_dilation(inside, structure=np.ones((3, 3)), iterations=2)
    on = adm[..., 3] > 0
    remove = np.zeros((H, W), bool)
    protect = np.zeros((H, W), bool)
    old_outline = np.zeros((H, W), bool)
    for i, path in enumerate(cfg["old"]):
        old = read(path, bb)
        in_area = old.representative_point().within(area.to_crs(old.crs).geometry.union_all())
        name = os.path.splitext(os.path.basename(path))[0]
        if in_area.any():
            r = mpl_lines(old[in_area], tmp, f"old{i}_in")
            print(f"  {name}: {in_area.sum()} units in the area, {r.sum()} px, in the layer {(r & on).sum()}")
            if cfg["restrict"]:
                r &= near2 if i == 0 else inside
            remove |= r
        if (~in_area).any():
            protect |= mpl_lines(old[~in_area], tmp, f"old{i}_out")
        if i == 0 and cfg["keep_outline"]:
            old_outline = mpl_lines(dissolved(old[in_area]), tmp, "old_outline") & near2
            protect |= old_outline
    remove &= ~protect & on
    for path in cfg["protect"]:
        remove &= ~mpl_lines(read(path, bb), tmp, os.path.basename(path))
    for png in cfg["protect_png"]:
        remove &= ~(np.asarray(Image.open(png))[..., 3] > 0)

    # layer pixels inside the area that stay but are on no new line: protected lines that run
    # inside (a neighbour's border drawn a few px over), bridges, or anything hand-drawn
    interior = ndimage.binary_erosion(inside, iterations=3)
    unknown = on & interior & ~remove & ~(edge | rim)
    print(f"  layer px inside the area {(on & interior).sum()}: to remove {(remove & interior).sum()}, "
          f"staying off the new lines {unknown.sum()}")

    # put back removed pixels that bridged a line still in the layer (a line crossing or
    # sharing a pixel with the old one), so those lines stay unbroken
    rest = on & ~remove
    restore = np.zeros_like(remove)
    rr, cc = np.nonzero(remove)
    for r, c in zip(rr, cc):
        if 0 < r < H - 1 and 0 < c < W - 1:
            nb = rest[r - 1:r + 2, c - 1:c + 2].copy()
            nb[1, 1] = False
            if nb.sum() >= 2 and ndimage.label(nb, structure=np.ones((3, 3)))[1] >= 2:
                restore[r, c] = True
    remove &= ~restore
    print(f"  removing {remove.sum()} old px ({restore.sum()} kept as bridges)")
    rest = on & ~remove

    if cfg["rim"] == "near":
        # the units' own outer edge, where the layer has no line within 2 px of it already
        # (J&K: the Line of Control is often missing, the Pakistani tehsils there are coarse)
        near = ndimage.binary_dilation(rest | edge, structure=np.ones((3, 3)), iterations=2)
        rim_add = rim & ~near
        # keep only real stretches; single specks next to an existing line are noise
        comp, n = ndimage.label(rim_add, structure=np.ones((3, 3)))
        sizes = ndimage.sum(np.ones_like(comp), comp, range(1, n + 1))
        rim_add = np.isin(comp, 1 + np.nonzero(sizes >= 4)[0])
    else:
        # the whole outer edge: the same pixels as the old outline, so this only puts back
        # stretches erased from the layer (Pakistan 2026-11-29: 503 px of the Line of Control)
        rim_add = rim & ~rest
    print(f"  outer edge added: {rim_add.sum()} px")
    edge |= rim_add

    if cfg["draw"] == "lines":
        # Agg now and then skips a pixel on a steep run of these hairlines: join two line ends
        # 2 px apart through the pixel between them
        ends = endpoints(rest | edge) & ndimage.binary_dilation(inside, iterations=3)
        pts = set(zip(*(a.tolist() for a in np.nonzero(ends))))
        filled = 0
        for r, c in pts:
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    if (max(abs(dr), abs(dc)) == 2 and (r + dr, c + dc) in pts
                            and (r, c) < (r + dr, c + dc)):       # each pair once
                        mr, mc = r + int(dr / 2), c + int(dc / 2)
                        if not (rest[mr, mc] or edge[mr, mc]):
                            edge[mr, mc] = True
                            filled += 1
        print(f"  1 px breaks closed: {filled}")

    out = adm.copy()
    out[remove] = 0
    out[edge] = RED
    print(f"  adm: {edge.sum()} new line px")
    near_area = ndimage.binary_dilation(inside, structure=np.ones((3, 3)), iterations=6)
    line_ends(on, out[..., 3] > 0, near_area, "adm")

    green, out2 = None, adm2
    if district is not None:
        # adm2 as the rest of that layer: whole district outlines, so the region lines and the
        # country outline go under the red ones too
        on2 = adm2[..., 3] > 0
        green = label_edges(district, inside) | edge | old_outline
        print(f"  adm2: {(on2 & near2).sum()} px already there in the area, {green.sum()} new line px "
              f"({(green & ~(edge | old_outline)).sum()} of them district lines only)")
        out2 = adm2.copy()
        out2[green] = GREEN
        line_ends(on2, out2[..., 3] > 0, near_area, "adm2")
    return out, out2, edge, green


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", nargs="+", choices=sorted(TARGETS))
    ap.add_argument("--state", default="01", help="india: pc11 state code (01 = Jammu & Kashmir)")
    ap.add_argument("--units", help="helper1m units file to draw (default: the target's; one target only)")
    ap.add_argument("--prefix", help="output path prefix (default: the target's, e.g. asia1m/pk)")
    ap.add_argument("--adm", help="an already exported adm layer PNG (skips Aseprite)")
    ap.add_argument("--adm2", help="an already exported adm2 layer PNG (skips Aseprite)")
    args = ap.parse_args(argv)
    if len(args.target) > 1 and (args.units or not args.prefix):
        ap.error("several targets: give --prefix, and no --units")

    tmp = tempfile.mkdtemp(prefix="redraw_adm_")
    try:
        nest = any(TARGETS[t].get("nest") for t in args.target)
        adm = np.array(Image.open(args.adm).convert("RGBA")) if args.adm else export_layer(tmp, "adm")
        adm2 = None
        if nest:
            adm2 = (np.array(Image.open(args.adm2).convert("RGBA")) if args.adm2
                    else export_layer(tmp, "adm2"))
        new = np.zeros((H, W), bool)
        new2 = np.zeros((H, W), bool)
        for t in args.target:
            print(t)
            cfg = dict(TARGETS[t])
            if t == "india":
                state_id = args.state

                def area():
                    s = gpd.read_file(os.path.join(MAPS, "data/asia1m/india/state.shp"))
                    return s[s["pc11_s_id"] == state_id]
                cfg["area"] = area
                cfg["units_filter"] = lambda u: u[u["pc11_s_id"] == state_id]
            adm, adm2, e, g = run(cfg, args.units or cfg["units"], adm, adm2, tmp)
            new |= e
            if g is not None:
                new2 |= g

        prefix = args.prefix or TARGETS[args.target[0]]["prefix"]
        layers = [("_new", new, RED, None), ("_adm", None, None, adm)]
        if nest:
            layers += [("_new2", new2, GREEN, None), ("_adm2", None, None, adm2)]
        for suffix, mask, colour, img in layers:
            if img is None:
                img = np.zeros((H, W, 4), np.uint8)
                img[mask] = colour
            Image.fromarray(img).save(prefix + suffix + ".png", optimize=True)
            print(f"wrote {prefix}{suffix}.png")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
