"""citypopulation.de admin page rows joined to OSM admin relations (T-4656 checks).
args: page.html fgb[,fgb2] levels(comma) status_regex out.gpkg [bbox lon0,lat0,lon1,lat1]
Each page row: code, names (en, wiki, native), status, area, every population column (dated). Joined to the OSM
relations of the given admin levels by name likeness plus area likeness, greedily, one to one."""
import sys, re, math, difflib, unicodedata, html as H
import numpy as np, pyogrio, shapely, geopandas as gpd
from pyproj import Geod
sys.stdout.reconfigure(encoding='utf-8')
page, fgbs, levels, status_re, out = sys.argv[1:6]
bbox = [float(x) for x in sys.argv[6].split(',')] if len(sys.argv) > 6 else None
t = open(page, encoding='utf-8', errors='replace').read() if not page.endswith('.csv') else ''
cols = re.findall(r'<th class="rpop"[^>]*data-coldate="([^"]+)"[^>]*data-colhead="([^"]+)"', t)
rows = []
for tr in re.findall(r'<tr [^>]*AdministrativeArea.*?</tr>', t, flags=re.S):
    m = re.search(r'<td class="rname" id="i([^"]+)"([^>]*)>', tr)
    if not m: continue
    attrs = m.group(2)
    st = re.search(r'class="rstatus">(.*?)<', tr)
    names = [H.unescape(x) for x in re.findall(r'<span itemprop="name">(.*?)</span>', tr)]
    wiki = re.search(r'data-wiki="([^"]*)"', attrs)
    area = re.search(r'data-area="([\d.]+)"', attrs)
    pops = re.findall(r'<td class="rpop[^"]*">([\d,]*|\.\.\.)</td>', tr)
    pops = [int(p.replace(',', '')) if p and p != '...' else None for p in pops]
    rows.append({'code': m.group(1), 'names': names + ([H.unescape(wiki.group(1))] if wiki else []), 'status': st.group(1) if st else '',
                 'area': float(area.group(1)) if area else None, 'pops': pops})
if page.endswith('.csv'):
    import pandas as pd
    c = pd.read_csv(page, dtype={'code': str})
    cols = [('pop', 'pop')]
    rows = [{'code': r.code, 'names': [r['name']], 'status': r.status, 'area': None, 'pops': [r['pop']]} for _, r in c.iterrows()]
units = [r for r in rows if re.fullmatch(status_re, r['status'])]
print(f'{len(rows)} rows, {len(units)} units by status; columns {[c[1] for c in cols]}')
def plain(s):
    s = unicodedata.normalize('NFKD', (s or '').lower())
    s = ''.join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r'\b(district|khet|amphoe|county|municipality|city|rayon|raion|okrug|quan|huyen|thanh pho|thi xa|province|of|region|department|commune|partido|municipio|distrito|comuna|governorate|subdistrict|sub-district|town)\b', ' ', s)
    return re.sub(r'[\W_]+', '', s)
osm = []
for f in fgbs.split(','):
    df = pyogrio.read_dataframe(f)
    df = df[df.admin_level.astype(str).isin(levels.split(','))]
    osm.append(df)
osm = gpd.GeoDataFrame(__import__('pandas').concat(osm, ignore_index=True), crs=4326)
if bbox:
    osm = osm[osm.geometry.intersects(shapely.box(*bbox))].reset_index(drop=True)
geod = Geod(ellps='WGS84')
km2 = np.array([abs(geod.geometry_area_perimeter(g)[0]) / 1e6 for g in osm.geometry])
onames = [[x for x in (a, b) if isinstance(x, str) and x] for a, b in zip(osm['name'], osm.get('name_en', osm['name']))]
op = [[plain(x) for x in ns] for ns in onames]
pairs = []
for k, r in enumerate(units):
    rp = [plain(x) for x in r['names'] if x]
    for i in range(len(osm)):
        sim = max((difflib.SequenceMatcher(None, a, b).ratio() for a in op[i] for b in rp if a and b), default=0)
        if sim < 0.6: continue
        off = abs(math.log(max(km2[i], 1e-3) / r['area'])) if r['area'] else 1.0
        pairs.append((sim + 0.5 * max(0.0, 1 - off / math.log(2)), sim, off, i, k))
pairs.sort(reverse=True)
ui, uk, outr = set(), set(), []
for s, sim, off, i, k in pairs:
    if i in ui or k in uk: continue
    if off > math.log(1.6) and sim < 0.95: continue
    ui.add(i); uk.add(k); r = units[k]
    rec = {'code': r['code'], 'name': r['names'][0], 'osm': onames[i][-1], 'sim': round(sim, 2), 'area_ratio': round(km2[i] / r['area'], 2) if r['area'] else None,
           'geometry': osm.geometry[i]}
    for (d, h), p in zip(cols, r['pops']): rec['p_' + d[:10]] = p
    outr.append(rec)
miss = [r for k, r in enumerate(units) if k not in uk]
print(f'joined {len(outr)} of {len(units)}; unjoined (top by last pop):', sorted(((r['pops'][-1] or 0, r['names'][0]) for r in miss), reverse=True)[:15])
gdf = gpd.GeoDataFrame(outr, geometry='geometry', crs=4326)
gdf.to_file(out, layer='units', driver='GPKG')
