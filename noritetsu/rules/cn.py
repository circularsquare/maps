"""China's rules for build_model.py (build_model.country_rules lists what it reads)."""
import re

# 2026-11-25 China Railway renumbering: N (140 km/h, former T) and V (120 km/h, former K/plain).
CN_TRAIN = re.compile(r"^(?:火车|Train\s*)?[GDCZTKYLSPNV]?\d{1,5}(?:/[A-Z]?\d{1,5})?(?![0-9号線线])")

SKIP_ROUTES = {
    # Shenzhen Metro Line 2 & 8 short-turn routes: OSM moved the full 63.0 km through-running
    # Chiwan - Xichong service onto combined route_master 21771804 (地铁 2&8号线) and trimmed
    # 13176924 / 21381276 to partial short-turns. Skipping them lets carry_line_aliases map saved
    # Line 2 and Line 8 rides onto m21771804 (clearing 1,434 live ride_check pairs).
    2752374, 9622750,       # 地铁 2号线 (m13176924): Wanxia - Liantang short-turn
    21381274, 21381275,     # 地铁 8号线 (m21381276): Shenwai Senior Campus - Xichong short-turn
    # Xi'an Kunming Lake Sightseeing ART (智轨): rubber-tired guided bus tagged railway=tram.
    18140008,               # 昆明池旅游观光智轨线 (m18140009)
}


def looks_like_service(tags, name, name_en):
    # OSM China maps single trains by number: "D2661西安北-西宁", "K27/28", "Z164/5：上海 ->
    # 拉萨", "6072：宝鸡 -> 平凉", or no name and a ref "C8600". Lines and patterns carry no
    # number up front (北京市郊铁路S2线, 金山铁路, 广清城际).
    return bool(CN_TRAIN.match(tags.get("name") or tags.get("ref") or ""))
