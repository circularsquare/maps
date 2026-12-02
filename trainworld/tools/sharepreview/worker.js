// T-3738: a shared network's link preview. Link previewers (Discord, X, iMessage, Slack, WhatsApp) read a link's page
// without running it, so a link to the game's page can only ever show the game's banner. A share's link is therefore
// its own path, `/trainsworld/s/<id>`, which no file answers: this Worker sits on that route alone and returns a small
// page that carries the share's picture, title and counts in its og: and twitter: tags and sends a player straight
// on to the game (`/trainsworld/?share=<id>`, which the game reads). The stub is the game's own page with its script,
// style and body taken out, so the tags it keeps are the game's and the two never drift apart.
// The picture is painted by shonei-server (trainworld_community_preview.go); the card is its public
// GET /trainworld/community/<id>. Notes and deploy steps: trainworld/notes/T-3738.md.

const SHARE_PATH = /^\/trainsworld\/(beta\/)?s\/([a-z2-9]{8})\/?$/;
/** how long a previewer waits on us for the server's card before the stub goes out with the game's own tags */
const CARD_TIMEOUT_MS = 1500;
/** the card is cached at the edge this long; a share stopped meanwhile still 404s its picture */
const CARD_CACHE_S = 300;

/** 1756 -> "1,756" */
const count = (n) => String(Math.max(0, Math.floor(Number(n) || 0))).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
const plural = (n, one, many) => `${count(n)} ${Number(n) === 1 ? one : many}`;

/** the tags' text for a share's card: its title, else "<name>'s network"; the counts, and who made it when named */
export function tagsFor(card) {
  const name = typeof card.name === "string" ? card.name.trim() : "";
  const title = (typeof card.title === "string" && card.title.trim()) || (name ? `${name}'s network` : "");
  const counts = `${plural(card.lines, "line", "lines")}, ${plural(card.stations, "station", "stations")}`;
  return { title, description: name ? `${counts}, by ${name}` : counts };
}

async function getCard(api, id) {
  const r = await fetch(`${api}/trainworld/community/${id}`, {
    headers: { accept: "application/json" },
    signal: AbortSignal.timeout(CARD_TIMEOUT_MS),
    cf: { cacheTtlByStatus: { "200-299": CARD_CACHE_S, "404": 60, "500-599": 0 }, cacheEverything: true },
  });
  if (!r.ok) return null;
  const card = await r.json();
  return card && card.id === id && Number.isInteger(card.rev) && card.rev > 0 ? card : null;
}

/** the game's address for a share: only the id and the preview flag are carried over, so nothing in the link reaches the page */
function gameAddress(url, game, id) {
  return `${game}?share=${id}${url.searchParams.has("community") ? "&community" : ""}`;
}

/** the game's page as a stub: its meta tags (with the share's in them), a redirect, and nothing else */
function stub(page, card, game, id, go, api, site) {
  const set = (value) => ({ element(e) { e.setAttribute("content", value); } });
  const gone = { element(e) { e.remove(); } };
  let r = new HTMLRewriter()
    .on("script", gone).on("link", gone).on("style", gone)
    .on('meta[http-equiv="Content-Security-Policy"]', gone) // its script-src would stop the redirect below
    .on("body", { element(e) { e.setInnerContent(""); } })
    .on("head", { element(e) { e.append(`<script>location.replace(${JSON.stringify(go)})</script><noscript><meta http-equiv="refresh" content="0;url=${go}"></noscript>`, { html: true }); } })
    .on('meta[property="og:url"]', set(`${site}${game}s/${id}`));
  if (card) {
    const { title, description } = tagsFor(card);
    const image = `${api}/trainworld/community/${id}/${card.rev}/preview.png`;
    r = r.on('meta[property="og:image"]', set(image))
      .on('meta[name="twitter:image"]', set(image))
      .on('meta[property="og:description"]', set(description))
      .on('meta[name="twitter:description"]', set(description))
      .on('meta[name="description"]', set(description));
    // no title and no name: the game's own title stays
    if (title) r = r.on('meta[property="og:title"]', set(title)).on('meta[name="twitter:title"]', set(title)).on("title", { element(e) { e.setInnerContent(title); } });
  }
  return r.transform(page);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const m = SHARE_PATH.exec(url.pathname);
    if (!m || (request.method !== "GET" && request.method !== "HEAD")) return fetch(request);
    const game = `/trainsworld/${m[1] || ""}`, id = m[2], go = gameAddress(url, game, id);
    const api = (env.SHARE_API || "https://market.anita.garden").replace(/\/$/, "");
    const site = (env.SITE || "https://anita.garden").replace(/\/$/, "");
    // any failure below sends the player on to the game, which is all the link has to do
    const toGame = () => Response.redirect(new URL(go, url).href, 302);
    try {
      const pending = fetch(new URL(game, site), { headers: { accept: "text/html" } });
      let card = null;
      try { card = await getCard(api, id); } catch { /* slow, down or not JSON: the game's own tags */ }
      const page = await pending;
      if (!page.ok || !(page.headers.get("content-type") ?? "").includes("text/html")) return toGame();
      const out = stub(page, card, game, id, go, api, site);
      return new Response(out.body, { status: 200, headers: { "content-type": "text/html; charset=utf-8", "cache-control": card ? "public, max-age=300" : "no-store" } });
    } catch { return toGame(); }
  },
};
