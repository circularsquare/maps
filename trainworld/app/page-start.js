// Inline in the page ahead of its content policy (vite.config.ts pageStart): answers for a start until the
// game's failure screen exists (`tw-started`, startLoadingGate). A file that failed gets one reload, then a
// message; a start with no answer after 90 s gets the message while the download goes on.
(function (texts) {
  // a browser without modules runs none of the game: legacy-browser.js says so
  if (!("noModule" in document.createElement("script"))) return;
  var failed = false, box = null;
  // where the page's own files are (the build names them ./assets/...): another site's or an extension's are not ours
  var home = new URL("./", location.href).href;

  // game/crashCount.ts reads this once a load gets in
  function note(what) {
    try { sessionStorage.setItem("tw-page-start", what); } catch (e) {}
  }

  // the loop guard, with nothing stored; a browser that can't say counts as reloaded
  function wasReload() {
    var n = performance.getEntriesByType && performance.getEntriesByType("navigation")[0];
    return n ? n.type === "reload" : !performance.navigation || performance.navigation.type === 1;
  }

  // the choice i18n/index.ts startLanguage makes
  function language() {
    var picks = [new URLSearchParams(location.search).get("lang")];
    if (picks[0] === "pseudo") return "en";
    try { picks.push(localStorage.getItem("trainworld-lang")); } catch (e) {}
    for (var i = 0; i < picks.length; i++) if (texts.hasOwnProperty(picks[i])) return picks[i];
    var tags = navigator.languages || [navigator.language];
    for (var j = 0; j < tags.length; j++) {
      var parts = String(tags[j]).toLowerCase().split(/[-_]/);
      // i18n/intl.ts langOfTag
      var hant = parts.slice(1).some(function (s) { return s === "hant" || s === "tw" || s === "hk" || s === "mo"; });
      var lang = parts[0] !== "zh" ? parts[0] : hant ? "zh-TW" : "zh-Hans";
      if (texts.hasOwnProperty(lang)) return lang;
    }
    return "en";
  }

  var lang = language(), text = texts[lang], saved;
  try { saved = JSON.parse(localStorage.getItem("trainworld-ui")); } catch (e) {}
  var colours = (__PAGE_COLOURS__)(saved || {});
  document.documentElement.dataset.theme = colours.theme;
  document.documentElement.dataset.shade = colours.shade;
  var scale = __UI_SCALE__;
  var size = saved && saved.v >= scale.since && saved.display ? saved.display.uiScale : undefined;
  document.documentElement.style.setProperty("--ui", size === undefined ? scale.initial :
    isFinite(size) ? Math.min(scale.max, Math.max(scale.min, size)) : 1);
  // Only the card knows its translation is available. The game may fall back to English.
  var card;
  // Interactive comes before deferred modules, even while they are still downloading.
  document.addEventListener("readystatechange", function () {
    if (document.readyState !== "interactive") return;
    card = document.getElementById("loading-root");
    if (!card) return;
    card.lang = lang;
    card.dir = text[2];
    card.hidden = !!box;
    var label = card.querySelector(".big");
    if (label) label.textContent = text[3];
  }, { once: true });

  function show() {
    if (box) return;
    if (!document.body) return document.addEventListener("DOMContentLoaded", show);
    if (card) card.hidden = true;
    box = document.createElement("div");
    box.id = "page-start";
    box.lang = lang;
    box.dir = text[2];
    box.setAttribute("role", "alert");
    box.style.cssText = "position:fixed;top:0;left:0;right:0;bottom:0;z-index:2147483647;display:flex;flex-direction:column;" +
      "align-items:center;justify-content:center;padding:24px;text-align:center;font:18px/1.5 system-ui,sans-serif;" +
      "background:var(--bg);color:var(--text)";
    var p = box.appendChild(document.createElement("p"));
    p.textContent = text[0];
    p.style.cssText = "max-width:28em;margin:0 0 16px";
    var button = box.appendChild(document.createElement("button"));
    button.textContent = text[1];
    button.style.cssText = "font:inherit;padding:8px 20px;border-radius:8px;background:none;color:inherit;cursor:pointer;border:2px solid var(--accent)";
    // set here: the content policy refuses an onclick attribute
    button.onclick = function () { location.reload(); };
    document.body.appendChild(box);
    button.focus();
  }

  function onError(e) {
    var el = e.target;
    var what = el.tagName === "SCRIPT" && el.type === "module" ? "script" : el.tagName === "LINK" && el.rel === "stylesheet" ? "stylesheet" : null;
    if (!what || failed || String(el.src || el.href).indexOf(home) !== 0) return;
    failed = true;
    note(what + " failed");
    if (wasReload() || navigator.onLine === false) return show();
    // at once for the stylesheet: the game's scripts don't wait for it, and would use up what is meant for the next page
    setTimeout(function () { location.reload(); }, what === "script" ? 1000 : 0);
  }

  document.addEventListener("error", onError, true);
  var slow = setTimeout(function () {
    if (failed) return;
    note("slow");
    show();
  }, 90000);
  document.addEventListener("tw-started", function () {
    clearTimeout(slow);
    document.removeEventListener("error", onError, true);
    // the page's stylesheet can still fail; one the game adds from here on is its own affair
    var sheets = document.querySelectorAll('link[rel="stylesheet"]');
    for (var i = 0; i < sheets.length; i++) sheets[i].addEventListener("error", onError);
    if (failed) return;
    // a message still waiting for the body goes too
    document.removeEventListener("DOMContentLoaded", show);
    if (box) box.remove();
    if (card) {
      card.hidden = false;
      card.removeAttribute("lang");
      card.removeAttribute("dir");
    }
  });
})(__TEXTS__);
