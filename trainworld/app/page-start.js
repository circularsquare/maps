// Inline in the page ahead of its content policy (vite.config.ts pageStart): answers for a start until the
// game's failure screen exists (`tw-started`, startLoadingGate). A file that failed gets one reload, then a
// message; a start with no answer after 90 s gets the message while the download goes on.
(function (texts) {
  // a browser without modules runs none of the game: legacy-browser.js says so
  if (!("noModule" in document.createElement("script"))) return;
  // ui.ts takes its initial colours from the page so the menu opens in the same theme.
  var root = document.documentElement;
  try {
    var saved = JSON.parse(localStorage.getItem("trainworld-ui") || "{}");
    // Keep choices saved before the colour names changed.
    var oldThemes = { cream: "pink", sky: "blue", matcha: "green" };
    if (typeof saved.theme === "string") root.dataset.theme = oldThemes[saved.theme] || saved.theme;
    if (typeof saved.shade === "string") root.dataset.shade = saved.shade;
  } catch (e) {}
  document.querySelector('meta[name="theme-color"]').content = getComputedStyle(root).getPropertyValue("--bg").trim();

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

  var lang = language(), text = texts[lang];
  // The line under the logo is in Nunito only if the file is in time for it (`optional`): never a change of font, and
  // so of width, in view. A name of its own, since game/fonts.ts adds "Nunito" later and that would change it.
  var font = "fonts/Nunito-" + (lang === "ru" ? "cyrillic" : "latin") + ".woff2";
  var early = document.head.appendChild(document.createElement("link"));
  early.rel = "preload";
  early.as = "font";
  early.type = "font/woff2";
  early.crossOrigin = "";
  early.href = font;
  document.fonts.add(new FontFace("Page start", 'url("' + font + '")', { weight: "200 1000", display: "optional" }));

  // Interactive comes before deferred modules, even while they are still downloading.
  document.addEventListener("readystatechange", function () {
    if (document.readyState !== "interactive") return;
    var line = document.getElementById("page-line");
    line.lang = lang;
    line.dir = text[2];
    line.textContent = text[3];
  }, { once: true });

  function show() {
    if (box) return;
    var page = document.getElementById("page-loading");
    if (!page) return document.addEventListener("DOMContentLoaded", show);
    page.className = "opening";
    box = document.createElement("div");
    box.id = "page-start";
    box.lang = lang;
    box.dir = text[2];
    box.setAttribute("role", "alert");
    var p = box.appendChild(document.createElement("p"));
    p.textContent = text[0];
    var button = box.appendChild(document.createElement("button"));
    button.textContent = text[1];
    // set here: the content policy refuses an onclick attribute
    button.onclick = function () { location.reload(); };
    page.insertBefore(box, document.getElementById("page-line"));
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
  });
})(__TEXTS__);
