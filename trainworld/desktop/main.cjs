// The downloadable game: one window on the built page (files.cjs answers what it asks for), which saves before it closes.
//   electron trainworld/desktop [--dist=<built folder>]
// Saves are the page's own storage in `trainsworld` under the user's app data. That name and the page's address never
// change: either would hide every save.
// TW_APP_TRIAL (trial.mjs) is JSON { data, downloads, pipe }: the window stays hidden and silent with its data in `data`,
// downloads go to `downloads` without asking, questions get the answers sent over `pipe`, and the app ends with the pipe.
'use strict';
const { app, BrowserWindow, Menu, dialog, net, protocol, screen, session, shell } = require('electron');
const trial = process.env.TW_APP_TRIAL ? { ...JSON.parse(process.env.TW_APP_TRIAL), shown: 0, answers: [], asked: [], opened: [], permissions: {} } : null;
if (trial) startTrial(); // ahead of everything that can fail: Electron shows a box for an error nobody caught
const path = require('node:path');
const { PAGE, answers, isPage, mayAsk, opensOutside } = require('./files.cjs');

/** how long a closing game may take to save before the player is asked; the page's own limit (clockClient.ts) */
const SAVE_WAIT_MS = 10_000;
/** how long a page that is let go may take to leave; one that hangs is ended then */
const LEAVE_MS = 3_000;
const PERMISSIONS = new Set(['clipboard-sanitized-write', 'persistent-storage', 'geolocation']);

const DIST = (!app.isPackaged && app.commandLine.getSwitchValue('dist')) || path.join(__dirname, 'dist');
const DATA = trial?.data ?? path.join(app.getPath('appData'), 'trainsworld');
app.setPath('userData', DATA);
protocol.registerSchemesAsPrivileged([{ scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true, stream: true, codeCache: true } }]);

/** @type {BrowserWindow} */
let win;
/** the window's close is being decided; is decided */
let asking = false, leaving = false;
// two windows would share one save store
if (app.requestSingleInstanceLock()) {
  app.on('second-instance', () => {
    if (!win || win.isDestroyed() || trial) return;
    if (win.isMinimized()) win.restore();
    win.focus();
  });
  app.on('window-all-closed', () => app.quit());
  void app.whenReady().then(open);
} else app.quit();

function open() {
  const s = session.defaultSession;
  s.webRequest.onBeforeRequest((ask, answer) => answer({ cancel: !mayAsk(ask.url) }));
  s.setPermissionRequestHandler((_page, name, answer) => answer(allowed(name)));
  s.setPermissionCheckHandler((_page, name) => allowed(name));
  protocol.handle('app', answers({ dist: DIST, files: path.join(DATA, 'files'), fetchWeb: (url, init) => net.fetch(url, init) }));
  if (trial) s.on('will-download', (_e, item) => item.setSavePath(path.join(trial.downloads, item.getFilename())));

  Menu.setApplicationMenu(null); // Electron's own has links and commands that aren't the game's
  const room = screen.getPrimaryDisplay().workAreaSize;
  win = new BrowserWindow({
    width: Math.min(1400, room.width), height: Math.min(900, room.height), backgroundColor: '#fbf7f0', title: 'trainsworld',
    ...(trial ? { show: false, useContentSize: true, skipTaskbar: true, focusable: false } : {}),
    webPreferences: {
      sandbox: true, contextIsolation: true, nodeIntegration: false,
      spellcheck: false, // its dictionaries are downloaded past the request list
      ...(trial ? { backgroundThrottling: false, offscreen: { useSharedTexture: true } } : {}),
    },
  });
  if (trial) hideWindow();
  win.webContents.setWindowOpenHandler(({ url }) => { openOutside(url); return { action: 'deny' }; });
  win.webContents.on('will-navigate', (e) => {
    if (isPage(e.url)) return;
    e.preventDefault();
    openOutside(e.url);
  });
  win.webContents.on('before-input-event', (e, key) => {
    if (key.type !== 'keyDown' || key.key !== 'F11') return;
    e.preventDefault();
    win.setFullScreen(!win.isFullScreen());
  });
  closeSaved();
  reopenCrashed();
  win.loadURL(PAGE).catch((err) => console.error(err));
}

function allowed(name) {
  const yes = PERMISSIONS.has(name);
  if (trial) trial.permissions[name] = yes;
  return yes;
}

function openOutside(url) {
  if (!opensOutside(url)) return;
  if (trial) trial.opened.push(url);
  else shell.openExternal(url).catch((err) => console.error(err));
}

/** The button the player picks: Enter is the first, Escape the last. */
function ask(message, ...buttons) {
  const cancelId = buttons.length - 1;
  if (trial) { trial.asked.push(message); return trial.answers.shift() ?? buttons[cancelId]; }
  return buttons[dialog.showMessageBoxSync(win, { type: 'warning', message, buttons, defaultId: 0, cancelId, noLink: true })];
}
const askToClose = () => ask("This game isn't saved. Close anyway?", 'Save and close', 'Close', 'Keep playing');

/** The window closes once the page has saved its game, or the player lets it go unsaved. */
function closeSaved() {
  const page = win.webContents;
  win.on('close', (e) => {
    if (leaving) return;
    e.preventDefault();
    if (asking) return;
    asking = true;
    void mayClose(page).then((yes) => {
      asking = false;
      if (!yes || win.isDestroyed()) return;
      leaving = true;
      // closed the usual way, so the page's other writes on leaving still start
      win.close();
      setTimeout(() => { if (!win.isDestroyed()) win.destroy(); }, LEAVE_MS);
    });
  });
  // The page holds itself while it has a change it can't save (saveSafety.ts). Electron would then do nothing at all,
  // also when the page reloads.
  page.on('will-prevent-unload', (e) => {
    const said = leaving ? 'Close' : askToClose();
    if (said === 'Close') e.preventDefault();
    else if (said === 'Save and close') setImmediate(() => win.close());
  });
}

async function mayClose(page) {
  for (;;) {
    if (page.isCrashed() || await saved(page) || page.isCrashed()) return true;
    // given up on, whatever the answer: a save that lands late has let the slot go, and nothing more could be saved
    page.mainFrame.executeJavaScript('window.twClosing?.stay()').catch(() => {});
    const said = askToClose();
    if (said !== 'Save and close') return said === 'Close';
  }
}

/** Whether the page has its game saved within the limit. */
function saved(page) {
  // on the frame: webContents' own executeJavaScript waits for a page that is still loading. No `twClosing` yet: no game
  const answer = page.mainFrame.executeJavaScript('window.twClosing ? window.twClosing.save().then(() => true, () => false) : true');
  return Promise.race([answer.catch(() => false), new Promise((done) => setTimeout(done, SAVE_WAIT_MS, false))]);
}

/** Once the start menu is up or a game plays. `twClosing` is there after the page has read the flag a crash left
 * (loading.ts LOAD_FLAG). */
const OPENED = `new Promise((done) => {
  const look = () => {
    const open = window.twClosing && (document.querySelector('.start-menu') || JSON.parse(sessionStorage.getItem('tw-load-started') || '{}').playing);
    if (open) done(); else setTimeout(look, 1000);
  };
  look();
})`;

/** A page that crashes is loaded again in the same window, where the game finds its flag and opens the save one step lighter
 * (oomRetry.ts). One that crashes again before anything is open isn't, or it could go on for ever: the player decides. */
function reopenCrashed() {
  const page = win.webContents;
  let crashed = false;
  page.on('dom-ready', () => { page.mainFrame.executeJavaScript(OPENED).then(() => { crashed = false; }, () => {}); });
  page.on('render-process-gone', () => setImmediate(() => {
    if (asking || leaving || win.isDestroyed()) return;
    if (crashed && ask('Failed to load :( Try reloading the page.', 'Reload page', 'Close') === 'Close') {
      leaving = true;
      win.destroy();
      return;
    }
    crashed = true;
    page.reload();
  }));
}

/** Nothing may show or sound, error boxes included, and no trial outlives the script that started it. */
function startTrial() {
  process.on('uncaughtException', (err) => { console.error(err); app.exit(3); });
  const pipe = require('node:net').connect(trial.pipe).on('error', () => {}).on('close', () => app.exit(4));
  require('node:readline').createInterface({ input: pipe }).on('line', (line) => {
    const { id, close, answer, crash } = JSON.parse(line), { shown, asked, opened, permissions } = trial;
    if (answer) trial.answers.push(answer);
    pipe.write(JSON.stringify({ id, shown, asked, opened, permissions }) + '\n');
    if (close) win.close();
    if (crash) win.webContents.forcefullyCrashRenderer();
  });
  dialog.showErrorBox = (title, text) => { trial.asked.push(`${title}: ${text}`); };
  for (const box of ['showMessageBox', 'showMessageBoxSync', 'showOpenDialog', 'showOpenDialogSync', 'showSaveDialog', 'showSaveDialogSync']) {
    dialog[box] = () => { throw new Error(`a trial opened ${box}`); };
  }
  for (const [name, value] of [['mute-audio'], ['use-angle', 'd3d11'], ['ignore-gpu-blocklist'], ['disable-renderer-backgrounding'], ['disable-backgrounding-occluded-windows']]) {
    app.commandLine.appendSwitch(name, value);
  }
}

function hideWindow() {
  win.on('show', () => { trial.shown++; win.hide(); });
  win.webContents.on('paint', (e) => e.texture?.release());
  win.webContents.setFrameRate(60);
  win.webContents.setAudioMuted(true);
}
