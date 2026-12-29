// Centurion Explorer: a native window around the same explorer that powers the website.
// Everything is local: no network access is needed after install.
const { app, BrowserWindow, Menu, shell, nativeTheme, net, dialog } = require("electron");
const fs = require("fs");
const path = require("path");

nativeTheme.themeSource = "dark";

function createWindow() {
  const win = new BrowserWindow({
    width: 1360,
    height: 900,
    minWidth: 820,
    minHeight: 600,
    backgroundColor: "#07080d",
    title: "Centurion Explorer",
    icon: path.join(__dirname, "build", "icon.png"),
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  win.loadFile(path.join(__dirname, "web", "index.html"));
  win.once("ready-to-show", () => win.show());

  // Open outside links (GitHub etc.) in the user's browser, never inside the app.
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:/.test(url)) shell.openExternal(url);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (e, url) => {
    if (/^https?:/.test(url)) { e.preventDefault(); shell.openExternal(url); }
  });
  return win;
}

function jump(id) {
  const w = BrowserWindow.getFocusedWindow();
  if (!w) return;
  const go = () => w.webContents.executeJavaScript(`document.getElementById(${JSON.stringify(id)}).scrollIntoView({behavior:'smooth'})`);
  // The full-screen 3D page has no sections: go back to the explorer first.
  if (!w.webContents.getURL().endsWith("index.html")) {
    w.webContents.once("did-finish-load", go);
    w.loadFile(path.join(__dirname, "web", "index.html"));
  } else go();
}


// ---------------------------------------------------------------- updates
// Asks GitHub for the latest release once at start (and from Help > Check for updates).
// Nothing is downloaded or installed automatically: "Download" opens the release page.
// Set CENTURION_NO_UPDATE_CHECK=1 to turn the start-up check off.
const REPO = "Normansrule/centurion-100";
const prefsFile = () => path.join(app.getPath("userData"), "prefs.json");
function readPrefs() { try { return JSON.parse(fs.readFileSync(prefsFile(), "utf8")); } catch (e) { return {}; } }
function writePrefs(p) { try { fs.mkdirSync(path.dirname(prefsFile()), { recursive: true }); fs.writeFileSync(prefsFile(), JSON.stringify(p)); } catch (e) { /* not fatal */ } }
function isNewer(a, b) {
  const pa = a.split(/[.-]/).map((x) => parseInt(x, 10) || 0), pb = b.split(/[.-]/).map((x) => parseInt(x, 10) || 0);
  for (let i = 0; i < 3; i++) if ((pa[i] || 0) !== (pb[i] || 0)) return (pa[i] || 0) > (pb[i] || 0);
  return false;
}
async function checkForUpdates(manual) {
  try {
    const r = await net.fetch(`https://api.github.com/repos/${REPO}/releases/latest`,
      { headers: { "User-Agent": "Centurion-Explorer", Accept: "application/vnd.github+json" } });
    if (!r.ok) throw new Error(`GitHub answered ${r.status}`);
    const rel = await r.json();
    const latest = String(rel.tag_name || "").replace(/^v/, ""), mine = app.getVersion();
    const prefs = readPrefs();
    if (latest && isNewer(latest, mine) && (manual || prefs.skip !== latest)) {
      const notes = String(rel.body || "").split("\n").filter((l) => l.trim()).slice(0, 6).join("\n");
      const { response } = await dialog.showMessageBox({
        type: "info", buttons: ["Download", "Later", "Skip this version"], defaultId: 0, cancelId: 1,
        message: `Centurion Explorer ${latest} is available`, detail: `You have ${mine}.\n\n${notes}`.trim(),
      });
      if (response === 0) shell.openExternal(rel.html_url || `https://github.com/${REPO}/releases/latest`);
      if (response === 2) writePrefs({ ...prefs, skip: latest });
    } else if (manual) {
      dialog.showMessageBox({ type: "info", message: "You're up to date", detail: `Centurion Explorer ${mine} is the latest version.` });
    }
  } catch (e) {
    if (manual) dialog.showMessageBox({ type: "warning", message: "Couldn't check for updates", detail: `${e.message}\n\nYou can always find the latest version at github.com/${REPO}/releases.` });
  }
}

function menu() {
  const isMac = process.platform === "darwin";
  const sections = [
    ["3D tower", "tower3d", "T"], ["Live lab", "lab", "Shift+L"], ["Block anatomy", "anatomy-s", "1"], ["Layer map", "map", "2"], ["Logit lens", "lens", "3"],
    ["Taps & early exit", "taps", "4"], ["Draft & correct", "correct", "5"], ["Experts", "moe", "6"],
    ["Loop & verifier", "loop", "7"], ["Calculator", "calc", "8"], ["Centurion-X", "x", "9"],
  ];
  const template = [
    ...(isMac ? [{ role: "appMenu" }] : []),
    { role: "fileMenu" },
    { label: "Explore", submenu: [{ label: "Top", accelerator: "CmdOrCtrl+0", click: () => jump("top") },
      { label: "Full-screen 3D tower", accelerator: "CmdOrCtrl+Shift+D", click: () => { const w = BrowserWindow.getFocusedWindow(); if (w) w.loadFile(path.join(__dirname, "web", "3d.html")); } },
      { label: "Head atlas", accelerator: "CmdOrCtrl+Shift+H", click: () => jump("atlas-s") },
      { label: "Guided tour (Learn)", accelerator: "CmdOrCtrl+L", click: () => { const w = BrowserWindow.getFocusedWindow(); if (w) w.loadFile(path.join(__dirname, "web", "learn.html")); } },
      { type: "separator" },
      ...sections.map(([label, id, key]) => ({ label, accelerator: `CmdOrCtrl+${key}`, click: () => jump(id) }))] },
    { role: "viewMenu" },
    { role: "windowMenu" },
    { role: "help", submenu: [
      { label: "Source code on GitHub", click: () => shell.openExternal("https://github.com/Normansrule/centurion-100") },
      { label: "Train your own tiny Centurion", click: () => shell.openExternal("https://github.com/Normansrule/centurion-100#quick-start") },
      { label: "Hands-on notebook (opens Colab)", click: () => shell.openExternal(`https://colab.research.google.com/github/${REPO}/blob/main/notebooks/tour.ipynb`) },
      { type: "separator" },
      { label: "Check for updates…", click: () => checkForUpdates(true) },
      { label: `Version ${app.getVersion()}`, enabled: false },
    ] },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

app.whenReady().then(() => {
  menu();
  createWindow();
  app.on("activate", () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
  if (!process.env.CENTURION_NO_UPDATE_CHECK) setTimeout(() => checkForUpdates(false), 4000);
});
app.on("window-all-closed", () => { if (process.platform !== "darwin") app.quit(); });
