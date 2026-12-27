// Centurion Explorer: a native window around the same explorer that powers the website.
// Everything is local: no network access is needed after install.
const { app, BrowserWindow, Menu, shell, nativeTheme } = require("electron");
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
      { label: "Guided tour (Learn)", accelerator: "CmdOrCtrl+L", click: () => { const w = BrowserWindow.getFocusedWindow(); if (w) w.loadFile(path.join(__dirname, "web", "learn.html")); } },
      { type: "separator" },
      ...sections.map(([label, id, key]) => ({ label, accelerator: `CmdOrCtrl+${key}`, click: () => jump(id) }))] },
    { role: "viewMenu" },
    { role: "windowMenu" },
    { role: "help", submenu: [
      { label: "Source code on GitHub", click: () => shell.openExternal("https://github.com/Normansrule/centurion-100") },
      { label: "Train your own tiny Centurion", click: () => shell.openExternal("https://github.com/Normansrule/centurion-100#quick-start") },
    ] },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

app.whenReady().then(() => {
  menu();
  createWindow();
  app.on("activate", () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});
app.on("window-all-closed", () => { if (process.platform !== "darwin") app.quit(); });
