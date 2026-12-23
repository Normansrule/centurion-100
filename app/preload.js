// Tell the page it is running inside the desktop app (it hides the download section).
const { contextBridge } = require("electron");
contextBridge.exposeInMainWorld("centurionDesktop", { platform: process.platform, version: process.versions.electron });
