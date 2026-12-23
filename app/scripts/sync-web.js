// Copy the website (../docs) into app/web so the desktop app ships the exact same explorer.
const fs = require("fs");
const path = require("path");
const src = path.join(__dirname, "..", "..", "docs");
const dst = path.join(__dirname, "..", "web");
fs.rmSync(dst, { recursive: true, force: true });
fs.cpSync(src, dst, { recursive: true });
console.log("synced", src, "->", dst);
