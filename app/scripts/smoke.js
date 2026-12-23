// CI smoke test: load the explorer the way the app does (file://) and fail on any page error.
const path = require("path");
const { chromium } = require("playwright");
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 860 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  await page.goto("file://" + path.join(__dirname, "..", "web", "index.html"));
  for (const id of ["map", "lens", "taps", "correct", "moe", "loop", "calc", "x"]) {
    await page.evaluate((i) => document.getElementById(i).scrollIntoView(), id);
    await page.waitForTimeout(600);
  }
  const ok = await page.evaluate(() => !!window.CENTURION_TRACES && document.querySelectorAll(".cell").length === 100);
  await browser.close();
  if (errors.length || !ok) { console.error("smoke failed", { ok, errors }); process.exit(1); }
  console.log("smoke ok");
})();
