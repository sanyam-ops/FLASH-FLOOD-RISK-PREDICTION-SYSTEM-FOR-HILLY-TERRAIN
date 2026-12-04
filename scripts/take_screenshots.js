// Captures every page of the running app (python app.py) into screenshots/.
// Usage: node scripts/take_screenshots.js [baseUrl] [outDir]
const { chromium } = require("playwright");
const path = require("path");
const base = process.argv[2] || "http://127.0.0.1:5000";
const out = process.argv[3] || path.join(__dirname, "..", "screenshots");
const pages = [["01_dashboard", "/"], ["02_dataset", "/dataset"], ["03_preprocessing", "/preprocessing"],
  ["04_models", "/models"], ["05_predict_form", "/predict"], ["07_explainability", "/explain"],
  ["08_history", "/history"], ["09_about", "/about"]];
(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: Number(process.env.DSF || 1) });
  const page = await ctx.newPage();
  const errors = [];
  page.on("console", m => { if (m.type() === "error") errors.push(`${page.url()}: ${m.text()}`); });
  page.on("pageerror", e => errors.push(`${page.url()}: ${e.message}`));
  // one prediction first so history/dashboard have data
  await page.goto(base + "/predict"); await page.click('[data-fill="flashy"]'); await page.click("#predictBtn");
  await page.waitForSelector(".risk-panel"); await page.waitForTimeout(800); await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: path.join(out, "06_predict_result.png"), fullPage: true });
  await page.goto(base + "/predict"); await page.click('[data-fill="non_flashy"]'); await page.click("#predictBtn");
  await page.waitForSelector(".risk-panel"); await page.waitForTimeout(500);
  for (const [name, url] of pages) {
    await page.goto(base + url, { waitUntil: "networkidle" });
    await page.waitForTimeout(900); await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({ path: path.join(out, name + ".png"), fullPage: true });
  }
  // mobile check
  const m = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1 });
  const mp = await m.newPage();
  await mp.goto(base + "/predict", { waitUntil: "networkidle" });
  const overflow = await mp.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  await mp.screenshot({ path: path.join(out, "10_mobile_predict.png") });
  console.log("horizontal overflow on mobile:", overflow);
  console.log(errors.length ? "CONSOLE ERRORS:\n" + errors.join("\n") : "No console errors.");
  await browser.close();
})();
