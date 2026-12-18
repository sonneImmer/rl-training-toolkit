import assert from "node:assert/strict";
import {mkdir, writeFile} from "node:fs/promises";
import {chromium} from "playwright";

const base = process.env.WORKBENCH_URL || "http://127.0.0.1:8766";
const output = process.env.WORKBENCH_TEST_OUTPUT;
const browser = await chromium.launch({headless: true, args: ["--no-sandbox"]});
const page = await browser.newPage({viewport: {width: 1600, height: 1000}});
const errors = [];
page.on("pageerror", error => errors.push(String(error)));
await page.route("**/*", route => route.request().url().startsWith(base) ? route.continue() : route.abort());
const start = Date.now();
try {
  await page.goto(`${base}/v2/`, {waitUntil: "domcontentloaded"});
  await page.getByRole("button", {name: "指标", exact: true}).waitFor({timeout: 120000});
  await page.getByRole("button", {name: "指标", exact: true}).click();
  await page.getByRole("textbox", {name: "筛选曲线"}).fill("actor/entropy");
  await page.locator(".chart canvas").first().waitFor();
  const focus = page.getByRole("textbox", {name: "筛选曲线"});
  await focus.focus();
  await page.waitForTimeout(11000);
  assert.equal(await focus.evaluate(element => document.activeElement === element), true);
  await page.getByRole("button", {name: "跟随最新"}).click();
  await page.getByRole("button", {name: "暂停跟随"}).waitFor();
  const imageDownload = page.waitForEvent("download");
  await page.getByRole("button", {name: "PNG", exact: true}).first().click();
  assert.match((await imageDownload).suggestedFilename(), /\.png$/);
  const svgDownload = page.waitForEvent("download");
  await page.getByRole("button", {name: "SVG", exact: true}).first().click();
  assert.match((await svgDownload).suggestedFilename(), /\.svg$/);
  await page.getByRole("button", {name: "Rollout", exact: true}).click();
  await page.locator("tbody tr").first().waitFor();
  await page.getByRole("button", {name: "下一页", exact: true}).click();
  await page.getByRole("button", {name: "原文", exact: true}).first().click();
  await page.getByRole("dialog").waitFor();
  await page.getByRole("button", {name: "关闭", exact: true}).click();
  await page.getByRole("button", {name: "日志与环境", exact: true}).click();
  await page.getByRole("textbox", {name: "检索材料"}).fill("step:");
  await page.getByRole("button", {name: "指标配置", exact: true}).click();
  await page.getByRole("heading", {name: "字段发现"}).waitFor();
  await page.getByRole("button", {name: "概览", exact: true}).click();
  if (output) {
    await mkdir(output, {recursive: true});
    await page.screenshot({path: `${output}/desktop.png`});
  }
  await page.setViewportSize({width: 390, height: 844});
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), true);
  if (output) await page.screenshot({path: `${output}/mobile.png`});
  assert.deepEqual(errors, []);
  const result = {browser: "chromium", network: "same-origin-only", assertions: ["live-data", "refresh-focus", "pause-follow", "PNG", "SVG", "sample-pagination", "sample-drawer", "log-search", "field-discovery", "narrow-screen"], elapsed_ms: Date.now() - start, errors};
  if (output) await writeFile(`${output}/browser-result.json`, JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
} finally {
  await browser.close();
}
