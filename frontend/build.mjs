import { build } from "esbuild";
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";

const output = "../src/rl_diagnostics/web/v2";
mkdirSync(output, { recursive: true });
await build({
  entryPoints: ["src/app.tsx"],
  bundle: true,
  minify: true,
  outfile: `${output}/app.js`,
  target: "es2022",
  legalComments: "eof",
});
copyFileSync("src/index.html", `${output}/index.html`);
copyFileSync("src/styles.css", `${output}/styles.css`);
const bundle = `${output}/app.js`;
const content = readFileSync(bundle, "utf8");
const legalStart = content.lastIndexOf("/*! Bundled license information:");
if (legalStart !== -1) {
  writeFileSync(bundle, content.slice(0, legalStart) + content.slice(legalStart).replace(/[ \t]+$/gm, ""));
}
