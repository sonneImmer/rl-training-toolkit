import { build } from "esbuild";
import { copyFileSync, mkdirSync } from "node:fs";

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
