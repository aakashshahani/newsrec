// Runs the site's in-browser model (site/model.js) under node for tests/test_site_parity.py.
//   node tests/site_parity.mjs <data dir> <histories.json>
// histories.json is a list of reading histories (article ids); prints, for each, the top 10
// ids and their scores as JSON.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { makeModel } from "../site/model.js";

const [dataDir, historiesPath] = process.argv.slice(2);
const catalog = JSON.parse(readFileSync(join(dataDir, "catalog.json"), "utf8"));
const model = JSON.parse(readFileSync(join(dataDir, "model.json"), "utf8"));
const buf = readFileSync(join(dataDir, "vectors.bin"));
const V = new Float32Array(new Uint8Array(buf).buffer);  // copy: node may not align buf
const { recommend } = makeModel(model, V);
const indexOf = new Map(catalog.ids.map((id, i) => [id, i]));

const out = JSON.parse(readFileSync(historiesPath, "utf8")).map((history) => {
  const { top, scores } = recommend(history.map((id) => indexOf.get(id)));
  return { top: top.map((i) => catalog.ids[i]), scores: top.map((i) => scores[i]) };
});
process.stdout.write(JSON.stringify(out));
