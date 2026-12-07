import { createServer } from "node:http";
import { createReadStream, statSync, realpathSync } from "node:fs";
import { join, extname } from "node:path";
const root = process.argv[2], port = Number(process.argv[3]);
const types = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
createServer((req, res) => {
  const p = join(root, decodeURIComponent(new URL(req.url, "http://x").pathname));
  try { const f = realpathSync(p); const s = statSync(f); if (s.isDirectory()) throw 0;
    res.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream", "content-length": s.size });
    createReadStream(f).pipe(res);
  } catch { res.writeHead(404).end(); }
}).listen(port, "127.0.0.1", () => console.log("ready " + port));
