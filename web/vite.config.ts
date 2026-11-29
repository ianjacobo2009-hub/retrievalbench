import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";

// The built dashboard ships inside the Python package, so `pip install` users
// get it without Node.
export default defineConfig({
  build: {
    outDir: fileURLToPath(new URL("../src/retrievalbench/server/static", import.meta.url)),
    emptyOutDir: true,
    assetsInlineLimit: 0,
  },
  server: {
    proxy: { "/api": "http://127.0.0.1:8765" },
    fs: { allow: [".."] },
  },
});
