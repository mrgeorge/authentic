import { defineConfig } from "vitest/config";

export default defineConfig({
  define: { __SHARE__: "false", __FIREFOX__: "false" }, // the dev build (src/shared/flavor.ts)
  test: { environment: "jsdom", include: ["test/**/*.test.ts"] },
});
