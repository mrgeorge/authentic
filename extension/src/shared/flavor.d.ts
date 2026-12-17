// Which build this is, as a constant the bundler folds (so the other build's code is dropped): build.mjs defines it
// true for the shareable build (AUTHENTIC_FLAVOR=share), which runs only the in-browser engine with the weights built
// in and has no local-server code or permission; false otherwise, as in vitest.config.ts. Every Firefox and Edge build
// is the shareable one, though they download their weights instead (src/engine/weights.ts).
declare const __SHARE__: boolean;
/** True in the Firefox build (AUTHENTIC_BROWSER=firefox), where it behaves differently. Wording names no browser. */
declare const __FIREFOX__: boolean;
/** True where the weights are downloaded on first use instead of built in: the Firefox, Edge and Safari builds. */
declare const __DOWNLOAD__: boolean;
/** True where every window is padded to a fixed length, whatever authentic-model.json says: the Safari build, whose
 * wasm must take the pooling bias (build.mjs checks it; src/engine/pad.ts says why). */
declare const __PAD__: boolean;
/** True in the Safari build (AUTHENTIC_BROWSER=safari), whose engine waits for the GPU after each model call
 * (src/engine/host.ts, `settle`). */
declare const __SAFARI__: boolean;
