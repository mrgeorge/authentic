// Which build this is, as a constant the bundler folds (so the other build's code is dropped): build.mjs defines it
// true for the shareable build (AUTHENTIC_FLAVOR=share), which runs only the in-browser engine with the weights built
// in and has no local-server code or permission; false otherwise, as in vitest.config.ts.
declare const __SHARE__: boolean;
