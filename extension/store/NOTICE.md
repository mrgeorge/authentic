# Authentic: notices

> Written with Claude Code.

Authentic is a free research preview. It labels text that reads as AI-written, as a signal to read more closely,
not as proof of how a text was written.

## The model

The scoring model (`engine/weights/`, `engine/model.wasm`) is fine-tuned from **Qwen3.5-2B-Base** by the Qwen team,
Alibaba Cloud, licensed under the Apache License 2.0 (`LICENSE-Apache-2.0.txt`). Our changes: LoRA fine-tuning,
added classification heads, a second input made from the unmodified model's own token statistics, and
4-bit quantization with MLC LLM for WebGPU.

Some of the text it was trained on is licensed for non-commercial use only (CC BY-NC-SA 4.0), so this build is
offered free of charge and for non-commercial use. Our changes to the model (the fine-tuned weights and the added
heads) are licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License
(https://creativecommons.org/licenses/by-nc-sa/4.0/). The parts that come from Qwen3.5-2B-Base remain under the
Apache License 2.0.

The extension's own code is licensed under the Apache License 2.0.

## Software

- **Apache TVM** (`engine/tvmjs.bundle.js`, and the runtime compiled into `engine/model.wasm`): Apache License 2.0,
  Copyright The Apache Software Foundation. It includes code under the MIT license, Copyright (c) Microsoft
  Corporation.
- **MLC LLM**, which compiled the model: Apache License 2.0.
- **Simple Icons** (the site logos in the popup and options page): the SVG paths are CC0 1.0. The logos themselves
  are trademarks of their owners, shown only to name each site next to its switch; this extension is not
  affiliated with or endorsed by any of them.
