# Graph Report - SIgnBridge  (2026-11-30)

## Corpus Check
- 34 files · ~199,479 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 11 file(s) not represented in the graph (top: (none) 3, .task 2, .wasm 2)

## Summary
- 1180 nodes · 2108 edges · 71 communities (40 shown, 31 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 78 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `25cca43d`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- _lib.js
- app.js
- vision_bundle.mjs
- n
- core.js
- r
- at
- m
- main
- ar
- init
- init
- download_include.py
- train_include.py
- package.json
- numpy
- oe
- applyLandmarkResult
- SignBridgeNet
- toast
- features.py
- ExceptionInfo
- ExceptionInfo
- xe
- gpu.test.mjs
- renderGuideCategories
- g
- export_quantized_model
- Signly
- haptic
- postRun
- postRun
- createLazyFile
- createLazyFile
- makeBlendState
- makeRenderPassDescriptor
- makeVertexAttributes
- Manager
- makeBlendState
- makeRenderPassDescriptor
- makeVertexAttributes
- Manager
- compareByDay
- compareByDay
- syncfs
- syncfs
- sw.js
- convertReturnValue
- custom_emscripten_dbgn
- deferCall
- _emscripten_stack_snapshot
- intArrayFromString
- leadingNulls
- makeDepthStencilState
- makeEntries
- registerType
- requestFullscreen
- convertReturnValue
- custom_emscripten_dbgn
- deferCall
- _emscripten_stack_snapshot
- intArrayFromString
- leadingNulls
- makeDepthStencilState
- makeEntries
- registerType
- requestFullscreen
- requestAnimationFrame
- requestAnimationFrame

## God Nodes (most connected - your core abstractions)
1. `m()` - 33 edges
2. `n()` - 28 edges
3. `e()` - 27 edges
4. `json()` - 20 edges
5. `r()` - 18 edges
6. `fn()` - 17 edges
7. `ln()` - 17 edges
8. `g()` - 16 edges
9. `xe()` - 14 edges
10. `da()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `main()` --calls--> `SignBridgeNet`  [EXTRACTED]
  training/train_include.py → training/model.py
- `eval_bg_rejection()` --calls--> `sequence_to_tensor()`  [EXTRACTED]
  training/train_include.py → training/features.py
- `extract_clip_features()` --calls--> `extract_frame_features()`  [EXTRACTED]
  training/train_include.py → training/features.py
- `main()` --calls--> `sequence_to_tensor()`  [EXTRACTED]
  training/train_include.py → training/features.py
- `main()` --calls--> `export_quantized_model()`  [EXTRACTED]
  training/train_include.py → training/model.py

## Import Cycles
- None detected.

## Communities (71 total, 31 thin omitted)

### Community 2 - "_lib.js"
Cohesion: 0.11
Nodes (41): base64UrlEncode(), createAppleClientSecret(), decodeJwtPayload(), onRequestPost(), onRequestGet(), onRequestGet(), onRequestGet(), constantTimeEqual() (+33 more)

### Community 3 - "app.js"
Cohesion: 0.06
Nodes (38): applySettings(), beginCapture(), captureFrames, closeModal(), DEFAULT_SETTINGS, detectorCanvas, detectorContext, displayLabel() (+30 more)

### Community 4 - "vision_bundle.mjs"
Cohesion: 0.07
Nodes (31): ae(), Bt, constructor(), D(), finishProcessing(), Go, has(), Ho() (+23 more)

### Community 5 - "n"
Cohesion: 0.13
Nodes (34): A(), aa, ba(), ca(), clone(), close(), da(), e() (+26 more)

### Community 6 - "core.js"
Cohesion: 0.12
Nodes (27): here, ADJ_TIPS, clampVal(), createSentenceStore(), createSignStabilizer(), distance(), extractHolisticFrameFeatures(), extractSingleHandHolistic() (+19 more)

### Community 7 - "r"
Cohesion: 0.18
Nodes (27): an(), bn(), br(), dn(), ee(), fn(), ge(), Gt() (+19 more)

### Community 8 - "at"
Cohesion: 0.10
Nodes (24): at(), ct(), dt(), et(), ft(), ht(), it(), j() (+16 more)

### Community 9 - "m"
Cohesion: 0.14
Nodes (24): cn(), Co(), en(), Fh(), gn(), h(), Ih(), Io() (+16 more)

### Community 10 - "main"
Cohesion: 0.14
Nodes (8): build_feature_cache(), eval_bg_rejection(), evaluate_model(), extract_clip_features(), IncludeHolisticDataset, main(), mirror_pose_and_hands(), update_ema()

### Community 11 - "ar"
Cohesion: 0.13
Nodes (21): ar(), c(), cr(), dr(), Er(), fr(), gr(), ii() (+13 more)

### Community 12 - "init"
Cohesion: 0.11
Nodes (19): abort(), addOnInit(), addRunDependency(), assert(), createContext(), createWasm(), receiveInstance(), receiveInstantiationResult() (+11 more)

### Community 13 - "init"
Cohesion: 0.11
Nodes (19): abort(), addOnInit(), addRunDependency(), assert(), createContext(), createWasm(), receiveInstance(), receiveInstantiationResult() (+11 more)

### Community 14 - "download_include.py"
Cohesion: 0.16
Nodes (6): alpha_key(), download_zip(), fetch_ai4bharat_splits(), fetch_daskoushik_catalog(), main(), parquet_to_arrays()

### Community 16 - "package.json"
Cohesion: 0.12
Nodes (17): description, devDependencies, http-server@^14.1.1, wrangler@^4.0.0, name, private, scripts, db:migrate (+9 more)

### Community 17 - "numpy"
Cohesion: 0.29
Nodes (10): active_stroke_slice(), analyze_motion(), analyze_zone(), article_for(), clip_score(), describe_handshape(), fill_short_hand_gaps(), interpolate_nan_2d() (+2 more)

### Community 18 - "oe"
Cohesion: 0.14
Nodes (17): clear(), delete(), entries(), Fe(), forEach(), get(), he(), kn() (+9 more)

### Community 19 - "applyLandmarkResult"
Cohesion: 0.23
Nodes (15): applyLandmarkResult(), assignHandsAnatomical(), detectorSize(), drawHand(), isMobileDevice(), processVideoFrame(), showCameraError(), startCamera() (+7 more)

### Community 20 - "SignBridgeNet"
Cohesion: 0.20
Nodes (4): AttentiveStatsPool, ConvNeXtBlock1D, SignBridgeNet, TransformerBlock

### Community 21 - "toast"
Cohesion: 0.24
Nodes (14): apiFetch(), deleteSample(), finishCapture(), initHands(), loadSamples(), openLocalDb(), refreshCloudSamples(), renderSamples() (+6 more)

### Community 22 - "features.py"
Cohesion: 0.28
Nodes (6): _clamp(), extract_frame_features(), _hand_features(), sequence_to_tensor(), _valid_pt2(), _valid_pt3()

### Community 26 - "gpu.test.mjs"
Cohesion: 0.27
Nodes (5): checkMediaPipeWebGL2Support(), isSafariBefore17(), probeWebGL2Gpu(), readWebGLRenderer(), tryGetWebGL2()

### Community 27 - "renderGuideCategories"
Cohesion: 0.29
Nodes (11): drawGuideFrame(), drawGuideHand(), escapeHtml(), initSignGuide(), interpPair(), openSignGuide(), renderGuideCategories(), renderGuideList() (+3 more)

### Community 28 - "g"
Cohesion: 0.29
Nodes (11): ac(), bh(), ce, F(), g(), Lh(), mh(), oc() (+3 more)

### Community 29 - "export_quantized_model"
Cohesion: 0.42
Nodes (7): export_quantized_model(), pack_conv(), pack_f32(), pack_lin(), pack_ln(), pack_qmatrix(), _quantize_int8_rows()

### Community 30 - "Signly"
Cohesion: 0.29
Nodes (6): Development, How it works, Model training, Repository layout, Screenshots, Signly

### Community 31 - "haptic"
Cohesion: 0.43
Nodes (7): addWord(), haptic(), renderSentence(), scheduleSentenceSpeech(), speak(), speakSentence(), updateTranslation()

### Community 32 - "postRun"
Cohesion: 0.29
Nodes (7): addOnPostRun(), addOnPreRun(), initRuntime(), postRun(), preRun(), run(), doRun()

### Community 33 - "postRun"
Cohesion: 0.29
Nodes (7): addOnPostRun(), addOnPreRun(), initRuntime(), postRun(), preRun(), run(), doRun()

### Community 34 - "createLazyFile"
Cohesion: 0.47
Nodes (3): createLazyFile(), stream_ops, writeChunks()

### Community 35 - "createLazyFile"
Cohesion: 0.47
Nodes (3): createLazyFile(), stream_ops, writeChunks()

### Community 36 - "makeBlendState"
Cohesion: 0.40
Nodes (5): makeBlendComponent(), makeBlendState(), makeColorState(), makeColorStates(), makeFragmentState()

### Community 37 - "makeRenderPassDescriptor"
Cohesion: 0.40
Nodes (5): makeColorAttachment(), makeColorAttachments(), makeDepthStencilAttachment(), makeRenderPassDescriptor(), makeRenderPassTimestampWrites()

### Community 38 - "makeVertexAttributes"
Cohesion: 0.40
Nodes (5): makeVertexAttribute(), makeVertexAttributes(), makeVertexBuffer(), makeVertexBuffers(), makeVertexState()

### Community 40 - "makeBlendState"
Cohesion: 0.40
Nodes (5): makeBlendComponent(), makeBlendState(), makeColorState(), makeColorStates(), makeFragmentState()

### Community 41 - "makeRenderPassDescriptor"
Cohesion: 0.40
Nodes (5): makeColorAttachment(), makeColorAttachments(), makeDepthStencilAttachment(), makeRenderPassDescriptor(), makeRenderPassTimestampWrites()

### Community 42 - "makeVertexAttributes"
Cohesion: 0.40
Nodes (5): makeVertexAttribute(), makeVertexAttributes(), makeVertexBuffer(), makeVertexBuffers(), makeVertexState()

### Community 44 - "compareByDay"
Cohesion: 0.50
Nodes (3): compareByDay(), getFirstWeekStartDate(), getWeekBasedYear()

### Community 45 - "compareByDay"
Cohesion: 0.50
Nodes (3): compareByDay(), getFirstWeekStartDate(), getWeekBasedYear()

### Community 46 - "syncfs"
Cohesion: 1.00
Nodes (3): syncfs(), doCallback(), done()

### Community 47 - "syncfs"
Cohesion: 1.00
Nodes (3): syncfs(), doCallback(), done()

## Knowledge Gaps
- **31 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ExceptionInfo()` connect `ExceptionInfo` to `vision_wasm_nosimd_internal.js`?**
  _High betweenness centrality (0.017) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `m()` (e.g. with `nn()` and `ve()`) actually correct?**
  _`m()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `vision_wasm_nosimd_internal.js` be split into smaller, more focused modules?**
  _Cohesion score 0.00904977375565611 - nodes in this community are weakly interconnected._
- **Why does `Manager()` connect `Manager` to `vision_wasm_internal.js`?**
  _High betweenness centrality (0.007) - this node is a cross-community bridge._
- **Are the 12 inferred relationships involving `n()` (e.g. with `vision_bundle.mjs` and `da()`) actually correct?**
  _`n()` has 12 INFERRED edges - model-reasoned connections that need verification._
- **Should `vision_wasm_internal.js` be split into smaller, more focused modules?**
  _Cohesion score 0.00904977375565611 - nodes in this community are weakly interconnected._
- **Why does `Manager()` connect `Manager` to `vision_wasm_nosimd_internal.js`?**
  _High betweenness centrality (0.007) - this node is a cross-community bridge._