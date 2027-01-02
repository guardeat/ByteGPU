# ByteGPU — Roadmap

One step per prompt. Each step: plan → implement → from-scratch build, tests, run (zero noise) → one commit.
Rendering features are validated **headless first** (image tests), presentation comes after.

## Phase 0 — Foundation
- [x] **Step 0 — Rules & design.** `CLAUDE.md`, `docs/architecture.md`, `docs/roadmap.md`.
- [x] **Step 1 — Build system.** Repo hygiene files, CMake presets (debug/release/asan/tsan/shared), options,
  warnings-as-errors, sanitizers, LTO, module skeletons with export macros, doctest harness,
  `00_device_info` sample printing the version.
- [x] **Step 2 — Core basics.** `Result<T_>`, `Error`, `BYTEE_ASSERT`, `LogSink`/`Logger`, `Flags<Enum_>`,
  `Extent2D/3D`, `Version`. Unit tests.
- [x] **Step 3 — Handles, resources, pools.** `Handle<Tag_>`, `Resource<Tag_, Deleter_>`, generational
  `Pool<Value_, Tag_>`. Unit tests (generation checks, moves, release) + micro-benchmark of pool operations.

## Phase 1 — RHI + Vulkan, headless first
- [x] **Step 4 — Instance.** `InstanceFactory` → `Instance`; volk + loader search, Vulkan 1.3, portability,
  validation into the logger, adapter enumeration with requirement checks. Sample lists GPUs.
- [x] **Step 5 — Device.** Adapter selection, universal queue, `VolkDeviceTable`, VMA, leak tracking,
  debug names. GPU tests with the zero-noise fixture.
- [x] **Step 6 — Timeline & retirement.** Timeline queues, typed retire lists, `SyncPoint`, `wait`/`is_complete`/
  `wait_idle`. Unit + white-box tests, sanitizer runs.
- [x] **Step 7 — Buffers & textures.** Pools + handles + `Resource` deleters, VMA allocations, deferred release,
  `info()` queries, CPU access to host-visible buffers. (Staging uploads moved to step 8: they need copy commands.)
- [x] **Step 8 — Command lists & barriers.** Per-thread command pools, `CommandList`, resource-state barriers
  (batched sync2), `submit()` → `SyncPoint`, copies, staging uploads (buffer → buffer / texture).
- [x] **Step 9 — Headless clear & readback.** Dynamic rendering clear into a texture, readback, image-compare test
  helper. `01_headless_clear` sample writes a PNG-free raw/PPM image.
- [x] **Step 10 — Shaders & graphics pipeline.** CMake GLSL → SPIR-V, `GraphicsPipeline`, push constants.
  **Headless triangle** image test.
- [x] **Step 11 — Bindless.** Global descriptor heap (slot = pool index), samplers. Textured quad image test.
- [x] **Step 12 — Window & swapchain.** `NativeWindow`, `Swapchain`, frames in flight, resize, present.
  `03_window` sample (GLFW): **triangle on screen**.
- [x] **Step 13 — Compute.** `ComputePipeline`, dispatch, storage resources. Compute image test.

## Phase 2 — Render graph
- [x] **Step 14 — Graph API.** Pass builder, transient + imported resources.
- [x] **Step 15 — Compile & execute.** Culling, ordering, automatic barriers, transient resource pool;
  samples ported to the graph.
- [x] **Step 16 — Graph tooling.** Pass markers, Graphviz dump, validation.

## Phase 3 — Usability & portability
- [x] **Step 17 — Debug tooling.** GPU markers/labels (with step 16), ImGui integration sample.
- [ ] **Step 18 — Windows & Linux.** Builds on all platforms; CI matrix with headless GPU tests (lavapipe).
  Done: Linux surfaces (Xlib / XCB / Wayland, no window-system headers), Linux window
  platforms in samples/common (03-05), MSVC support (relative source paths via `/d1trimfile`, no abort dialogs,
  `asan` preset without `/RTC1` and incremental linking), platform-independent path checks in tests.
  CI: Linux (GCC 15) with every GPU test on lavapipe, also under ASan; Windows (MSVC) and macOS without the GPU tests.
  Open: windows on a real Linux desktop; anything that renders on Windows.
- [ ] **Step 19 — Packaging.** `install()` + CMake package config: `find_package(ByteGPU)` / FetchContent.

## Phase 4 — Shadows and image-based lighting support (planned 2026-12-25, not started)
Decisions: attachment views are created with the texture (one per mip and layer; no locks or allocation while
recording); the graph tracks states per mip and layer; a pass still uses each texture once; new fields default to
today's behaviour. Lighting itself (IBL, materials) belongs in a layer above ByteGPU.
- [x] **Step 20 — Attachments in any mip / layer (RHI).** `mip_level` and `array_layer` on color and depth attachments,
  one function for mip extents. Test: a different color in every mip and layer, neighbours untouched.
- [x] **Step 21 — Subresources in the render graph.** State, culling and barriers per mip and layer; equal neighbours
  merge into one barrier; reading a layer no pass wrote is an error. Test: 4 layers written, all read: one barrier.
- [x] **Step 22 — Shadow map support.** Depth bias (positive = away from the camera; the backend handles reverse-Z), depth
  clamp (check adapter support first), depth comparison on array textures in `bindless.glsl`.
- [x] **Step 23 — Cascaded shadow maps sample.** 4 cascades in one array texture, stable edges, soft filtering; headless
  image test.
- [x] **Step 24 — Mip generation.** `generate_mips()`: mip 0 enters in `CopyDst`, every level leaves in it.
- [x] **Step 25 — Cubemaps.** `TextureCube` and shader functions. Faces hold what a normal right-handed camera sees; the
  shader functions hide Vulkan's mirrored lookup. Tested by direction.
- [x] **Step 26 — ByteRender becomes ByteGPU.** The name goes to the layer above (meshes, materials, lights, cameras), a
  separate library. `bytee::render::rhi` → `bytee::gpu`, `bytee::render` → `bytee::gpu::graph`; targets `bytee::gpu` and
  `bytee::gpu_graph`; `BYTEE_RHI_BACKEND` → `BYTEE_GPU_BACKEND`. No change in behavior.

## Phase 5 — What ByteRender needs
- [x] **Step 27 — Multisampling.** `sample_count`, samples read in shaders, alpha to coverage.
- [x] **Step 28 — GPU times.** `write_timestamp()`; the render graph measures its passes (`set_timing`, `pass_times`).
- [x] **Step 29 — Block compressed textures.** BC1, BC3, BC5, BC7: sampled, uploaded, downloaded.

## Backlog
- Null backend for GPU-less unit tests of RHI logic
- Transient memory aliasing, async compute and transfer queues
- Pipeline cache (persisted across runs) and asynchronous pipeline creation
- Math library decision (own vs. glm)
- Additional backends (Metal / D3D12)

## Open decisions
- (none)
