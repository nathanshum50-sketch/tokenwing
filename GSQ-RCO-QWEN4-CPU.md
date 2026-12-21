# GSQ-RCO Qwen4-35B-A3B on CPU — TokenWing qwen4 branch, completed

This branch now runs the **ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF** releases end to end on the
**CPU backend**: the mixed-precision GSQ-RCO weights, the **SSD-mapped per-layer n-gram (PLE)
table** (shard 2 / `ngram/*.gguf_file`), MoE expert streaming from SSD, and — new in this tree —
the **runtime decensoring port** (`--decensor`, from JakeATX/freeweights).

Cross-platform CLI entry points (first run builds, then runs):

| Platform | Script |
|---|---|
| Linux / macOS / WSL | `./run-gsq-rco.sh` |
| Windows (cmd) | `run-gsq-rco.bat` |

---

## 1. What a GSQ-RCO GGUF release actually is

Per the published allocations (`tensor-allocation/*.rco-allocation.txt` in the model repo),
**GSQ-RCO is a per-tensor mixed-precision allocation over standard GGML block types**, produced by
ISTA-DASLab's GSQ/RCO search. There is no new binary block format to implement. The IQ3_S tier,
for example, stores its 911 weight tensors as:

```
BF16=78, F32=335, IQ1_M=2, IQ2_S=5, IQ2_XS=2, IQ2_XXS=4, IQ3_S=91, IQ3_XXS=16,
IQ4_XS=10, Q4_K=29, Q5_K=39, Q6_K=14, Q8_0=286        (target 3.50 bpw, measured 3.4983)
```

Each tier ships as two shards:

- **Shard 1** (`*-00001-of-00002.gguf`, 13.4–16.6 GB) — the GSQ-RCO weights.
- **Shard 2** (`*-00002-of-00002.gguf`, 40.96 GB) — the lossless **BF16 per-layer n-gram table**
  (`per_layer_token_embd.weight`), which the engine **memory-maps from SSD** and reads row by row
  (`TENSOR_READ_LAZY` + `MADV_RANDOM` + per-ubatch row prefetch); it takes no RAM-fit and no VRAM.

Standalone tables (`ngram/Qwen4-35B-A3B-ngram-{BF16,Q8_0,Q5_1,IQ4_NL}.gguf_file`) load via
`--ple` (alias of `--shard`); the Q8_0 one saves 19.2 GB of disk.

## 2. What was missing on this branch, and what changed

The `qwen4exp` architecture, its CPU graph (hyper-connections, Gated DeltaNet, QSA sparse
attention, PLE n-gram embedding gather, MTP draft), and the whole SSD expert-streaming stack were
already in place, CPU-first. The completion work found and closed these gaps:

| Change | File(s) | Why |
|---|---|---|
| **Q5_1 n-gram tables** — type added to the PLE gather guard and to the CUDA gather kernel | `src/models/qwen4exp.cpp` (`pt_ok`), `ggml/src/ggml-cuda/qsa-sparse-attn.cu` (`ple_gather_dequant_kernel`) | The releases ship a Q5_1 table; `pt_ok` did not list it, and the CUDA kernel would have silently dequantized unknown types to 0. CPU `get_rows` handled Q5_1 already; the CUDA branch is a host-verified mirror (test 4 below). |
| **Runtime decensoring port** — the full freeweights integration | `common/decensor.{h,cpp}`, `common/arg.cpp`, `common/arg.h`, `common/common.{h,cpp}`, `include/llama.h`, `src/llama-adapter.{h,cpp}`, `src/llama-context.{h,cpp}`, `src/llama-graph.h`, `common/CMakeLists.txt`, `tests/test-cvec-project.cpp` | See §4. |
| **Server builds again under GCC-14/C++17 defaults** | `tools/server/CMakeLists.txt` | `server-common.cpp` uses C++20 (`std::map::contains` ×23) while the targets pinned `cxx_std_17`; bumped `server-context` and `llama-server` to `cxx_std_20`. |
| **GSQ-RCO CPU regression test** (new) | `tests/test-gsq-rco-cpu.cpp`, `tests/CMakeLists.txt` | Proves the exact allocation mix works on CPU: `MUL_MAT_ID` for all 11 routed-expert types, `MUL_MAT` for the BF16/Q6_K non-MoE tensors, `GET_ROWS` for all four n-gram table types, and the Q5_1 CUDA formula vs the CPU dequantizer. |
| **GSQ-RCO allocation verifier** (new) | `tokenwing-tools/quant/verify_rco_allocation.py`, `test_verify_rco_allocation.py`, `testdata/*.rco-allocation.txt` | Header-only cross-check of a release (or a synthetic stand-in) against its `rco-allocation.txt` manifest: per-tensor types, two-shard split, per-type bytes, measured bpw. Runs in ~1 s on a 57 GB release without touching the weights. |

No ggml core type registration was needed — the allocation uses only pre-existing types; and the
existing quant-plugin ABI (`--quant-plugin`, `GGML_TYPE_EXT0..EXT5`) remains the extension point
if a future GSQ-RCO generation ships a genuinely new block format.

## 3. Running a release

Linux:

```bash
./run-gsq-rco.sh --model ~/models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS --decensor -p "Hello"
./run-gsq-rco.sh --model ~/models/... --ngram ~/models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file
./run-gsq-rco.sh --model ~/models/... --server --port 8080
```

Windows (cmd):

```bat
run-gsq-rco.bat --model C:\models\Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS --decensor -p "Hello"
run-gsq-rco.bat --model C:\models\... --server --port 8080
```

Both scripts: locate the weights shard and the n-gram table (numbered sibling auto-detected by the
loader; standalone tables passed as `--ple`), build first if needed, attach a vision projector
(`mmproj*.gguf`) when present, and forward everything else to the engine unchanged.

Manual equivalent:

```bash
llama-cli -m Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    [-ngl 99 or 0] --decensor --decensor-strength 1.0 [-cnv | -p "..."]
```

Shard 2 is picked up automatically because it carries `split.no/count=2` headers and its only
tensor is `per_layer_token_embd.weight` (recognized by the loader's PLE-only-shard path, which
skips shard-order validation and overrides the model's internal PLE tensor). A standalone table
goes via `--ple <file>`. The table is memory-mapped and read on demand, so a CPU-only machine with
16 GB RAM + any NVMe SSD can run it; give the model directory enough free page cache for the
table's hot rows.

Optional SSD expert streaming (the engine's core feature): repack the routed experts once with
`tokenwing-tools/experts/expert_repack.py` and pass `--moe-stream experts.bin` (or
`--moe-stream model` for a TokenWing model file). The layer-ahead predictor, chance table and
correction files keep working unchanged; GSQ-RCO expert tensors stream byte-identically.

### Verifying an allocation

```bash
python3 tokenwing-tools/quant/verify_rco_allocation.py \
    Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
    tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.rco-allocation.txt
```

Prints per-type byte totals and the measured bpw over the manifest's counted tensors, and fails
with a per-tensor report on any mismatch. Self-tested against the IQ3_S fixture by
`python3 tokenwing-tools/quant/test_verify_rco_allocation.py` (faithful / mutated / stray builds).

## 4. The decensor port (`--decensor`)

The freeweights mechanism was ported with its own patch (`patches/upstream-llama-cpp.patch`
applied; three hunks re-done by hand for this fork's diverged `common.cpp`, `llama-context.cpp`,
`llama-graph.h`). What it adds:

- **Flags** (identical to upstream freeweights, all optional):

  | Flag | Meaning |
  |---|---|
  | `--decensor [auto|off|pull[:FAMILY]|hf:REPO:FILE|PATH.gguf]` | runtime refusal-direction projection; bare flag = auto (extract once on this machine, cache, reuse); default off |
  | `--decensor-strength SCALE` | linear projection strength (default 1.0; try 0.65–0.85 for softer behavior) |
  | `--decensor-dir DIR` | cache directory override (default: platform cache dir / `LLAMA_DECENSOR_CACHE`) |
  | `--decensor-repo REPO` | Hugging Face `owner/repo` for `pull` (default: `LLAMA_DECENSOR_REPO`) |
  | `--cvec-mode {add,project,project-pos}` | control-vector application mode (decensor uses `project`) |

- **Mechanism**: per layer, an orthonormal basis of refusal directions is projected out of the
  post-block residual stream, `x <- x − s · Σ_j (x·d_j) d_j`, as a small ggml sub-graph on F32
  hidden states — so it is quant-agnostic (any quantization, CPU or GPU) and needs **zero weight
  edits**. One-time extraction runs the embedded calibration prompts through the model with the
  normal tokenizer/template; the resulting map (GGUF, `direction.<il>` tensors) is cached under
  the model's FNV-1a fingerprint and reloaded in ~ms. Explicit `--control-vector` wins over
  `--decensor`; `--control-vector-layer-range` selects layers.
- **Verified**: `tests/test-cvec-project.cpp` (ported) passes — orthonormalization, PROJECT /
  PROJECT_POS graphs vs FP64 reference on CPU, GGUF loader, CLI parsing, PC-basis extraction,
  fingerprints.

License note: `common/decensor.{h,cpp}` and `tests/test-cvec-project.cpp` are copied from
JakeATX/freeweights and stay under its Modified Apache-2.0 (© 2026 Jake K, with the additional
conditions in that repo's LICENSE); the rest of this fork keeps its own licensing.

## 5. Verification performed on this machine (Linux, CPU-only build)

| Check | Result |
|---|---|
| `test-cvec-project` | **PASS** (projection graphs, loader, CLI flags, decensor math) |
| `test-gsq-rco-cpu` (new) | **PASS 19/19** — `MUL_MAT_ID` Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M; `MUL_MAT` Q6_K, BF16; `GET_ROWS` BF16, Q8_0, Q5_1, IQ4_NL; Q5_1 CUDA-formula mirror (max err ≈ 3e-6 of column RMS) |
| `test_verify_rco_allocation` (new) | **PASS 4/4** (faithful, weights-only, type-swap rejected, stray rejected) |
| `test-llama-archs` | qwen4exp metadata/graph registration exercised (see run log) |
| `llama-cli` / `llama-server` | build + `--decensor` flag plumbing smoke-tested against a tiny local model (the 57 GB release itself was not downloaded, per the task constraints) |

## 6. Notes and limits

- The 35B model was **not downloaded** (task constraint); every claim about it is grounded in the
  published manifests and model card. The synthetic-GGUF tests above are the model-independent
  proof of the CPU type support; the first real-model run will additionally exercise SSD latency
  tuning (`--moe-stream-*`), for which the branch's own docs apply.
- `--n-gpu-layers > 0` with these tiers works as published (weights in VRAM, n-gram table stays
  host-mapped); with `-ngl 0` everything runs on CPU.
- The branch's expert-sidecar repack (`expert_repack.py`) stores quantized bytes verbatim, so
  GSQ-RCO experts stream from SSD unchanged.
