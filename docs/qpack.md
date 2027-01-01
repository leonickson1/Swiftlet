# The .qpack container, version 1

A `.qpack` is a directory. The dense weights stay in memory. To fetch one
routed expert, read `expertStride` bytes at `expert * expertStride` in that
layer's file. No index lookup or decompression is needed after reading the
layout. Layer and expert numbers start at zero.

The examples use the published [Qwen3.6-35B-A3B 4-bit container][example].
The numbers describe that checkpoint. Use the JSON in each container for
the sizes, shapes and offsets.

## Directory

```text
model.qpack/
  manifest.json
  config.json
  model.safetensors
  tokenizer.json
  tokenizer_config.json
  vocab.json
  chat_template.jinja
  packed_experts/
    layout.json
    layer_00.bin
    ...
    layer_39.bin
```

`config.json` describes the source model. `model.safetensors` is a normal
safetensors file with the resident tensors, including embeddings, attention,
routers and shared experts. The repacker keeps their original data types and
bytes. The tokenizer files depend on the checkpoint. A directory may also
include `merges.txt`, `added_tokens.json` or `special_tokens_map.json`.

## manifest.json

Writers create this file last. The manifest and layout use UTF-8 JSON.
All sizes and offsets below count bytes. The [example manifest][manifest]
has 47 entries in `files`, totaling 19,535,719,047 bytes.

| Field | JSON type | Example | Meaning |
| --- | --- | --- | --- |
| `magic` | string | `"QPACK"` | Container signature, case sensitive |
| `version` | integer | `1` | Format version |
| `modelName` | string | `"qwen3_5_moe_text"` | Model type from the config |
| `sourceCheckpoint` | string | `"qwen3.6-35b-mlx4bit"` | Source name recorded by the writer, for example a directory name, repo or base URL |
| `quantBits` | integer, optional | `4` | Bits per quantized expert weight |
| `quantGroupSize` | integer, optional | `64` | Consecutive weights sharing a scale and bias within a row |
| `files` | object | `"packed_experts/layer_07.bin": 452984832` | Map from a path relative to the container root to its integer file size |

The quantization fields describe the **routed experts**. Dense tensors can
use a different precision. The writers resolve the expert projections on
layer 0, including per-module overrides. They refuse conflicting bit widths
or group sizes because v1 records one pair. Unquantized checkpoints can
omit the pair.

Check every listed path. The local repacker lists the layout and copied
auxiliary files too. The streaming repacker writing from raw shards lists
the dense file and layer files only. Always read the layout and check every
implied layer file, even if the manifest omits it. The manifest does not
count itself.

## packed_experts/layout.json

| Field | JSON type | Meaning |
| --- | --- | --- |
| `expertCount` | integer | Number of routed experts per layer, 256 in the example |
| `layerCount` | integer | Number of layer files, 40 here |
| `expertStride` | integer | Distance between consecutive experts, including end padding, 1,769,472 here |
| `linearLayers` | array of booleans | One per layer. True means linear attention (DeltaNet), false means full attention. Here `[true, true, true, false]` repeats ten times |
| `sections` | array of objects | The same per-expert tensor layout applies to every expert in every layer |

A layer file has no header. Its name uses the decimal layer number padded
to at least two digits. Its length is exactly `expertCount * expertStride`.
Each section gives the tensor's `name` (string), safetensors `dtype`
(string), `shape` (array of integers, with the expert axis removed),
`offset` (integer relative to the **expert**) and
`size` (integer byte length). The shape describes the stored elements,
so a packed weight's last dimension counts words.

Writers pack gate, up and down in order. Within each projection they store
weight, scales and biases in order, skipping absent tensors. A fully quantized
expert has nine sections. Plain floating-point projections only need their
weights. Sections are contiguous. Round the total payload **once** up to a
multiple of 16,384 bytes (16 KiB) to get the stride. Ignore any tail padding.

The [example layout][layout] fills exactly 108 pages per expert.

| Name | Dtype | Shape | Offset | Size |
| --- | --- | --- | ---: | ---: |
| `gate_proj.weight` | U32 | `[512, 256]` | 0 | 524288 |
| `gate_proj.scales` | BF16 | `[512, 32]` | 524288 | 32768 |
| `gate_proj.biases` | BF16 | `[512, 32]` | 557056 | 32768 |
| `up_proj.weight` | U32 | `[512, 256]` | 589824 | 524288 |
| `up_proj.scales` | BF16 | `[512, 32]` | 1114112 | 32768 |
| `up_proj.biases` | BF16 | `[512, 32]` | 1146880 | 32768 |
| `down_proj.weight` | U32 | `[2048, 64]` | 1179648 | 524288 |
| `down_proj.scales` | BF16 | `[2048, 8]` | 1703936 | 32768 |
| `down_proj.biases` | BF16 | `[2048, 8]` | 1736704 | 32768 |

For expert 42 of layer 7, seek to `42 * 1769472 = 74317824` in
`packed_experts/layer_07.bin`. The first up-projection word starts at
`74317824 + 589824 = 74907648`.

## Decode one MLX affine row

Read row-major, little-endian elements. Each U32 packs consecutive unsigned
weights along the input dimension, lowest bits first. With 4 bits, a word
holds 8 weights. With 8 bits, it holds 4. Decode scales and biases as the
floating-point types named by their sections. For BF16, place the 16 bits
in the upper half of a float32 bit pattern and zero the lower half.

For one projection, let `W`, `S` and `B` be its weight, scales and biases
views into the blob. For example, gate has 512 rows and 2,048 inputs per
row, stored as 256 words and 32 scale/bias pairs per row.

```text
bits = manifest.quantBits
group = manifest.quantGroupSize
perWord = 32 / bits
inputs = W.shape[1] * perWord
require inputs == S.shape[1] * group and S.shape == B.shape
for i in 0 ..< inputs:
    word = W[row, i // perWord]
    q = (word >> ((i % perWord) * bits)) & ((1 << bits) - 1)
    g = i // group
    output[i] = float(S[row, g]) * q + float(B[row, g])
```

At the up-projection offset above, bytes `49 9a 75 5b` give word
`0x5b759a49` and codes `9, 4, 10, 9, 5, 7, 11, 5`. Row 0, group 0 has
scale `0.0036773681640625` (`71 3b`) and bias `-0.0294189453125` (`f1 bc`).
The first two weights are `0.0036773681640625` and `-0.01470947265625`.

## Download and resume

`swiftlet-repack --source` repacks a local checkpoint. With `--from-hf`
or `--from-url`, the streaming installer either downloads an existing
container or repacks raw shards as they arrive.

- A packed source can publish `hashes.json` alongside the manifest. Its
  `files` object maps relative paths to lowercase SHA-256 hex strings.
  The installer checks a downloaded file against its entry, including
  existing and resumed files. Paths without a hash get size checks only.
  The layout is fetched separately as a small file. This sidecar is
  optional. The installed reader checks sizes.
- `.install-progress.json` belongs to an unfinished streaming install.
  It starts as `{}`. Direct downloads resume from the lengths of the
  local files. For raw checkpoints, the object maps each source shard
  name to the next byte offset to read. The installer checkpoints at 256 MiB
  boundaries and shard ends. It writes the manifest on completion, then
  tries to remove the sidecar.

## Compatibility and errors

[Qpack.verify][qpack] checks the following before the first expert read.

| `Qpack.Error` | Cause |
| --- | --- |
| `notAContainer` | No manifest or wrong magic |
| `unsupportedVersion` | The manifest declares a version other than 1 |
| `missingFile` | A listed path, the layout or an implied layer file is missing |
| `sizeMismatch` | A listed path has a different byte length |
| `layoutMismatch` | Nonpositive counts or stride, overflow in the layer length, empty section list, wrong number of layer flags, negative offset, nonpositive section size, section outside the stride, or a layer length inconsistent with the layout |

The verifier checks the magic and version before file sizes. A truncated
listed layer can fail with `sizeMismatch` before the layout check.
JSON decoding and file I/O can throw their own errors. Structural
verification does not check tensor names, shapes, overlap or alignment.
Model loaders must check the projections and quantization they use.

The three other `Qpack.Error` cases concern writing. `occupiedOutput`
protects an existing checkpoint, `interruptedInstall` prevents a
non-resumable repack over a partial install, and `insufficientSpace`
means the remaining data plus a 1 GiB margin would exceed available space.

Swiftlet reads and writes version 1. For a packed source the streaming
installer checks the version before creating the output directory or
downloading any files beyond the manifest. If the version is unsupported,
upgrade Swiftlet or choose a version 1 container.

Changes to field meanings, required fields, addressing or bit packing that
break a v1 reader need a new version. Different counts and offsets expressed
by the existing fields do not.

[example]: https://huggingface.co/Leonickson/Qwen3.6-35B-A3B-qpack/tree/a7bfb551f3a703a804fd0ab190274b745af7305d
[manifest]: https://huggingface.co/Leonickson/Qwen3.6-35B-A3B-qpack/blob/a7bfb551f3a703a804fd0ab190274b745af7305d/manifest.json
[layout]: https://huggingface.co/Leonickson/Qwen3.6-35B-A3B-qpack/blob/a7bfb551f3a703a804fd0ab190274b745af7305d/packed_experts/layout.json
[qpack]: ../Sources/SwiftletCore/Qpack.swift
