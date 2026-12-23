# Wizza Auto Pack on RTX

Use WIZZA.cmd and select the first GGUF shard. Keep all original shards together.
Focus uses the matching built-in DFlash2 bundle if the tokenizer, model geometry and draft agree.
The direct Qwen4 and standard Flash Next executables retain priority for already supported layouts.
The side executables handle additional formats. Build both on Windows with
`native-v2\build.cmd allbits` from the engine root. Compilation requires the VS 2022 C++ tools, Ninja, CMake and CUDA with SM 120 support.

| Model | Native trunk | Expert shape | Per-head PLE width |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | 40 or 40 + NextN | 2048 x 512, 256 experts | 128 |
| Qwen3.8 Flash Next | 48 | 2560 x 640, 512 experts | 160 |

The loader checks the tensor directory and the actual executable's expert support for every distinct layer layout.
It does not infer support from a model name such as IQ4_XS, Q4_K_M, GSQ or RCO.
The CUDA build targets SM 75, 86, 89 and 120. GPU memory requirements still depend on the model and context.
A compiled architecture is not a physical GPU performance test.

## Layouts

- Standard gate/up types available for ordered mixtures include Q1_0, Q2_0, Q4_0/1, Q5_0/1, Q8_0, Q2_K through Q6_K, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS and MXFP4.
- Fourteen original mixed IDs keep their single-launch kernels. Additional pairs use two CUDA launches over one quantized activation. Each role reads its own row stride.
- Same-format gate/up may also use NVFP4 or supported trellis types. Mixed gate/up plus NVFP4 scales, separate scale tensors and mixed Hadamard rotations require distinct handling. Avoid treating an unsupported combination as a successful HyperCore run.
- Row width must be divisible by the quant block size. A Flash Next down row has 640 elements and cannot contain complete 256-element K blocks. The gate and up rows can.
- Direct PLE access includes Q4_0/1, IQ4_NL, Q5_0/1, Q8_0, BF16, F16, F32, MXFP4, raw F8_E4M3 and tagged FP8/NVFP4 tables. Qwen4 also supports raw Q1_0, Q2_0 and NVFP4 rows.
- A supported automatic route maps the original GGUF for experts, PLE and eligible projections. It retains a dense cache, tokenizer and indices. Existing user sidecars are left intact. A fused Qwen4 trunk needs all trunk projections in shard one. Unsupported layouts can route to Universal GGUF, which is outside the native performance results.

## Verification

Build and run check_mixed_cuda and check_expert_cuda for each geometry. The former checks CPU/CUDA offsets, direct PLE rows and representative numeric kernels. The latter launches each supported homogeneous group and checks finite outputs, plus 11 independent MMVQ comparisons. A layout check alone says nothing about answer accuracy. Test real GGUF files separately and compare full replies, stop reasons, output lengths, decode speed and completion time.
