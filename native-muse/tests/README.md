# Native graph regression test

Use a CUDA build with the same pinned ggml API for both workers. Run the harness outside either worker folder to allow DLL selection. The test writes temporary FP32 outputs in the system temporary directory.

Example from Wizza root in an x64 Developer Command Prompt, where WORK contains the unpacked src and build directories.

```bat
cl /nologo /O2 /EHsc /std:c++17 /MD /I"%WORK%\src\ggml\include" native-muse\tests\dense_graph.cpp "%WORK%\build\ggml\src\ggml-base.lib" "%WORK%\build\ggml\src\ggml-cuda\ggml-cuda.lib" /Fe:"%WORK%\dense_graph.exe"
python -B native-muse\tests\check_graph.py "%WORK%\dense_graph.exe" models\muse-glimmer-1.5-30b\Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf bin\muse-sm89-fast bin\muse-dense-sm89
```

The comparison covers gate, down, attention key and attention query projections from block 6. Widths are 1 through 9, 12, 16, 32, 64, 127 and 128. Each graph uses generated activations with a fixed seed. Readback is checked against source GGUF bytes at width 1. The test requires all 60 packed matrices to be tagged, all original matrices to remain untagged and the complete output hashes to match. It checks these shapes and paths only.
