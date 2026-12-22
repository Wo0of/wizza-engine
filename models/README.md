# Models

Create one folder per model here. Keep every GGUF shard for the same model together, with its original filename.

```text
models/
  my-model/
    model.gguf
  another-model/
    model-00001-of-00002.gguf
    model-00002-of-00002.gguf
```

Run `WIZZA.cmd` from the parent folder. Choose **Select model** and then **Start engine**.

Wizza prepares compatible models on first use. Leave the generated `_shared` and `pack` folders in place. Download model weights separately.

[Model downloads and setup](../README.md#models)
