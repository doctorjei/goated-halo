# GGUF extra files

GGUF reader (`src/formats/gguf/cpp/gguf_reader.hpp`): a model's first file can
name further GGUF files beside it whose tensors join the model, for example a
large lookup table kept in its own file so model variants can share one copy.
- `core::kGgufExtraFilesKey` (`split.extra_files`, a string array on the first
  file, or the first shard of a split model): each entry is a file name in the
  model's directory. `GgufReader::OpenFile` opens each one, from whichever shard
  it is given, and adds its tensors and one mapped region after the shards'.
- An extra file must be a one-file GGUF of the same GGUF version and (when
  given) architecture, naming no extra files of its own. A name with a
  directory part, a missing file, a split file, or a tensor the model already
  has makes `OpenFile` fail with an error.

Compatibility: additive. Files without the key open exactly as before, and
readers that locate a tensor's file through `GetMappedRegions()` find extra
files' tensors the same way as a shard's.
