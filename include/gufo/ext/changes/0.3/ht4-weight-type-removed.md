# HT4 weight type removed

The HT4 dense format is no longer part of Gufo; EXL3 replaced it. No
extension uses these declarations, so they are removed within this series.

Removed from `src/formats/gguf/cpp/gguf_reader.hpp`: `GgmlType::kHT4` (65),
its `ToString` case, `IsRowSized` and `RowSizedEncodedBytes`. The GGUF reader
sizes every tensor from its element count again, so files that use the type
are refused. A `switch` over `GgmlType` without a `default` sees one fewer
value.

Migration: files with HT4 tensors need the Goated release that wrote them
(`goated-0.2.20261220`).
