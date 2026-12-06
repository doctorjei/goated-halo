# System prompt token file

`--warm-system-prompt` saves the system block of a chat prompt as token ids,
little-endian:

| Bytes | Content |
| --- | --- |
| 0-7 | `GUFOWSP1` |
| 8-11 | token count `n` (u32) |
| 12 on | `n` token ids (u32 each) |

A file of any other size is ignored. The automatic file is
`<--cache-disk or ~/.cache/gufo>/warm-system/<FNV-1a 64 of the model id>.tokens`.
Requests with `cache_persist: false` are never saved.
