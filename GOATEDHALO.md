# Goated Halo

**Gufo Optimized for AMD, Technical Experimental Design, Halo Build.**

Goated Halo is a fork of [Gufo](https://github.com/gufo-org/gufo) for AMD Strix
Halo (`gfx1151`). It tracks Gufo's `main` closely and adds speed work on top,
with long cached conversations as the main target: a large system prompt,
then turns of new tokens at growing depth. Changes that upstream Gufo might
want go there as pull requests too; this fork carries them all, including
those still in review and those that relax upstream's exactness rules.

## What differs from Gufo

Goated Halo's I4R128 prompt kernels write f16 down outputs, as Gufo's own
routed experts do; greedy replies were identical in every A/B below.
Binaries, options, environment variables and model files are Gufo's; only the
defaults and additions below differ.

### Speed

Measured on Loaf (Strix Halo, 128 GB), Qwen3.8 Flash-Next UD-Q4_K_XL with the
Q8_0 MTP head unless noted; times are first token unless noted.

| Change | Effect | Exact? |
| --- | --- | --- |
| Wide pass scratch kept mapped between prompts | warm 8K turns at 22K–53K depth: −3.7 % prompt time, about −170 ms per turn (giraffe, no drafter, against Gufo's per-width mapping, 2026-12-20) | yes |
| Wide pass scratch mapped at load | first prompt after start −5 % | yes |
| I4R128 experts: 128-token prompt tiles | −2.2 % at 27K | yes |
| I4R128 experts: f16 hand-off between gate/up and down | −1.1 % more on long passes | yes |
| I4R128 experts: deferred recurrent rollback | decode −2.8 to −3.9 % with MTP, −1.5 % without | yes |
| I4R128 experts: verify-batch members staged together | decode −0.7 % with MTP | yes |
| I4R128 experts: prompt down outputs written as coalesced f16 rows | −3.0 to −3.4 % ms per token on deep cached turns, 65K–128K (Qwen4 35B-A3B I4R128) | no |
| I4R128 experts: MoE epilogue left to the next combine (rotated f16 slot rows) | −0.6 to −1.6 % ms per token on prompt passes (Qwen4 35B-A3B I4R128, 58–74K) | no |

### Additions

- **I4R128 routed experts**: a rotated 4-bit expert format (4.125 bits per
  weight) with decode, verify and prompt-pass kernels, for Flash-Next and
  Qwen4 35B-A3B (`src/runtime/quant/i4r_rotation.hpp`, upstream PR
  [#1608](https://github.com/gufo-org/gufo/pull/1608)). Each expert matrix is
  stored as W = diag(sv)·H·M·H·diag(su): random ±1 sign vectors and a
  128-point Hadamard rotation spread outliers before M is quantized to 4 bits
  in 128-value blocks. A file's `rotation.*` metadata names each rotated
  tensor's sign tensors (one record per tensor, both sides, block 128); other
  layers and quants load as in Gufo. As of
  December 2026, a Qwen4 35B-A3B I4R128 file (experts from BF16, the rest from
  UD-Q4_K_XL) matched Q4_K_M within 0.15 % NLL and ran deep cached turns about
  32 % faster.
- **I4R7S experts and expert streaming**: I4R7S stores I4R128's values in
  per-expert slabs, so one aligned read loads an expert
  ([layout](docs/internal/models/qwen3.8-flash-next/I4R7S.md)). When the
  model does not fit the memory available, Flash-Next keeps its I4R7S
  experts in their files and streams them through a device cache sized to
  what the sessions leave, as Gufo does for DeepSeek V4.1, on Gufo's expert
  store: ClassLRU eviction with cycle shift, and router ranks 9
  to 16 of each decode and verify row refreshing their experts' ages. Replies
  are the same as with every expert resident. I4R128 files with `rotation.*`
  metadata also load, resident, repacked into slabs at upload.
- **Draft recency** (`--expert-draft-recency W`, 0 to 1, off by default): the
  store learns which experts each token routes, and at the start of each
  generated pass the experts its tokens usually route look younger to the
  eviction rule (age × (1 − W × P)). Replaying the routing of 13 coding
  sessions, W = 1 cut generated-pass misses by 0.7 % on average; it is not yet
  timed on the engine.
- **DFlash2**: machine costs live in per-model data files, with a user config
  file (`<data>/gufo/machine-costs.json`) for other hardware; Flash-Next picks
  widths by the long-run rate; and the drafter reads the trunk's BF16
  embedding and Q6_K head as stored, with no Q8_0 copies (1,355 MB less on
  the Goated weights). Without MTP, no Q8_0 head copy is kept.
- **Default drafter**: a model file can name its drafter in
  `general.speculative.draft_file`, a file beside it. It drafts when you give
  neither `--speculative` nor a draft file; `--speculative off` turns it off.
  The Goated weights name incoai's DFlash2 drafter.
- **8-bit KV cache by default**: Flash-Next and Qwen4 35B-A3B store
  attention keys and values as 8-bit codes with one f16 scale per 32 values,
  about half the memory of f16 (13.1 instead of 24.6 GB at a million
  Flash-Next tokens). The quantize rule is shared with Strycast's 8-bit cache.
  `--kv-cache f16` keeps full-precision rows.
- **I4R128 quantizer and I4R7S converter**: `tools/i4r128/` writes I4R128
  models from BF16 weights, including the rotation metadata and sign tensors,
  and `to_i4r7s.py` rewrites them as I4R7S ([README](tools/i4r128/README.md)).
- **Checkpoint doubling** (`--checkpoint-doubling N`, default 4): each
  conversation keeps its system prompt's RAM checkpoint (pinned), one per turn
  and the newest reply's, instead of Gufo's grid and retry checkpoints. Turns
  that add 4,096 tokens or fewer share the previous turn's checkpoint, and
  older turn checkpoints thin so the gap between kept ones doubles every `N`:
  at most F(x) = 2^⌊(x−1)/N⌋ + F(x−1) turns back for the x-th, 25 checkpoints
  at 200 turns with `N = 4`. Measured on Flash-Next's T2 run, Gufo kept 99 to
  113 checkpoints (12–14 GiB) at 36 turns; the schedule keeps at most 15
  there (computed, not yet measured).
- **System prompt warm-up**: the server saves the newest system message of
  1,024 tokens or more and prefills it at the next start, so the first
  conversation after a restart finds it cached (`--warm-system-prompt`;
  [cache docs](docs/cache.md#system-prompt-warm-up)).
- Tool calls glued to a closing code fence parse correctly (merged upstream
  as [#1687](https://github.com/gufo-org/gufo/pull/1687)).

## Goated release weights

On this runtime, the recommended weights for Flash-Next are our own release,
[doctorjei/Goated-Qw3.8FN-I4R-HT4](https://huggingface.co/doctorjei/Goated-Qw3.8FN-I4R-HT4):
rotated 4-bit experts in per-expert slabs (I4R7S), a 4-bit trunk (HT4), the
n-gram table in IQ4_NL in its own file (read from disk as needed), and an
optional MTP head. It needs this runtime's 0.2 release or later; stock Gufo and
llama.cpp can't load it, and files from the 0.1 release (I4R128) need
`goated-0.1.20261211`. The model card has the speed and memory numbers.

| File | Needed for |
| --- | --- |
| `Goated-Qw3.8FN-I4R-HT4-0000{1,2}-of-00002.gguf` | Text |
| `Goated-Qw3.8FN-I4R-HT4-ngram-IQ4_NL.gguf` | Text (n-gram table) |
| `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` | DFlash2 drafting (default) |
| `mmproj-BF16.gguf` | Images |
| `MTP/mtp-Goated-Qw3.8FN-I4R-HT4.gguf` | MTP drafting (optional) |

The DFlash2 drafter is incoai's, unchanged, from
[incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF).
Keep all files in one folder; the first shard names the n-gram table and the
drafter, and the runtime finds the other shard and the image projector beside
it.

```sh
hf download doctorjei/Goated-Qw3.8FN-I4R-HT4 --local-dir Goated-Qw3.8FN
cd Goated-Qw3.8FN
gufo serve llm --model Goated-Qw3.8FN-I4R-HT4-00001-of-00002.gguf
```

That drafts with DFlash2. MTP drafting instead: `--speculative mtp
--mtp-model MTP/mtp-Goated-Qw3.8FN-I4R-HT4.gguf`; no drafting:
`--speculative off`.

On a machine with less memory, the experts stream from their files on their
own; `--expert-cache-bytes N` bounds their cache. The stock Q4 GGUF on the
[Flash-Next page](docs/models/qwen3.8-flash-next.md) also runs here.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `--warm-system-prompt` | `auto` | `auto`: save the newest system message of 1,024+ tokens, one file per model, under `--cache-disk` or `~/.cache/gufo`, and prefill it at startup. `FILE`: warm from a fixed file, written only while it is missing. `off`: neither. |
| `--checkpoint-doubling` | `4` (`1` with `--low-memory`) | RAM checkpoints per conversation: the system prompt's, one per turn on the doubling schedule, and the newest reply's. `0` keeps every turn, `-1` only the system prompt's, `gufo` Gufo's own selection. |
| `--low-memory` | off | Spend no extra memory for speed: the wide prompt-pass scratch is mapped per pass and returned after it, as in Gufo. Without it the set stays mapped while 8 GiB of device and host memory stay free. |
| `--kv-cache` | `q8_0` | `f16`: full-precision attention keys and values, as in Gufo, at about twice the memory. |
| `--stream-experts` | when the model does not fit | Stream I4R7S routed experts from their files through a device cache instead of uploading them all. |
| `--expert-cache-bytes` | what the sessions leave | Bounds the streamed expert cache, in bytes; implies `--stream-experts`. |
| `--expert-draft-recency` | `0` | Streamed experts: how much a generated pass's own tokens keep the experts they usually route from eviction, 0 (off) to 1. |

## Upstream

Pull requests from this work to Gufo:
Open: [#2272](https://github.com/gufo-org/gufo/pull/2272) (DFlash2 machine
costs as per-model data files, with a user config file).
Merged: [#2274](https://github.com/gufo-org/gufo/pull/2274) (DFlash2 reads the
trunk's BF16 embedding and Q6_K head),
[#2275](https://github.com/gufo-org/gufo/pull/2275) (no Q8_0 head copy without
MTP),
[#2278](https://github.com/gufo-org/gufo/pull/2278) (the expert store's read
pool in its own file),
[#1655](https://github.com/gufo-org/gufo/pull/1655) (splice lookup),
[#1671](https://github.com/gufo-org/gufo/pull/1671) (n-gram page cache),
[#1672](https://github.com/gufo-org/gufo/pull/1672) (system-message checkpoint),
[#1687](https://github.com/gufo-org/gufo/pull/1687),
[#2225](https://github.com/gufo-org/gufo/pull/2225),
[#2230](https://github.com/gufo-org/gufo/pull/2230) and
[#2247](https://github.com/gufo-org/gufo/pull/2247) (expert-stream store setup,
cycle shift and near-miss recency), and
[#2251](https://github.com/gufo-org/gufo/pull/2251) (routed expert GEMMs in
their own file).

Goated Halo merges Gufo's `main` regularly. Build, run and documentation are
otherwise exactly Gufo's: see the [README](README.md).
