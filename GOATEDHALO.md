# Goated Halo

**Gufo Optimized for AMD, Technical Experimental Design, Halo Build.**

Goated Halo is a fork of [Gufo](https://github.com/gufo-org/gufo) for AMD Strix
Halo (`gfx1151`). It tracks Gufo's `main` closely and adds speed work on top,
with long cached conversations as the main target: a large system prompt,
then turns of new tokens at growing depth. Changes that upstream Gufo might
want go there as pull requests too; this fork carries them all, including
those still in review and those that relax upstream's exactness rules.

## What differs from Gufo

**Fast by default.** Gufo keeps several computations bit-exact: the same bytes
however a prompt is split into passes, and exact F32 indexer scores. Goated Halo
uses faster kernels whose results differ within tolerance (greedy replies were
identical in every A/B below). `GUFO_PRECISION=exact` brings back Gufo's exact
kernels for all of them.

Everything else here gives the same results as Gufo. Binaries, options,
environment variables and model files are Gufo's; only the defaults above and
the additions below differ.

### Speed

Measured on Loaf (Strix Halo, 128 GB), Qwen3.8 Flash-Next UD-Q4_K_XL with the
Q8_0 MTP head unless noted; times are first token unless noted.

| Change | Effect | Exact? |
| --- | --- | --- |
| Indexer block scoring on the matrix cores, prompt passes | first token −3 % at 65K to −8 % at 225K deep cached turns | no (`GUFO_PRECISION=exact`) |
| Chunked gated delta rule for prompt passes | about 1–2 % more on top of the indexer change | no (`GUFO_PRECISION=exact`) |
| Draft head's prompt pass on the wide routes | about −1 % on long cached turns | no (`GUFO_PRECISION=exact`) |
| Wide pass scratch kept mapped between prompts | −6.5 to −7.5 % on turns at 92K–105K depth; up to −5 to −9 % on warm 8K prompts | yes |
| Wide pass scratch mapped at load | first prompt after start −5 % | yes |
| Prompt lookup splices the next list entry into copied lines | tool-call turns −27 to −42 % ms per token | yes |
| N-gram table read through the OS page cache | −1.0 % at 7K, −1.8 % at 27K | yes |
| Checkpoint at the end of a long system message | later conversations sharing it: first token 6.5× sooner | yes |
| I4R128 experts: 128-token prompt tiles | −2.2 % at 27K | yes |
| I4R128 experts: f16 hand-off between gate/up and down | −1.1 % more on long passes | yes |
| I4R128 experts: deferred recurrent rollback | decode −2.8 to −3.9 % with MTP, −1.5 % without | yes |
| I4R128 experts: verify-batch members staged together | decode −0.7 % with MTP | yes |
| I4R128 experts: prompt down outputs written as coalesced f16 rows | −3.0 to −3.4 % ms per token on deep cached turns, 65K–128K (Qwen4 35B-A3B I4R128) | no (`GUFO_PRECISION=exact`) |
| I4R128 experts: MoE epilogue left to the next combine (rotated f16 slot rows) | −0.6 to −1.6 % ms per token on prompt passes (Qwen4 35B-A3B I4R128, 58–74K) | no (`GUFO_PRECISION=exact`) |

Together on deep cached turns, the indexer, chunked delta rule and scratch
changes give −3.7 % at 65K growing to −10 % at 225K against Gufo's exact
kernels.

### Additions

- **I4R128 routed experts**: a rotated 4-bit expert format (4.125 bits per
  weight) with decode, verify and prompt-pass kernels, for Flash-Next and
  Qwen4 35B-A3B (`src/runtime/quant/i4r_rotation.hpp`, upstream PR
  [#1608](https://github.com/gufo-org/gufo/pull/1608)). Each expert matrix is
  stored as W = diag(sv)·H·M·H·diag(su): random ±1 sign vectors and a
  128-point Hadamard rotation spread outliers before M is quantized to 4 bits
  in 128-value blocks. A file loads I4R128 experts only when it carries the
  metadata `qwen4exp.experts.rotation = hadamard128` and each converted layer
  has its five sign tensors (`blk.N.ffn_experts_rot.su`,
  `ffn_gate_exps_rot.sv`, `ffn_up_exps_rot.sv`, `ffn_down_exps_rot.su`,
  `ffn_down_exps_rot.sv`); other layers and quants load as in Gufo. As of
  December 2026, a Qwen4 35B-A3B I4R128 file (experts from BF16, the rest from
  UD-Q4_K_XL) matched Q4_K_M within 0.15 % NLL and ran deep cached turns about
  32 % faster.
- **8-bit KV cache by default**: Flash-Next and Qwen4 35B-A3B store
  attention keys and values as 8-bit codes with one f16 scale per 32 values,
  about half the memory of f16 (13.1 instead of 24.6 GB at a million
  Flash-Next tokens). The quantize rule is shared with Strycast's 8-bit cache.
  `--kv-cache f16` keeps full-precision rows.
- **I4R128 quantizer**: `tools/i4r128/` writes I4R128 models from BF16
  weights, including the rotation metadata and sign tensors
  ([README](tools/i4r128/README.md)).
- **System prompt warm-up**: the server saves the newest system message of
  1,024 tokens or more and prefills it at the next start, so the first
  conversation after a restart finds it cached (`--warm-system-prompt`;
  [cache docs](docs/cache.md#system-prompt-warm-up)).
- Tool calls glued to a closing code fence parse correctly (merged upstream
  as [#1687](https://github.com/gufo-org/gufo/pull/1687)).

## Goated release weights

On this runtime, the recommended weights for Flash-Next are our own release,
[doctorjei/Goated-Qw3.8FN-I4R-HT4](https://huggingface.co/doctorjei/Goated-Qw3.8FN-I4R-HT4):
rotated 4-bit experts (I4R128), a 4-bit trunk (HT4), the n-gram table in IQ4_NL
in its own file (read from disk as needed), and a matching MTP head. It needs
this runtime, tag `goated-0.1.20261211` or later; stock Gufo and llama.cpp can't
load it. The model card has the speed and memory numbers.

| File | Needed for |
| --- | --- |
| `Goated-Qw3.8FN-I4R-HT4-0000{1..4}-of-00004.gguf` | Text |
| `Goated-Qw3.8FN-I4R-HT4-ngram-IQ4_NL.gguf` | Text (n-gram table) |
| `mmproj-BF16.gguf` | Images |
| `MTP/mtp-Goated-Qw3.8FN-I4R-HT4.gguf` | MTP (optional, recommended) |

Keep all files in one folder; the first shard names the n-gram table, and the
runtime finds the other shards and the image projector beside it.

```sh
hf download doctorjei/Goated-Qw3.8FN-I4R-HT4 --local-dir Goated-Qw3.8FN
cd Goated-Qw3.8FN
gufo serve llm --model Goated-Qw3.8FN-I4R-HT4-00001-of-00004.gguf \
  --speculative mtp --mtp-model MTP/mtp-Goated-Qw3.8FN-I4R-HT4.gguf
```

Use MTP drafting with these weights; DFlash2 has not been measured with them.
The stock Q4 GGUF in the [Flash-Next page](docs/models/qwen3.8-flash-next.md)
also runs here.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `GUFO_PRECISION` | `fp16` | `exact`: Gufo's exact kernels for the indexer, the gated delta rule, the draft head's prompt pass and the I4R128 prompt down outputs and epilogue. `fp16`: the faster kernels, which differ within tolerance. |
| `--warm-system-prompt` | `auto` | `auto`: save the newest system message of 1,024+ tokens, one file per model, under `--cache-disk` or `~/.cache/gufo`, and prefill it at startup. `FILE`: warm from a fixed file, written only while it is missing. `off`: neither. |
| `--kv-cache` | `q8_0` | `f16`: full-precision attention keys and values, as in Gufo, at about twice the memory. |
| `GUFO_WIDE_KEEP_GIB` | `8` | Minimum free memory (GiB, device and host, above Gufo's floor) for keeping the wide pass scratch mapped between prompts; `0` keeps it down to the floor, a value above installed memory never keeps it. Gufo's own memory mapping takes it back first when it runs short. |

## Upstream

Pull requests from this work to Gufo:
[#1608](https://github.com/gufo-org/gufo/pull/1608) (I4R128 experts),
[#1655](https://github.com/gufo-org/gufo/pull/1655) (splice lookup),
[#1671](https://github.com/gufo-org/gufo/pull/1671) (n-gram page cache),
[#1672](https://github.com/gufo-org/gufo/pull/1672) (system-message checkpoint);
[#1687](https://github.com/gufo-org/gufo/pull/1687) is merged.

Goated Halo merges Gufo's `main` regularly. Build, run and documentation are
otherwise exactly Gufo's: see the [README](README.md).
