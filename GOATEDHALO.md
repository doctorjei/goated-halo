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
| I4R128 experts: f16 hand-off between gate/up and down | −1.1 % more on long passes | within one f16 rounding |
| I4R128 experts: deferred recurrent rollback | decode −2.8 to −3.9 % with MTP, −1.5 % without | yes |
| I4R128 experts: verify-batch members staged together | decode −0.7 % with MTP | yes |
| Indexer shortlist above 262K context | warm turns −6 % at 300K, −17 % at 500–700K, −30 % at 900K+ (Qwen4 35B-A3B) | no (`GUFO_INDEXER_SHORTLIST=0`) |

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
- **I4R128 quantizer**: `tools/i4r128/` writes I4R128 models from BF16
  weights, including the rotation metadata and sign tensors
  ([README](tools/i4r128/README.md)).
- **Indexer shortlist** (long contexts): the sparse-attention indexer scores
  every 4-token block of the context for each new token, so its cost grows
  with depth (about a quarter of GPU time at 860K). Above 262K tokens the
  shortlist first scores 32-token super-blocks by their mean key and runs the
  exact block scoring only inside the best 128K tokens of them. As of
  December 2026 on Qwen4 35B-A3B: warm turns from 48K to 993K took 15.9 %
  less prompt time in total (−30 % at 900K+, unchanged below 262K), with
  matched-token NLL within ±0.07 % of exact at 800K.
- **System prompt warm-up**: the server saves the newest system message of
  1,024 tokens or more and prefills it at the next start, so the first
  conversation after a restart finds it cached (`--warm-system-prompt`;
  [cache docs](docs/cache.md#system-prompt-warm-up)).
- Tool calls glued to a closing code fence parse correctly (merged upstream
  as [#1687](https://github.com/gufo-org/gufo/pull/1687)).

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `GUFO_INDEXER_SHORTLIST` | `32768` | Blocks (4 tokens each) the long-context indexer shortlist keeps. Above twice that context (262K tokens by default), prompt passes rank 32-token super-blocks by their mean key and score only the best ones exactly; below it, selection is exact. `0` keeps exact selection at every length. |
| `GUFO_PRECISION` | `fp16` | `exact`: Gufo's exact kernels for the indexer, the gated delta rule and the draft head's prompt pass. `fp16`: the faster kernels, which differ within tolerance. |
| `--warm-system-prompt` | `auto` | `auto`: save the newest system message of 1,024+ tokens, one file per model, under `--cache-disk` or `~/.cache/gufo`, and prefill it at startup. `FILE`: warm from a fixed file, written only while it is missing. `off`: neither. |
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
