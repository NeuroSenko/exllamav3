from __future__ import annotations
from typing_extensions import override
import os
import torch

from ..model.config import Config, no_default
from ..model.model import Model
from ..constants import PAGE_SIZE
from ..modules.arch_specific.deepseek_v4 import DSV4Embedding, DSV4Block, DSV4Head


class DeepSeekV4Config(Config):
    arch_string = "DeepseekV4ForCausalLM"

    def __init__(self, directory: str, **kwargs):
        super().__init__(directory, {"text": DeepSeekV4Model}, **kwargs)

        self.hidden_size = self.read_cfg(int, "hidden_size", no_default)
        self.num_hidden_layers = self.read_cfg(int, "num_hidden_layers", no_default)
        self.rms_norm_eps = self.read_cfg(float, "rms_norm_eps", no_default)
        self.tie_word_embeddings = self.read_cfg(bool, "tie_word_embeddings", False)

        # Attention. Key and value are the same 512-dim latent, shared by all query heads,
        # so this is MQA (num_key_value_heads == 1), not MLA with a KV up-projection.
        self.num_q_heads = self.read_cfg(int, "num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, "num_key_value_heads", 1)
        assert self.num_kv_heads == 1, "DeepSeek-V4 attention has a single shared KV head"
        self.head_dim = self.read_cfg(int, "head_dim", no_default)
        self.qk_rope_head_dim = self.read_cfg(int, "qk_rope_head_dim", no_default)
        self.q_lora_rank = self.read_cfg(int, "q_lora_rank", no_default)
        self.o_lora_rank = self.read_cfg(int, "o_lora_rank", no_default)
        self.o_groups = self.read_cfg(int, "o_groups", no_default)
        self.sliding_window = self.read_cfg(int, "sliding_window", no_default)

        # Per-layer KV compression: 0 = window only, 4 = CSA (compressor + indexer),
        # 128 = HCA (compressor only). The list carries one extra entry for the MTP block.
        self.compress_ratios = self.read_cfg(list, "compress_ratios", no_default)
        assert len(self.compress_ratios) >= self.num_hidden_layers
        assert set(self.compress_ratios) <= {0, 4, 128}, \
            f"unexpected compress_ratios: {sorted(set(self.compress_ratios))}"
        self.compress_rope_theta = self.read_cfg(float, "compress_rope_theta", no_default)

        # Indexer (CSA layers only)
        self.index_n_heads = self.read_cfg(int, "index_n_heads", no_default)
        self.index_head_dim = self.read_cfg(int, "index_head_dim", no_default)
        self.index_topk = self.read_cfg(int, "index_topk", no_default)

        # MoE
        self.num_experts = self.read_cfg(int, "n_routed_experts", no_default)
        self.num_experts_per_tok = self.read_cfg(int, "num_experts_per_tok", no_default)
        self.num_shared_experts = self.read_cfg(int, "n_shared_experts", 1)
        assert self.num_shared_experts == 1
        self.moe_intermediate_size = self.read_cfg(int, "moe_intermediate_size", no_default)
        self.scoring_func = self.read_cfg(str, "scoring_func", "sqrtsoftplus")
        self.routed_scaling_factor = self.read_cfg(float, "routed_scaling_factor", 1.0)
        self.swiglu_limit = self.read_cfg(float, "swiglu_limit", 0.0)
        self.num_hash_layers = self.read_cfg(int, "num_hash_layers", 0)

        # mHC
        self.hc_mult = self.read_cfg(int, "hc_mult", no_default)
        self.hc_sinkhorn_iters = self.read_cfg(int, "hc_sinkhorn_iters", no_default)
        self.hc_eps = self.read_cfg(float, "hc_eps", 1e-6)

        # RoPE. The reference builds frequencies directly, so we keep the raw YaRN parameters
        # rather than going through RopeSettings: window-only layers disable YaRN entirely and
        # compressed layers use a different base (compress_rope_theta).
        self.rope_theta = self.read_cfg(float, "rope_theta", no_default)
        rs = self.read_cfg(dict, "rope_scaling", None) or {}
        self.rope_factor = float(rs.get("factor", 1.0))
        self.rope_original_max_position = int(rs.get("original_max_position_embeddings", 0))
        self.rope_beta_fast = int(rs.get("beta_fast", 32))
        self.rope_beta_slow = int(rs.get("beta_slow", 1))

        # Cache extent; overridden by the caller when allocating
        self.max_seq_len = self.max_position_embeddings

    @override
    def get_tensor_name_fixes(self):
        # DeepSeek names its block scales "<key>.scale", but exl3 reserves that suffix for a legacy
        # EXL3 field and asserts on it when reloading a quantized module. Rename on read.
        return {".scale": ".dsv4_scale"}

    @override
    def default_max_position_embeddings(self):
        return 65536


class DeepSeekV4Model(Model):
    config_class = DeepSeekV4Config

    def __init__(self, config: DeepSeekV4Config, **kwargs):
        super().__init__(config, **kwargs)

        # The windowed + compressed attention keeps its running state (sliding-window ring,
        # compressor kv/score state, carried window) inside the modules rather than in the paged
        # KV cache, and rebuilds it by replaying the prompt from position 0. Prefix reuse would let
        # the generator skip that replay for cached pages, leaving the compressor state empty, so it
        # must be disabled: every request re-prefills its whole prompt (in page-aligned chunks, which
        # the attention handles). The compressed cache is tiny, so this costs little.
        # DSV4_PAGED: the compressed state lives in the paged store (per physical page), so the
        # generator's native token-id-hashed prefix reuse works directly -- full pages are shared by
        # ref-count and the DSV4 forward reconstructs state from them. Native reuse must stay
        # page-aligned (the compressor only restarts on a block/page boundary), so the token-level
        # partial-page copy is blocked via dsv4_page_aligned_reuse. The custom append-only reuse is
        # then redundant. When not paged, keep the old contiguous path (no_kv_reuse + dsv4_reuse).
        paged = os.environ.get("DSV4_PAGED", "0") == "1"
        self.caps["no_kv_reuse"] = not paged
        self.caps["dsv4_page_aligned_reuse"] = paged

        # Append-only prefix reuse (dsv4_reuse cap): the running state IS restorable to a page
        # boundary of the *resident* sequence -- the compressed block caches are append-only, so a
        # prefix stays valid, and reuse_checkpoint/restore snapshot the small rolling window +
        # accumulators. When a new request extends the resident sequence, the generator skips the
        # shared prefix's prefill and continues from the checkpoint, instead of replaying it. Only
        # the single-sequence, append-only case is handled; anything else falls back to full prefill.
        self.caps["dsv4_reuse"] = (not paged) and os.environ.get("DSV4_REUSE", "1") != "0"
        self._dsv4_ckpt_hashes = None    # resident sequence's page-hash prefix at the checkpoint
        self._dsv4_ckpt_pos = 0          # page-aligned position of the latest checkpoint

        self.modules += [DSV4Embedding(config, "embed")]
        self.first_block_idx = len(self.modules)

        self.modules += [
            DSV4Block(config, f"layers.{idx}", idx)
            for idx in range(config.num_hidden_layers)
        ]

        self.last_kv_module_idx = len(self.modules) - 1
        self.modules += [DSV4Head(config, "head")]
        self.logit_layer_idx = len(self.modules) - 1

        self.calibration_all_experts = True

    def alloc_cache(self, max_bsz: int, max_seq: int, device = None, dtype = torch.half):
        """Stage-2 cache: contiguous per-sequence buffers owned by each attention module.
        Paged allocation and prefix reuse come later.

        With a layer split the blocks sit on different devices, so each cache must be allocated on
        the device of its own attention module; `device` only overrides that for single-GPU runs.
        """
        self.config.max_seq_len = max_seq
        for m in self.modules:
            if isinstance(m, DSV4Block):
                dev = device or m.attn.device
                assert dev is not None, "load the model before allocating the cache"
                m.attn.alloc_cache(max_bsz, max_seq, dev, dtype)

    # --- Append-only prefix reuse (driven from Job.prefill) -------------------------------------

    def _dsv4_attn_layers(self):
        return [m.attn for m in self.modules if isinstance(m, DSV4Block)]

    def dsv4_reset_reuse(self):
        """Forget the resident checkpoint (a cold prefill is about to overwrite the module state)."""
        self._dsv4_ckpt_hashes = None
        self._dsv4_ckpt_pos = 0

    def dsv4_checkpoint(self, page_hashes: list, pos: int):
        """At a page boundary during prefill, snapshot every layer's continuation state and record
        the resident sequence's page-hash prefix so a later request can be matched against it."""
        for a in self._dsv4_attn_layers():
            a.reuse_checkpoint()
        self._dsv4_ckpt_hashes = list(page_hashes[:pos // PAGE_SIZE])
        self._dsv4_ckpt_pos = pos

    def dsv4_restore(self):
        """Roll every layer back to the last checkpoint before continuing prefill from it."""
        for a in self._dsv4_attn_layers():
            a.reuse_restore()

    def dsv4_reuse_tokens(self, page_hashes: list) -> int:
        """Longest common page-prefix between a new prompt and the resident sequence, capped at the
        checkpoint position. Returns a page-aligned token count that is safe to skip (the module
        state is restorable to exactly there). 0 if nothing is reusable."""
        res = self._dsv4_ckpt_hashes
        if not res or not page_hashes:
            return 0
        limit = min(len(res), len(page_hashes), self._dsv4_ckpt_pos // PAGE_SIZE)
        n = 0
        while n < limit and res[n] == page_hashes[n]:
            n += 1
        return n * PAGE_SIZE

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        # Hash-routed MoE layers select experts by token id, so input_ids must reach them.
        params["input_ids"] = input_ids

        # Driven by the generator, position comes as cache_seqlens (per-sequence past length); driven
        # directly (generate.py), start_pos is set by the caller. The single-sequence path only:
        # every row must share one position, since the attention carries a scalar start_pos.
        cs = params.get("cache_seqlens")
        if cs is not None:
            cs = cs.reshape(-1)
            assert int(cs.min()) == int(cs.max()), \
                "DeepSeek-V4 generator path is single-sequence only (bsz=1); ragged batch not supported"
            params["start_pos"] = int(cs[0].item())
        else:
            params.setdefault("start_pos", 0)
        return input_ids
