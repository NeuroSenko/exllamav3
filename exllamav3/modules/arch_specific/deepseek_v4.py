from __future__ import annotations
from typing_extensions import override
import math
import os
import torch
import torch.nn.functional as F

from ..module import Module
from ..linear import Linear
from ..multilinear import MultiLinear
from ...ext import exllamav3_ext as ext
from ...constants import PAGE_SIZE
from ..block_sparse_mlp import BlockSparseMLP
from ..mlp import GatedMLP
from ...cache.cache import CacheLayer
from ...util.rope import RopeStyle

"""
DeepSeek-V4 building blocks.

Three mechanisms have no analogue elsewhere in exllamav3:

  mHC (manifold-constrained hyper-connections)
      The residual stream is hc_mult (=4) parallel copies of the hidden state. Every sublayer
      folds them to one vector (pre), runs, then unfolds back (post) and re-mixes the residual
      with a doubly-stochastic matrix produced by Sinkhorn iterations. Carried through the module
      pipeline flattened as [b, s, hc_mult * hidden_size].

  Hybrid attention (SWA + CSA + HCA)
      Every layer attends to a 128-token sliding window of raw KV. Layers with compress_ratio 4
      additionally compress KV 4:1 (overlapping windows) and use an indexer to pick the top-k
      compressed blocks (CSA). Layers with ratio 128 compress 128:1 and attend to all compressed
      blocks (HCA). Layers with ratio 0 are window-only. One gather-based attention call covers
      the window and the compressed blocks together.

  Hash routing
      The first num_hash_layers MoE layers pick experts by token id through a frozen lookup table
      instead of by hidden state, so input_ids must reach the MoE forward.

The residual stream is carried in **bf16**, not fp16. It accumulates across all 43 layers and
reaches |x| ~ 6.9e4 by layer 40, which exceeds fp16's maximum (65504): the next hc_post overflows
to Inf, attention turns that into NaN, and quantization fails on a non-positive-definite Hessian.
bf16 is needed for its exponent range, not its precision (fp16's mantissa is in fact longer).
Only the *normed* sublayer inputs (|x| < ~30) are cast down to fp16 for the quantized Linear path.

Attention and MoE are driven by plain torch here — a gather-based sparse attention and a python
loop over experts. Correct, but slow; dedicated kernels and a paged cache are the next step.
"""


class CacheLayer_DSV4(CacheLayer):
    """DeepSeek-V4's KV state does not fit exllamav3's paged flash-attention cache: every layer keeps
    a sliding window of raw KV, compressed KV blocks, and a running compressor state, all indexed by
    absolute position and consumed by a gather-based sparse attention -- not a flash kernel over
    (k_cache, v_cache) pages. So this layer presents no K/V through get_kv/update_kv; those are inert.

    It exists to (a) satisfy the Cache/Generator attachment contract so the model is drivable by the
    generator at all, and (b) own the allocation lifetime of the attention's own per-sequence buffers,
    sized to max_num_tokens. This is the bsz=1 path: one sequence's worth of contiguous state, indexed
    directly by the generator's cache_seqlens (which for a single fresh sequence equals the absolute
    position, so the page-indexed block_table is not needed). Continuous batching and prefix reuse --
    which would require paging the compressor's running state per sequence -- are not done here.
    """

    def __init__(self, config, attention, cache_id, max_num_tokens, **kwargs):
        super().__init__(config, attention, cache_id, max_num_tokens)
        self.attention = attention
        self.device = None

    @override
    def alloc(self, device: torch.device):
        self.device = device
        # Contiguous per-forward working buffers (attention math runs on these), plus the paged
        # persistent store (dim-0 = physical page) that survives across requests and is shared /
        # evicted by the pagetable. Phase 1 wires the paged store; the forward gather/scatter and
        # native reuse land in later phases.
        self.attention.alloc_cache(1, self.max_num_tokens, device)
        if os.environ.get("DSV4_PAGED", "0") == "1":     # native paging (opt-in until validated)
            self.attention.alloc_paged(self.max_num_tokens // PAGE_SIZE, device)

    @override
    def free(self):
        self.device = None
        self.attention.kv_cache = None
        self.attention.freqs_cis = None
        for a in ("pg_raw", "pg_blk", "pg_acc_kv", "pg_acc_sc", "pg_iblk", "pg_iacc_kv", "pg_iacc_sc"):
            setattr(self.attention, a, None)

    @override
    def get_kv(self, cache_seqlens, block_table, sliding_window: int = -1) -> tuple:
        return None, None       # the sparse attention reads its own buffers, not a paged K/V pool

    @override
    def get_kv_alloc_placeholder(self):
        return None

    @override
    def update_kv(self, cache_seqlens, block_table, k, v, length):
        pass

    @override
    def update_kv_direct(self, cache_seqlens, block_table, k, v, length):
        pass                    # the DSV4 forward scatters to pages itself (later phase)

    @override
    def copy_page(self, source, from_page: int, to_page: int, num_tokens: int):
        # Relocate one page of DSV4 state (used by the pagetable for prefix reuse). Raw KV is per
        # token; compressed blocks are ratio-reduced; accumulator snapshots are per-page boundary.
        sa, da = source.attention, self.attention
        r = da.ratio
        da.pg_raw[to_page, :num_tokens].copy_(sa.pg_raw[from_page, :num_tokens], non_blocking = True)
        if r:
            nb = num_tokens // r
            da.pg_blk[to_page, :nb].copy_(sa.pg_blk[from_page, :nb], non_blocking = True)
            if da.compressor.coff > 1:      # non-overlap compressors keep no per-page accumulator
                da.pg_acc_kv[to_page].copy_(sa.pg_acc_kv[from_page], non_blocking = True)
                da.pg_acc_sc[to_page].copy_(sa.pg_acc_sc[from_page], non_blocking = True)
        if da.indexer is not None:
            nb = num_tokens // r
            da.pg_iblk[to_page, :nb].copy_(sa.pg_iblk[from_page, :nb], non_blocking = True)
            da.pg_iacc_kv[to_page].copy_(sa.pg_iacc_kv[from_page], non_blocking = True)
            da.pg_iacc_sc[to_page].copy_(sa.pg_iacc_sc[from_page], non_blocking = True)

    @override
    def get_tensors(self):
        a = self.attention
        names = ("pg_raw", "pg_blk", "pg_acc_kv", "pg_acc_sc", "pg_iblk", "pg_iacc_kv", "pg_iacc_sc")
        return [t for t in (getattr(a, n, None) for n in names) if t is not None]

    @override
    def storage_size(self):
        return sum(t.numel() * t.element_size() for t in self.get_tensors())

    @override
    def overhead_size(self):
        return 0

    @override
    def tp_export(self, plan):
        return {"cls": CacheLayer_DSV4,
                "args": {"cache_id": self.cache_id, "max_num_tokens": self.max_num_tokens}}


# ---------------------------------------------------------------------------------------------
# RoPE (reference-compatible: complex rotation over the last qk_rope_head_dim dims)
# ---------------------------------------------------------------------------------------------

def precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: int,
    beta_slow: int,
    device: torch.device,
) -> torch.Tensor:
    """YaRN-scaled rotary frequencies. original_seq_len == 0 disables YaRN."""

    def correction_dim(num_rotations):
        return dim * math.log(original_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype = torch.float32, device = device) / dim))
    if original_seq_len > 0:
        low = max(math.floor(correction_dim(beta_fast)), 0)
        high = min(math.ceil(correction_dim(beta_slow)), dim - 1)
        if low == high:
            high += 0.001
        ramp = ((torch.arange(dim // 2, dtype = torch.float32, device = device) - low) / (high - low)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = torch.arange(seqlen, dtype = torch.float32, device = device)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """In-place rotation of x[..., :] by freqs_cis. inverse=True de-rotates (used on attn output)."""
    y = x
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if xc.ndim == 3:
        freqs_cis = freqs_cis.view(1, xc.size(1), xc.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    y.copy_(torch.view_as_real(xc * freqs_cis).flatten(-2))
    return y


_had_cache: dict = {}


def _hadamard_matrix(n: int, device) -> torch.Tensor:
    """Sylvester-order Hadamard matrix, built once per size/device."""
    key = (n, str(device))
    h = _had_cache.get(key)
    if h is None:
        h = torch.ones(1, 1, dtype = torch.float32, device = device)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _had_cache[key] = h
    return h


def hadamard_transform(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Walsh-Hadamard transform, Sylvester (natural) order. Matches fast_hadamard_transform.

    The transform is linear and the size is fixed (the indexer head dim, 128), so it runs as a
    single matmul against a cached matrix. The recursive butterfly is ~14 kernel launches on a
    one-token tensor, which is pure overhead at decode.
    """
    n = x.shape[-1]
    assert n & (n - 1) == 0, f"Hadamard size must be a power of two, got {n}"
    h = _hadamard_matrix(n, x.device)
    return (x.float().reshape(-1, n) @ h * scale).reshape(x.shape).to(x.dtype)


# ---------------------------------------------------------------------------------------------
# Fake quantization (QAT was performed with these in the loop, so inference must keep them)
# ---------------------------------------------------------------------------------------------

FP8_MAX = 448.0
FP4_MAX = 6.0
E2M1_LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


_e2m1_cache: dict = {}


def _e2m1_tables(device):
    """e2m1 magnitudes and the midpoints between them, built once per device."""
    t = _e2m1_cache.get(str(device))
    if t is None:
        levels = torch.tensor(E2M1_LEVELS, dtype = torch.float32, device = device)
        t = (levels, (levels[:-1] + levels[1:]) / 2)
        _e2m1_cache[str(device)] = t
    return t


def _pow2_scale(amax: torch.Tensor, max_inv: float) -> torch.Tensor:
    """2^ceil(log2(amax * max_inv)), matching the reference's IEEE754 bit trick."""
    v = (amax * max_inv).float()
    bits = v.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127
    return torch.exp2((exp + ((bits & ((1 << 23) - 1)) != 0).to(torch.int32)).float())


def _fq8(x: torch.Tensor, block: int) -> torch.Tensor:
    n = x.size(-1)
    z = x.float().unflatten(-1, (n // block, block))
    s = _pow2_scale(z.abs().amax(-1, keepdim = True).clamp(min = 1e-4), 1.0 / FP8_MAX)
    q = (z / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    return (q * s).flatten(-2).to(x.dtype)


def fake_quant_fp8(x: torch.Tensor, block: int = 64) -> torch.Tensor:
    """Block-wise fp8 quant+dequant with ue8m0 scales, in place.

    Not compiled: Triton has no e4m3 on Ampere, and a layer split puts some layers on 3090s.
    """
    assert x.size(-1) % block == 0
    x.copy_(_fq8(x, block))
    return x


def _fq4(x: torch.Tensor, block: int, levels: torch.Tensor, mid: torch.Tensor) -> torch.Tensor:
    n = x.size(-1)
    z = x.float().unflatten(-1, (n // block, block))
    s = _pow2_scale(z.abs().amax(-1, keepdim = True).clamp(min = 6 * 2.0 ** -126), 1.0 / FP4_MAX)
    v = z / s
    a = v.abs().clamp(max = FP4_MAX)
    idx = torch.bucketize(a, mid, right = True)
    lo = (idx - 1).clamp(min = 0)
    # Round half to even. A tie is exactly "a sits on the midpoint below it", so it is one gather
    # and one compare — not a [..., 7] broadcast against every midpoint.
    tie = (idx > 0) & (a == mid[lo])
    idx = torch.where(tie & (idx % 2 != 0), lo, idx)
    return (torch.sign(v) * levels[idx] * s).flatten(-2).to(x.dtype)


def fake_quant_fp4(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Block-wise e2m1 quant+dequant with power-of-two scales, in place."""
    assert x.size(-1) % block == 0
    levels, mid = _e2m1_tables(x.device)
    x.copy_(_fq4(x, block, levels, mid))
    return x


# ---------------------------------------------------------------------------------------------
# Sparse attention: gather top-k KV slots, online softmax with a learned sink
# ---------------------------------------------------------------------------------------------

Q_CHUNK = 256
# Indexer KV block-chunk. The indexer's per-head score tensor is [b, q_chunk, n_heads, KV_CHUNK]
# fp32; at long context this transient dominates peak memory -- both at runtime and inside the
# autosplit loader's per-layer dummy forward (at 256k with KV_CHUNK=16384 it is ~2 GB per CSA layer,
# which is what blocks the split). Keep it small; the cost is only a few more loop iterations.
KV_CHUNK = 2048
HC_CHUNK = 2048


def sparse_attn(
    q: torch.Tensor,          # [b, m, h, d]
    kv: torch.Tensor,         # [b, n, d]   (key and value are the same tensor)
    attn_sink: torch.Tensor,  # [h]
    topk_idxs: torch.Tensor,  # [b, m, t], -1 marks an empty slot
    softmax_scale: float,
) -> torch.Tensor:
    """Gathering the selected KV materializes [b, m, topk, d], which at prefill length 2048 and
    640 selected slots is gigabytes. Queries are processed in chunks and the gathered KV is kept
    in the input dtype; only the scores are promoted to fp32."""
    b, m, h, d = q.shape
    out = torch.empty_like(q)

    for i in range(0, m, Q_CHUNK):
        j = min(i + Q_CHUNK, m)
        idxs = topk_idxs[:, i:j]
        valid = idxs >= 0
        idx = idxs.clamp(min = 0).long()
        t = idx.size(-1)

        kv_g = torch.gather(
            kv.unsqueeze(1).expand(b, j - i, kv.size(1), d), 2,
            idx.unsqueeze(-1).expand(b, j - i, t, d)
        )
        s = torch.einsum("bmhd,bmtd->bmht", q[:, i:j], kv_g).float() * softmax_scale
        s = s.masked_fill(~valid.unsqueeze(2), float("-inf"))
        smax = s.amax(-1, keepdim = True)
        p = torch.exp(s - smax)
        denom = p.sum(-1, keepdim = True) + torch.exp(attn_sink.float().view(1, 1, h, 1) - smax)
        o = torch.einsum("bmht,bmtd->bmhd", (p / denom).to(kv_g.dtype), kv_g)
        out[:, i:j] = o

    return out


def hc_split_sinkhorn(
    mixes: torch.Tensor,      # [b, s, (2 + hc) * hc]
    hc_scale: torch.Tensor,   # [3]
    hc_base: torch.Tensor,    # [(2 + hc) * hc]
    hc_mult: int,
    iters: int,
    eps: float,
):
    """Split the mix vector into pre/post weights and a doubly-stochastic residual mixing matrix."""
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim = True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim = True) + eps)
        comb = comb / (comb.sum(-2, keepdim = True) + eps)
    return pre, post, comb


# ---------------------------------------------------------------------------------------------
# Index helpers: which KV slots each query position may attend to
# ---------------------------------------------------------------------------------------------

def window_topk_idxs(window: int, bsz: int, seqlen: int, start_pos: int, device) -> torch.Tensor:
    """Slots of the raw-KV ring buffer visible to each query position. -1 = empty."""
    if start_pos >= window - 1:
        p = start_pos % window
        mat = torch.cat([torch.arange(p + 1, window, device = device),
                         torch.arange(0, p + 1, device = device)])
    elif start_pos > 0:
        mat = F.pad(torch.arange(start_pos + 1, device = device), (0, window - start_pos - 1), value = -1)
    else:
        base = torch.arange(seqlen, device = device).unsqueeze(1)
        mat = (base - window + 1).clamp(0) + torch.arange(min(seqlen, window), device = device)
        mat = torch.where(mat > base, -1, mat)
    return mat.unsqueeze(0).expand(bsz, -1, -1)


# The decode variants of the two helpers above take the position as a device tensor and keep their
# shapes fixed, which is what lets the whole step be captured as a CUDA graph. They emit the full
# window / the full block table every step and mark the not-yet-written slots with -1, instead of
# returning a shorter tensor -- sparse_attn already masks -1, so the cost is only that it gathers a
# few unused rows early in the sequence.

def window_idxs_decode(window: int, pos: torch.Tensor, bsz: int, device) -> torch.Tensor:
    # Ring slot i holds the token at every position congruent to i mod window, so the slots in
    # oldest-to-newest order are (arange + pos + 1) % window. A slot is empty until its first
    # token has been written, i.e. while its index is still ahead of pos.
    idx = (torch.arange(window, device = device) + pos + 1) % window
    idx = torch.where(idx <= pos, idx, torch.full_like(idx, -1))
    return idx.view(1, 1, window).expand(bsz, 1, window)


def compress_idxs_decode(ratio: int, pos: torch.Tensor, offset: int, n_max: int,
                         bsz: int, device) -> torch.Tensor:
    b = torch.arange(n_max, device = device)
    limit = (pos + 1) // ratio        # a block is visible only once it lies fully behind the query
    idx = torch.where(b < limit, b + offset, torch.full_like(b, -1))
    return idx.view(1, 1, n_max).expand(bsz, 1, n_max)


# Chunked-prefill variants: a mid-sequence chunk [start_pos, start_pos+seqlen) whose queries attend
# to a chronological context of `pre` earlier raw tokens (the carried window) concatenated with the
# chunk's own raw KV, then the compressed blocks. Positions are absolute so the causal masks are
# right for a chunk that starts partway through the sequence.

def window_idxs_chunk(window: int, pre: int, seqlen: int, device) -> torch.Tensor:
    """Causal sliding window into the [pre + seqlen] raw context. Query i sits at context index
    pre + i and sees the `window` slots ending there; slots before the context start are -1."""
    q = torch.arange(seqlen, device = device) + pre                       # context index per query
    idx = q.unsqueeze(1) - window + 1 + torch.arange(window, device = device)
    return torch.where(idx < 0, torch.full_like(idx, -1), idx).unsqueeze(0)


def compress_idxs_chunk(ratio: int, start_pos: int, seqlen: int, offset: int, device) -> torch.Tensor:
    """All causally valid compressed blocks per query, for an HCA chunk (no indexer top-k)."""
    n_max = (start_pos + seqlen) // ratio
    b = torch.arange(n_max, device = device)
    limit = ((start_pos + torch.arange(1, seqlen + 1, device = device)) // ratio).unsqueeze(1)
    return torch.where(b.unsqueeze(0) < limit, b + offset, torch.full_like(b, -1).unsqueeze(0)).unsqueeze(0)


def compress_topk_idxs(ratio: int, bsz: int, seqlen: int, start_pos: int, offset: int, device) -> torch.Tensor:
    """All causally valid compressed blocks (HCA layers attend to every one of them)."""
    if start_pos > 0:
        mat = torch.arange(0, (start_pos + 1) // ratio, device = device) + offset
    else:
        mat = torch.arange(seqlen // ratio, device = device).repeat(seqlen, 1)
        mask = mat >= torch.arange(1, seqlen + 1, device = device).unsqueeze(1) // ratio
        mat = torch.where(mask, -1, mat + offset)
    return mat.unsqueeze(0).expand(bsz, -1, -1)


# ---------------------------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------------------------

class DSV4Base(Module):
    """Holds raw (unquantized) tensors loaded straight from the checkpoint."""

    def __init__(self, config, key: str, qmap: str | None = None):
        super().__init__(config, key, qmap)
        self.t = {}

    def _load(self, device, names: dict[str, torch.dtype]):
        for n, dt in names.items():
            t = self.config.stc.get_tensor(f"{self.key}.{n}", device)
            self.t[n] = t.to(dt) if dt is not None else t
        self.device = device

    @override
    def unload(self):
        self.t = {}
        super().unload()        # recurses into submodules; skipping this leaks every Linear

    @override
    def get_tensors(self):
        return {f"{self.key}.{n}": t for n, t in self.t.items()}

    @override
    def optimizer_targets(self):
        return []

    @override
    def forward(self, x, params, out_dtype = None):
        raise NotImplementedError


GRAPH_MAX_S = 8         # decode only: prefill shapes are large, vary, and are not launch-bound


class DecodeGraph:
    """Capture a fixed-shape, side-effect-free subgraph once and replay it instead of relaunching.

    On a decode step every mHC kernel works on a [1, 1, 4, 4096] tensor and takes microseconds, but
    there are on the order of a hundred of them per block: the Sinkhorn normalization alone is 20
    iterations of four elementwise ops on 4x4 matrices. At that size the GPU is idle and the step is
    bounded by how fast the host can push launches, so the fix is to push fewer of them.

    One graph is captured per (callable, input shape/dtype) and keyed on the latter, so an unseen
    shape simply captures another. The captured outputs are static buffers, valid only until the
    next replay of the same graph; every caller here consumes them within the same block forward.

    The wrapped function may write to persistent buffers (the KV cache, the compressor's running
    state) as long as state_fn lists them: capturing a graph runs the function six times -- warmup,
    capture, and a verification pass -- and those writes are not all idempotent, so the buffers are
    snapshotted and rolled back around each of them. Anything else the function reads (the position,
    say) must be a tensor it closes over, and the caller must fill it before the call.
    """

    def __init__(self, fn, state_fn = None):
        self.fn = fn
        self.state_fn = state_fn
        self.entries = {}

    def __call__(self, *tensors):
        key = tuple((tuple(t.shape), t.dtype) for t in tensors)
        entry = self.entries.get(key) or self.capture(key, tensors)
        static_in, out, graph = entry
        for s, t in zip(static_in, tensors):
            s.copy_(t)
        graph.replay()
        return out

    def _state(self):
        return list(self.state_fn()) if self.state_fn else []

    def capture(self, key, tensors):
        device = tensors[0].device
        with torch.cuda.device(device):
            static_in = [t.clone() for t in tensors]
            state = self._state()
            snap = [t.clone() for t in state]

            def rollback():
                for t, s in zip(state, snap):
                    t.copy_(s)

            # Warm up on a side stream first: the first calls allocate workspaces and run cuBLAS
            # heuristics, neither of which may happen during capture.
            stream = torch.cuda.Stream(device = device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.fn(*static_in)
            torch.cuda.current_stream().wait_stream(stream)
            rollback()

            # The capture stream must be passed explicitly. torch.cuda.graph keeps its default one
            # in a class attribute, created once on whichever device was current the first time --
            # so on a model split across GPUs every later capture would make that other device's
            # stream current, our kernels would go to this device's stream instead, and the graph
            # would come out EMPTY. Replaying an empty graph is silent: it leaves the output buffers
            # holding whatever the capture computed, so the model keeps answering with a stale
            # residual instead of crashing.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream = stream):
                out = self.fn(*static_in)
            rollback()

            # Insurance against exactly that, once per graph: perturb the input, run the function
            # eagerly, roll the state back, replay, and check the graph reproduced both the output
            # and the writes. This is also what catches a stale shape baked into the capture.
            for s, t in zip(static_in, tensors):
                s.copy_(t * 0.5 + 0.1)
            outs = out if isinstance(out, tuple) else (out,)
            want = [o.clone() for o in self._as_tuple(self.fn(*static_in))]
            want_state = [t.clone() for t in state]
            rollback()
            graph.replay()
            for g, w in zip(outs, want):
                assert torch.allclose(g.float(), w.float(), rtol = 1e-3, atol = 1e-3), \
                    f"CUDA graph on {device} did not reproduce its output (captured {key})"
            for g, w in zip(state, want_state):
                assert torch.allclose(g.float(), w.float(), rtol = 1e-3, atol = 1e-3), \
                    f"CUDA graph on {device} did not reproduce its writes (captured {key})"
            rollback()

        entry = (static_in, out, graph)
        self.entries[key] = entry
        return entry

    @staticmethod
    def _as_tuple(x):
        return x if isinstance(x, tuple) else (x,)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim = True) + eps)
    return (weight.float() * xf).to(dtype)


def _hc_post_math(x, residual, post, comb):
    """Scatter the sublayer output back over the streams and re-mix the residual. See DSV4Block."""
    y = post.unsqueeze(-1) * x.float().unsqueeze(-2) \
        + torch.einsum("bsij,bsid->bsjd", comb, residual.float())
    return y.to(residual.dtype)


class DSV4Compressor(DSV4Base):
    """Learned gated pooling of `ratio` consecutive tokens into one KV vector.

    ratio == 4 uses overlapping windows (coff = 2): the projections emit two halves, one for the
    overlapping window and one for the aligned window. Decode keeps the partially filled window in
    kv_state / score_state until it closes.
    """

    def __init__(self, config, key, ratio: int, head_dim: int, rotate: bool):
        super().__init__(config, key)
        self.ratio = ratio
        self.head_dim = head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.overlap = (ratio == 4)
        self.coff = 1 + self.overlap
        self.rotate = rotate
        self.eps = config.rms_norm_eps
        self.kv_cache = None      # assigned by the owning attention module
        self.freqs_cis = None
        self.kv_state = None
        self.score_state = None

    def load(self, device, **kwargs):
        self._load(device, {
            "ape": torch.float32,
            "wkv.weight": torch.float32,
            "wgate.weight": torch.float32,
            "norm.weight": torch.float32,
        })

    @override
    def unload(self):
        self.kv_state = None
        self.score_state = None
        self.kv_cache = None
        self.freqs_cis = None
        super().unload()

    def alloc_state(self, max_bsz: int, device):
        d = self.coff * self.head_dim
        self.kv_state = torch.zeros(max_bsz, self.coff * self.ratio, d, dtype = torch.float32, device = device)
        self.score_state = torch.full((max_bsz, self.coff * self.ratio, d), float("-inf"),
                                      dtype = torch.float32, device = device)

    def _overlap_transform(self, t: torch.Tensor, value: float) -> torch.Tensor:
        b, s = t.shape[0], t.shape[1]
        r, d = self.ratio, self.head_dim
        out = t.new_full((b, s, 2 * r, d), value)
        out[:, :, r:] = t[:, :, :, d:]
        out[:, 1:, :r] = t[:, :-1, :, :d]
        return out

    def compress(self, x: torch.Tensor, start_pos: int):
        """Writes compressed KV into self.kv_cache. Returns the new blocks (prefill) or None."""
        bsz, seqlen, _ = x.shape
        r, d, rd = self.ratio, self.head_dim, self.rope_dim
        dtype = x.dtype
        xf = x.float()
        kv = F.linear(xf, self.t["wkv.weight"])
        score = F.linear(xf, self.t["wgate.weight"])
        ape = self.t["ape"]

        if seqlen == 1 and start_pos > 0:
            # Single-token eager decode: add the token to the running window, pool when a block
            # closes. Unchanged from before.
            should = (start_pos + 1) % r == 0
            score = score + ape[start_pos % r]
            if self.overlap:
                self.kv_state[:bsz, r + start_pos % r] = kv.squeeze(1)
                self.score_state[:bsz, r + start_pos % r] = score.squeeze(1)
                if should:
                    ks = torch.cat([self.kv_state[:bsz, :r, :d], self.kv_state[:bsz, r:, d:]], dim = 1)
                    ss = torch.cat([self.score_state[:bsz, :r, :d], self.score_state[:bsz, r:, d:]], dim = 1)
                    kv = (ks * ss.softmax(dim = 1)).sum(dim = 1, keepdim = True)
                    self.kv_state[:bsz, :r] = self.kv_state[:bsz, r:]
                    self.score_state[:bsz, :r] = self.score_state[:bsz, r:]
            else:
                self.kv_state[:bsz, start_pos % r] = kv.squeeze(1)
                self.score_state[:bsz, start_pos % r] = score.squeeze(1)
                if should:
                    kv = (self.kv_state[:bsz] * self.score_state[:bsz].softmax(dim = 1)).sum(dim = 1, keepdim = True)
            if not should:
                return None
            kv = rms_norm(kv.to(dtype), self.t["norm.weight"], self.eps)
            apply_rotary_emb(kv[..., -rd:], self.freqs_cis[start_pos + 1 - r].unsqueeze(0))
            if self.rotate:
                kv = hadamard_transform(kv, kv.size(-1) ** -0.5)
                fake_quant_fp4(kv, 32)
            else:
                fake_quant_fp8(kv[..., :-rd], 64)
            self.kv_cache[:bsz, start_pos // r] = kv.squeeze(1)
            return kv

        # Block-aligned prefill. start_pos == 0, or a mid-sequence chunk whose start is a multiple
        # of ratio -- which every prefill chunk is, since the generator page-aligns them to 256 and
        # 256 is a multiple of both compress ratios (4 and 128), so no block straddles a chunk edge.
        # The path is unified by seeding block 0's overlap from the running state: at start_pos == 0
        # that state is the -inf/0 init (no overlap), which is exactly the original behaviour, so a
        # single-shot prefill is byte-identical; a chunk instead carries the previous chunk's last
        # block as the seed.
        assert start_pos % r == 0, \
            f"prefill chunk must be block-aligned (start_pos {start_pos}, ratio {r})"
        remainder = seqlen % r
        cutoff = seqlen - remainder
        should = cutoff >= r
        offset = r if self.overlap else 0

        if self.overlap and start_pos > 0:                     # read the seed before overwriting it
            seed_kv = self.kv_state[:bsz, :r, :d].clone()
            seed_sc = self.score_state[:bsz, :r, :d].clone()
        if self.overlap and cutoff >= r:                       # stash this chunk's last block
            self.kv_state[:bsz, :r] = kv[:, cutoff - r : cutoff]
            self.score_state[:bsz, :r] = score[:, cutoff - r : cutoff] + ape
        if remainder > 0:                                      # stash the trailing partial block
            kv, self.kv_state[:bsz, offset : offset + remainder] = kv.split([cutoff, remainder], dim = 1)
            self.score_state[:bsz, offset : offset + remainder] = score[:, cutoff:] + ape[:remainder]
            score = score[:, :cutoff]

        if not should:
            return None

        kv = kv.unflatten(1, (-1, r))
        score = score.unflatten(1, (-1, r)) + ape
        if self.overlap:
            kv = self._overlap_transform(kv, 0.0)
            score = self._overlap_transform(score, float("-inf"))
            if start_pos > 0:                                  # block 0 overlaps the previous chunk
                kv[:, 0, :r] = seed_kv
                score[:, 0, :r] = seed_sc
        kv = (kv * score.softmax(dim = 2)).sum(dim = 2)

        kv = rms_norm(kv.to(dtype), self.t["norm.weight"], self.eps)
        apply_rotary_emb(kv[..., -rd:], self.freqs_cis[start_pos : start_pos + cutoff : r])
        if self.rotate:
            kv = hadamard_transform(kv, kv.size(-1) ** -0.5)
            fake_quant_fp4(kv, 32)
        else:
            fake_quant_fp8(kv[..., :-rd], 64)
        self.kv_cache[:bsz, start_pos // r : (start_pos + cutoff) // r] = kv
        return kv

    def compress_decode(self, x: torch.Tensor, pos: torch.Tensor):
        """One-token compress with no data-dependent control flow, for the captured decode step.

        A block only closes every `ratio` tokens, and the eager path branches on that: it pools the
        window, writes the block, and rolls the state forward only on the closing token. A graph
        cannot branch, so instead every step does all of it and the two writes are steered:

          - the pooled block goes to slot `pos // ratio` on a closing token and to a scratch row
            past the end of the cache otherwise (hence the +1 row alloc_cache reserves);
          - the state roll is a select against the un-rolled state.

        The wasted work is a softmax and a weighted sum over `ratio` rows of the running window,
        which is nothing next to the launches it saves.
        """
        r, d, rd = self.ratio, self.head_dim, self.rope_dim
        dtype = x.dtype
        xf = x.float()
        kv = F.linear(xf, self.t["wkv.weight"])                     # [b, 1, coff * d]
        score = F.linear(xf, self.t["wgate.weight"])
        slot = pos % r
        score = score + self.t["ape"].index_select(0, slot)
        closing = (pos + 1) % r == 0

        if self.overlap:
            self.kv_state.index_copy_(1, r + slot, kv.float())
            self.score_state.index_copy_(1, r + slot, score.float())
            ks = torch.cat([self.kv_state[:, :r, :d], self.kv_state[:, r:, d:]], dim = 1)
            ss = torch.cat([self.score_state[:, :r, :d], self.score_state[:, r:, d:]], dim = 1)
            pooled = (ks * ss.softmax(dim = 1)).sum(dim = 1, keepdim = True)
            self.kv_state[:, :r].copy_(torch.where(closing, self.kv_state[:, r:], self.kv_state[:, :r]))
            self.score_state[:, :r].copy_(
                torch.where(closing, self.score_state[:, r:], self.score_state[:, :r]))
        else:
            self.kv_state.index_copy_(1, slot, kv.float())
            self.score_state.index_copy_(1, slot, score.float())
            pooled = (self.kv_state * self.score_state.softmax(dim = 1)).sum(dim = 1, keepdim = True)

        kv = rms_norm(pooled.to(dtype), self.t["norm.weight"], self.eps)
        apply_rotary_emb(kv[..., -rd:], self.freqs_cis.index_select(0, (pos + 1 - r).clamp(min = 0)))
        if self.rotate:
            kv = hadamard_transform(kv, kv.size(-1) ** -0.5)
            fake_quant_fp4(kv, 32)
        else:
            fake_quant_fp8(kv[..., :-rd], 64)

        trash = self.kv_cache.shape[1] - 1
        self.kv_cache.index_copy_(1, torch.where(closing, pos // r, torch.full_like(pos, trash)), kv)

    def state_tensors(self):
        return [self.kv_state, self.score_state, self.kv_cache]


class DSV4Indexer(DSV4Base):
    """Lightning-indexer over compressed blocks: picks the top-k blocks for CSA layers."""

    def __init__(self, config, key, ratio: int):
        super().__init__(config, key)
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.topk = config.index_topk
        self.ratio = ratio
        self.softmax_scale = self.head_dim ** -0.5
        # wq_b is FP8 in the checkpoint, so it must go through Linear's dequantizing loader.
        # qmap = None keeps it unquantized: the indexer was QAT'd to FP4 and its scores decide
        # which KV blocks are read at all, so it is the wrong place to spend a bit budget.
        self.wq_b = Linear(config, f"{key}.wq_b", config.q_lora_rank,
                           self.n_heads * self.head_dim, qmap = None)
        self.register_submodule(self.wq_b)
        self.compressor = DSV4Compressor(config, f"{key}.compressor", ratio, self.head_dim, True)
        self.register_submodule(self.compressor)
        self.kv_cache = None
        self.freqs_cis = None

    def load(self, device, **kwargs):
        self._load(device, {"weights_proj.weight": None})
        self.wq_b.load(device)
        self.compressor.load(device)

    @override
    def unload(self):
        self.kv_cache = None
        self.freqs_cis = None
        super().unload()

    def alloc_cache(self, max_bsz: int, max_seq: int, device, dtype):
        self.n_blocks_max = max_seq // self.ratio
        # Fixed per cache, so the decode step's shapes stay static: a short cache can hold fewer
        # blocks than the indexer would like to select.
        self.k = min(self.topk, self.n_blocks_max)
        # + 1: the scratch row the captured decode step writes to on non-closing tokens
        self.kv_cache = torch.zeros(max_bsz, self.n_blocks_max + 1, self.head_dim,
                                    dtype = dtype, device = device)
        self.compressor.kv_cache = self.kv_cache
        self.compressor.freqs_cis = self.freqs_cis
        self.compressor.alloc_state(max_bsz, device)

    def select_decode(self, x: torch.Tensor, qr: torch.Tensor, pos: torch.Tensor,
                      offset: int) -> torch.Tensor:
        """Fixed-shape top-k for the captured decode step.

        The eager path scores only the blocks that exist so far and takes min(topk, n_blocks) of
        them, so both its score matrix and its result grow with the context. Here every block slot
        is scored, the ones not yet behind the query are masked out, and top-k always returns topk
        entries -- the illegal picks come back as -1, which sparse_attn already treats as empty.
        """
        bsz = x.shape[0]
        r, rd, n_max = self.ratio, self.rope_dim, self.n_blocks_max
        dev = x.device

        q = self.wq_b.forward(qr, {}).unflatten(-1, (self.n_heads, self.head_dim))
        apply_rotary_emb(q[..., -rd:], self.freqs_cis.index_select(0, pos))
        q = hadamard_transform(q, self.head_dim ** -0.5)
        fake_quant_fp4(q, 32)

        w = F.linear(x, self.t["weights_proj.weight"]) * (self.softmax_scale * self.n_heads ** -0.5)
        sc = torch.einsum("bshd,btd->bsht", q, self.kv_cache[:bsz, :n_max])
        score = (sc.relu().float() * w.unsqueeze(-1).float()).sum(dim = 2)      # [b, 1, n_max]

        limit = (pos + 1) // r
        score = score.masked_fill(torch.arange(n_max, device = dev) >= limit, float("-inf"))
        idxs = score.topk(self.k, dim = -1)[1]
        return torch.where(idxs >= limit, -1, idxs + offset)

    def state_tensors(self):
        return self.compressor.state_tensors()

    def compress(self, x: torch.Tensor, start_pos: int):
        """Fold the whole sequence into the indexer's own compressed KV. Must run once per forward,
        before any scoring: the query side is chunked, the compressor state is not."""
        self.compressor.compress(x, start_pos)

    def select(
        self,
        x: torch.Tensor,          # [b, c, d]      this query chunk only
        qr: torch.Tensor,         # [b, c, q_lora]
        start_pos: int,
        offset: int,
        q_offset: int = 0,        # absolute index of this chunk within the sequence
        seqlen_total: int = None,
    ) -> torch.Tensor:
        bsz, c, _ = x.shape
        r, rd = self.ratio, self.rope_dim
        seqlen_total = seqlen_total if seqlen_total is not None else c
        end_pos = start_pos + seqlen_total
        freqs = self.freqs_cis[start_pos + q_offset : start_pos + q_offset + c]

        q = self.wq_b.forward(qr, {}).unflatten(-1, (self.n_heads, self.head_dim))
        apply_rotary_emb(q[..., -rd:], freqs)
        q = hadamard_transform(q, self.head_dim ** -0.5)
        fake_quant_fp4(q, 32)

        w = F.linear(x, self.t["weights_proj.weight"]) * (self.softmax_scale * self.n_heads ** -0.5)

        # The per-head score matrix is [b, c, n_heads, n_blocks] — proportional to context length,
        # so at long context it dwarfs the model itself (llama.cpp measured 4 GiB per CSA layer at
        # 131k). ReLU sits between the head dot-product and the head-weighted sum, so the head axis
        # cannot be factored out; instead the KV blocks are chunked too, and top-k is taken here so
        # the full score matrix never exists.
        n_blocks = end_pos // r
        k = min(self.topk, n_blocks)
        kvc = self.kv_cache[:bsz, :n_blocks]
        dev = x.device
        block_pos = torch.arange(n_blocks, device = dev)

        score = torch.zeros(bsz, c, n_blocks, dtype = torch.float32, device = dev)
        for t0 in range(0, n_blocks, KV_CHUNK):
            t1 = min(t0 + KV_CHUNK, n_blocks)
            sc = torch.einsum("bshd,btd->bsht", q, kvc[:, t0:t1])
            score[:, :, t0:t1] = (sc.relu().float() * w.unsqueeze(-1).float()).sum(dim = 2)

        # A block is visible only once it is fully behind the query (reference semantics:
        # block index < (pos + 1) // ratio). The limit uses the ABSOLUTE query position, so it is
        # right whether this is a full prefill (start_pos 0), a mid-sequence chunk, or a decode step;
        # at decode the limit equals n_blocks, so nothing is masked. Mask before top-k, then
        # invalidate any pick that is still non-causal -- top-k must return k entries even when fewer
        # are legal.
        limit = ((start_pos + torch.arange(q_offset + 1, q_offset + c + 1, device = dev)) // r).unsqueeze(1)
        score = score.masked_fill((block_pos.unsqueeze(0) >= limit).unsqueeze(0), float("-inf"))
        idxs = score.topk(k, dim = -1)[1]
        idxs = torch.where(idxs >= limit, -1, idxs + offset)
        return idxs


class DSV4Attention(DSV4Base):
    """MQA with head_dim 512 (key == value), a learned attention sink, a 128-token sliding window,
    and — depending on compress_ratio — compressed KV with or without an indexer.

    The output's rope dims come back still rotated (because value == key), so they are de-rotated
    by the query's own position before the grouped low-rank output projection.
    """

    def __init__(self, config, key, layer_idx: int):
        super().__init__(config, key, qmap = "block.attn")
        self.layer_idx = layer_idx
        self.cfg = config
        self.dim = config.hidden_size
        self.n_heads = config.num_q_heads
        self.head_dim = config.head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.n_groups = config.o_groups
        self.o_lora_rank = config.o_lora_rank
        self.window = config.sliding_window
        self.ratio = config.compress_ratios[layer_idx]
        self.eps = config.rms_norm_eps
        self.softmax_scale = self.head_dim ** -0.5
        self.caps.update({"kv_cache": True})
        self.num_kv_heads = config.num_kv_heads      # 1; read by the cache attachment machinery
        # The generator drives this module through a CacheLayer_DSV4 (an inert shim: the window +
        # compressed KV + compressor state live in the module itself, see alloc_cache). The Cache
        # honours this attribute to pick that layer type instead of the default paged fp16 one.
        self.cache_layer_type = CacheLayer_DSV4
        self.cache_layers = []

        # Quantizable projections. wq_b reads the q-LoRA latent, not the hidden state, and each
        # o_lora group reads its own slice of the attention output, so they all get distinct qmaps
        # (the qmap names the input state whose Hessian the quantizer accumulates).
        gdim = self.n_heads * self.head_dim // self.n_groups
        self.wq_a = Linear(config, f"{key}.wq_a", self.dim, config.q_lora_rank, qmap = "block.attn")
        self.wkv = Linear(config, f"{key}.wkv", self.dim, self.head_dim, qmap = "block.attn")
        self.wq_b = Linear(config, f"{key}.wq_b", config.q_lora_rank,
                           self.n_heads * self.head_dim, qmap = "block.attn.qr")
        self.wo_a = [
            Linear(config, f"{key}.wo_a.{g}", gdim, self.o_lora_rank,
                   fkey = f"{key}.wo_a", frange = (g * self.o_lora_rank, (g + 1) * self.o_lora_rank),
                   qmap = f"block.attn.o.{g}")
            for g in range(self.n_groups)
        ]
        self.wo_b = Linear(config, f"{key}.wo_b", self.n_groups * self.o_lora_rank,
                           self.dim, qmap = "block.attn.ob")
        for m in [self.wq_a, self.wkv, self.wq_b, *self.wo_a, self.wo_b]:
            self.register_submodule(m)

        self.compressor = None
        self.indexer = None
        if self.ratio:
            self.compressor = DSV4Compressor(config, f"{key}.compressor", self.ratio, self.head_dim, False)
            self.register_submodule(self.compressor)
            if self.ratio == 4:
                self.indexer = DSV4Indexer(config, f"{key}.indexer", self.ratio)
                self.register_submodule(self.indexer)

        self.kv_cache = None
        self.freqs_cis = None
        self.multi_wo_a = None
        self.wo_a_bufs = {}
        self.n_blocks_max = 0
        self.max_bsz = 0
        self.max_seq = 0
        self.last_topk = None      # indexer selection, kept for validation
        # Chronological buffer of the last `window` raw KV tokens, carried across prefill chunks so a
        # chunk's early queries can still see the sliding window that reaches into the previous chunk
        # (the ring buffer alone can't serve them -- it gets overwritten within the chunk).
        self.win_raw = None
        self._reuse_ckpt = None    # latest append-only reuse snapshot (reuse_checkpoint/restore)
        self.paged = False         # native paging: forward reads/writes the paged store (alloc_paged)
        # Position (exclusive) up to which the live module state is valid. A decode step that starts
        # elsewhere did not continue this state -- the whole prompt was a prefix-reuse hit and no
        # prefill chunk ran -- so it must reconstruct from pages first (see DSV4Block.forward).
        self._live_pos = 0

    def load(self, device, **kwargs):
        self._load(device, {
            "q_norm.weight": torch.float32, "kv_norm.weight": torch.float32,
            "attn_sink": torch.float32,
        })
        for m in [self.wq_a, self.wkv, self.wq_b, *self.wo_a, self.wo_b]:
            m.load(device)

        # The output projection's eight groups are eight GEMMs of the same shape, and at decode each
        # one is a single row against a 2048x1024 weight -- far too few output tiles to fill the GPU,
        # so each runs at ~100 GB/s and the eight together cost 147 us, a sixth of the whole block.
        # exl3_mgemm already does exactly this shape: it takes a list of weight matrices, gives each
        # its own input row (bszm_in > 1) and spreads them over gridDim.z. One launch, eight times
        # the output tiles.
        # Unquantized (the toy, and every Linear during calibration) has no trellis to point at.
        self.multi_wo_a = MultiLinear(device, self.wo_a) \
            if all(l.quant_type == "exl3" for l in self.wo_a) else None
        self.wo_a_bufs = {}
        if self.compressor is not None:
            self.compressor.load(device)
        if self.indexer is not None:
            self.indexer.load(device)

    def _build_freqs(self, max_seq: int, device):
        # Compressed layers use YaRN and a longer rope base; window-only layers use the plain base.
        c = self.cfg
        if self.ratio:
            orig, theta = c.rope_original_max_position, c.compress_rope_theta
        else:
            orig, theta = 0, c.rope_theta
        self.freqs_cis = precompute_freqs_cis(
            self.rope_dim, max_seq, orig, theta,
            c.rope_factor, c.rope_beta_fast, c.rope_beta_slow, device
        )

    @override
    def unload(self):
        self.kv_cache = None
        self.freqs_cis = None
        self.last_topk = None
        self.multi_wo_a = None
        self.wo_a_bufs = {}
        self.win_raw = None
        self.max_bsz = 0
        self.max_seq = 0
        super().unload()

    def alloc_cache(self, max_bsz: int, max_seq: int, device, dtype = torch.half):
        self.win_raw = None
        max_seq = max(max_seq, self.window)
        if self.ratio:
            max_seq = -(-max_seq // self.ratio) * self.ratio      # round up to a whole block
        self.max_bsz, self.max_seq = max_bsz, max_seq
        self._build_freqs(max_seq, device)
        self.n_blocks_max = max_seq // self.ratio if self.ratio else 0
        # One row past the end of the compressed blocks: the captured decode step writes its pooled
        # block unconditionally and steers it here on the tokens where no block actually closes.
        n = self.window + self.n_blocks_max + (1 if self.ratio else 0)
        self.kv_cache = torch.zeros(max_bsz, n, self.head_dim, dtype = dtype, device = device)
        if self.compressor is not None:
            self.compressor.kv_cache = self.kv_cache[:, self.window:]
            self.compressor.freqs_cis = self.freqs_cis
            self.compressor.alloc_state(max_bsz, device)
        if self.indexer is not None:
            self.indexer.freqs_cis = self.freqs_cis
            self.indexer.alloc_cache(max_bsz, max_seq, device, dtype)

    def wo_a_fused(self, o: torch.Tensor) -> torch.Tensor:
        """o: [b, s, n_groups, gdim] -> [b, s, n_groups * o_lora_rank], as one grouped GEMM."""
        b, s = o.shape[0], o.shape[1]
        ml = self.multi_wo_a
        if ml is None:
            return torch.cat([self.wo_a[g].forward(o[:, :, g].contiguous(), {})
                              for g in range(self.n_groups)], dim = -1)
        a = o.permute(2, 0, 1, 3).reshape(self.n_groups, b * s, ml.in_features).contiguous()
        buf = self.wo_a_bufs.get(b * s)
        if buf is None:
            buf = (torch.empty_like(a),
                   torch.empty((self.n_groups, b * s, ml.out_features),
                               dtype = torch.half, device = a.device))
            self.wo_a_bufs[b * s] = buf
        a_had, out = buf
        ext.exl3_mgemm(a, ml.ptrs_trellis, out, ml.ptrs_suh, a_had, ml.ptrs_svh,
                       None, None, ml.K, -1, ml.mcg, ml.mul1, -1, -1, 0)
        return out.permute(1, 0, 2).reshape(b, s, self.n_groups * ml.out_features)

    def state_tensors(self):
        s = [self.kv_cache]
        if self.compressor is not None:
            s += self.compressor.state_tensors()
        if self.indexer is not None:
            s += self.indexer.state_tensors()
        return s

    # --- Phase 1: native paging (storage behind CacheLayer_DSV4) -------------------------------
    # Persistent per-page tensors indexed by PHYSICAL page (dim 0). The module's contiguous
    # working buffers (self.kv_cache, compressor state) are gathered from / scattered to these
    # pages via block_table around each forward. Every per-page datum is a deterministic function
    # of the page's token ids, so once the pagetable shares a page by token-hash, the stored state
    # is correct for reuse -- that is what makes native prefix reuse / multi-session sound. With an
    # identity block_table over a fresh sequence this reproduces the old contiguous path exactly.

    def alloc_paged(self, num_pages: int, device, dtype = torch.half):
        P = PAGE_SIZE
        self.num_pages = num_pages
        self._build_freqs(num_pages * P, device)
        # Sliding-window snapshot per page: the last `window` raw KV of each page. The window at a
        # page boundary B is exactly the last `window` raw tokens before B, i.e. the snapshot of page
        # B/PAGE - 1 -- so we never store raw KV for the whole sequence, only one window per page.
        self.pg_raw = torch.zeros(num_pages, self.window, self.head_dim, dtype = dtype, device = device)
        if self.ratio:
            bpp = P // self.ratio                                  # compressed blocks per page
            self.pg_blk = torch.zeros(num_pages, bpp, self.head_dim, dtype = dtype, device = device)
            # Compressor accumulator snapshot at each page's END boundary (overlap seed for the next
            # block). Only overlapping compressors (coff > 1, i.e. ratio == 4) carry state across a
            # block close; a non-overlapping one (ratio == 128, coff == 1) fully resets on close, and
            # every page boundary (256) is a multiple of its ratio, so its accumulator is always empty
            # there -- no snapshot needed (this would otherwise be the largest paged tensor: coff*ratio
            # = 128 rows of fp32 per page). Gather resets it instead. Can't be re-derived from pooled
            # blocks, so the overlapping case is paged.
            c = self.compressor
            if c.coff > 1:
                cd = c.coff * self.head_dim
                self.pg_acc_kv = torch.zeros(num_pages, c.coff * self.ratio, cd, dtype = torch.float32, device = device)
                self.pg_acc_sc = torch.full((num_pages, c.coff * self.ratio, cd), float("-inf"),
                                            dtype = torch.float32, device = device)
        if self.indexer is not None:
            ix = self.indexer
            ix.freqs_cis = self.freqs_cis
            self.pg_iblk = torch.zeros(num_pages, P // self.ratio, ix.head_dim, dtype = dtype, device = device)
            ic = ix.compressor
            icd = ic.coff * ix.head_dim
            self.pg_iacc_kv = torch.zeros(num_pages, ic.coff * self.ratio, icd, dtype = torch.float32, device = device)
            self.pg_iacc_sc = torch.full((num_pages, ic.coff * self.ratio, icd), float("-inf"),
                                         dtype = torch.float32, device = device)
        # Set only after every paged tensor is live: an OOM partway through must leave paged=False so
        # the retry re-runs alloc_paged from scratch rather than the forward hitting a missing pg_*.
        self.paged = True

    def reuse_checkpoint(self):
        """Snapshot the minimal state needed to later continue this layer from the current position
        on a following request (append-only prefix reuse). Must be called at a page boundary, where
        the sliding window is chronological and every compress block is closed. The compressed block
        caches (compressor / indexer kv_cache) are append-only, so a prefix of them stays valid and
        is not copied; only the rolling window (win_raw) and the compressors' block accumulators are
        captured. Keeps a single, latest checkpoint."""
        snap = {"win_raw": None if self.win_raw is None else self.win_raw.clone()}
        if self.compressor is not None:
            snap["c_kv"] = self.compressor.kv_state.clone()
            snap["c_sc"] = self.compressor.score_state.clone()
        if self.indexer is not None:
            snap["i_kv"] = self.indexer.compressor.kv_state.clone()
            snap["i_sc"] = self.indexer.compressor.score_state.clone()
        self._reuse_ckpt = snap

    def reuse_restore(self):
        """Roll this layer's running state back to the last reuse_checkpoint(), discarding whatever
        was computed past it (later blocks are recomputed identically by the continuation prefill).
        The following forward() must be a chunk starting at the checkpoint position."""
        snap = self._reuse_ckpt
        self.win_raw = None if snap["win_raw"] is None else snap["win_raw"].clone()
        if self.compressor is not None:
            self.compressor.kv_state.copy_(snap["c_kv"])
            self.compressor.score_state.copy_(snap["c_sc"])
        if self.indexer is not None:
            self.indexer.compressor.kv_state.copy_(snap["i_kv"])
            self.indexer.compressor.score_state.copy_(snap["i_sc"])

    def _gather_from_pages(self, bt: torch.Tensor, start_pos: int, set_ring: bool = False):
        """Reconstruct the contiguous working state (window seed + compressed blocks + compressor
        accumulator) at start_pos, reading from the paged store via block_table. start_pos must be
        page-aligned. bsz=1.

        A prefill chunk rebuilds the sliding-window ring buffer itself, so set_ring is False for it.
        A decode step entered directly on reused pages (no prefill chunk ran -- the whole prompt was a
        prefix-reuse hit) has no chance to rebuild the ring, so set_ring populates it here: at a page
        boundary (a multiple of win) the window is chronological, so the ring is just the snapshot."""
        P, r, win = start_pos, self.ratio, self.window
        dev = self.pg_raw.device
        bt = bt.reshape(-1).to(dev)
        # window at page boundary P = last `window` raw tokens before P = snapshot of the prior page
        self.win_raw = self.pg_raw[bt[P // PAGE_SIZE - 1]].unsqueeze(0).contiguous()
        if set_ring:
            self.kv_cache[:1, :win] = self.win_raw
        if r:
            nb = P // r
            bp = torch.arange(nb, device = dev) * r
            self.compressor.kv_cache[:1, :nb] = self.pg_blk[bt[bp // PAGE_SIZE], (bp % PAGE_SIZE) // r]
            if self.compressor.coff > 1:
                lp = bt[P // PAGE_SIZE - 1]
                self.compressor.kv_state[:1] = self.pg_acc_kv[lp]
                self.compressor.score_state[:1] = self.pg_acc_sc[lp]
            else:
                # non-overlapping compressor: accumulator is empty at every page boundary (see
                # alloc_paged), so restore the reset state rather than a snapshot
                self.compressor.kv_state[:1].zero_()
                self.compressor.score_state[:1].fill_(float("-inf"))
        if self.indexer is not None:
            nb = P // r
            bp = torch.arange(nb, device = dev) * r
            self.indexer.kv_cache[:1, :nb] = self.pg_iblk[bt[bp // PAGE_SIZE], (bp % PAGE_SIZE) // r]
            lp = bt[P // PAGE_SIZE - 1]
            self.indexer.compressor.kv_state[:1] = self.pg_iacc_kv[lp]
            self.indexer.compressor.score_state[:1] = self.pg_iacc_sc[lp]

    def _scatter_to_pages(self, bt: torch.Tensor, start_pos: int, seqlen: int, kv: torch.Tensor):
        """Write a prefill chunk's new raw KV + compressed blocks + (at a page-aligned end) the
        compressor accumulator snapshot into the paged store via block_table. bsz=1."""
        P, S, r, win = start_pos, seqlen, self.ratio, self.window
        dev = self.pg_raw.device
        bt = bt.reshape(-1).to(dev)
        # write the window snapshot (last `window` raw tokens) of every page fully covered by this
        # chunk. A prefill chunk carries all its tokens in kv, so the window ending at boundary e is
        # kv[e-win : e]. A decode step (S == 1) uses attn.decode, which keeps the window in the ring
        # buffer self.kv_cache; a page boundary is a multiple of win (128), so at that moment the ring
        # is already chronological and self.kv_cache[0, :win] is exactly that snapshot.
        e = (P // PAGE_SIZE + 1) * PAGE_SIZE
        while e <= P + S:
            if S == 1:
                self.pg_raw[bt[e // PAGE_SIZE - 1]] = self.kv_cache[0, :win]
            else:
                self.pg_raw[bt[e // PAGE_SIZE - 1]] = kv[0, e - win - P : e - P]
            e += PAGE_SIZE
        aligned = (P + S) % PAGE_SIZE == 0
        if r:
            b0, b1 = P // r, (P + S) // r
            if b1 > b0:
                bp = torch.arange(b0, b1, device = dev) * r
                self.pg_blk[bt[bp // PAGE_SIZE], (bp % PAGE_SIZE) // r] = self.compressor.kv_cache[0, b0:b1]
            if aligned and self.compressor.coff > 1:
                lp = bt[(P + S) // PAGE_SIZE - 1]
                self.pg_acc_kv[lp] = self.compressor.kv_state[0]
                self.pg_acc_sc[lp] = self.compressor.score_state[0]
        if self.indexer is not None:
            b0, b1 = P // r, (P + S) // r
            if b1 > b0:
                bp = torch.arange(b0, b1, device = dev) * r
                self.pg_iblk[bt[bp // PAGE_SIZE], (bp % PAGE_SIZE) // r] = self.indexer.kv_cache[0, b0:b1]
            if aligned:
                lp = bt[(P + S) // PAGE_SIZE - 1]
                self.pg_iacc_kv[lp] = self.indexer.compressor.kv_state[0]
                self.pg_iacc_sc[lp] = self.indexer.compressor.score_state[0]

    def decode(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """One token, no data-dependent shapes or control flow, so it can be captured.

        Same computation as forward() with seqlen == 1 and start_pos > 0; it differs only in that
        the position arrives as a device tensor and every table is emitted at its full size (see
        window_idxs_decode / compress_idxs_decode / DSV4Indexer.select_decode).
        """
        bsz = x.shape[0]
        win, r, rd = self.window, self.ratio, self.rope_dim
        dev = x.device
        freqs = self.freqs_cis.index_select(0, pos)

        qr = rms_norm(self.wq_a.forward(x, {}), self.t["q_norm.weight"], self.eps)

        kv = rms_norm(self.wkv.forward(x, {}), self.t["kv_norm.weight"], self.eps)
        apply_rotary_emb(kv[..., -rd:], freqs)
        fake_quant_fp8(kv[..., :-rd], 64)
        self.kv_cache.index_copy_(1, pos % win, kv)

        if r:
            self.compressor.compress_decode(x, pos)
        if self.indexer is not None:
            self.indexer.compressor.compress_decode(x, pos)

        q = self.wq_b.forward(qr, {}).unflatten(-1, (self.n_heads, self.head_dim))
        q = q * torch.rsqrt(q.square().mean(-1, keepdim = True, dtype = torch.float32)
                            + self.eps).to(q.dtype)
        apply_rotary_emb(q[..., -rd:], freqs)

        idxs = window_idxs_decode(win, pos, bsz, dev)
        if r:
            if self.indexer is not None:
                c_idxs = self.indexer.select_decode(x, qr, pos, win)
            else:
                c_idxs = compress_idxs_decode(r, pos, win, self.n_blocks_max, bsz, dev)
            idxs = torch.cat([idxs, c_idxs], dim = -1)
            self.last_topk_decode = c_idxs

        o = sparse_attn(q, self.kv_cache[:bsz], self.t["attn_sink"], idxs.int(), self.softmax_scale)
        apply_rotary_emb(o[..., -rd:], freqs, True)

        o = self.wo_a_fused(o.view(bsz, 1, self.n_groups, -1))
        return self.wo_b.forward(o, {})

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype = None) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        start_pos = params.get("start_pos", 0)   # calibration runs each row from scratch
        end_pos = start_pos + seqlen

        # Generator path: a CacheLayer_DSV4 is attached, so size the buffers to the cache's full token
        # budget rather than the prompt length -- decode must not grow the cache mid-sequence, which
        # the compressor's running state cannot do. This is only safe at a sequence start, so a buffer
        # allocated too small by an earlier warmup/simulation forward (which runs before the cache is
        # attached, with no cache_layers) is grown to the budget here on the first real forward.
        if self.cache_layers and start_pos == 0:
            budget = self.cache_layers[0].max_num_tokens
            if self.kv_cache is None or self.max_seq < budget or self.max_bsz < bsz:
                self.alloc_cache(max(bsz, self.max_bsz), budget, self.device or x.device, x.dtype)
                if os.environ.get("DSV4_PAGED", "0") == "1" and not self.paged:
                    self.alloc_paged(budget // PAGE_SIZE, self.device or x.device, x.dtype)

        # Quantization calibration drives modules directly and never calls alloc_cache, so the
        # cache is grown on demand. Only safe to (re)allocate at the start of a sequence.
        if self.kv_cache is None or self.max_bsz < bsz or self.max_seq < end_pos:
            assert start_pos == 0, "cannot grow the KV cache mid-sequence"
            self.alloc_cache(max(bsz, self.max_bsz), end_pos, x.device, x.dtype)

        # Native paging: reconstruct the working state from the paged store before a mid-sequence
        # prefill chunk (page-aligned start), and write it back after. Guarded on a block_table being
        # present (generator path); direct/calibration forwards keep the contiguous path.
        # Only a prefill chunk (seqlen > 1) gathers: it begins at a page boundary and may not continue
        # the live module state (reuse jump / session switch). Decode (seqlen == 1) continues the live
        # state carried from the prefill -- its start_pos is not page-aligned, so a gather there would
        # be meaningless; it only scatters newly completed pages as it crosses their boundaries.
        paged = self.paged and params.get("block_table") is not None \
            and not params.get("autosplit_sim")
        pbt = params.get("block_table") if paged else None
        if paged and start_pos > 0 and seqlen > 1:
            self._gather_from_pages(pbt, start_pos)

        win, r, rd = self.window, self.ratio, self.rope_dim
        freqs = self.freqs_cis[start_pos : start_pos + seqlen]
        dev = x.device

        qr = rms_norm(self.wq_a.forward(x, params), self.t["q_norm.weight"], self.eps)

        # single shared KV head; nope dims are fp8 fake-quantized to match QAT
        kv = rms_norm(self.wkv.forward(x, params), self.t["kv_norm.weight"], self.eps)
        apply_rotary_emb(kv[..., -rd:], freqs)
        fake_quant_fp8(kv[..., :-rd], 64)

        if start_pos == 0:
            # Fresh sequence: clear the running compressor/window state. The generator does not
            # re-alloc the cache between requests, so without this a new prompt would inherit the
            # previous sequence's accumulator residue (read back during decode -> wrong output).
            self.win_raw = None
            if self.compressor is not None:
                self.compressor.kv_state.zero_()
                self.compressor.score_state.fill_(float("-inf"))
            if self.indexer is not None:
                self.indexer.compressor.kv_state.zero_()
                self.indexer.compressor.score_state.fill_(float("-inf"))
            if seqlen <= win:
                self.kv_cache[:bsz, :seqlen] = kv
            else:
                cut = seqlen % win
                self.kv_cache[:bsz, cut : win], self.kv_cache[:bsz, :cut] = \
                    kv[:, -win:].split([win - cut, cut], dim = 1)
            self.win_raw = kv[:, -win:].clone()   # chronological window seed for a following chunk
            kv_full = kv
            if r:
                kv_c = self.compressor.compress(x, start_pos)
                if kv_c is not None:
                    kv_full = torch.cat([kv, kv_c], dim = 1)
            offset = kv.size(1)
            pre = 0
        else:
            # Mid-sequence prefill chunk (seqlen > 1, start_pos > 0); a one-token step is instead the
            # captured decode path. The generator page-aligns chunk boundaries to 256, a multiple of
            # both compress ratios (4, 128) and of the window (128), so a chunk begins on a fresh
            # block and carries exactly `win` raw tokens of history. That history is win_raw (kept
            # chronological); the ring buffer is rewritten here only so the decode that follows the
            # last chunk sees the correct window. The chunk's own attention reads kv_ctx directly.
            pre = self.win_raw.size(1)
            kv_ctx = torch.cat([self.win_raw, kv], dim = 1)   # [b, pre + seqlen, d], chronological
            assert kv_ctx.size(1) >= win, "chunk must carry a full window of history"
            tail = kv_ctx[:, -win:]
            cut = end_pos % win
            if cut == 0:
                self.kv_cache[:bsz, :win] = tail
            else:
                self.kv_cache[:bsz, cut : win], self.kv_cache[:bsz, :cut] = \
                    tail.split([win - cut, cut], dim = 1)
            self.win_raw = tail.clone()
            kv_full = kv_ctx
            offset = kv_ctx.size(1)
            if r:
                self.compressor.compress(x, start_pos)        # updates compressor.kv_cache in place
                n_blocks = end_pos // r
                if n_blocks > 0:
                    kv_full = torch.cat(
                        [kv_ctx, self.compressor.kv_cache[:bsz, :n_blocks]], dim = 1)

        if self.indexer is not None:
            self.indexer.compress(x, start_pos)      # once for the whole sequence

        out, topk = [], []
        for i in range(0, seqlen, Q_CHUNK):
            j = min(i + Q_CHUNK, seqlen)
            # .contiguous(): a token-slice of a [b, s, d] tensor is strided for b > 1, and the
            # Linear kernels take a flat view of their input
            xc = x[:, i:j].contiguous()
            qrc = qr[:, i:j].contiguous()
            fc = freqs[i:j]

            q = self.wq_b.forward(qrc, params).unflatten(-1, (self.n_heads, self.head_dim))
            # dtype = fp32 accumulates in fp32 without materializing an fp32 copy of q
            q = q * torch.rsqrt(q.square().mean(-1, keepdim = True, dtype = torch.float32)
                                + self.eps).to(q.dtype)
            apply_rotary_emb(q[..., -rd:], fc)

            if pre:      # chunk: causal window / blocks over absolute positions (see helpers above)
                idxs = window_idxs_chunk(win, pre, seqlen, dev).expand(bsz, -1, -1)[:, i:j]
            else:
                idxs = window_topk_idxs(win, bsz, seqlen, start_pos, dev)[:, i:j]
            if r:
                if self.indexer is not None:
                    c_idxs = self.indexer.select(xc, qrc, start_pos, offset, q_offset = i,
                                                 seqlen_total = seqlen)
                    topk.append(c_idxs)
                elif pre:
                    c_idxs = compress_idxs_chunk(r, start_pos, seqlen, offset, dev).expand(bsz, -1, -1)[:, i:j]
                else:
                    c_idxs = compress_topk_idxs(r, bsz, seqlen, start_pos, offset, dev)[:, i:j]
                idxs = torch.cat([idxs, c_idxs], dim = -1)

            o = sparse_attn(q, kv_full, self.t["attn_sink"], idxs.int(), self.softmax_scale)
            apply_rotary_emb(o[..., -rd:], fc, True)     # value == key, so undo the rotation

            # grouped low-rank output projection: each group compresses its own 8 heads to rank
            # o_lora_rank, and wo_b mixes the groups afterwards
            o = o.view(bsz, j - i, self.n_groups, -1)
            # .contiguous(): the EXL3 gemm kernel reads its input directly and cannot take a
            # strided slice (torch's matmul can, which is why this only breaks once quantized)
            o = torch.cat([self.wo_a[g].forward(o[:, :, g].contiguous(), params)
                           for g in range(self.n_groups)], dim = -1)
            out.append(self.wo_b.forward(o, params))

        if topk:
            self.last_topk = torch.cat(topk, dim = 1) if len(topk) > 1 else topk[0]
        if paged:
            self._scatter_to_pages(pbt, start_pos, seqlen, kv)
        self._live_pos = end_pos    # decode continues from here (see DSV4Block.forward)
        return torch.cat(out, dim = 1) if len(out) > 1 else out[0]


class DSV4MoE(BlockSparseMLP):
    """256 routed experts (top-6) + one shared expert, on exllamav3's fused MoE path.

    Only the router is DeepSeek-specific:
      - scores are sqrt(softplus(logits)), computed in fp32 (the gate weight is fp32 in the
        checkpoint and the top-k margins are small)
      - the noaux_tc bias shifts SELECTION only; the weights are gathered from the unbiased scores.
        Every bias in this checkpoint is ~8.08, so using biased scores as weights would flatten the
        expert distribution to near-uniform.
      - the first num_hash_layers layers do not use the router for selection at all: the experts
        are a frozen lookup on the token id, which is why input_ids must reach every MoE forward.

    The SwiGLU clamp is exllamav3's own act_limit, whose semantics already match the reference
    exactly (up clamped both ways, gate clamped from above only).
    """

    def __init__(self, config, key, layer_idx: int):
        self.hash = layer_idx < config.num_hash_layers
        super().__init__(
            config = config,
            key = key,
            hidden_size = config.hidden_size,
            intermediate_size = config.moe_intermediate_size,
            num_experts = config.num_experts,
            num_experts_per_tok = config.num_experts_per_tok,
            key_up = "experts.{expert_idx}.w3",
            key_gate = "experts.{expert_idx}.w1",
            key_down = "experts.{expert_idx}.w2",
            key_routing_gate = "gate",
            key_e_score_bias = None if self.hash else "gate.bias",
            qmap = "block.mlp",
            router_type = self._route,
            routed_scaling_factor = config.routed_scaling_factor,
            act_limit = config.swiglu_limit,
            interm_dtype = torch.half,
            out_dtype = torch.float,
            shared_experts = GatedMLP(
                config = config,
                key = f"{key}.shared_experts",
                hidden_size = config.hidden_size,
                intermediate_size = config.moe_intermediate_size,
                key_up = "w3",
                key_gate = "w1",
                key_down = "w2",
                qmap = "block.mlp",
                act_limit = config.swiglu_limit,
                interm_dtype = torch.half,
                out_dtype = torch.float,
            ),
        )
        self.layer_idx = layer_idx
        self.score_func = config.scoring_func
        self.gate_fp32 = None
        self.bias_fp32 = None
        self.tid2eid = None

    @override
    def load(self, device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        # Score in fp32 against the checkpoint's fp32 gate and bias, not the fp16 copies the fused
        # path keeps. The noaux_tc bias is ~8.08 while the top-k margins between experts are tiny,
        # and fp16's step at that magnitude (~0.008) is enough to reorder them: with an fp16 bias
        # the selection flips on ~0.8% of tokens, which is a 6% error in the layer output.
        self.gate_fp32 = stc.get_tensor(f"{self.key}.gate.weight", device).float()
        if self.hash:
            self.tid2eid = stc.get_tensor(f"{self.key}.gate.tid2eid", device)
        else:
            self.bias_fp32 = stc.get_tensor(f"{self.key}.gate.bias", device).float()

    @override
    def unload(self):
        self.gate_fp32 = None
        self.bias_fp32 = None
        self.tid2eid = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.hash and self.tid2eid is not None:
            t[f"{self.key}.gate.tid2eid"] = self.tid2eid
        return t

    def _route(self, bsz, cfg, y, params):
        scores = F.softplus(F.linear(y.float(), self.gate_fp32))
        scores = scores.sqrt() if self.score_func == "sqrtsoftplus" else scores

        if params.get("activate_all_experts"):
            # Quantization calibration: every expert must see data. Weights stay exact.
            indices = torch.arange(cfg.num_experts, device = y.device).expand(scores.shape[0], -1)
        elif self.hash:
            input_ids = params["input_ids"].to(self.tid2eid.device).flatten()
            indices = self.tid2eid[input_ids[:scores.shape[0]]]
        else:
            choice = scores + self.bias_fp32.unsqueeze(0)   # selection only, fp32
            indices = choice.topk(cfg.num_experts_per_tok, dim = -1, sorted = False)[1]

        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(-1, keepdim = True) + 1e-20)
        weights = weights * cfg.routed_scaling_factor
        return indices, weights.half()


class DSV4Embedding(DSV4Base):
    """Embedding, expanded into hc_mult identical residual streams (flattened into the last dim)."""

    def __init__(self, config, key):
        super().__init__(config, key)
        self.hc_mult = config.hc_mult

    def load(self, device, **kwargs):
        self._load(device, {"weight": None})

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype = None) -> torch.Tensor:
        h = F.embedding(x, self.t["weight"]).to(torch.bfloat16)   # residual stream is bf16
        return h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1).flatten(2)


class DSV4Block(DSV4Base):
    """Transformer block with mHC instead of plain residual connections.

    The hidden state arrives flattened as [b, s, hc_mult * d]. Attention and the MoE each get their
    own fold/unfold pair: fold hc_mult streams into one vector, run the sublayer, then scatter the
    result back and re-mix the residual with a doubly-stochastic matrix.
    """

    def __init__(self, config, key, layer_idx: int):
        super().__init__(config, key)
        self.hc_mult = config.hc_mult
        self.hc_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.eps = config.rms_norm_eps
        self.dim = config.hidden_size
        self.layer_idx = layer_idx

        self.attn = DSV4Attention(config, f"{key}.attn", layer_idx)
        self.ffn = DSV4MoE(config, f"{key}.ffn", layer_idx)
        self.register_submodule(self.attn)
        self.register_submodule(self.ffn)
        self.graphs = {}
        self.pos_buf = None

    def load(self, device, **kwargs):
        self._load(device, {
            "attn_norm.weight": torch.float32, "ffn_norm.weight": torch.float32,
            "hc_attn_fn": torch.float32, "hc_ffn_fn": torch.float32,
            "hc_attn_base": torch.float32, "hc_ffn_base": torch.float32,
            "hc_attn_scale": torch.float32, "hc_ffn_scale": torch.float32,
        })
        self.attn.load(device)
        self.ffn.load(device)
        # Not an inference tensor: loading runs under inference_mode, but the decode step writes the
        # position into this buffer from normal mode, and torch forbids that on a tensor born there.
        with torch.inference_mode(False):
            self.pos_buf = torch.zeros(1, dtype = torch.long, device = device)

    # mHC is entirely per-token, but it runs in fp32 over the flattened hc_mult * hidden vector:
    # [b, s, 16384] fp32 is 2 GB at 32k and 4 GB at 64k. Chunking over tokens is exact and bounds
    # the peak; without it prefill OOMs well before the context lengths this model exists for.

    # The mHC mixers are pure functions of the hidden state, so on a decode step -- where their
    # shapes are fixed -- they can be captured as CUDA graphs. They are more than half of the step,
    # almost entirely in launch overhead, and this is where that goes away. Attention cannot be
    # captured the same way: its shapes grow with the context.

    def _mixes(self, x, which: str):
        """The 24-element mix vector per token. Stays in cuBLAS: it reads 1.5 MB of mixing weights
        and wants the whole GPU, which one block per token cannot give it.

        Chunked over tokens because the gemv needs the residual in fp32, and [b, s, hc * d] fp32 is
        2 GB at 32k -- the peak, not the total, is what has to be bounded."""
        s_len = x.shape[1]
        fn = self.t[f"hc_{which}_fn"]

        def chunk(xc):
            xf = xc.flatten(2).float()
            return F.linear(xf, fn) * torch.rsqrt(xf.square().mean(-1, keepdim = True) + self.eps)

        if s_len <= HC_CHUNK:
            return chunk(x)
        return torch.cat([chunk(x[:, i : i + HC_CHUNK].contiguous())
                          for i in range(0, s_len, HC_CHUNK)], dim = 1)

    def _pre_norm(self, x, which: str, norm_key: str):
        """Fold the residual streams, Sinkhorn, and norm -- one kernel, at any sequence length."""
        x = x.to(torch.bfloat16)        # forward() already does this; a test may drive us directly
        b, s = x.shape[0], x.shape[1]
        n = b * s
        mixes = self._mixes(x, which)

        h = torch.empty((n, self.dim), dtype = torch.half, device = x.device)
        post = torch.empty((n, self.hc_mult), dtype = torch.float, device = x.device)
        comb = torch.empty((n, self.hc_mult, self.hc_mult), dtype = torch.float, device = x.device)
        ext.dsv4_hc_pre(x.reshape(n, self.hc_mult, self.dim), mixes.reshape(n, -1),
                        self.t[f"hc_{which}_scale"], self.t[f"hc_{which}_base"],
                        self.t[norm_key], h, post, comb,
                        self.hc_iters, self.eps, self.hc_eps)
        return (h.view(b, s, self.dim), post.view(b, s, self.hc_mult),
                comb.view(b, s, self.hc_mult, self.hc_mult))

    def _post_c(self, x, residual, post, comb):
        residual = residual.to(torch.bfloat16)
        b, s = x.shape[0], x.shape[1]
        n = b * s
        out = torch.empty((n, self.hc_mult, self.dim), dtype = torch.bfloat16, device = x.device)
        ext.dsv4_hc_post(x.reshape(n, self.dim), residual.reshape(n, self.hc_mult, self.dim),
                         post.reshape(n, self.hc_mult),
                         comb.reshape(n, self.hc_mult, self.hc_mult), out)
        return out.view(b, s, self.hc_mult, self.dim)

    def _graph(self, name: str, fn, state_fn = None):
        if name not in self.graphs:
            self.graphs[name] = DecodeGraph(fn, state_fn)
        return self.graphs[name]

    @override
    def unload(self):
        self.graphs = {}        # the captured graphs pin the weights they were captured against
        self.pos_buf = None
        super().unload()

    def _attn_sublayer(self, x):
        """mHC fold, attention, mHC unfold -- the whole attention half of a decode step, captured
        as one graph. The position is read from pos_buf, which the caller fills before the replay."""
        res = x
        h, post, comb = self._pre_norm(x, "attn", "attn_norm.weight")
        h = self.attn.decode(h, self.pos_buf)
        return self._post_c(h, res, post, comb)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype = None) -> torch.Tensor:
        # The block owns the residual dtype: bf16 regardless of what the caller hands it (a resumed
        # quantization job replays an fp16 state from its checkpoint).
        x = x.to(torch.bfloat16).unflatten(-1, (self.hc_mult, self.dim))
        start_pos = params.get("start_pos", 0)
        graphed = x.shape[1] <= GRAPH_MAX_S

        # A one-token step past the first: the only case where attention has no data-dependent
        # shapes left, so the whole sublayer -- mixers and attention together -- is one graph.
        decode_step = x.shape[1] == 1 and start_pos > 0 and self.attn.kv_cache is not None
        if decode_step and self.attn.paged:
            # Native paging: run the same decode sublayer eagerly (graph capture is disabled because
            # persisting a completed page has data-dependent control flow), then scatter any page this
            # step just filled. Decode normally continues the live ring/compressor state -- no gather.
            # But if this step does not continue that state (start_pos != _live_pos), the whole prompt
            # was a prefix-reuse hit and no prefill chunk ran, so reconstruct the state from the reused
            # pages first (start_pos is then a page boundary).
            bt = params.get("block_table")
            if bt is not None and start_pos != self.attn._live_pos:
                self.attn._gather_from_pages(bt, start_pos, set_ring = True)
            self.pos_buf.fill_(start_pos)
            x = self._attn_sublayer(x)
            if bt is not None:
                self.attn._scatter_to_pages(bt, start_pos, 1, None)
            self.attn._live_pos = start_pos + 1
        elif graphed and decode_step:
            self.pos_buf.fill_(start_pos)
            g = self._graph("attn_sub", self._attn_sublayer, self.attn.state_tensors)
            x = g(x)
        else:
            res = x
            h, post, comb = self._pre_norm(x, "attn", "attn_norm.weight")
            h = self.attn.forward(h, params)
            x = self._post_c(h, res, post, comb)

        # The MoE stays eager: it reads input_ids and dispatches through exllamav3's own fused
        # kernels, so only the mixers around it are captured.
        res = x
        if graphed:
            h, post, comb = self._graph("pre_ffn", lambda t: self._pre_norm(t, "ffn", "ffn_norm.weight"))(x)
        else:
            h, post, comb = self._pre_norm(x, "ffn", "ffn_norm.weight")
        h = self.ffn.forward(h, params)
        x = self._graph("post_ffn", self._post_c)(h, res, post, comb) if graphed \
            else self._post_c(h, res, post, comb)

        return x.flatten(2)


class DSV4Head(DSV4Base):
    """Collapse the hc_mult streams (sigmoid-gated, no Sinkhorn), norm, project to logits."""

    def __init__(self, config, key):
        super().__init__(config, key)
        self.hc_mult = config.hc_mult
        self.dim = config.hidden_size
        self.eps = config.rms_norm_eps
        self.hc_eps = config.hc_eps
        self.caps.update({"logits_output": True})
        self.head = Linear(config, "head", config.hidden_size, config.vocab_size,
                           qmap = "block", qbits_key = "head_bits", caps = {"logits_output": True})
        self.register_submodule(self.head)

    # The final norm and the mHC head weights sit at the root of the checkpoint, but the converter
    # only keeps tensors whose name starts with the owning module's key. So they are re-emitted
    # under "head." and load() accepts either spelling (original checkpoint or converted model).
    RAW = ("hc_head_fn", "hc_head_base", "hc_head_scale", "norm.weight")

    def load(self, device, **kwargs):
        for n in self.RAW:
            t = self.config.stc.get_tensor(f"{self.key}.{n}", device, optional = True)
            if t is None:
                t = self.config.stc.get_tensor(n, device)
            self.t[n] = t.float()
        self.head.load(device)
        self.device = device

    @override
    def get_tensors(self):
        return {f"{self.key}.{n}": t for n, t in self.t.items()}

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype = None) -> torch.Tensor:
        x = x.unflatten(-1, (self.hc_mult, self.dim))
        shape, dtype = x.shape, x.dtype
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim = True) + self.eps)
        mixes = F.linear(xf, self.t["hc_head_fn"]) * rsqrt
        pre = torch.sigmoid(mixes * self.t["hc_head_scale"] + self.t["hc_head_base"]) + self.hc_eps
        h = (pre.unsqueeze(-1) * xf.view(shape)).sum(dim = 2).to(dtype)
        h = rms_norm(h, self.t["norm.weight"], self.eps).half()
        return self.head.forward(h, params)
