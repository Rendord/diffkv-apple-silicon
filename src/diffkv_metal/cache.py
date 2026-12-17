"""A DiffKV KV cache that plugs into mlx-lm.

Holds only quantized data. Demotion from ``K8V4`` to ``K4V2`` requantizes from the dequantized high
codes rather than from originals -- a real system has no originals to return to, and keeping them
would quietly invalidate the memory measurement this exists to produce.

Prefill runs through exact attention and the resulting score matrix drives the initial tier
assignment, matching the paper's prompt phase. Decoding then runs on the packed cache, with each
step's scores coming free out of the attention kernel.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from diffkv_ref import Tier

from .fast_attention import two_tier_attention
from .quantize import quantize_pack, unpack_reference

HIGH_BITS = (8, 4)
LOW_BITS = (4, 2)
# Quantization groups per tier, from the reference implementation's Qwen2 config
# (examples/debug_qwen2.py: quant_groups = [1, 2, 2, 4]). Finer grouping as precision falls.
HIGH_GROUPS = (1, 2)
LOW_GROUPS = (2, 4)
RECENT_WINDOW = 64


def _dequantize(codes, scale, zero, bits, dim) -> np.ndarray:
    return unpack_reference(codes, scale, zero, bits, dim)


@dataclass
class TierStore:
    """Packed codes and metadata for one precision tier, one layer."""

    key_bits: int
    value_bits: int
    key_groups: int = 1
    value_groups: int = 1
    k_codes: mx.array | None = None
    k_scale: mx.array | None = None
    k_zero: mx.array | None = None
    v_codes: mx.array | None = None
    v_scale: mx.array | None = None
    v_zero: mx.array | None = None

    @property
    def empty(self) -> bool:
        return self.k_codes is None

    def nbytes(self) -> int:
        if self.empty:
            return 0
        return sum(
            a.nbytes
            for a in (self.k_codes, self.k_scale, self.k_zero,
                      self.v_codes, self.v_scale, self.v_zero)
        )


class DiffKVCache:
    """Per-layer differentiated KV cache.

    One instance per transformer layer, matching mlx-lm's cache convention.
    """

    def __init__(
        self,
        alpha_high: float,
        alpha_low: float,
        window: int = RECENT_WINDOW,
        high_bits: tuple[int, int] = HIGH_BITS,
        low_bits: tuple[int, int] = LOW_BITS,
        high_groups: tuple[int, int] = HIGH_GROUPS,
        low_groups: tuple[int, int] = LOW_GROUPS,
        enable_low_tier: bool = True,
    ):
        self.alpha_high = alpha_high
        self.alpha_low = alpha_low
        self.window = window
        self.high_bits = high_bits
        self.low_bits = low_bits
        self.high_groups = high_groups
        self.low_groups = low_groups
        self.enable_low_tier = enable_low_tier

        self.offset = 0
        self.n_kv_heads: int | None = None
        self.head_dim: int | None = None

        # Full-precision staging for the prompt phase only; released by compress().
        self._pending_k: list[mx.array] = []
        self._pending_v: list[mx.array] = []
        self._compressed = False

        # Dense per-token storage, one entry per position, tier recorded separately.
        self.tiers: np.ndarray | None = None
        self.score_sum: np.ndarray | None = None
        self.score_count: np.ndarray | None = None
        self.high = TierStore(*high_bits, *high_groups)
        self.low = TierStore(*low_bits, *low_groups)

        # Cached validity masks, rebuilt only when tiers change.
        self._high_valid: mx.array | None = None
        self._low_valid: mx.array | None = None
        self._valid_dirty = True
        self._low_occupied = True
        # GPU-resident score accumulator, folded into score_sum only when tiering needs it.
        self._score_sum_gpu: mx.array | None = None
        self._gpu_steps = 0

    # --- mlx-lm cache interface --------------------------------------------------------------

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        """Stage during prefill, append to the packed store during decode.

        The prefill return feeds mlx-lm's ordinary attention path. After :meth:`compress` the return
        is ignored -- the patched SDPA reads the packed cache off this object instead.
        """
        if self.n_kv_heads is None:
            self.n_kv_heads = keys.shape[1]
            self.head_dim = keys.shape[3]

        if self._compressed:
            self.append(keys, values)
            return keys, values

        self._pending_k.append(keys)
        self._pending_v.append(values)
        self.offset += keys.shape[2]
        return mx.concatenate(self._pending_k, axis=2), mx.concatenate(self._pending_v, axis=2)

    @property
    def is_compressed(self) -> bool:
        return self._compressed

    def state_arrays(self):
        """Staged full-precision cache, ``[n_kv_heads, n_tokens, head_dim]`` each."""
        k = mx.concatenate(self._pending_k, axis=2)[0]
        v = mx.concatenate(self._pending_v, axis=2)[0]
        return k, v

    # --- compression -------------------------------------------------------------------------

    def assign_initial_tiers(self, scores: np.ndarray) -> None:
        """Tier every staged token from prompt-phase importance scores.

        ``scores`` is ``[n_kv_heads, n_tokens]``. The trailing ``window`` positions are forced to the
        high tier regardless of score.
        """
        n_kv, n_tokens = scores.shape
        position = np.arange(1, n_tokens + 1, dtype=np.float64)

        tiers = np.full((n_kv, n_tokens), Tier.PRUNED, dtype=np.int8)
        if self.enable_low_tier:
            tiers[scores >= self.alpha_low / position] = Tier.LOW
            tiers[scores >= self.alpha_high / position] = Tier.HIGH
        else:
            # With the low tier off, alpha_low is the retention threshold and survivors are all
            # high precision -- the paper's own parameterization for Qwen2.5-7B.
            tiers[scores >= self.alpha_low / position] = Tier.HIGH
        if self.window > 0:
            tiers[:, max(0, n_tokens - self.window):] = Tier.HIGH

        self.tiers = tiers
        self.score_sum = scores * (n_tokens - np.arange(n_tokens))
        self.score_count = np.tile(
            (n_tokens - np.arange(n_tokens)).astype(np.float64), (n_kv, 1)
        )

    def compress(self) -> None:
        """Quantize the staged cache into tiered storage and release full precision."""
        if self._compressed:
            return
        k, v = self.state_arrays()
        k_np = np.array(k.astype(mx.float32))
        v_np = np.array(v.astype(mx.float32))

        self._pack_tiers(k_np, v_np)
        self._pending_k.clear()
        self._pending_v.clear()
        self._compressed = True

    def _pack_tiers(self, k_np: np.ndarray, v_np: np.ndarray) -> None:
        """Pack each tier's tokens, leaving pruned slots zeroed and unread."""
        n_kv, n_tokens, dim = k_np.shape

        for store, tier in ((self.high, Tier.HIGH), (self.low, Tier.LOW)):
            kb, vb = store.key_bits, store.value_bits
            kg, vg = store.key_groups, store.value_groups
            # Pack the full grid; the valid mask keeps other tiers out of attention. Wasteful in
            # host memory, but the reported footprint counts only in-tier tokens.
            kc, ks, kz = quantize_pack(mx.array(k_np.reshape(-1, dim)), kb, kg)
            vc, vs, vz = quantize_pack(mx.array(v_np.reshape(-1, dim)), vb, vg)
            store.k_codes = kc.reshape(n_kv, n_tokens, -1)
            store.k_scale = ks.reshape(n_kv, n_tokens, kg)
            store.k_zero = kz.reshape(n_kv, n_tokens, kg)
            store.v_codes = vc.reshape(n_kv, n_tokens, -1)
            store.v_scale = vs.reshape(n_kv, n_tokens, vg)
            store.v_zero = vz.reshape(n_kv, n_tokens, vg)
            mx.eval(store.k_codes, store.k_scale, store.k_zero,
                    store.v_codes, store.v_scale, store.v_zero)

    # --- attention ---------------------------------------------------------------------------

    def attend(self, queries: mx.array, scale: float) -> mx.array:
        """Attention of a single decode query against the packed cache.

        ``queries`` is ``[1, n_q_heads, 1, head_dim]``. Importance accumulation stays on the GPU --
        the previous host round trip per layer per token dominated decode time.
        """
        q = queries[0, :, 0, :]
        group = q.shape[0] // self.n_kv_heads

        if self._high_valid is None or self._valid_dirty:
            self._refresh_valid()

        out, probs_high, probs_low = two_tier_attention(
            q, self.high, self.low, self._high_valid, self._low_valid,
            kv_group_size=group, head_dim=self.head_dim, scale=scale,
            low_occupied=self._low_occupied,
        )
        self._accumulate_scores(probs_high + probs_low, group)
        return out[None, :, None, :]

    def _refresh_valid(self) -> None:
        high = self.tiers == Tier.HIGH
        low = self.tiers == Tier.LOW
        self._high_valid = mx.array(high.astype(np.uint8))
        self._low_valid = mx.array(low.astype(np.uint8))
        self._low_occupied = bool(low.any())
        self._valid_dirty = False

    def _accumulate_scores(self, probs: mx.array, group: int) -> None:
        """Fold this step's attention into the running per-token importance.

        Query heads sharing a KV head combine by maximum, per the paper's GQA rule. Kept as MLX
        arrays so no device sync is forced; the host copy happens only when tiering needs it.
        """
        per_kv = mx.max(probs.reshape(self.n_kv_heads, group, -1), axis=1)
        if self._score_sum_gpu is None:
            self._score_sum_gpu = per_kv
        else:
            self._score_sum_gpu = self._score_sum_gpu + per_kv
        self._gpu_steps += 1

    def _sync_scores(self) -> None:
        """Fold GPU-side score accumulation back into the host arrays used for tiering."""
        if self._score_sum_gpu is None or self._gpu_steps == 0:
            return
        mx.eval(self._score_sum_gpu)
        acc = np.array(self._score_sum_gpu)
        width = min(acc.shape[1], self.score_sum.shape[1])
        self.score_sum[:, :width] += acc[:, :width]
        self.score_count[:, :width] += self._gpu_steps
        self._score_sum_gpu = None
        self._gpu_steps = 0

    # --- generation-phase tiering ------------------------------------------------------------

    def append(self, key: mx.array, value: mx.array) -> None:
        """Add one generated token at the high tier and retier whatever left the window."""
        k_np = np.array(key.astype(mx.float32)).reshape(self.n_kv_heads, 1, self.head_dim)
        v_np = np.array(value.astype(mx.float32)).reshape(self.n_kv_heads, 1, self.head_dim)

        for store in (self.high, self.low):
            kg, vg = store.key_groups, store.value_groups
            kc, ks, kz = quantize_pack(mx.array(k_np.reshape(-1, self.head_dim)), store.key_bits, kg)
            vc, vs, vz = quantize_pack(mx.array(v_np.reshape(-1, self.head_dim)), store.value_bits, vg)
            store.k_codes = mx.concatenate([store.k_codes, kc.reshape(self.n_kv_heads, 1, -1)], axis=1)
            store.k_scale = mx.concatenate([store.k_scale, ks.reshape(self.n_kv_heads, 1, kg)], axis=1)
            store.k_zero = mx.concatenate([store.k_zero, kz.reshape(self.n_kv_heads, 1, kg)], axis=1)
            store.v_codes = mx.concatenate([store.v_codes, vc.reshape(self.n_kv_heads, 1, -1)], axis=1)
            store.v_scale = mx.concatenate([store.v_scale, vs.reshape(self.n_kv_heads, 1, vg)], axis=1)
            store.v_zero = mx.concatenate([store.v_zero, vz.reshape(self.n_kv_heads, 1, vg)], axis=1)

        self.tiers = np.concatenate(
            [self.tiers, np.full((self.n_kv_heads, 1), Tier.HIGH, dtype=np.int8)], axis=1
        )
        self.score_sum = np.concatenate(
            [self.score_sum, np.zeros((self.n_kv_heads, 1))], axis=1
        )
        self.score_count = np.concatenate(
            [self.score_count, np.zeros((self.n_kv_heads, 1))], axis=1
        )
        self.offset += 1
        self._valid_dirty = True
        self._retier_window_exit()

    def _retier_window_exit(self) -> None:
        """Tier the token that just aged out of the recent window, then demote one victim."""
        self._sync_scores()
        n_tokens = self.tiers.shape[1]
        idx = n_tokens - self.window - 1
        if idx < 0:
            return

        # A token that has never been scored must not be tiered on its empty score. Matters when
        # window is 0, where the token leaving the window is the one just appended.
        if np.all(self.score_count[:, idx] == 0):
            return

        position = idx + 1
        score = self.score_sum[:, idx] / np.maximum(self.score_count[:, idx], 1)

        tier = np.full(self.n_kv_heads, Tier.PRUNED, dtype=np.int8)
        if self.enable_low_tier:
            tier[score >= self.alpha_low / position] = Tier.LOW
            tier[score >= self.alpha_high / position] = Tier.HIGH
        else:
            tier[score >= self.alpha_low / position] = Tier.HIGH
        self.tiers[:, idx] = tier

        self._demote_one(exclude_from=n_tokens - self.window)

    def _demote_one(self, exclude_from: int) -> None:
        """Algorithm 1's demotion step: one token, one level, per head.

        Membership is snapshotted before mutation so a token demoted HIGH -> LOW here cannot also be
        pruned in the same step.
        """
        n_tokens = self.tiers.shape[1]
        position = np.arange(1, n_tokens + 1, dtype=np.float64)
        mean_score = self.score_sum / np.maximum(self.score_count, 1)

        for head in range(self.n_kv_heads):
            eligible = np.arange(exclude_from)
            if self.enable_low_tier:
                steps = ((Tier.HIGH, self.alpha_high, Tier.LOW),
                         (Tier.LOW, self.alpha_low, Tier.PRUNED))
            else:
                # No intermediate tier to fall into; a failing token is pruned outright.
                steps = ((Tier.HIGH, self.alpha_low, Tier.PRUNED),)

            snapshot = [
                (threshold, target, eligible[self.tiers[head, :exclude_from] == tier])
                for tier, threshold, target in steps
            ]
            for threshold, target, members in snapshot:
                if members.size == 0:
                    continue
                victim = members[np.argmin(mean_score[head, members])]
                if mean_score[head, victim] < threshold / position[victim]:
                    self.tiers[head, victim] = target

    # --- accounting ----------------------------------------------------------------------------

    def finalize(self) -> None:
        """Fold any pending GPU score accumulation back to the host. Call before reading tiers."""
        self._sync_scores()

    def tier_counts(self) -> dict[str, int]:
        return {
            "high": int((self.tiers == Tier.HIGH).sum()),
            "low": int((self.tiers == Tier.LOW).sum()),
            "pruned": int((self.tiers == Tier.PRUNED).sum()),
        }
