"""Stateful fp32 CPU inference for the existing Prelude/Core/Coda weights."""
from dataclasses import dataclass
import math
from typing import List

import torch
import torch.nn.functional as F

from .kernels import chunked_gla, chunked_gla_decay
from .sampling import sample


@dataclass
class SequenceState:
    prelude: List[torch.Tensor]
    core: List[List[torch.Tensor]]
    positions: torch.Tensor

    def matrices(self):
        return self.prelude + [s for tick in self.core for s in tick]

    @property
    def nbytes(self):
        return sum(s.numel() * s.element_size() for s in self.matrices() + [self.positions])


@dataclass
class InferenceOutput:
    logits: torch.Tensor
    state: SequenceState
    ticks: torch.Tensor


class InferenceEngine:
    """Owns no sequence history: callers explicitly pass a mutable SequenceState.

    Equal-length unpadded prompts are accepted in a batch. For unequal lengths,
    prefill separately or group by length; EOS padding is not a real prompt.
    Halting skips later ticks for each row and preserves their previous states.
    This changes their state trajectories relative to full-depth training.
    """
    def __init__(self, model, K=4, chunk_size=32, halt='none', halt_threshold=.01):
        if not isinstance(K, int) or K < 1 or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError('K and chunk_size must be positive integers')
        if halt not in ('none', 'hidden', 'kl'):
            raise ValueError('halt must be none, hidden or kl')
        if not math.isfinite(halt_threshold) or halt_threshold < 0:
            raise ValueError('halt_threshold must be finite and nonnegative')
        if any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError('CPU inference requires fp32 model weights on CPU')
        self.model = model.eval()
        self.K, self.chunk_size = K, chunk_size
        self.halt, self.halt_threshold = halt, halt_threshold

    def new_state(self, batch_size):
        m = self.model
        def zero():
            return torch.zeros(batch_size, m.num_heads, m.d_head, m.d_head, dtype=torch.float32)
        return SequenceState([zero() for _ in m.prelude.layers],
                             [[zero() for _ in m.core_layers] for _ in range(self.K)],
                             torch.zeros(batch_size, dtype=torch.long))

    def _validate(self, ids, state=None):
        if ids.device.type != 'cpu' or ids.dtype != torch.long or ids.ndim != 2 or not all(ids.shape):
            raise ValueError('input_ids must be a nonempty CPU int64 [batch, time] tensor')
        if (ids < 0).any() or (ids >= self.model.vocab_size).any():
            raise ValueError('token ID outside the model vocabulary')
        if state is not None:
            expected = (ids.shape[0], self.model.num_heads, self.model.d_head, self.model.d_head)
            if (len(state.prelude) != len(self.model.prelude.layers) or len(state.core) != self.K
                or any(len(t) != len(self.model.core_layers) for t in state.core)
                or state.positions.shape != (ids.shape[0],)
                or any(s.shape != expected or s.dtype != torch.float32 or s.device.type != 'cpu'
                       for s in state.matrices())):
                raise ValueError('state does not match batch size, model or tick count')

    def _block(self, layer, h, initial, state):
        x = layer.attn_norm(h + initial)
        a = layer.attn
        if getattr(a, 'style', 'legacy') == 'gla':
            q, k, v, g = a.project(x)
            out, state = chunked_gla_decay(q, k, v, g, initial_state=state, output_final_state=True)
            h = h + a.readout(out)
            h = h + layer.ffn(layer.ffn_norm(h))
            return h, state
        shape = (*x.shape[:2], a.num_heads, a.d_head)
        q, k, v = (p(x).reshape(shape) for p in (a.q_proj, a.k_proj, a.v_proj))
        out, state = chunked_gla(q, k, v, initial_state=state, output_final_state=True)
        h = h + a.o_proj(out.reshape(*x.shape[:2], -1))
        h = h + layer.ffn(layer.ffn_norm(h))
        return h, state

    def _chunk_hidden(self, ids, state):
        h = self.model.embeddings(ids)
        for i, layer in enumerate(self.model.prelude.layers):
            h, state.prelude[i] = self._block(layer, h, h, state.prelude[i])
        initial = h
        for tick in range(self.K):
            for i, layer in enumerate(self.model.core_layers):
                h, state.core[tick][i] = self._block(layer, h, initial, state.core[tick][i])
        state.positions += ids.shape[1]
        return h

    def _head(self, hidden):
        h, _ = self.model.coda(hidden)
        return F.linear(h, self.model.embeddings.weight)

    @torch.inference_mode()
    def prefill(self, input_ids, state=None):
        """Consume a prompt in chunks; return [B,V] last-position logits only."""
        self._validate(input_ids, state)
        if state is None:
            state = self.new_state(input_ids.shape[0])
        if self.halt != 'none':
            # Each token must make its own halting decision, just as in decode.
            for token in input_ids.unbind(1):
                out = self.step(token, state)
            return out
        for start in range(0, input_ids.shape[1], self.chunk_size):
            hidden = self._chunk_hidden(input_ids[:, start:start+self.chunk_size], state)
        logits = self._head(hidden[:, -1:])[:, 0]
        return InferenceOutput(logits, state, torch.full((input_ids.shape[0],), self.K, dtype=torch.long))

    @torch.inference_mode()
    def step(self, input_ids, state, active_mask=None):
        """Consume one token per active row. Inactive rows perform no updates."""
        ids = input_ids[:, None] if input_ids.ndim == 1 else input_ids
        self._validate(ids, state)
        if ids.shape[1] != 1:
            raise ValueError('step consumes exactly one token per row')
        batch = ids.shape[0]
        if active_mask is None:
            active_mask = torch.ones(batch, dtype=torch.bool)
        if active_mask.shape != (batch,) or active_mask.dtype != torch.bool or active_mask.device.type != 'cpu':
            raise ValueError('active_mask must be CPU bool [batch]')
        rows = active_mask.nonzero().flatten()
        logits = torch.zeros(batch, self.model.vocab_size)
        ticks = torch.zeros(batch, dtype=torch.long)
        if rows.numel() == 0:
            return InferenceOutput(logits, state, ticks)
        h = self.model.embeddings(ids.index_select(0, rows))
        for i, layer in enumerate(self.model.prelude.layers):
            h, updated = self._block(layer, h, h, state.prelude[i].index_select(0, rows))
            state.prelude[i].index_copy_(0, rows, updated)
        initial = h
        previous_logp = None
        for tick in range(self.K):
            previous = h
            for i, layer in enumerate(self.model.core_layers):
                h, updated = self._block(layer, h, initial, state.core[tick][i].index_select(0, rows))
                state.core[tick][i].index_copy_(0, rows, updated)
            stop = torch.full((rows.numel(),), tick == self.K - 1, dtype=torch.bool)
            current_logits = self._head(h)[:, 0] if self.halt == 'kl' else None
            if self.halt == 'hidden' and tick > 0:
                relative = (h - previous).norm(dim=-1)[:, 0] / previous.norm(dim=-1)[:, 0].clamp_min(1e-8)
                stop |= relative <= self.halt_threshold
            elif self.halt == 'kl':
                # Tiny KL values subtract nearly equal log probabilities. fp32
                # cancellation can move identical rows across a halt threshold
                # merely by changing batch size; only this signal uses fp64.
                logp = F.log_softmax(current_logits, dim=-1, dtype=torch.float64)
                if previous_logp is not None:
                    # KL(P_current || P_previous), per sequence, never softmax.log().
                    divergence = (logp.exp() * (logp - previous_logp)).sum(-1).clamp_min(0)
                    stop |= divergence <= self.halt_threshold
            if stop.any():
                chosen = current_logits[stop] if current_logits is not None else self._head(h[stop])[:, 0]
                logits.index_copy_(0, rows[stop], chosen)
                ticks[rows[stop]] = tick + 1
            keep = ~stop
            if not keep.any():
                break
            rows, h, initial = rows[keep], h[keep], initial[keep]
            if self.halt == 'kl':
                previous_logp = logp[keep]
        state.positions[active_mask] += 1
        return InferenceOutput(logits, state, ticks)

    @torch.inference_mode()
    def generate(self, prompt_ids, max_new_tokens=100, temperature=1.0, top_k=0,
                 top_p=1.0, repetition_penalty=1.0, eos_token_id=None, generator=None):
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError('max_new_tokens must be a nonnegative integer')
        self._validate(prompt_ids)
        if eos_token_id is not None and not 0 <= eos_token_id < self.model.vocab_size:
            raise ValueError('eos_token_id outside vocabulary')
        if max_new_tokens == 0:
            return prompt_ids.clone()
        batch, length = prompt_ids.shape
        # Output storage grows with the requested output, never inside the cache.
        generated = torch.empty(batch, length + max_new_tokens, dtype=torch.long)
        generated[:, :length] = prompt_ids
        out = self.prefill(prompt_ids)
        finished = torch.zeros(batch, dtype=torch.bool)
        for offset in range(max_new_tokens):
            token = sample(out.logits, temperature=temperature, top_k=top_k, top_p=top_p,
                           repetition_penalty=repetition_penalty, history=generated[:, :length+offset],
                           generator=generator)
            if eos_token_id is not None:
                token[finished] = eos_token_id
                finished |= token == eos_token_id
            generated[:, length+offset] = token
            if finished.all() or offset == max_new_tokens - 1:
                return generated[:, :length+offset+1]
            out = self.step(token, out.state, active_mask=~finished)
