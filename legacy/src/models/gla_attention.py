"""
Key-Tied Gated Linear Attention with O(1) sequence memory and per-tick recurrent state.

Following Yang et al. (ICML 2024) and SpikingBrain (arXiv:2509.05276), this implements:
  - Forget gate tied to key vector: alpha_t = 1 - sigmoid(k_t).
  - Per-tick recurrent state: S_t^{(m)} = S_{t-1}^{(m)} * (alpha_t ⊙ 1^T) + k_t @ v_t^T.
  - FP32 state to prevent decay underflow (crucial for per-tick stability).
  - Carry-forward on early exit: if halt at tick m* < K_max, state stays at S_t^{(m*)}.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math
from .cpu_linear import CPUStableLinear


class KeyTiedGLA(nn.Module):
    """
    Gated Linear Attention with key-tied forget gate and per-tick recurrent state.
    
    Per head, maintains FP32 recurrent state S_t^{(m)} in R^{d_k x d_v}.
    
    Forward pass per tick m:
      1. Compute Q, K, V from input.
      2. Compute forget gate: alpha_t = 1 - sigmoid(K).
      3. Update state: S_t^{(m)} = S_{t-1}^{(m)} * (alpha_t ⊙ 1^T) + K @ V^T.
      4. Compute output: o_t = S_t^{(m)^T @ Q.
      5. Store S_t^{(m)} for next token or next tick.
    
    Backward pass uses autograd through the state update (no custom BPTT logic here).
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        d_head: Optional[int] = None,
        bias: bool = False,
        style: str = 'legacy',
        gate_rank: int = 16,
        gate_tau: float = 16.0,
        half_life_range: Tuple[float, float] = (4.0, 512.0),
        init_std: float = 0.02,
        out_init_std: Optional[float] = None,
    ):
        """
        Args:
            d_model: Model dimension.
            num_heads: Number of attention heads.
            d_head: Dimension per head (defaults to d_model // num_heads).
            bias: Whether to use bias in linear projections.
            style: 'legacy' keeps the original key-tied gate alpha = 1 - sigmoid(k),
                unscaled query, no output norm and gain-0.01 init (bit-identical to
                old checkpoints). 'gla' uses a separate low-rank forget gate
                log(alpha) = logsigmoid(W_up W_down x + b) / tau with per-head
                half-life initialization, 1/sqrt(d_head) query scaling, a per-head
                RMSNorm on the readout and N(0, init_std) projections.
            gate_rank, gate_tau: Low-rank gate width and temperature (GLA paper: 16, 16).
            half_life_range: Initial forget-gate half-lives in tokens, spread
                geometrically across heads ('gla' only).
            init_std / out_init_std: Projection init for 'gla'; out defaults to init_std.
        """
        super().__init__()
        if style not in ('legacy', 'gla'):
            raise ValueError("style must be 'legacy' or 'gla'")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_head or (d_model // num_heads)
        self.style = style
        self.gate_tau = gate_tau
        self.backend = 'reference'  # CPU reference; training CLI explicitly selects CUDA FLA.

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        # Projections for Q, K, V, O.
        self.q_proj = CPUStableLinear(d_model, num_heads * self.d_head, bias=bias)
        self.k_proj = CPUStableLinear(d_model, num_heads * self.d_head, bias=bias)
        self.v_proj = CPUStableLinear(d_model, num_heads * self.d_head, bias=bias)
        self.o_proj = CPUStableLinear(num_heads * self.d_head, d_model, bias=bias)

        if style == 'legacy':
            # Initialize with smaller variance to stabilize training.
            for proj in [self.q_proj, self.k_proj, self.v_proj, self.o_proj]:
                nn.init.xavier_uniform_(proj.weight, gain=0.01)
            return

        for proj in [self.q_proj, self.k_proj, self.v_proj]:
            nn.init.normal_(proj.weight, std=init_std)
        nn.init.normal_(self.o_proj.weight, std=out_init_std or init_std)
        # Decoupled low-rank forget gate: what to keep is no longer what is written.
        self.gate_down = CPUStableLinear(d_model, gate_rank, bias=False)
        self.gate_up = CPUStableLinear(gate_rank, num_heads * self.d_head, bias=True)
        nn.init.normal_(self.gate_down.weight, std=init_std)
        nn.init.normal_(self.gate_up.weight, std=init_std)
        with torch.no_grad():
            lo, hi = half_life_range
            half_lives = torch.logspace(math.log10(lo), math.log10(hi), num_heads)
            # alpha = 0.5 ** (1 / half_life) = sigmoid(b) ** (1 / tau)  =>  b = logit(alpha ** tau)
            p = (0.5 ** (gate_tau / half_lives)).clamp(1e-4, 1 - 1e-4)
            b = torch.log(p) - torch.log1p(-p)
            self.gate_up.bias.copy_(b.repeat_interleave(self.d_head))
        # Per-head RMSNorm on the readout (GLA's GroupNorm) keeps attention output scale-free.
        self.out_norm = nn.Parameter(torch.ones(self.d_head))

    def project(self, x: torch.Tensor):
        """Return q, k, v [B,T,H,D] and log-decay g [B,T,H,D] (fp32; None means legacy key-tied)."""
        batch, seq_len, _ = x.shape
        shape = (batch, seq_len, self.num_heads, self.d_head)
        q = self.q_proj(x).view(shape)
        k = self.k_proj(x).view(shape)
        v = self.v_proj(x).view(shape)
        if self.style == 'legacy':
            return q, k, v, None
        q = q * (self.d_head ** -0.5)
        g = F.logsigmoid(self.gate_up(self.gate_down(x)).float()).view(shape) / self.gate_tau
        return q, k, v, g

    def readout(self, o: torch.Tensor) -> torch.Tensor:
        """Map recurrence output [B,T,H,D] to the residual stream [B,T,d_model]."""
        batch, seq_len = o.shape[:2]
        if self.style == 'gla':
            o = o.float()
            o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + 1e-6) * self.out_norm
            o = o.to(self.o_proj.weight.dtype)
        return self.o_proj(o.reshape(batch, seq_len, -1))

    def forward(
        self,
        x: torch.Tensor,
        recurrent_state: Optional[torch.Tensor] = None,
        return_state: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for one tick across the sequence.
        
        Args:
            x: Input of shape (batch, seq_len, d_model).
            recurrent_state: Optional initial recurrent state dict containing
                            per-head FP32 states S from the previous token.
                            If None, initializes to zero.
            return_state: If True, return updated recurrent state for next token.
        
        Returns:
            (output, recurrent_state):
              - output: (batch, seq_len, d_model).
              - recurrent_state: Dict mapping head_idx to per-head state (batch, d_head, d_head).
                                 Used internally between tokens; exposed here for state passing.
        """
        batch, seq_len, d_model = x.shape

        if self.style == 'gla':
            q, k, v, g = self.project(x)
            if self.backend == 'fla':
                from .training_gla import fla_gla_decay
                output, final_state = fla_gla_decay(q, k, v, g, initial_state=recurrent_state,
                                                    output_final_state=return_state)
            else:
                from .training_gla import gla_decay_reference
                output, final_state = gla_decay_reference(q, k, v, g, initial_state=recurrent_state,
                                                          output_final_state=return_state)
            return self.readout(output), final_state

        # Project Q, K, V.
        q = self.q_proj(x)  # (batch, seq_len, num_heads * d_head)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape to (batch, seq_len, num_heads, d_head) for per-head processing.
        q = q.view(batch, seq_len, self.num_heads, self.d_head)
        k = k.view(batch, seq_len, self.num_heads, self.d_head)
        v = v.view(batch, seq_len, self.num_heads, self.d_head)

        if self.backend == 'fla':
            from .training_gla import fla_gla
            output, final_state = fla_gla(q, k, v, initial_state=recurrent_state,
                                          output_final_state=return_state)
            return self.o_proj(output.reshape(batch, seq_len, -1)), final_state
        
        # Initialize or retrieve recurrent states (per head, FP32).
        if recurrent_state is None:
            # Zero state: (batch, num_heads, d_head, d_head) in FP32.
            recurrent_state = torch.zeros(
                batch, self.num_heads, self.d_head, self.d_head,
                dtype=torch.float32, device=x.device
            )
        else:
            # Assume recurrent_state is passed as a tensor of shape (batch, num_heads, d_head, d_head).
            if isinstance(recurrent_state, dict):
                # Legacy: convert dict to tensor if needed.
                recurrent_state = torch.stack([
                    recurrent_state[h] for h in range(self.num_heads)
                ], dim=1)
        
        # Ensure state is FP32.
        recurrent_state = recurrent_state.to(torch.float32)
        
        # Process sequence with per-token recurrent updates.
        output_seq = []
        s_current = recurrent_state  # (batch, num_heads, d_head, d_head)
        
        for t in range(seq_len):
            q_t = q[:, t, :, :]  # (batch, num_heads, d_head)
            k_t = k[:, t, :, :]  # (batch, num_heads, d_head)
            v_t = v[:, t, :, :]  # (batch, num_heads, d_head)
            
            # Compute forget gate: alpha_t = 1 - sigmoid(k_t).
            # Shape: (batch, num_heads, d_head)
            alpha_t = 1.0 - torch.sigmoid(k_t)
            
            # Update recurrent state: S_t = S_{t-1} * (alpha_t ⊙ 1^T) + k_t @ v_t^T.
            # alpha_t ⊙ 1^T broadcasts: (batch, num_heads, d_head) -> (batch, num_heads, d_head, 1).
            alpha_broadcast = alpha_t.unsqueeze(-1)  # (batch, num_heads, d_head, 1)
            
            # Element-wise decay: S_{t-1} * alpha_t.
            s_decayed = s_current * alpha_broadcast
            
            # Outer product: k_t @ v_t^T.
            # k_t: (batch, num_heads, d_head, 1), v_t: (batch, num_heads, d_head, 1)^T.
            k_t_unsq = k_t.unsqueeze(-1)  # (batch, num_heads, d_head, 1)
            v_t_unsq = v_t.unsqueeze(-1)  # (batch, num_heads, d_head, 1)
            kv_product = torch.bmm(
                k_t_unsq.reshape(batch * self.num_heads, self.d_head, 1),
                v_t_unsq.reshape(batch * self.num_heads, self.d_head, 1).transpose(1, 2),
            )  # (batch*num_heads, d_head, d_head)
            kv_product = kv_product.reshape(batch, self.num_heads, self.d_head, self.d_head)
            
            # Update state.
            s_current = s_decayed + kv_product
            
            # Compute output: o_t = S_t^T @ q_t.
            # S_t^T: (batch, num_heads, d_head, d_head)^T = (batch, num_heads, d_head, d_head).
            # q_t: (batch, num_heads, d_head, 1).
            q_t_unsq = q_t.unsqueeze(-1)  # (batch, num_heads, d_head, 1)
            o_t = torch.bmm(
                s_current.transpose(2, 3).reshape(batch * self.num_heads, self.d_head, self.d_head),
                q_t_unsq.reshape(batch * self.num_heads, self.d_head, 1),
            )  # (batch*num_heads, d_head, 1)
            o_t = o_t.reshape(batch, self.num_heads, self.d_head, 1).squeeze(-1)
            
            output_seq.append(o_t)
        
        # Concatenate per-token outputs into sequence.
        output = torch.stack(output_seq, dim=1)  # (batch, seq_len, num_heads, d_head)
        output = output.reshape(batch, seq_len, self.num_heads * self.d_head)
        
        # Project output.
        output = self.o_proj(output)  # (batch, seq_len, d_model)
        
        # Return state for next token (or next tick).
        if return_state:
            return output, s_current
        else:
            return output, None


def create_gla_head(
    d_model: int,
    num_heads: int = 8,
    style: str = 'legacy',
    out_init_std: Optional[float] = None,
) -> KeyTiedGLA:
    """Factory function to create a GLA attention head."""
    return KeyTiedGLA(
        d_model=d_model,
        num_heads=num_heads,
        d_head=d_model // num_heads,
        bias=False,
        style=style,
        out_init_std=out_init_std,
    )
