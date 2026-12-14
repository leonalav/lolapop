"""
Prelude–Core–Coda Recurrent Architecture with Per-Tick Latent Reasoning.

Splits 7 physical layers into:
  - Prelude (2 layers): Embeds token to initial latent h^{(0)}.
  - Core (3 shared layers, unrolled K ticks): Applies residual input injection at each tick.
  - Coda (2 layers): Projects h^{(K)} to logits.

Per-tick recurrent state S_t^{(m)} is maintained separately; early exit at tick m* < K
simply carries forward state without further mutation (zero additional compute).

Gradient flow: torch.no_grad() for ticks 1..max(0,K-4), backprop through final min(K,4) ticks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, List
import math

from .quantized_linear import create_if_linear_layer
from .gla_attention import create_gla_head


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm)."""
    
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d_model))
        self.eps = eps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model) or (..., d_model).
        
        Returns:
            Normalized x with same shape.
        """
        norm = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + self.eps)
        return self.scale * (x / norm)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network: (x @ W_up) * swish(x @ W_gate) @ W_down."""
    
    def __init__(self, d_model: int, d_ff: int, bias: bool = False,
                 init_std: Optional[float] = None, out_init_std: Optional[float] = None):
        super().__init__()
        # Using IF-quantized linear layers.
        self.up = create_if_linear_layer(d_model, d_ff, bias=bias)
        self.gate = create_if_linear_layer(d_model, d_ff, bias=bias)
        self.down = create_if_linear_layer(d_ff, d_model, bias=bias)
        if init_std is not None:  # Legacy keeps N(0, 0.01) from AdaptiveIFLinear.
            nn.init.normal_(self.up.weight, std=init_std)
            nn.init.normal_(self.gate.weight, std=init_std)
            nn.init.normal_(self.down.weight, std=out_init_std or init_std)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model) or (..., d_model).
        
        Returns:
            (batch, seq_len, d_model) or (..., d_model).
        """
        return self.down(F.silu(self.gate(x)) * self.up(x))


class CoreBlock(nn.Module):
    """
    Single shared core block used for all K ticks.
    
    Components:
      1. RMSNorm + residual input injection.
      2. Key-Tied GLA attention.
      3. RMSNorm + SwiGLU FFN.
    """
    
    def __init__(self, d_model: int, d_ff: int, num_heads: int = 8, attn_style: str = 'legacy',
                 out_init_std: Optional[float] = None):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = create_gla_head(d_model, num_heads=num_heads, style=attn_style,
                                    out_init_std=out_init_std)
        
        self.ffn_norm = RMSNorm(d_model)
        modern = attn_style != 'legacy'
        self.ffn = SwiGLUFFN(d_model, d_ff, bias=False, init_std=.02 if modern else None,
                             out_init_std=out_init_std if modern else None)
    
    def forward(
        self,
        x: torch.Tensor,
        h_initial: torch.Tensor,
        recurrent_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with residual input injection.
        
        Args:
            x: Hidden state h_t^{(m-1)} of shape (batch, seq_len, d_model).
            h_initial: Initial latent h_t^{(0)} for injection, same shape.
            recurrent_state: Per-tick GLA state from previous tick.
        
        Returns:
            (x_new, recurrent_state_new):
              - x_new: Updated hidden state h_t^{(m)}.
              - recurrent_state_new: Updated GLA state for next tick.
        """
        # Attention with residual input injection.
        x_norm = self.attn_norm(x + h_initial)  # Inject h_initial via residual norm.
        attn_out, state_new = self.attn(x_norm, recurrent_state=recurrent_state, return_state=True)
        x = x + attn_out
        
        # FFN with residual.
        ffn_out = self.ffn(self.ffn_norm(x))
        x = x + ffn_out
        
        return x, state_new


class PreludeBlock(nn.Module):
    """Prelude: 2 layers mapping token embedding to initial latent."""
    
    def __init__(self, d_model: int, d_ff: int, num_heads: int = 8, attn_style: str = 'legacy',
                 out_init_std: Optional[float] = None):
        super().__init__()
        # Two blocks: attention + FFN each.
        self.layers = nn.ModuleList([
            CoreBlock(d_model, d_ff, num_heads=num_heads, attn_style=attn_style, out_init_std=out_init_std),
            CoreBlock(d_model, d_ff, num_heads=num_heads, attn_style=attn_style, out_init_std=out_init_std),
        ])
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: Embedded tokens (batch, seq_len, d_model).
        
        Returns:
            (h_initial, dummy_states):
              - h_initial: Output of prelude (batch, seq_len, d_model).
              - dummy_states: Empty list (prelude doesn't use recurrent state).
        """
        # Note: Prelude blocks don't use recurrent GLA state; pass None.
        for layer in self.layers:
            x, _ = layer(x, h_initial=x, recurrent_state=None)
        return x, [None, None]


class CodaBlock(nn.Module):
    """
    Coda: 2 layers for final processing (RMSNorm + SwiGLU only, no GLA).
    
    Coda projects from core latent to vocabulary without maintaining recurrent state.
    This keeps the per-tick state confined to the 3 core layers (3 * 8 * 64^2 * 4B per tick).
    
    Uses tied embeddings: lm_head is shared with model.embeddings.weight.
    """
    
    def __init__(self, d_model: int, d_ff: int, vocab_size: int, embedding_weight=None,
                 init_std: Optional[float] = None, out_init_std: Optional[float] = None):
        super().__init__()
        # Two feed-forward blocks (no GLA, no recurrent state).
        self.norm1 = RMSNorm(d_model)
        self.ffn1 = SwiGLUFFN(d_model, d_ff, bias=False, init_std=init_std, out_init_std=out_init_std)
        
        self.norm2 = RMSNorm(d_model)
        self.ffn2 = SwiGLUFFN(d_model, d_ff, bias=False, init_std=init_std, out_init_std=out_init_std)
        
        # Final norm before head projection (crucial for initialization stability).
        self.final_norm = RMSNorm(d_model)
        
        # Note: LM head is tied to embeddings but computed at top level (SpikingGLATransformer.forward)
        # This ensures the tie is not frozen after .to(device).
        # If embedding_weight is provided, it's referenced at top level.
        if embedding_weight is not None:
            self.register_buffer('_embedding_weight_ref', embedding_weight, persistent=False)
        self.lm_head_separate = None  # For testing without full model; not used normally
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Args:
            x: Hidden state from core (batch, seq_len, d_model).
        
        Returns:
            (normalized_x, None):
              - normalized_x: (batch, seq_len, d_model) - output after final norm, before head.
              - None: Coda has no recurrent state.
        
        Note: Head projection is done at top level to maintain tied embedding semantics.
        """
        # First FFN block.
        ffn1_out = self.ffn1(self.norm1(x))
        x = x + ffn1_out
        
        # Second FFN block.
        ffn2_out = self.ffn2(self.norm2(x))
        x = x + ffn2_out
        
        # Apply final norm (crucial for init stability and training).
        x = self.final_norm(x)
        
        return x, None


class SpikingGLATransformer(nn.Module):
    """
    Complete Prelude–Core–Coda recurrent architecture (46,144,000 default parameters).
    
    Configuration:
      - vocab_size = 50,304 (tied embeddings).
      - d_model = 512.
      - d_ff = 1408 (2.75x expansion for SwiGLU).
      - num_heads = 8.
      - d_head = 64.
      - Prelude: 2 layers, Core: 3 shared layers (K ticks), Coda: 2 layers.
    
    Training:
      - K=1 for first 20% of steps (warmup).
      - K ~ LogNormal(mean=4, [1, 8]) for remaining 80% (randomized unrolling).
      - Gradient flow: torch.no_grad() for ticks 1..max(0, K-4), backprop last min(K,4).
      - Single CE loss on Coda(h^{(K)}).
    
    Inference:
      - Run ticks until KL(P^{(m)} || P^{(m-1)}) < epsilon or m == K_max.
      - Carry forward recurrent state at zero compute cost on early exit.
    """
    
    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 512,
        d_ff: int = 1408,
        num_heads: int = 8,
        device: str = "cpu",
        attn_style: str = "legacy",
    ):
        """attn_style='legacy' reproduces the original key-tied model (and its checkpoints);
        'gla' uses the decoupled-gate attention and GPT-2-style residual init (see KeyTiedGLA)."""
        super().__init__()
        self.attn_style = attn_style
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        
        # Tied embeddings (initialized to N(0, 0.02) for stability).
        self.embeddings = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embeddings.weight, std=0.02)
        
        # Prelude: 2 layers (no recurrent state).
        # Residual-branch output projections scaled by 1/sqrt(2 * residual layers) (GPT-2).
        out_std = .02 / math.sqrt(2 * 7) if attn_style != 'legacy' else None
        self.prelude = PreludeBlock(d_model, d_ff, num_heads=num_heads, attn_style=attn_style,
                                    out_init_std=out_std)
        
        # Core: 3 shared layers, each maintains per-tick GLA state.
        self.core_layers = nn.ModuleList([
            CoreBlock(d_model, d_ff, num_heads=num_heads, attn_style=attn_style, out_init_std=out_std)
            for _ in range(3)
        ])
        
        # Coda: 2 feed-forward layers + tied LM head (no GLA, no recurrent state).
        self.coda = CodaBlock(d_model, d_ff, vocab_size, embedding_weight=self.embeddings.weight,
                              init_std=.02 if attn_style != 'legacy' else None, out_init_std=out_std)
        
        self.to(device)
    
    def initialize_core_states(
        self,
        batch_size: int,
        seq_len: int,
        device: str,
    ) -> List[List[torch.Tensor]]:
        """
        Initialize recurrent states for all K ticks across all 3 core layers only.
        
        Coda has no recurrent state (only feed-forward).
        
        Returns:
            List of length K, each containing list of length 3 (3 core layers).
            Each state: (batch, num_heads, d_head, d_head) in FP32.
        """
        # We'll initialize lazily per tick in forward(); return empty structure.
        return None
    
    def forward(
        self,
        input_ids: torch.Tensor,
        K: int = 1,
        core_states_per_tick: Optional[List[List[torch.Tensor]]] = None,
        training_step: int = 0,
        total_training_steps: int = 1000,
        return_hidden: bool = False,
    ) -> Dict:
        """
        Forward pass with per-tick recurrent depth.
        
        Args:
            input_ids: Token indices (batch, seq_len).
            K: Number of ticks to unroll. During training, sampled from LogNormal.
            core_states_per_tick: Optional list of recurrent states from previous forward
                                  (for multi-token generation). If None, initialize to zero.
            training_step: Current training step (used for K=1 warmup scheduling).
            total_training_steps: Total steps for warmup calculation.
        
        Returns:
            Dict containing:
              - 'logits': (batch, seq_len, vocab_size) from tick K.
              - 'loss': Scalar if training (computed on final tick only).
              - 'core_states': Recurrent states for next token generation.
              - 'per_tick_logits': List of logits from each tick (for analysis/early halt).
              - 'active_tick': Final tick at which model halted (for inference with KL halting).
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Embed tokens.
        x = self.embeddings(input_ids)  # (batch, seq_len, d_model)
        
        # Prelude: map embeddings to initial latent.
        h_initial, _ = self.prelude(x)  # h_initial: (batch, seq_len, d_model)
        
        # Initialize per-tick recurrent states if not provided.
        if core_states_per_tick is None:
            # Zero state for each tick, each core layer (3 core layers only).
            core_states_per_tick = [
                [
                    torch.zeros(
                        batch_size, self.num_heads, self.d_head, self.d_head,
                        dtype=torch.float32, device=device
                    )
                    for _ in range(3)  # 3 core layers only (no coda states).
                ]
                for _ in range(K)
            ]
        
        # Determine whether to use gradient flow for this batch.
        # During warmup (first 20% of steps), use K=1 but still backprop through it.
        # After warmup, backprop only through last min(K, 4) ticks for memory efficiency.
        warmup_steps = int(0.2 * total_training_steps)
        ticks_to_backprop = min(K, 4)
        
        # Respect outer torch.no_grad() context
        grad_enabled_outer = torch.is_grad_enabled()
        
        per_tick_logits = []
        core_states_next = None
        h = h_initial  # Initialize once; chain across ticks
        
        # Unroll K ticks.
        for m in range(K):
            # Determine whether to track gradients for this tick.
            # Always backprop through final min(K, 4) ticks (not just post-warmup).
            should_grad = (m >= K - ticks_to_backprop)
            
            with torch.set_grad_enabled(grad_enabled_outer and should_grad):
                # Retrieve states for this tick (core only).
                tick_states_core = core_states_per_tick[m]
                
                # Apply core layers (3 shared layers), CHAINING h across ticks.
                states_core_updated = []
                
                for layer_idx, core_layer in enumerate(self.core_layers):
                    h, state_new = core_layer(
                        h,
                        h_initial=h_initial,
                        recurrent_state=tick_states_core[layer_idx]
                    )
                    states_core_updated.append(state_new)
                
                # Apply coda layers (feed-forward only, no recurrent state).
                # Returns normalized hidden state before head projection.
                if not return_hidden or m == K - 1:
                    h_coda, _ = self.coda(h)
                    per_tick_logits.append(h_coda)
                
                # Update state for next token (core states only).
                core_states_next = states_core_updated
        
        # Compute logits from final normalized hidden state using tied embeddings.
        # This ensures the tie is not frozen after .to(device).
        final_hidden = per_tick_logits[-1]
        if return_hidden:
            # The trainer tiles its tied vocabulary loss and checkpoints each
            # head tile instead of retaining a B*T*V activation for backward.
            return {'hidden': final_hidden, 'core_states': core_states_next, 'active_tick': K - 1}
        final_logits = F.linear(final_hidden, self.embeddings.weight, None)
        
        result = {
            'logits': final_logits,
            'per_tick_logits': per_tick_logits,
            'core_states': core_states_next,
            'active_tick': K - 1,  # Zero-indexed final tick.
        }
        
        return result

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Tied vocabulary projection for bounded training/validation loss tiles."""
        return F.linear(hidden, self.embeddings.weight, None)
    
    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 100,
        K_max: int = 4,
        kl_halt_threshold: Optional[float] = None,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        CPU generation with persistent prelude and per-tick core states.
        
        Args:
            prompt_ids: (batch, prompt_len).
            max_new_tokens: Maximum tokens to generate.
            K_max: Maximum ticks per token.
            kl_halt_threshold: Explicitly enable KL halting; disabled by default.
            temperature: Sampling temperature.
            top_k: Top-k sampling (0 = no filtering).
        
        Returns:
            (batch, prompt_len + max_new_tokens) token IDs.
        """
        if __package__ and '.' in __package__:
            from ..inference.engine import InferenceEngine
        else:
            from inference.engine import InferenceEngine
        engine = InferenceEngine(
            self, K=K_max,
            halt='kl' if kl_halt_threshold is not None else 'none',
            halt_threshold=kl_halt_threshold if kl_halt_threshold is not None else .01,
        )
        return engine.generate(
            prompt_ids, max_new_tokens=max_new_tokens, temperature=temperature,
            top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty,
            eos_token_id=eos_token_id,
        )
