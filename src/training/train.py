"""
Training script for Spiking GLA Transformer.

Configuration:
  - Stage 0 (Sanity): TinyStories, 100M–300M tokens, K=1 for 20% then randomized.
  - Single T4/L4/A100 optimization.
  - Gradient checkpointing optional for memory efficiency.
  - Per-tick recurrent state management.
"""

import argparse
import os
import sys
import json
from pathlib import Path
from typing import Optional, Dict, Tuple
import math
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

# Add src to path.
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.architecture import SpikingGLATransformer
from data.dataset import BinaryDataset, DataLoader, GPT2Tokenizer, prepare_tinystories


class Trainer:
    """Main training loop for Spiking GLA."""
    
    def __init__(
        self,
        model: SpikingGLATransformer,
        train_loader: DataLoader,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.1,
        warmup_steps: int = 1000,
        grad_clip: float = 1.0,
        log_dir: str = "./logs",
        checkpoint_dir: str = "./checkpoints",
    ):
        self.model = model
        self.train_loader = train_loader
        self.device = device
        self.grad_clip = grad_clip
        self.warmup_steps = warmup_steps
        
        # Optimizer (AdamW with decoupled weight decay).
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
        )
        
        # Learning rate scheduler with warmup + cosine decay.
        self.scheduler = self._create_scheduler(warmup_steps)
        
        # Logging.
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.writer = SummaryWriter(str(self.log_dir))
        self.global_step = 0
        self.total_loss = 0.0
        self.num_batches = 0
    
    def _create_scheduler(self, warmup_steps: int):
        """Create learning rate scheduler with warmup + cosine decay."""
        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / max(1, warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / (100000 - warmup_steps))))
        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def _sample_K(self, training_step: int, total_training_steps: int) -> int:
        """
        Sample number of ticks K for this batch.
        
        K=1 for first 20% of training (warmup).
        Then K ~ LogNormal(mean=4, [1, 8]) for remaining 80%.
        """
        warmup_steps = int(0.2 * total_training_steps)
        
        if training_step < warmup_steps:
            return 1
        
        # LogNormal sampling: mu = log(4), sigma ≈ 0.5 to keep mean ~4.
        # For simplicity, use discrete uniform over [1, 8] with bias toward 4.
        K_values = [1, 1, 2, 3, 4, 4, 5, 6, 8]  # Skew toward 4.
        return np.random.choice(K_values)
    
    def train_epoch(
        self,
        total_training_steps: int,
        num_epochs: int,
        log_interval: int = 100,
    ):
        """
        Train for multiple epochs.
        
        Args:
            total_training_steps: Total steps for LR scheduling.
            num_epochs: Number of epochs.
            log_interval: Log loss every N batches.
        """
        self.model.train()
        
        for epoch in range(num_epochs):
            print(f"\n=== Epoch {epoch + 1}/{num_epochs} ===")
            
            for batch_idx, (input_ids, target_ids) in enumerate(self.train_loader):
                # Move to device.
                input_ids = torch.from_numpy(input_ids).long().to(self.device)
                target_ids = torch.from_numpy(target_ids).long().to(self.device)
                
                # Sample K for this batch.
                K = self._sample_K(self.global_step, total_training_steps)
                
                # Forward pass.
                result = self.model.forward(
                    input_ids,
                    K=K,
                    training_step=self.global_step,
                    total_training_steps=total_training_steps,
                )
                
                logits = result['logits']  # (batch, seq_len, vocab_size)
                
                # Compute loss (only on final tick).
                loss = nn.CrossEntropyLoss()(
                    logits.view(-1, self.model.vocab_size),
                    target_ids.view(-1)
                )
                
                # Backward pass.
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping.
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
                self.optimizer.step()
                self.scheduler.step()
                
                # Logging.
                self.total_loss += loss.item()
                self.num_batches += 1
                self.global_step += 1
                
                if (batch_idx + 1) % log_interval == 0:
                    avg_loss = self.total_loss / self.num_batches
                    lr = self.optimizer.param_groups[0]['lr']
                    print(
                        f"Epoch {epoch + 1} | Batch {batch_idx + 1} | "
                        f"Loss: {avg_loss:.4f} | LR: {lr:.2e} | K: {K}"
                    )
                    self.writer.add_scalar("train/loss", avg_loss, self.global_step)
                    self.writer.add_scalar("train/lr", lr, self.global_step)
                    self.writer.add_scalar("train/K", K, self.global_step)
                
                # Checkpoint every 5000 steps.
                if self.global_step % 5000 == 0:
                    self.save_checkpoint(f"ckpt_step_{self.global_step}.pt")
        
        print("\nTraining complete!")
    
    def save_checkpoint(self, name: str = "checkpoint_latest.pt"):
        """Save model checkpoint."""
        checkpoint = {
            'step': self.global_step,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
        }
        path = self.checkpoint_dir / name
        torch.save(checkpoint, path)
        print(f"Saved checkpoint: {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        self.global_step = checkpoint['step']
        print(f"Loaded checkpoint from {path}, step {self.global_step}")


def main():
    parser = argparse.ArgumentParser(description="Train Spiking GLA Transformer")
    parser.add_argument("--data-path", type=str, default="./data/tinystories.bin",
                        help="Path to .bin dataset")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size (adjust for GPU memory)")
    parser.add_argument("--seq-len", type=int, default=512,
                        help="Sequence length (tokens)")
    parser.add_argument("--num-epochs", type=int, default=1,
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device (cuda or cpu)")
    parser.add_argument("--log-dir", type=str, default="./logs",
                        help="TensorBoard log directory")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints",
                        help="Checkpoint save directory")
    parser.add_argument("--load-checkpoint", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--prepare-data", action="store_true",
                        help="Download and prepare TinyStories dataset")
    
    args = parser.parse_args()
    
    # Prepare dataset if requested.
    if args.prepare_data:
        print("Preparing TinyStories dataset...")
        args.data_path = prepare_tinystories(output_dir="./data", seq_len=args.seq_len)
    
    # Check dataset exists.
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(
            f"Dataset not found: {args.data_path}\n"
            f"Use --prepare-data to download TinyStories."
        )
    
    # Create model.
    print("Creating SpikingGLATransformer (48.3M parameters)...")
    model = SpikingGLATransformer(
        vocab_size=50304,
        d_model=512,
        d_ff=1408,
        num_heads=8,
        device=args.device,
    )
    
    # Count parameters.
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} ({trainable_params:,} trainable)")
    
    # Create data loader.
    print(f"Loading dataset from {args.data_path}...")
    dataset = BinaryDataset(args.data_path, seq_len=args.seq_len)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    print(f"Dataset size: {len(dataset)} sequences")
    
    # Create trainer.
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        device=args.device,
        lr=args.lr,
        log_dir=args.log_dir,
        checkpoint_dir=args.checkpoint_dir,
    )
    
    # Load checkpoint if provided.
    if args.load_checkpoint:
        trainer.load_checkpoint(args.load_checkpoint)
    
    # Estimate total training steps (for K scheduling).
    total_training_steps = len(train_loader) * args.num_epochs
    
    # Train.
    print(f"\nStarting training on {args.device}...")
    trainer.train_epoch(
        total_training_steps=total_training_steps,
        num_epochs=args.num_epochs,
        log_interval=100,
    )
    
    # Save final checkpoint.
    trainer.save_checkpoint("checkpoint_final.pt")


if __name__ == "__main__":
    main()
