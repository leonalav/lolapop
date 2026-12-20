"""GPU, kernel and backbone check; writes runs/ENV.md.   python scripts/env_check.py --config configs/base.yaml"""
import argparse
import inspect
from pathlib import Path
import subprocess
import time

import torch
import transformers
from transformers import AutoModelForCausalLM

from jepa_interp.config import load_config

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='configs/base.yaml')
config = load_config(parser.parse_args().config)

gpu = torch.cuda.get_device_properties(0)
n = 8192
a, b = (torch.randn(n, n, device='cuda', dtype=torch.bfloat16) for _ in range(2))
out = a @ b
for _ in range(3):
    torch.matmul(a, b, out=out)
torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(20):
    torch.matmul(a, b, out=out)
torch.cuda.synchronize()
tflops = 20 * 2 * n ** 3 / (time.perf_counter() - start) / 1e12
power = subprocess.run(['nvidia-smi', '--query-gpu=power.draw,power.limit,clocks.sm,clocks.max.sm,temperature.gpu',
                        '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
del a, b, out
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

model = AutoModelForCausalLM.from_pretrained(config.model_id, revision=config.model_revision, dtype=torch.bfloat16,
                                             attn_implementation='sdpa').cuda().eval()
text = model.config.get_text_config()
ids = torch.randint(0, 50_000, (1, 256), device='cuda')
with torch.no_grad():
    result = model(input_ids=ids, output_hidden_states=True)
finite = all(bool(h.isfinite().all()) for h in result.hidden_states) and bool(result.logits.isfinite().all())
kernel = 'n/a'
module = inspect.getmodule(type(model))
if hasattr(module, 'torch_chunk_gated_delta_rule'):
    closure = inspect.getclosurevars(module.torch_chunk_gated_delta_rule).nonlocals
    kernel = closure['implementation'].__module__ if 'implementation' in closure else 'unknown'

lines = ['# Environment', '',
         f'- GPU: {gpu.name}, {gpu.total_memory / 2 ** 30:.1f} GiB',
         f'- bf16 matmul (8192^3, 20 iterations): {tflops:.1f} TFLOPS',
         f'- power draw, power limit, clock, max clock, temperature just after: {power}',
         f'- torch {torch.__version__}, transformers {transformers.__version__}',
         f'- model: {config.model_id} @ {config.model_revision}',
         f'- num_layers {text.num_hidden_layers}, hidden_size {text.hidden_size}, '
         f'parameters {sum(p.numel() for p in model.parameters()):,}',
         f'- delta-rule kernel: {kernel}',
         f'- 256-token forward with all hidden states: finite = {finite}, '
         f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB']
Path(config.run_dir).mkdir(exist_ok=True)
Path(config.run_dir, 'ENV.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
