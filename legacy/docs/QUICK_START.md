# Quick start

Upload [notebook.ipynb](notebook.ipynb) alone to a Linux CUDA runtime and Run all.
All fixed model, data, trainer and audit code is embedded inside it. It installs
dependencies and downloads/prepares the corpus automatically. Edit the first
configuration cell to adjust the run; no separate repository or ZIP is required.
It materializes and launches the same canonical trainer used outside notebooks.

```bash
pip install -r requirements-gpu.txt
python -m src.data.dataset --output-dir data/tinystories --train-stories 100000 --validation-stories 2000
python -m src.training.train --manifest data/tinystories/manifest.json --device cuda --backend fla --precision fp32 --max-steps 10000 --checkpoint-dir checkpoints/tinystories_100k --log-dir logs/tinystories_100k
```

Run the GPU/CPU parity gate before training and the scaled audit after training;
[the training guide](docs/training.md) documents both. Warmup updates weights,
EOS targets are trained, and validation—not training loss—selects checkpoints.
The old 1,000-story padded trainer has been removed. No accepted generalizing
checkpoint or measured GPU throughput is claimed yet.

For existing CPU inference:

```bash
python infer.py generate --prompt "Once upon a time" --max-new-tokens 80
```

[CPU usage](docs/inference.md). No INT8 weight path exists; inference additions
remain frozen until a checkpoint generalizes.
