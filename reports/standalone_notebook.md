# Standalone primary notebook

`notebook.ipynb` now contains all 27 required source/configuration files in readable
embedded cells. Uploading that file alone to a Linux CUDA runtime is sufficient
to load all fixes. It materializes and hashes the canonical code, installs
dependencies, prepares TinyStories and runs the training/validation/audit flow.
Internet access is needed for dependencies and the initial dataset download.

The first cell controls data sizes, seed, model dimensions/IF settings, batch,
accumulation, steps, learning rate, depth, validation/saving intervals, output
location and resume. The old checkpoint is optional for its historical numerical
comparison; its absence is recorded and does not block fresh training. Mandatory
kernel CE preflight still runs on a newly initialized model.

Dedicated tests passed: **3 passed**. They verify the embedded files exactly match
current source and checksums, execute extraction into an otherwise empty directory,
and train/validate/save/reload a tiny model using only those extracted files.
Notebook schema and all cell syntax were also checked. These local checks do not
establish GPU parity, throughput, generalization or EOS stopping.

`scripts/build_training_notebook.py` rebuilds the embedded source from the tested
canonical files so notebook and repository training fixes stay synchronized.
The earlier ZIP is an optional snapshot; the current primary artifact is the
standalone `.ipynb`, which does not need that ZIP.
