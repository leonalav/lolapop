"""Hugging Face Hub sync for training states (resume anywhere, keep intermediate checkpoints).

Layout in the repo (``hub.repo_id``, model repo):

    <prefix>stage<k>/ckpt_<step>.pt      full resume state (model, optimizer, RNG, data cursor)
    <prefix>stage<k>/final.pt            end-of-stage state
    <prefix>stage<k>/latest.json         {"file", "step", "tokens", "final"}: newest uploaded state
    <prefix>logs/stage<k>.jsonl          training metrics
    LICENSE, NOTICE                      uploaded once (derivative of SmolLM2, Apache-2.0)

The hybrid trainer (``src.training.hybrid``) passes a run name instead of a stage number; its folder
is then ``<prefix><name>/`` (latest.pt, final.pt) with the log in ``<prefix>logs/<name>.jsonl``.

Uploads run on one background thread, one atomic commit per checkpoint (state + pointer +
log), with retries; a failed upload is logged and never stops training. Authentication uses
the ``HF_TOKEN`` environment variable (or a cached ``huggingface-cli login``); the token is
never written anywhere by this code.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Callable, Dict, Optional


def run_folder(stage) -> str:
    """Stage number -> 'stage<k>'; a run name is its own folder."""
    return f'stage{stage}' if isinstance(stage, int) else str(stage)


class HubSync:
    def __init__(self, repo_id: str, every_minutes: float = 30.0, private: bool = True, prefix: str = '',
                 api=None, log: Optional[Callable] = None, retries: int = 3, retry_seconds: float = 30.0):
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi()
        self.api, self.repo_id = api, repo_id
        self.every_seconds = 60.0 * every_minutes
        self.prefix = (prefix.strip('/') + '/') if prefix else ''
        self.log = log or (lambda event, **values: None)
        self.retries, self.retry_seconds = retries, retry_seconds
        self.last_upload = time.time()          # first upload after one interval of training
        self._queue: 'queue.Queue' = queue.Queue()
        self._pending: set = set()
        self._lock = threading.Lock()
        self.failures = 0
        self.uploads = 0
        user = self.api.whoami()                # fail fast without credentials
        self.user = user.get('name') if isinstance(user, dict) else str(user)
        self.api.create_repo(repo_id, repo_type='model', private=private, exist_ok=True)
        self._thread = threading.Thread(target=self._worker, name='hub-sync', daemon=True)
        self._thread.start()

    # -- scheduling ---------------------------------------------------------------
    def due(self) -> bool:
        return time.time() - self.last_upload >= self.every_seconds

    def pending(self) -> set:
        with self._lock:
            return set(self._pending)

    def submit(self, stage: int, checkpoint: Path, step: int, tokens: int, final: bool = False,
               log_file: Optional[Path] = None, extra: Optional[Dict[str, Path]] = None):
        """Queue one atomic upload of a checkpoint (+ pointer, + log). Returns immediately."""
        checkpoint = Path(checkpoint)
        with self._lock:
            self._pending.add(checkpoint.resolve())
        self.last_upload = time.time()
        self._queue.put((stage, checkpoint, step, tokens, final, log_file, dict(extra or {})))

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until queued uploads finish (or timeout). True when nothing is pending."""
        deadline = None if timeout is None else time.time() + timeout
        while self.pending():
            if deadline is not None and time.time() > deadline:
                return False
            time.sleep(0.2)
        return True

    # -- worker -------------------------------------------------------------------
    def _operations(self, stage, checkpoint, step, tokens, final, log_file, extra):
        from huggingface_hub import CommitOperationAdd
        folder = self.prefix + run_folder(stage)
        name = 'final.pt' if final else checkpoint.name
        pointer = json.dumps({'file': name, 'step': step, 'tokens': tokens, 'final': final,
                              'uploaded_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, indent=2)
        operations = [CommitOperationAdd(f'{folder}/{name}', str(checkpoint)),
                      CommitOperationAdd(f'{folder}/latest.json', pointer.encode())]
        if log_file is not None and Path(log_file).exists():
            operations.append(CommitOperationAdd(f'{self.prefix}logs/{Path(log_file).name}', str(log_file)))
        for path_in_repo, local in extra.items():
            if Path(local).exists():
                operations.append(CommitOperationAdd(path_in_repo, str(local)))
        return operations

    def _worker(self):
        while True:
            job = self._queue.get()
            stage, checkpoint, step, tokens, final, log_file, extra = job
            started = time.time()
            ok, error = False, None
            for attempt in range(1, self.retries + 1):
                try:
                    self.api.create_commit(self.repo_id, repo_type='model',
                                           operations=self._operations(*job),
                                           commit_message=f'stage {stage} step {step} ({tokens:,} tokens)'
                                                          + (' final' if final else ''))
                    ok = True
                    break
                except Exception as exc:  # network, rate limit, quota: retry, then give up
                    error = f'{type(exc).__name__}: {exc}'[:300]
                    if attempt < self.retries:
                        time.sleep(self.retry_seconds * attempt)
            if ok:
                self.uploads += 1
            else:
                self.failures += 1
            self.log('hub_upload', ok=ok, stage=stage, upload_step=step, file=checkpoint.name, final=final,
                     seconds=round(time.time() - started, 1), error=error, repo=self.repo_id)
            with self._lock:
                self._pending.discard(checkpoint.resolve())
            self._queue.task_done()

    # -- resume from the Hub --------------------------------------------------------
    def fetch_latest(self, stage: int, directory: Path) -> Optional[Path]:
        """Download this stage's newest uploaded state into ``directory``; None if absent."""
        import shutil
        import tempfile
        from huggingface_hub import hf_hub_download
        folder = self.prefix + run_folder(stage)
        try:
            pointer = json.loads(Path(hf_hub_download(self.repo_id, f'{folder}/latest.json')).read_text())
        except Exception:
            return None
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory, prefix='.hub-') as scratch:
            downloaded = Path(hf_hub_download(self.repo_id, f"{folder}/{pointer['file']}", local_dir=scratch))
            target = directory / pointer['file']
            shutil.move(str(downloaded), str(target))
        return target


def make_hub(config: Dict, log: Optional[Callable] = None, api=None) -> Optional[HubSync]:
    """HubSync from the config's ``hub`` section, or None when disabled / not configured."""
    hub = config.get('hub') or {}
    if not hub.get('repo_id') or not hub.get('enabled', True) or os.environ.get('LOLAPOP_NO_HUB'):
        return None
    return HubSync(hub['repo_id'], every_minutes=float(hub.get('upload_every_minutes', 30)),
                   private=bool(hub.get('private', True)), prefix=hub.get('path_prefix', ''), api=api, log=log,
                   retries=int(hub.get('retries', 3)), retry_seconds=float(hub.get('retry_seconds', 30)))


def main(argv=None):
    """Upload folders (reports, the exported model) to the configured repo, or check access.

        python -m src.training.hub --config configs/l40s_6h.yaml --check
        python -m src.training.hub --config configs/l40s_6h.yaml --folder reports/eq --to reports/eq
    """
    import argparse
    import yaml
    parser = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--check', action='store_true', help='verify credentials and repo access, then exit')
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--to', default='', help='path in the repo')
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    hub = config.get('hub') or {}
    if not hub.get('repo_id') or not hub.get('enabled', True):
        print(json.dumps({'hub': 'disabled'}))
        return
    from huggingface_hub import HfApi
    api = HfApi()
    user = api.whoami()['name']                  # raises without HF_TOKEN / login
    api.create_repo(hub['repo_id'], repo_type='model', private=bool(hub.get('private', True)), exist_ok=True)
    if args.folder is not None:
        prefix = (hub.get('path_prefix', '').strip('/') + '/') if hub.get('path_prefix') else ''
        api.upload_folder(repo_id=hub['repo_id'], folder_path=str(args.folder), path_in_repo=prefix + args.to,
                          commit_message=f'upload {args.folder}')
    print(json.dumps({'hub': hub['repo_id'], 'user': user, 'uploaded': str(args.folder) if args.folder else None}))


if __name__ == '__main__':
    main()
