"""Chat/Q&A fine-tuning data: packed rows with per-token role masks.

Conversation format (plain-text role markers, so the pretrained embeddings
already know every token; EOS ends each assistant reply so the existing
EOS-stopping behaviour carries over to answers):

    User: What is your name?
    Assistant: My name is Tom.<EOS>User: How old are you?
    Assistant: I am 7.<EOS>

Storage (one directory per prepared dataset):
    {split}.tokens.npy  uint16 (rows, seq_len + 1)  token ids, EOS padded
    {split}.roles.npy   uint8  (rows, seq_len + 1)  0 = padding, 1 = prompt/user, 2 = assistant reply (incl. EOS)
    {split}.jsonl       the conversations themselves (audit / generation eval)
    manifest.json       counts, checksums, sources and the data_hash

Conversations are packed greedily into rows without ever crossing a row
boundary, so every answer is scored with its full question in context.
"""

import hashlib
import json
from pathlib import Path
import random
import re
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .tokenizer import load_tokenizer

PAD, PROMPT, ANSWER = 0, 1, 2
USER_PREFIX, ASSISTANT_PREFIX = 'User: ', '\nAssistant:'
FORMAT_VERSION = 'qa-rows-v1'


def encode_prompt(tokenizer, question, history: Sequence[tuple[str, str]] = ()):
    """Inference prompt ids; history holds earlier (user, assistant) turns, each reply closed by EOS."""
    ids = []
    for u, a in history:
        ids += tokenizer.encode(f'{USER_PREFIX}{u.strip()}{ASSISTANT_PREFIX}').tolist()
        ids += tokenizer.encode(' ' + a.strip()).tolist() + [tokenizer.eos_id]
    return ids + tokenizer.encode(f'{USER_PREFIX}{question.strip()}{ASSISTANT_PREFIX}').tolist()


def encode_conversation(turns, tokenizer):
    """turns: [(user, assistant), ...] -> (ids, roles) numpy arrays."""
    ids, roles = [], []
    for user, assistant in turns:
        prompt = tokenizer.encode(f'{USER_PREFIX}{user.strip()}{ASSISTANT_PREFIX}').tolist()
        answer = tokenizer.encode(' ' + assistant.strip()).tolist() + [tokenizer.eos_id]
        ids += prompt + answer
        roles += [PROMPT] * len(prompt) + [ANSWER] * len(answer)
    return np.asarray(ids, dtype=np.uint16), np.asarray(roles, dtype=np.uint8)


def truncate_to_fit(turns, tokenizer, max_tokens):
    """Longest prefix of whole turns that fits in max_tokens (None if not even one)."""
    kept, total = [], 0
    for turn in turns:
        n = len(encode_conversation([turn], tokenizer)[0])
        if total + n > max_tokens:
            break
        kept.append(turn)
        total += n
    return kept or None


# ----------------------------------------------------------------------------- sources

_TINYCHAT_TURN = re.compile(r'<([AB])>(.*?)<end>', re.S)


def tinychat_turns(text):
    """raincandy-u/TinyChat '<A>..<end>\\n<B>..<end>' -> [(A, B), ...] with A as the user."""
    parsed = [(speaker, body.strip()) for speaker, body in _TINYCHAT_TURN.findall(text)]
    turns = []
    for (s1, u), (s2, a) in zip(parsed[0::2], parsed[1::2]):
        if s1 != 'A' or s2 != 'B' or not u or not a:
            break
        turns.append((u, a))
    return turns


def chat_messages_turns(messages):
    """[{'role': 'user'|'assistant'|'system', 'content': ...}] -> [(user, assistant), ...]."""
    messages = [m for m in messages if m['role'] in ('user', 'assistant')]
    turns = []
    for m1, m2 in zip(messages[0::2], messages[1::2]):
        if m1['role'] != 'user' or m2['role'] != 'assistant':
            break
        turns.append((m1['content'], m2['content']))
    return turns


# ----------------------------------------------------------------------------- packing

def pack_rows(conversations, tokenizer, seq_len):
    """Greedy first-fit-in-order packing; no conversation crosses a row boundary."""
    width = seq_len + 1
    rows_ids, rows_roles = [], []
    cur_ids, cur_roles = [], []

    def flush():
        if cur_ids:
            ids = np.full(width, tokenizer.eos_id, dtype=np.uint16)
            roles = np.zeros(width, dtype=np.uint8)
            ids[:len(cur_ids)] = cur_ids
            roles[:len(cur_roles)] = cur_roles
            rows_ids.append(ids)
            rows_roles.append(roles)

    for turns in conversations:
        ids, roles = encode_conversation(turns, tokenizer)
        if len(cur_ids) + len(ids) > width:
            flush()
            cur_ids, cur_roles = [], []
        cur_ids += ids.tolist()
        cur_roles += roles.tolist()
    flush()
    if not rows_ids:
        return np.zeros((0, width), np.uint16), np.zeros((0, width), np.uint8)
    return np.stack(rows_ids), np.stack(rows_roles)


def _sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def write_split(conversations, directory, name, tokenizer, seq_len):
    directory = Path(directory)
    ids, roles = pack_rows(conversations, tokenizer, seq_len)
    np.save(directory / f'{name}.tokens.npy', ids)
    np.save(directory / f'{name}.roles.npy', roles)
    with (directory / f'{name}.jsonl').open('w', encoding='utf-8') as file:
        for turns in conversations:
            file.write(json.dumps({'turns': turns}, ensure_ascii=False) + '\n')
    return {
        'conversations': len(conversations), 'turns': sum(map(len, conversations)), 'rows': int(len(ids)),
        'answer_tokens': int((roles == ANSWER).sum()), 'prompt_tokens': int((roles == PROMPT).sum()),
        'tokens_sha256': _sha(directory / f'{name}.tokens.npy'),
        'roles_sha256': _sha(directory / f'{name}.roles.npy'),
        'jsonl_sha256': _sha(directory / f'{name}.jsonl'),
    }


def prepare(conversations: Iterable, output_dir, *, holdout: Iterable | None = None, seq_len=512,
            validation=2000, train_probe=2000, seed=42, source='local', revision='local', tokenizer=None):
    """Dedupe, split (seeded), truncate to seq_len and pack.

    If `holdout` is given it is used verbatim as the validation split and every
    conversation in it is excluded from training; otherwise `validation`
    conversations are drawn from `conversations` with a seeded shuffle.
    """
    tokenizer = tokenizer or load_tokenizer()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    width = seq_len + 1

    def clean(stream):
        seen, kept, dropped = set(), [], 0
        for turns in stream:
            key = json.dumps(turns, ensure_ascii=False)
            if not turns or key in seen:
                dropped += 1
                continue
            seen.add(key)
            fitted = truncate_to_fit(turns, tokenizer, width)
            if fitted is None:
                dropped += 1
                continue
            kept.append(fitted)
        return kept, dropped

    pool, dropped = clean(conversations)
    rng = random.Random(seed)
    rng.shuffle(pool)
    if holdout is not None:
        val, _ = clean(holdout)
        held = {json.dumps(t, ensure_ascii=False) for t in val}
        train = [t for t in pool if json.dumps(t, ensure_ascii=False) not in held]
    else:
        val, train = pool[:validation], pool[validation:]
    probe = random.Random(seed + 1).sample(train, min(train_probe, len(train)))
    splits = {name: write_split(convs, out, name, tokenizer, seq_len)
              for name, convs in (('train', train), ('validation', val), ('train_probe', probe))}
    manifest = {'format': FORMAT_VERSION, 'seq_len': seq_len, 'seed': seed, 'eos_token_id': tokenizer.eos_id,
                'template': {'user': USER_PREFIX, 'assistant': ASSISTANT_PREFIX, 'end_of_answer': 'EOS'},
                'source': source, 'revision': revision, 'dropped_duplicate_or_overlong': dropped,
                'splits': splits}
    manifest['data_hash'] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return out / 'manifest.json'


def load_manifest(path):
    path = Path(path)
    manifest = json.loads(path.read_text(encoding='utf-8'))
    body = {k: v for k, v in manifest.items() if k != 'data_hash'}
    if hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest() != manifest['data_hash']:
        raise ValueError('QA manifest provenance hash mismatch')
    for name, split in manifest['splits'].items():
        for kind in ('tokens', 'roles'):
            if _sha(path.parent / f'{name}.{kind}.npy') != split[f'{kind}_sha256']:
                raise ValueError(f'QA manifest checksum mismatch for {name}.{kind}')
    return manifest


# ----------------------------------------------------------------------------- torch datasets

class QARowDataset(Dataset):
    """(inputs, labels) rows. loss_on='answer' scores assistant replies (+EOS) only;
    loss_on='all' scores every real token, user turns included."""

    def __init__(self, directory, split, loss_on='answer'):
        if loss_on not in ('answer', 'all'):
            raise ValueError("loss_on must be 'answer' or 'all'")
        directory = Path(directory)
        self.ids = np.load(directory / f'{split}.tokens.npy', mmap_mode='r')
        self.roles = np.load(directory / f'{split}.roles.npy', mmap_mode='r')
        self.loss_on = loss_on

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        ids = torch.from_numpy(np.asarray(self.ids[index], dtype=np.int64))
        roles = torch.from_numpy(np.asarray(self.roles[index], dtype=np.int64))
        target_roles = roles[1:]
        keep = target_roles == ANSWER if self.loss_on == 'answer' else target_roles != PAD
        labels = torch.where(keep, ids[1:], torch.full_like(ids[1:], -100))
        return ids[:-1].clone(), labels


class MixedDataset(Dataset):
    """QA rows plus a fixed fraction of pretraining rows (rehearsal against forgetting).

    Index i < len(qa) is a QA row; the rest map deterministically onto evenly
    spaced rows of the story dataset, so the mix is identical across runs.
    """

    def __init__(self, qa, stories, story_fraction):
        if not 0 <= story_fraction < 1:
            raise ValueError('story_fraction must be in [0, 1)')
        self.qa, self.stories = qa, stories
        self.extra = int(round(len(qa) * story_fraction / (1 - story_fraction)))
        self.stride = max(1, len(stories) // max(1, self.extra))

    def __len__(self):
        return len(self.qa) + self.extra

    def __getitem__(self, index):
        if index < len(self.qa):
            return self.qa[index]
        return self.stories[((index - len(self.qa)) * self.stride) % len(self.stories)]


# ----------------------------------------------------------------------------- CLI

def _tinychat(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    for text in data:
        yield tinychat_turns(text)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Prepare packed chat/Q&A fine-tuning data')
    parser.add_argument('source', choices=('tinychat', 'everyday'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seq-len', type=int, default=512)
    parser.add_argument('--validation', type=int, default=2000)
    parser.add_argument('--train-probe', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tinychat-json', type=Path, default=Path('data/qa_raw/tinychat/3.json'))
    args = parser.parse_args(argv)
    if args.source == 'tinychat':
        manifest = prepare(_tinychat(args.tinychat_json), args.output_dir, seq_len=args.seq_len,
                           validation=args.validation, train_probe=args.train_probe, seed=args.seed,
                           source='raincandy-u/TinyChat:3.json', revision='bd7381b71c8a9c517b728ce7f0736299c22f6af8')
    else:
        from datasets import load_dataset
        name, revision = 'HuggingFaceTB/everyday-conversations-llama3.1-2k', '14f543216b9ba42b6b951dc5bd199460d193b162'
        train = load_dataset(name, split='train_sft', revision=revision)
        test = load_dataset(name, split='test_sft', revision=revision)
        manifest = prepare((chat_messages_turns(r['messages']) for r in train), args.output_dir,
                           holdout=[chat_messages_turns(r['messages']) for r in test], seq_len=args.seq_len,
                           train_probe=min(args.train_probe, 200), seed=args.seed, source=name, revision=revision)
    print(manifest)
    print(Path(manifest).read_text())


if __name__ == '__main__':
    main()
