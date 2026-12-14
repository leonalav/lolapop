import json

import numpy as np
import pytest
import torch

from src.data.dataset import EOS_TOKEN_ID
from src.data.qa import (ANSWER, PROMPT, MixedDataset, QARowDataset, chat_messages_turns, encode_conversation,
                         encode_prompt, load_manifest, pack_rows, prepare, tinychat_turns)

tiktoken = pytest.importorskip('tiktoken')
from src.data.dataset import GPT2Tokenizer  # noqa: E402


@pytest.fixture(scope='module')
def tok():
    return GPT2Tokenizer()


def test_tinychat_parse_pairs_a_as_user():
    text = '<A>Hi there. <end>\n<B>Hello! <end>\n<A>Do you like cats? <end>\n<B>Yes. <end>\n<A>dangling <end>'
    assert tinychat_turns(text) == [('Hi there.', 'Hello!'), ('Do you like cats?', 'Yes.')]


def test_chat_messages_skip_system_and_stop_on_role_break():
    msgs = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'q1'},
            {'role': 'assistant', 'content': 'a1'}, {'role': 'user', 'content': 'q2'}]
    assert chat_messages_turns(msgs) == [('q1', 'a1')]


def test_answer_mask_scores_reply_and_eos_only(tok):
    ids, roles = encode_conversation([('What is your name?', 'Tom.')], tok)
    assert ids[-1] == EOS_TOKEN_ID and roles[-1] == ANSWER
    assert tok.decode(ids[roles == ANSWER][:-1]) == ' Tom.'
    assert tok.decode(ids[roles == PROMPT]) == 'User: What is your name?\nAssistant:'
    # The inference prompt is exactly the training prompt prefix.
    assert encode_prompt(tok, 'What is your name?') == ids[roles == PROMPT].tolist()


def test_packing_never_splits_a_conversation(tok):
    convs = [[('Hello.', 'Hi! ' * 5)]] * 7
    one = len(encode_conversation(convs[0], tok)[0])
    seq_len = one * 2 + 3  # room for two whole conversations per row
    ids, roles = pack_rows(convs, tok, seq_len)
    assert ids.shape == (4, seq_len + 1)
    for row in roles:
        assert (row != 0).sum() % one == 0


def test_dataset_labels_shift_and_modes(tok, tmp_path):
    convs = [[('Hi.', 'Hello.'), ('Name?', 'Tom.')]] + [[(f'q{i}', f'a{i}')] for i in range(12)]
    prepare(convs, tmp_path, seq_len=64, validation=2, train_probe=2)
    manifest = load_manifest(tmp_path / 'manifest.json')
    assert manifest['splits']['validation']['conversations'] == 2
    answer, every = QARowDataset(tmp_path, 'train'), QARowDataset(tmp_path, 'train', 'all')
    x, y = answer[0]
    raw = np.load(tmp_path / 'train.tokens.npy')[0]
    roles = np.load(tmp_path / 'train.roles.npy')[0]
    assert torch.equal(x, torch.from_numpy(raw[:-1].astype(np.int64)))
    scored = y != -100
    assert torch.equal(y[scored], torch.from_numpy(raw[1:].astype(np.int64))[scored])
    assert scored.sum() == (roles[1:] == ANSWER).sum()
    assert (every[0][1] != -100).sum() > scored.sum()
    # Held-out conversations never appear in training.
    train = {json.dumps(json.loads(l)['turns']) for l in (tmp_path / 'train.jsonl').open()}
    val = {json.dumps(json.loads(l)['turns']) for l in (tmp_path / 'validation.jsonl').open()}
    assert not train & val


def test_mixed_dataset_fraction():
    qa = [('qa', i) for i in range(30)]
    stories = [('story', i) for i in range(100)]
    mixed = MixedDataset(qa, stories, .25)
    kinds = [mixed[i][0] for i in range(len(mixed))]
    assert kinds.count('story') == 10 and kinds.count('qa') == 30


def test_recall_probe_values_never_seen_in_training():
    from src.data.recall import POOLS, TINYCHAT_DEFAULTS
    for pools in POOLS.values():
        assert pools['probe'] and not set(pools['probe']) & set(pools['train'])
    assert not set(POOLS['names']['probe']) & TINYCHAT_DEFAULTS


def test_recall_conversation_answer_is_stated_earlier():
    import random
    from src.data.recall import conversation
    rng = random.Random(0)
    filler = [('Do you like cats?', 'Yes.'), ('It is sunny.', 'Let us play.')]
    for _ in range(50):
        turns, probes = conversation(rng, filler, pool='probe', echo_rate=0.)
        for index, accepted, slot, fillers in probes:
            earlier = ' '.join(u for u, _ in turns[:index])
            assert any(a in earlier for a in accepted)
            assert any(a in turns[index][1] for a in accepted)
            assert not any(a in turns[index][0] for a in accepted)


def test_invented_values_never_hit_probe_pool():
    import random
    from src.data.recall import POOLS, conversation, invent_word
    rng = random.Random(3)
    probe = {v.lower() for pools in POOLS.values() for v in pools['probe']}
    words = {invent_word(rng) for _ in range(5000)}
    assert len(words) > 4000 and not words & probe
    filler = [('Hi.', 'Hello.')]
    for _ in range(200):
        _, probes = conversation(rng, filler, invent=1.)
        for _, accepted, slot, _ in probes:
            assert not {a.lower() for a in accepted} & probe
