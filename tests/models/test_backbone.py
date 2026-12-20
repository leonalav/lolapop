import pytest
import torch

from jepa_interp.models.backbone import add_lora, count_trainable, feature_layers, layer_features, load_backbone

pytestmark = pytest.mark.gpu


@pytest.fixture(scope='module')
def backbone(config):
    return load_backbone(config)


def batch(tokenizer):
    enc = tokenizer(['a = 1\nb = a + 2\n' * 6, 'x = [1, 2]\n'], return_tensors='pt', padding=True, padding_side='right')
    return enc['input_ids'].cuda(), enc['attention_mask'].cuda()


def test_layer_features_shape(config, backbone):
    model, tok = backbone
    ids, mask = batch(tok)
    l_x, l_y = feature_layers(config, model)
    assert (l_x, l_y) == (18, 12)
    assert layer_features(model, ids, mask, l_x).shape == (*ids.shape, model.config.get_text_config().hidden_size)


def test_truncated_equals_full(config, backbone):
    model, tok = backbone
    ids, mask = batch(tok)
    with torch.no_grad():
        full = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    for layer in feature_layers(config, model):
        assert torch.allclose(layer_features(model, ids, mask, layer), full[layer], atol=1e-2)
    alone = layer_features(model, ids[1:, :int(mask[1].sum())], None, 18)       # padding changes nothing
    padded = layer_features(model, ids, mask, 18)[1:, :alone.shape[1]]
    assert (alone - padded).float().norm() / alone.float().norm() < 0.05


def test_lora_trainable_count(config):
    model, _ = load_backbone(config)
    model = add_lora(model, 16, 32)
    assert count_trainable(model) > 0
    assert all(p.requires_grad == ('lora_' in n) for n, p in model.named_parameters())
