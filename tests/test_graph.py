from types import SimpleNamespace

import pytest
import torch
from torch import nn

from qwen_lab.graph import FULL, LINEAR, Skip, layer_order, rewire_layers, run_layers
from qwen_lab.experiments import decode, benchmark, perplexity


class FakeLayer(nn.Module):
    def __init__(self, layer_type, value):
        super().__init__()
        self.layer_type = layer_type
        mixer = nn.Linear(1, 1, bias=False)
        mixer.layer_idx = value
        if layer_type == LINEAR:
            self.linear_attn = mixer
        else:
            self.self_attn = mixer
        self.value = value

    def forward(self, hidden, **kwargs):
        return hidden + self.value


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([FakeLayer(LINEAR, 1), FakeLayer(FULL, 2), FakeLayer(LINEAR, 3)])
        self.config = self.model.config = SimpleNamespace(num_hidden_layers=3, layer_types=[LINEAR, FULL, LINEAR])


def test_select_layers():
    assert layer_order(4, drop=(1, 3)) == (0, 2)
    assert layer_order(4, order=(3, 0, 2)) == (3, 0, 2)
    for kwargs in ({"drop": (4,)}, {"order": (1, 1)}, {"order": ()}, {"drop": (1,), "order": (0,)}):
        with pytest.raises(ValueError):
            layer_order(4, **kwargs)


def test_rewire_physically_removes_and_reindexes():
    model = FakeModel()
    old = model.model.layers[1]
    count = sum(p.numel() for p in model.parameters())
    rewire_layers(model, (1, 2))
    assert model.model.layers[0] is old
    assert old.self_attn.layer_idx == 0
    assert model.model.layers[1].linear_attn.layer_idx == 1
    assert model.config.layer_types == [FULL, LINEAR]
    assert model.config.num_hidden_layers == 2
    assert sum(p.numel() for p in model.parameters()) < count


def test_rewire_rejects_missing_attention_type_without_mutation():
    model = FakeModel()
    with pytest.raises(ValueError):
        rewire_layers(model, (0, 2))
    assert len(model.model.layers) == 3


def test_skip_is_an_extra_edge_not_a_replacement():
    layers = FakeModel().model.layers
    kwargs = dict(rotary=None, positions=None, causal_mask=None)
    h = torch.tensor([2.0])
    assert run_layers(layers, h, **kwargs).item() == 8
    assert run_layers(layers, h, skip=Skip(0, 2, 0.5), **kwargs).item() == 9.5
    assert run_layers(layers, h, skip=Skip(0, 2, 0), **kwargs).item() == 8
    for skip in [Skip(2, 0), Skip(0, 3), Skip(0, 2, float("nan"))]:
        with pytest.raises(ValueError):
            skip.validate(3)


class ToyGraph:
    def __init__(self):
        self.lengths = []

    def __call__(self, ids, *, cache=None, use_cache=False, logits_to_keep=1):
        self.lengths.append(ids.shape[1])
        logits = torch.zeros(1, ids.shape[1], 4)
        logits.scatter_(-1, ((ids + 1) % 4).unsqueeze(-1), 5)
        return logits if logits_to_keep == 0 else logits[:, -logits_to_keep:], object() if use_cache else None


def test_decode_cached_and_uncached():
    ids = torch.tensor([[0, 1]])
    a, b = ToyGraph(), ToyGraph()
    cached, _ = decode(a, ids, 4, True)
    full, _ = decode(b, ids, 4, False)
    assert torch.equal(cached, full)
    assert cached.tolist() == [[2, 3, 0, 1]]
    assert a.lengths == [2, 1, 1, 1]
    assert b.lengths == [2, 3, 4, 5]
    stopped, _ = decode(ToyGraph(), ids, 4, True, {3})
    assert stopped.tolist() == [[2, 3]]


def test_benchmark_and_quality():
    ids = torch.tensor([[0, 1, 2, 3, 0]])
    result = benchmark(ToyGraph(), ids, 3, True, 1, 2)
    assert len(result["runs"]) == 2
    assert result["median"]["decode_tokens_per_s"] > 0
    assert result["median"]["peak_allocated_mib"] is None
    result = perplexity(ToyGraph(), ids, 3)
    assert result["scored_tokens"] == 3
    assert 1 < result["perplexity"] < 1.1
