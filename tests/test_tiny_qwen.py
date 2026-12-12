"""Real hybrid attention smoke tests with random tiny weights, no download."""
import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from qwen_lab.graph import ResearchGraph, Skip, rewire_layers
from qwen_lab.experiments import check_graph


@pytest.mark.parametrize("order,skip", [((0, 1, 2, 3), None), ((0, 3), None), ((3, 0, 2), None), ((0, 1, 3), Skip(0, 2, 0.1))])
def test_real_hybrid_graph(order, skip):
    torch.manual_seed(7)
    config = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 1.0, "mrope_section": [2, 1, 1]},
    )
    config._attn_implementation = "eager"
    model = Qwen3_5ForCausalLM(config).eval()
    rewire_layers(model, order)
    graph = ResearchGraph(model, skip).eval()
    report = check_graph(graph, torch.tensor([[4, 8, 15, 16, 23, 42]]), atol=1e-4, rtol=1e-3)
    assert report["full_vs_cached"]["cosine"] > 0.999
