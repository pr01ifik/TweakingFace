import torch

from tweakingface_engine.ops import abliterate as ab


def test_refusal_direction_unit_norm():
    r = ab.refusal_direction(torch.tensor([3.0, 0, 0]), torch.tensor([0.0, 0, 0]))
    assert torch.allclose(r, torch.tensor([1.0, 0, 0]))


def test_orthogonalize_out_removes_direction():
    torch.manual_seed(0)
    r = torch.nn.functional.normalize(torch.randn(8), dim=0)
    W = torch.randn(8, 5)
    W2 = ab.orthogonalize_out(W, r)
    assert torch.allclose(r @ W2, torch.zeros(5), atol=1e-5)
    # components orthogonal to r are unchanged
    P = torch.eye(8) - torch.outer(r, r)
    assert torch.allclose(P @ W2, P @ W, atol=1e-5)


def test_orthogonalize_embed_removes_direction():
    torch.manual_seed(1)
    r = torch.nn.functional.normalize(torch.randn(8), dim=0)
    E = torch.randn(20, 8)
    E2 = ab.orthogonalize_embed(E, r)
    assert torch.allclose(E2 @ r, torch.zeros(20), atol=1e-5)


def test_scale_partial():
    r = torch.tensor([1.0, 0.0])
    W = torch.tensor([[2.0, 4.0], [1.0, 1.0]])
    W2 = ab.orthogonalize_out(W, r, scale=0.5)
    assert torch.allclose(W2[0], torch.tensor([1.0, 2.0]))


def test_norm_preserving():
    torch.manual_seed(2)
    r = torch.nn.functional.normalize(torch.randn(8), dim=0)
    W = torch.randn(8, 6)
    W2 = ab.orthogonalize_out(W, r, norm_preserving=True)
    assert torch.allclose(W2.norm(dim=0), W.norm(dim=0), atol=1e-5)
    E = torch.randn(10, 8)
    E2 = ab.orthogonalize_embed(E, r, norm_preserving=True)
    assert torch.allclose(E2.norm(dim=1), E.norm(dim=1), atol=1e-5)


def test_bf16_dtype_kept():
    r = torch.tensor([0.0, 1.0])
    W = torch.randn(2, 3).to(torch.bfloat16)
    assert ab.orthogonalize_out(W, r).dtype == torch.bfloat16


def test_layer_selection_prefers_separated_layer():
    torch.manual_seed(0)
    n, d = 40, 16
    sep = torch.zeros(d); sep[0] = 5.0
    h = torch.randn(n, d); hl = torch.randn(n, d)
    h_sep = h + sep
    good = ab.separation_score(h_sep[:20], hl[:20], h_sep[20:], hl[20:])
    bad = ab.separation_score(h[:20], hl[:20], h[20:], hl[20:])
    assert good > bad
    assert ab.candidate_layers(32)[0] == 12 and ab.candidate_layers(32)[-1] <= 25


def test_apply_abliteration_on_tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2)
    model = LlamaForCausalLM(cfg)
    r = torch.nn.functional.normalize(torch.randn(16), dim=0)
    n = ab.apply_abliteration(model, r, 1.0, False, ["embed", "o_proj", "down_proj"], lambda s: None)
    assert n == 1 + 2 * 2
    for l in model.model.layers:
        assert torch.allclose(r @ l.self_attn.o_proj.weight, torch.zeros(16), atol=1e-5)
        assert torch.allclose(r @ l.mlp.down_proj.weight, torch.zeros(32), atol=1e-5)
    assert torch.allclose(model.model.embed_tokens.weight @ r, torch.zeros(32), atol=1e-5)
