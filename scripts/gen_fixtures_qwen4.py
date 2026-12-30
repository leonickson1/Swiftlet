"""Tiny Qwen4 (qwen4_moe) fixtures for the Swift runtime.

Builds a seeded-random Qwen4 with mlx-lm's reference implementation
(mlx_lm.models.qwen4_exp, mlx-lm PR #2140), saves its weights + config the
way mlx-community checkpoints lay them out, runs one teacher-forcing forward
pass, and dumps every layer's output (all residual streams) plus the final
mixer output and logits.

The tiny model keeps every Qwen4 piece in play: 4 residual streams, the
n-gram embedding block (with an EOS inside the prompt), the sigmoid DeltaNet
gate, and a QSA indexer budget far below the prompt length so most queries
attend to picked key blocks only. Regenerate with an mlx-lm that has
qwen4_exp:  <venv>/bin/python scripts/gen_fixtures_qwen4.py
"""

import json
import pathlib

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models import qwen4_exp

OUT = pathlib.Path(__file__).resolve().parent.parent / "fixtures"
TINY = OUT / "tiny-model-qwen4"
TINY.mkdir(parents=True, exist_ok=True)

EOS = 127

TEXT = dict(
    model_type="qwen4_moe_text",
    hidden_size=64,
    num_hidden_layers=8,  # 6 DeltaNet + 2 full attention (interval 4)
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=128,
    rms_norm_eps=1e-6,
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 10_000_000.0,
        "partial_rotary_factor": 0.25,
    },
    eos_token_id=EOS,
    bos_token_id=EOS,
    num_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    linear_conv_kernel_dim=4,
    full_attention_interval=4,
    max_position_embeddings=512,
    hidden_act="silu",
    output_gate_type="sigmoid",
    hc_count=4,
    hc_lowrank=16,
    # Budget 16 with blocks of 4: queries from position 20 on read only
    # their top 4 blocks plus their own partial block.
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=8,
    indexer_budget=16,
    indexer_compress_ratio=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=50,
    ple_embed_dim=32,
    ple_layer_ids=[2],
    ple_conv_kernel_size=4,
    tie_word_embeddings=False,
)

# 64 tokens with an EOS at index 30: the trigram after it must not reach past it.
TOKENS = [
    1, 5, 9, 42, 7, 99, 3, 17, 64, 2,
    23, 88, 101, 54, 12, 71, 33, 90, 6, 47,
    120, 15, 78, 29, 4, 61, 110, 8, 36, 95,
    EOS, 27, 83, 14, 68, 41, 126, 19, 73, 32,
    58, 11, 104, 45, 21, 87, 66, 30, 116, 53,
    25, 92, 38, 79, 16, 107, 44, 9, 9, 60,
    13, 98, 70, 5,
]


def main() -> None:
    # CPU device: the ops path (exact reference), comparable to Swift f32.
    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    args = qwen4_exp.ModelArgs(model_type="qwen4_moe", text_config=TEXT)
    model = qwen4_exp.Model(args)
    mx.eval(model.parameters())

    # Norm weights start at ones; spread them so a skipped or misplaced
    # norm weight shows up in the outputs.
    params = dict(tree_flatten(model.parameters()))
    for name, value in params.items():
        if name.endswith("norm.weight") or name.endswith("layernorm.weight") or "norm_" in name:
            if "linear_attn.norm" not in name:
                params[name] = 1 + 0.2 * mx.random.normal(value.shape)
    model.update(tree_unflatten(list(params.items())))
    mx.eval(model.parameters())

    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(TINY / "model.safetensors"), weights)
    (TINY / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": TEXT}, indent=2)
    )

    inputs = mx.array([TOKENS])
    inner = model.model
    fixtures: dict[str, mx.array] = {"input_ids": inputs}
    h = inner.embed_tokens(inputs)
    mask = create_attention_mask(h, cache=None)
    conv_mask = create_ssm_mask(h, cache=None)
    h = mx.tile(h, (1, 1, inner.hc))
    fixtures["embed"] = h
    for i, layer in enumerate(inner.layers):
        h = layer(h, mask=mask, conv_mask=conv_mask, cache=None, ids=inputs)
        fixtures[f"layer_{i:02d}"] = h
    h = inner.hyper_connection_mixer(h)
    fixtures["final_norm"] = h
    logits = model.lm_head(h)
    fixtures["logits"] = logits
    mx.eval(fixtures)

    # Same logits through the model's own call, so the capture above
    # cannot drift from Qwen4ExpModel.__call__ unnoticed.
    direct = model(inputs)
    assert mx.allclose(direct, logits, atol=1e-5).item(), "capture differs from model call"

    mx.save_safetensors(str(OUT / "tiny_forward_qwen4.safetensors"), fixtures)
    greedy = mx.argmax(logits[0], axis=-1).tolist()
    (OUT / "tiny_forward_qwen4.json").write_text(
        json.dumps({"tokens": TOKENS, "greedy_next_tokens": greedy}, indent=2)
    )
    print(f"wrote qwen4 tiny model + fixture ({len(weights)} weights); greedy: {greedy}")


if __name__ == "__main__":
    main()
