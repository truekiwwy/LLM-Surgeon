"""Reference fixtures of tests/parity.rs: tiny random decoders and their f32 outputs from
the official transformers implementations.

For each case, writes next to this script:
  <name>/config.json         the config as published checkpoints write it
  <name>/model.safetensors   the weights, named as in published checkpoints
  <name>.safetensors         input_ids [T] (i64), logits [T, vocab] and resid_post
                             [layers, T, hidden] (residual stream after each layer), f32

Usage (CPU torch and transformers in a throwaway venv):
  python -m venv venv
  venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
  venv/bin/pip install transformers safetensors
  venv/bin/python -I tests/fixtures/parity/generate.py

Generated with torch 2.15.0 and transformers 5.24.1. The weights are seeded, so a rerun
with the same versions gives the same files.
"""

import json
import os
import tempfile

import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.integrations.mxfp4 import convert_moe_packed_tensors

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_IDS = [3, 17, 42, 5, 63, 0, 29, 11, 50, 7]

GEMMA2 = {
    "model_type": "gemma2",
    "architectures": ["Gemma2ForCausalLM"],
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 3,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "query_pre_attn_scalar": 12,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 100.0,
    "sliding_window": 4,
    "attn_logit_softcapping": 2.0,
    "final_logit_softcapping": 3.0,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_activation": "gelu_pytorch_tanh",
    "tie_word_embeddings": True,
}

# Multimodal checkpoint: a partial text_config (the class defaults fill the rest), the
# older sliding_window_pattern, a linear-scaled global RoPE and a local base.
GEMMA3_TEXT = {
    "model_type": "gemma3_text",
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "query_pre_attn_scalar": 8,
    "max_position_embeddings": 64,
    "sliding_window": 3,
    "sliding_window_pattern": 2,
    "rope_theta": 1000.0,
    "rope_local_base_freq": 50.0,
    "rope_scaling": {"rope_type": "linear", "factor": 2.0},
}

MISTRAL_TEXT = {
    "model_type": "mistral",
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "sliding_window": None,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
}

# transformers v5 form (rope_parameters), YaRN and the Llama 4 query scale, which a small
# original_max_position_embeddings makes active within the prompt.
MINISTRAL_TEXT = {
    "model_type": "ministral3",
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "max_position_embeddings": 16,
    "rms_norm_eps": 1e-5,
    "sliding_window": None,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "rope_parameters": {
        "rope_type": "yarn",
        "rope_theta": 10000.0,
        "factor": 4.0,
        "original_max_position_embeddings": 4,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.1,
    },
}

QWEN3_MOE = {
    "model_type": "qwen3_moe",
    "architectures": ["Qwen3MoeForCausalLM"],
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 32,
    "moe_intermediate_size": 8,
    "num_hidden_layers": 3,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": True,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [1],
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "use_sliding_window": False,
    "sliding_window": None,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
}

# MXFP4 experts as released; YaRN with an attention factor; a small swiglu_limit so the
# clamps bite.
GPT_OSS = {
    "model_type": "gpt_oss",
    "architectures": ["GptOssForCausalLM"],
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "num_local_experts": 4,
    "num_experts_per_tok": 2,
    "experts_per_token": 2,
    "layer_types": ["sliding_attention", "full_attention"],
    "sliding_window": 3,
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-5,
    "rope_theta": 1000.0,
    "rope_scaling": {
        "rope_type": "yarn",
        "factor": 8.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "truncate": False,
        "original_max_position_embeddings": 16,
    },
    "swiglu_limit": 1.5,
    "attention_bias": True,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
}


def text_model(config: dict):
    """The official model for a flat config, f32, eager attention."""
    cfg = AutoConfig.for_model(**config)
    model = AutoModelForCausalLM.from_config(
        cfg, attn_implementation="eager", dtype=torch.float32
    )
    return model.eval()


def randomize(model, seed: int, gemma: bool):
    """Weights with enough spread that every block matters: transformers' own init (std
    0.02) makes the logits nearly constant."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            noise = torch.randn(p.shape, generator=gen)
            if "norm" in name:
                # Gemma stores w of (1 + w); the others w itself.
                p.copy_(0.2 * noise + (0.0 if gemma else 1.0))
            elif name.endswith("sinks"):
                p.copy_(noise)
            elif "embed_tokens" in name:
                p.copy_(0.5 * noise)
            elif "bias" in name:
                p.copy_(0.1 * noise)
            else:
                p.copy_(0.25 * noise)


def published_tensors(model) -> dict:
    """The tensors as save_pretrained writes them (per-expert names, published layout)."""
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        tensors = {}
        for file in sorted(os.listdir(tmp)):
            if file.endswith(".safetensors"):
                with safe_open(os.path.join(tmp, file), "pt") as f:
                    for key in f.keys():
                        tensors[key] = f.get_tensor(key).contiguous()
        return tensors


def run(model):
    """Logits and the residual stream after each decoder layer, for INPUT_IDS."""
    captured = []

    def keep(_module, _inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        captured.append(out[0].detach().clone())

    hooks = [layer.register_forward_hook(keep) for layer in model.model.layers]
    with torch.no_grad():
        logits = model(torch.tensor([INPUT_IDS])).logits[0]
    for hook in hooks:
        hook.remove()
    return logits.float().contiguous(), torch.stack(captured).float().contiguous()


def write(name: str, config: dict, tensors: dict, logits, resid):
    out = os.path.join(HERE, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    save_file(
        {
            "input_ids": torch.tensor(INPUT_IDS, dtype=torch.int64),
            "logits": logits,
            "resid_post": resid,
        },
        os.path.join(HERE, f"{name}.safetensors"),
        metadata={"torch": torch.__version__, "transformers": transformers.__version__},
    )


def flat(name: str, config: dict, seed: int, gemma: bool = False):
    model = text_model(config)
    randomize(model, seed, gemma)
    write(name, config, published_tensors(model), *run(model))


def nested(name: str, outer: dict, text: dict, prefix: str, head: str, seed: int, gemma=False):
    """A multimodal checkpoint: the text decoder's tensors under `prefix` (and its lm_head
    as `head`), its config in text_config. No vision tower: the forward never reads it."""
    model = text_model(text)
    randomize(model, seed, gemma)
    tensors = {}
    for key, value in published_tensors(model).items():
        if key.startswith("model."):
            tensors[prefix + key[len("model."):]] = value
        elif key == "lm_head.weight":
            tensors[head] = value
    write(name, dict(outer, text_config=text), tensors, *run(model))


def mxfp4_experts(model, seed: int) -> dict:
    """Random MXFP4 blocks and scales for every expert projection, the model set to their
    dequantization by transformers; returns the packed tensors under published names."""
    gen = torch.Generator().manual_seed(seed)
    packed = {}
    with torch.no_grad():
        for i, layer in enumerate(model.model.layers):
            experts = layer.mlp.experts
            for proj in ("gate_up_proj", "down_proj"):
                param = getattr(experts, proj)
                e, cols, rows = param.shape  # [E, in, out] = transposed [E, rows, cols]
                blocks = torch.randint(0, 256, (e, rows, cols // 32, 16), generator=gen)
                scales = torch.randint(121, 125, (e, rows, cols // 32), generator=gen)
                blocks, scales = blocks.to(torch.uint8), scales.to(torch.uint8)
                param.copy_(convert_moe_packed_tensors(blocks, scales).float())
                base = f"model.layers.{i}.mlp.experts.{proj}"
                packed[f"{base}_blocks"] = blocks
                packed[f"{base}_scales"] = scales
    return packed


def gpt_oss(seed: int):
    model = text_model(GPT_OSS)
    randomize(model, seed, gemma=False)
    packed = mxfp4_experts(model, seed + 1)
    tensors = {
        k: v
        for k, v in published_tensors(model).items()
        if not k.endswith(("experts.gate_up_proj", "experts.down_proj"))
    }
    tensors.update(packed)
    write("gpt_oss", GPT_OSS, tensors, *run(model))


def main():
    flat("gemma2", GEMMA2, seed=1, gemma=True)
    nested(
        "gemma3",
        {"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"]},
        GEMMA3_TEXT,
        prefix="language_model.model.",
        head="language_model.lm_head.weight",
        seed=2,
        gemma=True,
    )
    nested(
        "mistral3",
        {"model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"]},
        MISTRAL_TEXT,
        prefix="model.language_model.",
        head="lm_head.weight",
        seed=3,
    )
    nested(
        "ministral3",
        {"model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"]},
        MINISTRAL_TEXT,
        prefix="language_model.model.",
        head="language_model.lm_head.weight",
        seed=4,
    )
    flat("qwen3_moe", QWEN3_MOE, seed=5)
    gpt_oss(seed=6)


if __name__ == "__main__":
    main()
