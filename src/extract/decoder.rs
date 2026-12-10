//! Forward pass of a decoder of [`DecoderConfig`] that stops at layer L and exposes its
//! activation.
//!
//! Adapted from candle-transformers 0.11.1, `src/models/qwen2.rs`
//! (Copyright (c) the candle authors; dual-licensed under MIT OR Apache-2.0,
//! <https://github.com/huggingface/candle>). Same math, same candle ops, in the same order:
//! RMSNorm (`candle_nn::RmsNorm`), rotate-half RoPE (`candle_nn::rotary_emb::rope`, sin/cos
//! computed in the model dtype), GQA through `repeat_kv` (concatenation), biases on q/k/v
//! only, causal mask with sliding window (built in f32, then cast), softmax on the last
//! dimension, SwiGLU (`act(gate) * up -> down`). Changes: no KV cache (one pass, batch of
//! one, offset 0), sin/cos computed for the prompt length instead of every position (each
//! entry is a single product, so the values are identical), and an early exit at layer L
//! with a choice of site. The other decoders change only what [`Variant`] and the config
//! say, each checked against transformers 5.24 (`tests/parity.rs`): biases, per-head
//! `q_norm`/`k_norm` before RoPE, `head_dim`, RoPE scaling (Llama 3, linear, YaRN); Gemma's
//! `(1 + w)` norms in f32, scaled embeddings, sandwich norms, `query_pre_attn_scalar`, score
//! and logit soft caps, local/global layers with their own window and RoPE base; gpt-oss's
//! attention sinks and clamped-GLU experts; Qwen3-MoE's routed experts; Ministral 3's
//! per-position query scale. Those follow transformers' conventions (sin/cos in f32, a
//! window of `sliding_window` positions). With Qwen2's variant every op is the one above, in
//! the same order, so its results are unchanged.

use std::collections::HashMap;

use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{Activation, Embedding, Linear, RmsNorm, VarBuilder};
use serde::{Deserialize, Serialize};

use super::config::{DecoderConfig, Ffn, Llama3Scaling, RopeScaling, YarnScaling};
use super::error::{ExtractError, Result};
use super::weights::{load_tensors, required_tensors, TensorSource};

/// Llama 3's frequency scaling of RoPE (`Cache::new` of candle's `llama.rs`): long
/// wavelengths divided by `factor`, short ones kept, a smooth blend in between.
fn llama3_scaled(inv_freq: Vec<f32>, s: Llama3Scaling) -> Vec<f32> {
    let original = s.original_max_position_embeddings as f32;
    let (low_wavelen, high_wavelen) = (original / s.low_freq_factor, original / s.high_freq_factor);
    inv_freq
        .into_iter()
        .map(|freq| {
            let wavelen = 2. * std::f32::consts::PI / freq;
            if wavelen < high_wavelen {
                freq
            } else if wavelen > low_wavelen {
                freq / s.factor
            } else {
                let smooth = (original / wavelen - s.low_freq_factor)
                    / (s.high_freq_factor - s.low_freq_factor);
                (1. - smooth) * freq / s.factor + smooth * freq
            }
        })
        .collect()
}

/// `_compute_yarn_parameters` of transformers: the blended frequencies and the factor
/// applied to sin/cos.
fn yarn_scaled(
    inv_freq: Vec<f32>,
    y: YarnScaling,
    theta: f64,
    dim: usize,
    max_position_embeddings: usize,
) -> (Vec<f32>, f64) {
    let original = y.original_max_position_embeddings as f64;
    let factor = y
        .factor
        .unwrap_or(max_position_embeddings as f64 / original);
    let mscale = |m: f64| match factor <= 1.0 {
        true => 1.0,
        false => 0.1 * m * factor.ln() + 1.0,
    };
    let attention = y
        .attention_factor
        .unwrap_or(match (y.mscale, y.mscale_all_dim) {
            (Some(m), Some(all)) if m != 0.0 && all != 0.0 => mscale(m) / mscale(all),
            _ => mscale(1.0),
        });
    // Python's `x or default`: a zero counts as unset.
    let beta_fast = y.beta_fast.filter(|b| *b != 0.0).unwrap_or(32.0);
    let beta_slow = y.beta_slow.filter(|b| *b != 0.0).unwrap_or(1.0);
    let correction = |rotations: f64| {
        dim as f64 * (original / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln())
    };
    let (mut low, mut high) = (correction(beta_fast), correction(beta_slow));
    if y.truncate {
        (low, high) = (low.floor(), high.ceil());
    }
    let (low, mut high) = (low.max(0.0) as f32, high.min(dim as f64 - 1.0) as f32);
    if low == high {
        high += 0.001;
    }
    let factor = factor as f32;
    let blended = inv_freq
        .into_iter()
        .enumerate()
        .map(|(i, extrapolation)| {
            let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
            let keep = 1.0 - ramp;
            extrapolation / factor * (1.0 - keep) + extrapolation * keep
        })
        .collect();
    (blended, attention)
}

fn default_inv_freq(theta: f64, dim: usize) -> Vec<f32> {
    (0..dim)
        .step_by(2)
        .map(|i| 1f32 / theta.powf(i as f64 / dim as f64) as f32)
        .collect()
}

/// Where the activation of layer L is read.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
    clap::ValueEnum,
)]
#[serde(rename_all = "snake_case")]
pub enum Site {
    /// Residual stream at the output of layer L, before any later norm.
    #[default]
    #[value(name = "resid_post")]
    ResidPost,
    /// Output of the MLP of layer L (before the residual addition).
    #[value(name = "mlp_out")]
    MlpOut,
}

impl Site {
    pub fn as_str(self) -> &'static str {
        match self {
            Site::ResidPost => "resid_post",
            Site::MlpOut => "mlp_out",
        }
    }

    pub fn hook_point(self) -> HookPoint {
        match self {
            Site::ResidPost => HookPoint::ResidPost,
            Site::MlpOut => HookPoint::MlpOut,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookPoint {
    AttnOut,
    MlpOut,
    ResidPost,
}

pub type LayerHook<'a> = dyn FnMut(usize, HookPoint, Tensor) -> Result<Tensor> + 'a;

/// RMSNorm as the architecture defines it.
enum Norm {
    /// `candle_nn::RmsNorm`.
    Plain(RmsNorm),
    /// Gemma: normalized in f32, scaled by `1 + w` in f32, cast back.
    Offset { scale: Tensor, eps: f32 },
}

impl Norm {
    fn new(cfg: &DecoderConfig, dim: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        match cfg.variant().gemma {
            false => candle_nn::rms_norm(dim, cfg.rms_norm_eps, vb).map(Norm::Plain),
            true => Ok(Norm::Offset {
                scale: (vb.get(dim, "weight")?.to_dtype(DType::F32)? + 1.0)?,
                eps: cfg.rms_norm_eps as f32,
            }),
        }
    }
}

impl Module for Norm {
    fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Norm::Plain(norm) => norm.forward(xs),
            Norm::Offset { scale, eps } => {
                candle_nn::ops::rms_norm(&xs.to_dtype(DType::F32)?, scale, *eps)?
                    .to_dtype(xs.dtype())
            }
        }
    }
}

struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act_fn: Activation,
}

impl Mlp {
    fn new(
        h: usize,
        i: usize,
        bias: bool,
        act_fn: Activation,
        vb: VarBuilder,
    ) -> candle_core::Result<Self> {
        Ok(Self {
            gate_proj: candle_nn::linear_b(h, i, bias, vb.pp("gate_proj"))?,
            up_proj: candle_nn::linear_b(h, i, bias, vb.pp("up_proj"))?,
            down_proj: candle_nn::linear_b(i, h, bias, vb.pp("down_proj"))?,
            act_fn,
        })
    }
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        let lhs = xs.apply(&self.gate_proj)?.apply(&self.act_fn)?;
        let rhs = xs.apply(&self.up_proj)?;
        (lhs * rhs)?.apply(&self.down_proj)
    }
}

/// Top-k `(expert, score)` of a router row, highest first.
fn top_k(row: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    order.into_iter().take(k).map(|e| (e, row[e])).collect()
}

/// `Σ_k w_k expert_k(x)` for every row of `x` (`[T, hidden]`), expert by expert in
/// increasing order as transformers adds them.
fn combine(
    x: &Tensor,
    routes: &[Vec<(usize, f32)>],
    experts: usize,
    run: impl Fn(usize, &Tensor) -> candle_core::Result<Tensor>,
) -> candle_core::Result<Tensor> {
    let mut out = x.zeros_like()?;
    for expert in 0..experts {
        let (rows, weights): (Vec<u32>, Vec<f32>) = routes
            .iter()
            .enumerate()
            .flat_map(|(t, route)| {
                route
                    .iter()
                    .filter(move |(e, _)| *e == expert)
                    .map(move |(_, w)| (t as u32, *w))
            })
            .unzip();
        if rows.is_empty() {
            continue;
        }
        let n = rows.len();
        let rows = Tensor::from_vec(rows, n, x.device())?;
        let weights = Tensor::from_vec(weights, (n, 1), x.device())?.to_dtype(x.dtype())?;
        let y = run(expert, &x.index_select(&rows, 0)?)?.broadcast_mul(&weights)?;
        out = out.index_add(&rows, &y, 0)?;
    }
    Ok(out)
}

/// Qwen3-MoE's sparse block: softmax over the router logits in f32, top-k, optionally
/// renormalized, cast to the model dtype; per-expert SwiGLU.
struct SparseMoe {
    gate: Linear,
    experts: Vec<Mlp>,
    top_k: usize,
    norm_topk: bool,
}

impl SparseMoe {
    fn new(cfg: &DecoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let (h, n) = (cfg.hidden_size, cfg.num_experts());
        let inter = cfg.moe_intermediate_size.unwrap_or(0);
        let vb_e = vb.pp("experts");
        Ok(Self {
            gate: candle_nn::linear_no_bias(h, n, vb.pp("gate"))?,
            experts: (0..n)
                .map(|e| Mlp::new(h, inter, false, cfg.hidden_act, vb_e.pp(e)))
                .collect::<candle_core::Result<_>>()?,
            top_k: cfg.num_experts_per_tok.unwrap_or(0),
            norm_topk: cfg.norm_topk_prob,
        })
    }
}

impl Module for SparseMoe {
    fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        let x = xs.reshape(((), xs.dim(D::Minus1)?))?;
        let logits = x.apply(&self.gate)?.to_dtype(DType::F32)?;
        let probs = candle_nn::ops::softmax_last_dim(&logits)?.to_vec2::<f32>()?;
        let routes: Vec<_> = probs
            .iter()
            .map(|row| {
                let mut route = top_k(row, self.top_k);
                if self.norm_topk {
                    let sum: f32 = route.iter().map(|(_, w)| w).sum();
                    route.iter_mut().for_each(|(_, w)| *w /= sum);
                }
                route
            })
            .collect();
        combine(&x, &routes, self.experts.len(), |e, rows| {
            self.experts[e].forward(rows)
        })?
        .reshape(xs.shape())
    }
}

/// gpt-oss's experts: router with bias, softmax over the top-k logits, fused
/// `gate_up_proj` (`[E, hidden, 2I]`, gate and up interleaved) and `down_proj`
/// (`[E, I, hidden]`) with biases, `(up + 1) * gate * sigmoid(alpha gate)` after clamping.
struct GptOssMoe {
    router: Linear,
    gate_up: Tensor,
    gate_up_bias: Tensor,
    down: Tensor,
    down_bias: Tensor,
    top_k: usize,
    alpha: f64,
    limit: f64,
}

impl GptOssMoe {
    fn new(cfg: &DecoderConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let (e, h, i) = (cfg.num_experts(), cfg.hidden_size, cfg.intermediate_size);
        let ex = vb.pp("experts");
        Ok(Self {
            router: candle_nn::linear(h, e, vb.pp("router"))?,
            gate_up: ex.get((e, h, 2 * i), "gate_up_proj")?,
            gate_up_bias: ex.get((e, 2 * i), "gate_up_proj_bias")?,
            down: ex.get((e, i, h), "down_proj")?,
            down_bias: ex.get((e, h), "down_proj_bias")?,
            top_k: cfg.num_experts_per_tok.unwrap_or(0),
            alpha: cfg.swiglu_alpha.unwrap_or(1.702),
            limit: cfg.swiglu_limit.unwrap_or(7.0),
        })
    }

    fn expert(&self, e: usize, x: &Tensor) -> candle_core::Result<Tensor> {
        let gate_up = x
            .matmul(&self.gate_up.get(e)?)?
            .broadcast_add(&self.gate_up_bias.get(e)?)?;
        let (n, width) = gate_up.dims2()?;
        let pairs = gate_up.reshape((n, width / 2, 2))?;
        let gate = pairs.narrow(2, 0, 1)?.squeeze(2)?.minimum(self.limit)?;
        let up = pairs
            .narrow(2, 1, 1)?
            .squeeze(2)?
            .clamp(-self.limit, self.limit)?;
        let glu = (&gate * candle_nn::ops::sigmoid(&(&gate * self.alpha)?)?)?;
        ((up + 1.0)? * glu)?
            .matmul(&self.down.get(e)?)?
            .broadcast_add(&self.down_bias.get(e)?)
    }
}

impl Module for GptOssMoe {
    fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        let x = xs.reshape(((), xs.dim(D::Minus1)?))?;
        let logits = x
            .apply(&self.router)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let routes: Vec<_> = logits
            .iter()
            .map(|row| {
                let mut route = top_k(row, self.top_k);
                let max = route.first().map_or(0.0, |(_, w)| *w);
                route.iter_mut().for_each(|(_, w)| *w = (*w - max).exp());
                let sum: f32 = route.iter().map(|(_, w)| w).sum();
                route.iter_mut().for_each(|(_, w)| *w /= sum);
                route
            })
            .collect();
        let experts = self.gate_up.dim(0)?;
        combine(&x, &routes, experts, |e, rows| self.expert(e, rows))?.reshape(xs.shape())
    }
}

enum FeedForward {
    Dense(Mlp),
    Qwen3Moe(SparseMoe),
    GptOss(GptOssMoe),
}

impl FeedForward {
    fn new(cfg: &DecoderConfig, layer: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(match cfg.ffn(layer) {
            Ffn::Dense => FeedForward::Dense(Mlp::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.variant().mlp_bias,
                cfg.hidden_act,
                vb,
            )?),
            Ffn::Qwen3Moe => FeedForward::Qwen3Moe(SparseMoe::new(cfg, vb)?),
            Ffn::GptOss => FeedForward::GptOss(GptOssMoe::new(cfg, vb)?),
        })
    }
}

impl Module for FeedForward {
    fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            FeedForward::Dense(mlp) => mlp.forward(xs),
            FeedForward::Qwen3Moe(moe) => moe.forward(xs),
            FeedForward::GptOss(moe) => moe.forward(xs),
        }
    }
}

/// Position-dependent tables of one call: RoPE sin/cos of the global and the local layers,
/// Ministral 3's query scale (`[1, 1, q_len, 1]`).
struct Positions {
    global: (Tensor, Tensor),
    local: Option<(Tensor, Tensor)>,
    q_scale: Option<Tensor>,
}

impl Positions {
    fn rope(&self, local: bool) -> &(Tensor, Tensor) {
        match (local, &self.local) {
            (true, Some(local)) => local,
            _ => &self.global,
        }
    }
}

/// What the layers of one call share: positions and one causal mask per distinct window.
struct Step {
    positions: Positions,
    masks: Vec<(Option<usize>, Option<Tensor>)>,
}

impl Step {
    fn mask(&self, window: Option<usize>) -> Option<&Tensor> {
        self.masks
            .iter()
            .find(|(w, _)| *w == window)
            .and_then(|(_, mask)| mask.as_ref())
    }
}

struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    /// Qwen3, Gemma 3: RMSNorm over each head of q and k, before RoPE.
    q_norm: Option<Norm>,
    k_norm: Option<Norm>,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    /// `num_heads * head_dim` (the hidden size in Qwen2).
    attn_dim: usize,
    scale: f64,
    /// Gemma 2: `cap * tanh(scores / cap)` before the mask.
    softcap: Option<f64>,
    /// gpt-oss: one logit per head that takes part in the softmax, then is dropped.
    sinks: Option<Tensor>,
    /// Gemma 3: the local RoPE table.
    local: bool,
}

/// `candle_transformers::utils::repeat_kv`.
fn repeat_kv(xs: Tensor, n_rep: usize) -> candle_core::Result<Tensor> {
    if n_rep == 1 {
        Ok(xs)
    } else {
        let (b_sz, n_kv_head, seq_len, head_dim) = xs.dims4()?;
        Tensor::cat(&vec![&xs; n_rep], 2)?.reshape((b_sz, n_kv_head * n_rep, seq_len, head_dim))
    }
}

impl Attention {
    fn new(cfg: &DecoderConfig, layer: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        let h = cfg.hidden_size;
        let (num_heads, num_kv_heads, head_dim) = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim(),
        );
        let v = cfg.variant();
        let norm = |name: &str| match v.qk_norm {
            true => Norm::new(cfg, head_dim, vb.pp(name)).map(Some),
            false => Ok(None),
        };
        Ok(Self {
            q_proj: candle_nn::linear_b(h, num_heads * head_dim, v.qkv_bias, vb.pp("q_proj"))?,
            k_proj: candle_nn::linear_b(h, num_kv_heads * head_dim, v.qkv_bias, vb.pp("k_proj"))?,
            v_proj: candle_nn::linear_b(h, num_kv_heads * head_dim, v.qkv_bias, vb.pp("v_proj"))?,
            o_proj: candle_nn::linear_b(num_heads * head_dim, h, v.o_bias, vb.pp("o_proj"))?,
            q_norm: norm("q_norm")?,
            k_norm: norm("k_norm")?,
            num_heads,
            num_kv_heads,
            num_kv_groups: num_heads / num_kv_heads,
            head_dim,
            attn_dim: num_heads * head_dim,
            scale: cfg.attn_scale(),
            softcap: cfg.attn_logit_softcapping,
            sinks: match v.sinks {
                true => Some(vb.get(num_heads, "sinks")?),
                false => None,
            },
            local: cfg.local_rope(layer),
        })
    }

    /// `[b, heads, seq, head_dim]` of a projection, through the per-head norm if any
    /// (applied on the last dimension, so before or after the transpose is the same).
    fn heads(
        &self,
        proj: &Linear,
        norm: Option<&Norm>,
        xs: &Tensor,
        n_heads: usize,
    ) -> candle_core::Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let x = proj
            .forward(xs)?
            .reshape((b_sz, q_len, n_heads, self.head_dim))?;
        let x = match norm {
            Some(norm) => norm.forward(&x)?,
            None => x,
        };
        x.transpose(1, 2)
    }

    /// Attention over the prompt alone (no cache kept).
    fn forward(
        &self,
        xs: &Tensor,
        positions: &Positions,
        mask: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        self.forward_cached(xs, positions, mask, &mut None)
    }

    /// The new keys/values (after RoPE, before `repeat_kv`) are appended to `cache` along
    /// the sequence axis and attention runs over the whole cached sequence. `positions`
    /// covers the new positions only.
    fn forward_cached(
        &self,
        xs: &Tensor,
        positions: &Positions,
        mask: Option<&Tensor>,
        cache: &mut Option<(Tensor, Tensor)>,
    ) -> candle_core::Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let q = self.heads(&self.q_proj, self.q_norm.as_ref(), xs, self.num_heads)?;
        let k = self.heads(&self.k_proj, self.k_norm.as_ref(), xs, self.num_kv_heads)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        self.attend(q, k, v, positions, mask, cache)?
            .reshape((b_sz, q_len, self.attn_dim))?
            .apply(&self.o_proj)
    }

    /// RoPE, cache append, attention of `q` (`[b, heads, q_len, head_dim]`) over the cached
    /// sequence; the heads merged, before `o_proj`: `[b, q_len, heads * head_dim]`.
    fn attend(
        &self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        positions: &Positions,
        mask: Option<&Tensor>,
        cache: &mut Option<(Tensor, Tensor)>,
    ) -> candle_core::Result<Tensor> {
        let (b_sz, _, q_len, _) = q.dims4()?;
        let (cos, sin) = positions.rope(self.local);
        let q = rope(&q.contiguous()?, cos, sin)?;
        let q = match &positions.q_scale {
            Some(scale) => q.broadcast_mul(scale)?,
            None => q,
        };
        let k = rope(&k.contiguous()?, cos, sin)?;
        let v = v.contiguous()?;
        let (k, v) = match cache.take() {
            None => (k, v),
            Some((past_k, past_v)) => (
                Tensor::cat(&[&past_k, &k], 2)?,
                Tensor::cat(&[&past_v, &v], 2)?,
            ),
        };
        *cache = Some((k.clone(), v.clone()));
        let k = repeat_kv(k, self.num_kv_groups)?.contiguous()?;
        let v = repeat_kv(v, self.num_kv_groups)?.contiguous()?;
        let weights = (q.matmul(&k.transpose(2, 3)?)? * self.scale)?;
        let weights = match self.softcap {
            Some(cap) => ((weights / cap)?.tanh()? * cap)?,
            None => weights,
        };
        let weights = match mask {
            None => weights,
            Some(mask) => weights.broadcast_add(mask)?,
        };
        let weights = match &self.sinks {
            None => candle_nn::ops::softmax_last_dim(&weights)?,
            Some(sinks) => {
                let (b, h, q, kv) = weights.dims4()?;
                let sink = sinks
                    .to_dtype(weights.dtype())?
                    .reshape((1, h, 1, 1))?
                    .broadcast_as((b, h, q, 1))?
                    .contiguous()?;
                candle_nn::ops::softmax_last_dim(&Tensor::cat(&[&weights, &sink], 3)?)?
                    .narrow(3, 0, kv)?
                    .contiguous()?
            }
        };
        weights
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((b_sz, q_len, self.attn_dim))
    }

    /// One new token for each of B sequences (`xs`: `[B, hidden]`): the projections run on
    /// the whole batch, attention on each sequence's cache with its own positions.
    fn forward_batch(
        &self,
        xs: &Tensor,
        steps: &[Step],
        window: Option<usize>,
        caches: &mut [&mut Option<(Tensor, Tensor)>],
    ) -> candle_core::Result<Tensor> {
        let (b_sz, _) = xs.dims2()?;
        let split = |proj: &Linear, norm: Option<&Norm>, n_heads: usize| {
            let x = proj
                .forward(xs)?
                .reshape((b_sz, 1, n_heads, self.head_dim))?;
            let x = match norm {
                Some(norm) => norm.forward(&x)?,
                None => x,
            };
            x.transpose(1, 2)
        };
        let q = split(&self.q_proj, self.q_norm.as_ref(), self.num_heads)?;
        let k = split(&self.k_proj, self.k_norm.as_ref(), self.num_kv_heads)?;
        let v = split(&self.v_proj, None, self.num_kv_heads)?;
        let mut merged = Vec::with_capacity(b_sz);
        for (b, cache) in caches.iter_mut().enumerate() {
            merged.push(self.attend(
                q.narrow(0, b, 1)?,
                k.narrow(0, b, 1)?,
                v.narrow(0, b, 1)?,
                &steps[b].positions,
                steps[b].mask(window),
                cache,
            )?);
        }
        Tensor::cat(&merged, 0)?
            .reshape((b_sz, self.attn_dim))?
            .apply(&self.o_proj)
    }
}

struct DecoderLayer {
    self_attn: Attention,
    ffn: FeedForward,
    input_layernorm: Norm,
    /// The norm read by the FFN: `post_attention_layernorm`, Gemma's
    /// `pre_feedforward_layernorm`.
    ffn_norm: Norm,
    /// Gemma: `post_attention_layernorm` and `post_feedforward_layernorm` on each sublayer
    /// output, before the residual addition.
    attn_out_norm: Option<Norm>,
    ffn_out_norm: Option<Norm>,
    /// Largest query - key distance attended to.
    window: Option<usize>,
}

impl DecoderLayer {
    fn new(cfg: &DecoderConfig, layer: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        let norm = |name: &str| Norm::new(cfg, cfg.hidden_size, vb.pp(name));
        let gemma = cfg.variant().gemma;
        let sandwich = |name: &str| match gemma {
            true => norm(name).map(Some),
            false => Ok(None),
        };
        Ok(Self {
            self_attn: Attention::new(cfg, layer, vb.pp("self_attn"))?,
            ffn: FeedForward::new(cfg, layer, vb.pp("mlp"))?,
            input_layernorm: norm("input_layernorm")?,
            ffn_norm: norm(match gemma {
                true => "pre_feedforward_layernorm",
                false => "post_attention_layernorm",
            })?,
            attn_out_norm: sandwich("post_attention_layernorm")?,
            ffn_out_norm: sandwich("post_feedforward_layernorm")?,
            window: cfg.layer_window(layer),
        })
    }

    /// What the attention adds to the stream.
    fn attn_out(&self, attn: Tensor) -> candle_core::Result<Tensor> {
        match &self.attn_out_norm {
            Some(norm) => norm.forward(&attn),
            None => Ok(attn),
        }
    }

    /// What the FFN adds to the stream `xs`.
    fn ffn_out(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        let out = xs.apply(&self.ffn_norm)?.apply(&self.ffn)?;
        match &self.ffn_out_norm {
            Some(norm) => norm.forward(&out),
            None => Ok(out),
        }
    }

    fn forward(
        &self,
        xs: &Tensor,
        step: &Step,
        index: usize,
        hook: &mut LayerHook,
    ) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let attn = self
            .self_attn
            .forward(&xs, &step.positions, step.mask(self.window))?;
        let attn_out = hook(index, HookPoint::AttnOut, self.attn_out(attn)?)?;
        let xs = (attn_out + residual)?;
        let mlp_out = hook(index, HookPoint::MlpOut, self.ffn_out(&xs)?)?;
        hook(index, HookPoint::ResidPost, (&xs + &mlp_out)?)
    }

    /// Residual stream after the layer, attention through the KV cache.
    fn forward_cached(
        &self,
        xs: &Tensor,
        step: &Step,
        cache: &mut Option<(Tensor, Tensor)>,
    ) -> candle_core::Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let xs =
            self.self_attn
                .forward_cached(&xs, &step.positions, step.mask(self.window), cache)?;
        let xs = (self.attn_out(xs)? + residual)?;
        &xs + &self.ffn_out(&xs)?
    }

    /// [`Attention::forward_batch`] then the FFN, on `[B, hidden]`.
    fn forward_batch(
        &self,
        xs: &Tensor,
        steps: &[Step],
        caches: &mut [&mut Option<(Tensor, Tensor)>],
    ) -> candle_core::Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self
            .self_attn
            .forward_batch(&xs, steps, self.window, caches)?;
        let xs = (self.attn_out(xs)? + residual)?;
        &xs + &self.ffn_out(&xs)?
    }
}

/// Per-layer keys and values of the tokens already processed (batch of one).
pub struct KvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
}

impl KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
        }
    }

    /// Cached sequence length (layer 0 always runs first, so it is never behind).
    pub(super) fn len(&self) -> usize {
        match self.layers.first() {
            Some(Some((k, _))) => k.dim(2).unwrap_or(0),
            _ => 0,
        }
    }
}

/// Final norm and output projection, only loaded by [`HookedDecoder::from_tensors_full`].
struct LmHead {
    norm: Norm,
    lm_head: Linear,
    /// Gemma 2: `cap * tanh(logits / cap)`.
    softcap: Option<f64>,
}

impl LmHead {
    fn logits(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        let logits = xs.apply(&self.norm)?.apply(&self.lm_head)?;
        match self.softcap {
            Some(cap) => (logits / cap)?.tanh()? * cap,
            None => Ok(logits),
        }
    }
}

/// RoPE frequencies of a model.
struct Rope {
    /// Inverse frequencies of the global layers and the factor applied to sin/cos (YaRN).
    global: (Vec<f32>, f64),
    /// Gemma 3's local layers: their own base, no scaling.
    local: Option<Vec<f32>>,
    /// transformers: tables computed in f32 then cast; candle: in the model dtype.
    f32_tables: bool,
    llama4: Option<(f64, usize)>,
}

impl Rope {
    fn new(cfg: &DecoderConfig) -> Self {
        let dim = cfg.head_dim();
        let base = default_inv_freq(cfg.rope_theta, dim);
        let global = match cfg.rope_scaling {
            None => (base, 1.0),
            Some(RopeScaling::Llama3(s)) => (llama3_scaled(base, s), 1.0),
            Some(RopeScaling::Linear(factor)) => (base.iter().map(|f| f / factor).collect(), 1.0),
            Some(RopeScaling::Yarn(y)) => {
                yarn_scaled(base, y, cfg.rope_theta, dim, cfg.max_position_embeddings)
            }
        };
        let local = (cfg.model_type == "gemma3_text")
            .then(|| default_inv_freq(cfg.rope_local_base_freq.unwrap_or(10_000.0), dim));
        Self {
            global,
            local,
            f32_tables: cfg.variant().hf,
            llama4: cfg.llama4_attn_scale,
        }
    }

    /// `RotaryEmbedding::new` of the reference, for the first `len` positions.
    fn table(
        &self,
        inv_freq: &[f32],
        attention: f64,
        len: usize,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let table_dtype = match self.f32_tables {
            true => DType::F32,
            false => dtype,
        };
        let inv_freq =
            Tensor::from_slice(inv_freq, (1, inv_freq.len()), device)?.to_dtype(table_dtype)?;
        let t = Tensor::arange(0u32, len as u32, device)?
            .to_dtype(table_dtype)?
            .reshape((len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let (cos, sin) = match attention == 1.0 {
            true => (freqs.cos()?, freqs.sin()?),
            false => ((freqs.cos()? * attention)?, (freqs.sin()? * attention)?),
        };
        Ok((cos.to_dtype(dtype)?, sin.to_dtype(dtype)?))
    }
}

/// What a forward needs besides the weights, in the model dtype: RoPE tables and causal
/// masks. Shared by the whole model and by a layer built alone ([`StreamedLayer`]).
struct Frame {
    rope: Rope,
    dtype: DType,
    device: Device,
}

impl Frame {
    fn new(cfg: &DecoderConfig, dtype: DType, device: &Device) -> Self {
        Self {
            rope: Rope::new(cfg),
            dtype,
            device: device.clone(),
        }
    }

    /// RoPE tables and query scale of positions `offset..offset + q_len`: the tables of
    /// the first `offset + q_len` positions, narrowed (same values as a full pass).
    fn positions(&self, offset: usize, q_len: usize) -> candle_core::Result<Positions> {
        let len = offset + q_len;
        let table = |inv_freq: &[f32], attention: f64| -> candle_core::Result<(Tensor, Tensor)> {
            let (cos, sin) = self
                .rope
                .table(inv_freq, attention, len, self.dtype, &self.device)?;
            Ok((
                cos.narrow(0, offset, q_len)?.contiguous()?,
                sin.narrow(0, offset, q_len)?.contiguous()?,
            ))
        };
        let (inv_freq, attention) = &self.rope.global;
        let q_scale = match self.rope.llama4 {
            None => None,
            Some((beta, original)) => {
                let scale: Vec<f32> = (offset..len)
                    .map(|p| (1.0 + beta * (1.0 + (p / original) as f64).ln()) as f32)
                    .collect();
                Some(
                    Tensor::from_vec(scale, (1, 1, q_len, 1), &self.device)?
                        .to_dtype(self.dtype)?,
                )
            }
        };
        Ok(Positions {
            global: table(inv_freq, *attention)?,
            local: self
                .rope
                .local
                .as_deref()
                .map(|f| table(f, 1.0))
                .transpose()?,
            q_scale,
        })
    }

    /// Causal mask for `q_len` new tokens after `offset` cached ones, keys farther than
    /// `window` positions masked; `None` when nothing is masked (a single token inside the
    /// window).
    fn mask_at(
        &self,
        offset: usize,
        q_len: usize,
        window: Option<usize>,
    ) -> candle_core::Result<Option<Tensor>> {
        if q_len == 1 && window.is_none_or(|w| offset <= w) {
            return Ok(None);
        }
        let kv_len = offset + q_len;
        let mask: Vec<f32> = (0..q_len)
            .flat_map(|i| {
                (0..kv_len).map(move |j| {
                    if j > offset + i || window.is_some_and(|w| j + w < offset + i) {
                        f32::NEG_INFINITY
                    } else {
                        0.
                    }
                })
            })
            .collect();
        let mask = Tensor::from_slice(&mask, (q_len, kv_len), &self.device)?
            .expand((1, 1, q_len, kv_len))?
            .to_dtype(self.dtype)?;
        Ok(Some(mask))
    }

    /// RoPE tables and one causal mask per distinct window of the layers run.
    fn step(
        &self,
        offset: usize,
        q_len: usize,
        windows: impl Iterator<Item = Option<usize>>,
    ) -> candle_core::Result<Step> {
        let mut masks: Vec<(Option<usize>, Option<Tensor>)> = Vec::new();
        for window in windows {
            if !masks.iter().any(|(w, _)| *w == window) {
                masks.push((window, self.mask_at(offset, q_len, window)?));
            }
        }
        Ok(Step {
            positions: self.positions(offset, q_len)?,
            masks,
        })
    }
}

/// Gemma scales the embeddings by `sqrt(hidden)` rounded to the model dtype, as
/// transformers does; `None` for the other models.
fn embed_scale(cfg: &DecoderConfig, dtype: DType) -> candle_core::Result<Option<f64>> {
    if !cfg.variant().gemma {
        return Ok(None);
    }
    Tensor::new((cfg.hidden_size as f64).sqrt() as f32, &Device::Cpu)?
        .to_dtype(dtype)?
        .to_dtype(DType::F64)?
        .to_scalar::<f64>()
        .map(Some)
}

/// One decoder layer built alone from its tensors (`model.layers.{index}.*`), for the
/// layer-by-layer extraction: one layer in memory at a time, the residual stream of every
/// prompt kept outside. The layer code, RoPE and masks of [`HookedDecoder`]: the same
/// numbers.
pub struct StreamedLayer {
    layer: DecoderLayer,
    index: usize,
    frame: Frame,
}

impl StreamedLayer {
    pub fn new(
        cfg: &DecoderConfig,
        index: usize,
        tensors: HashMap<String, Tensor>,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if index >= cfg.num_hidden_layers {
            return Err(ExtractError::InvalidArgument(tr!(
                "layer {index} out of bounds: num_hidden_layers = {}",
                "couche {index} hors bornes : num_hidden_layers = {}",
                cfg.num_hidden_layers
            )));
        }
        let vb = VarBuilder::from_tensors(tensors, dtype, device);
        let layer = DecoderLayer::new(cfg, index, vb.pp("model").pp("layers").pp(index))?;
        Ok(Self {
            layer,
            index,
            frame: Frame::new(cfg, dtype, device),
        })
    }

    /// `[1, seq, hidden]` in the model dtype through the layer; `hook` sees its sites as in
    /// [`HookedDecoder::forward_hooked`].
    pub fn forward(&self, xs: &Tensor, hook: &mut LayerHook) -> Result<Tensor> {
        let (_, seq_len, _) = xs.dims3()?;
        let step = self
            .frame
            .step(0, seq_len, std::iter::once(self.layer.window))?;
        self.layer.forward(xs, &step, self.index, hook)
    }
}

/// Rotate-half RoPE. The fused kernel has no HIP build in the ROCm fork of candle: the same
/// math in plain tensor ops there.
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let device = x.device();
    match device.is_cpu() || device.is_cuda() || device.is_metal() {
        true => candle_nn::rotary_emb::rope(x, cos, sin),
        false => candle_nn::rotary_emb::rope_slow(x, cos, sin),
    }
}

/// The input of layer 0 from the embedding rows of a prompt (`[1, seq, hidden]` in the
/// model dtype): Gemma's scale applied as [`HookedDecoder`] does.
pub fn scale_embeddings(cfg: &DecoderConfig, rows: Tensor) -> Result<Tensor> {
    Ok(match embed_scale(cfg, rows.dtype())? {
        Some(scale) => (rows * scale)?,
        None => rows,
    })
}

pub struct HookedDecoder {
    embed_tokens: Embedding,
    /// Gemma: `sqrt(hidden)` rounded to the model dtype, as transformers does.
    embed_scale: Option<f64>,
    layers: Vec<DecoderLayer>,
    head: Option<LmHead>,
    frame: Frame,
}

/// The historical name, kept for the library API.
pub type HookedQwen2 = HookedDecoder;

fn no_head() -> ExtractError {
    ExtractError::Compute(
        crate::i18n::pick(
            "model loaded without a final norm or lm_head",
            "modèle chargé sans norme finale ni lm_head",
        )
        .into(),
    )
}

impl HookedDecoder {
    /// Reads the embeddings and layers `0..=up_to_layer` only.
    pub fn load(
        src: &dyn TensorSource,
        cfg: &DecoderConfig,
        up_to_layer: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let required = required_tensors(cfg, up_to_layer);
        let tensors = load_tensors(src, &required, dtype, device, &mut |_, _| {
            std::ops::ControlFlow::Continue(())
        })?;
        Self::from_tensors(tensors, cfg, up_to_layer, dtype, device)
    }

    /// Builds the model from tensors named as in the checkpoint (`model.layers.0...`).
    pub fn from_tensors(
        tensors: HashMap<String, Tensor>,
        cfg: &DecoderConfig,
        up_to_layer: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        Self::build(tensors, cfg, up_to_layer, dtype, device, false)
    }

    /// Every layer, the final norm and `lm_head` (the embeddings when
    /// `tie_word_embeddings`), for [`Self::forward_logits`]. Tensors as listed by
    /// `weights::required_tensors_full`.
    pub fn from_tensors_full(
        tensors: HashMap<String, Tensor>,
        cfg: &DecoderConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        Self::build(tensors, cfg, cfg.num_hidden_layers - 1, dtype, device, true)
    }

    fn build(
        tensors: HashMap<String, Tensor>,
        cfg: &DecoderConfig,
        up_to_layer: usize,
        dtype: DType,
        device: &Device,
        with_head: bool,
    ) -> Result<Self> {
        if up_to_layer >= cfg.num_hidden_layers {
            return Err(ExtractError::InvalidArgument(tr!(
                "layer {up_to_layer} out of bounds: num_hidden_layers = {}",
                "couche {up_to_layer} hors bornes : num_hidden_layers = {}",
                cfg.num_hidden_layers
            )));
        }
        let root = VarBuilder::from_tensors(tensors, dtype, device);
        let vb = root.pp("model");
        let embed_tokens =
            candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))?;
        let vb_l = vb.pp("layers");
        let layers = (0..=up_to_layer)
            .map(|i| DecoderLayer::new(cfg, i, vb_l.pp(i)))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let head = match with_head {
            false => None,
            true => Some(LmHead {
                norm: Norm::new(cfg, cfg.hidden_size, vb.pp("norm"))?,
                lm_head: match cfg.tie_word_embeddings {
                    true => Linear::new(embed_tokens.embeddings().clone(), None),
                    false => candle_nn::linear_no_bias(
                        cfg.hidden_size,
                        cfg.vocab_size,
                        root.pp("lm_head"),
                    )?,
                },
                softcap: cfg.final_logit_softcapping,
            }),
        };
        Ok(Self {
            embed_tokens,
            embed_scale: embed_scale(cfg, dtype)?,
            layers,
            head,
            frame: Frame::new(cfg, dtype, device),
        })
    }

    fn embed(&self, input_ids: &Tensor) -> candle_core::Result<Tensor> {
        let xs = self.embed_tokens.forward(input_ids)?;
        match self.embed_scale {
            Some(scale) => xs * scale,
            None => Ok(xs),
        }
    }

    fn step(&self, offset: usize, q_len: usize) -> candle_core::Result<Step> {
        let windows = self.layers.iter().map(|layer| layer.window);
        self.frame.step(offset, q_len, windows)
    }

    pub fn forward_hooked(&self, input_ids: &Tensor, hook: &mut LayerHook) -> Result<Tensor> {
        let (_b, seq_len) = input_ids.dims2()?;
        if seq_len == 0 {
            return Err(ExtractError::InvalidArgument(
                crate::i18n::pick("empty sequence", "séquence vide").into(),
            ));
        }
        let step = self.step(0, seq_len)?;
        let mut xs = self.embed(input_ids)?;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &step, i, hook)?;
        }
        Ok(xs)
    }

    /// `[1, seq, hidden]` at layer `up_to_layer`; nothing after it is computed.
    pub fn forward_capture(&self, input_ids: &Tensor, site: Site) -> Result<Tensor> {
        let last = self.layers.len() - 1;
        let mut mlp_last = None;
        let resid = self.forward_hooked(input_ids, &mut |i, point, t| {
            if i == last && point == HookPoint::MlpOut {
                mlp_last = Some(t.clone());
            }
            Ok(t)
        })?;
        match site {
            Site::ResidPost => Ok(resid),
            Site::MlpOut => mlp_last.ok_or_else(|| {
                ExtractError::Compute(
                    crate::i18n::pick("target layer missing", "couche cible absente").into(),
                )
            }),
        }
    }

    /// `[seq, vocab]` logits in f32 for a batch of one (teacher forcing on the prompt):
    /// every layer, final norm, `lm_head`. Needs [`Self::from_tensors_full`].
    pub fn forward_logits(&self, input_ids: &Tensor) -> Result<Tensor> {
        let head = self.head.as_ref().ok_or_else(no_head)?;
        let hidden = self.forward_hooked(input_ids, &mut |_, _, t| Ok(t))?;
        Ok(head.logits(&hidden)?.squeeze(0)?.to_dtype(DType::F32)?)
    }

    /// Layers `0..n_layers` on `input_ids` (`[1, new_tokens]`) continuing `cache`: RoPE
    /// offset = cached length, causal mask only when several tokens come in.
    /// `after_layer(i, resid)` sees and may replace the residual stream after layer `i`
    /// (steering, capture) and may abort with an error (cancellation). Returns the stream
    /// after the last executed layer.
    pub fn forward_cached(
        &self,
        input_ids: &Tensor,
        cache: &mut KvCache,
        n_layers: usize,
        after_layer: &mut dyn FnMut(usize, Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (batch, q_len) = input_ids.dims2()?;
        if batch != 1 || q_len == 0 {
            return Err(ExtractError::InvalidArgument(
                crate::i18n::pick(
                    "forward_cached: a batch of one non-empty sequence expected",
                    "forward_cached : un lot de une séquence non vide attendu",
                )
                .into(),
            ));
        }
        if cache.layers.len() != self.layers.len() || n_layers == 0 || n_layers > self.layers.len()
        {
            return Err(ExtractError::InvalidArgument(tr!(
                "forward_cached: {n_layers} layer(s) requested, cache of {} out of {}",
                "forward_cached : {n_layers} couche(s) demandée(s), cache de {} sur {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let step = self.step(cache.len(), q_len)?;
        let mut xs = self.embed(input_ids)?;
        for (i, (layer, slot)) in self
            .layers
            .iter()
            .zip(&mut cache.layers)
            .take(n_layers)
            .enumerate()
        {
            xs = layer.forward_cached(&xs, &step, slot)?;
            xs = after_layer(i, xs)?;
        }
        Ok(xs)
    }

    /// One decode step for B sequences: `ids[b]` is the next token of the sequence whose
    /// cache is `caches[b]`. The embeddings, norms, projections, FFN and output head run on
    /// `[B, hidden]` (each weight is read once for the whole batch); attention runs per
    /// sequence over its own cache, at its own RoPE position, so no padding is needed.
    /// Returns the f32 logits of each sequence. Needs [`Self::from_tensors_full`].
    pub fn forward_batch_step(
        &self,
        ids: &[u32],
        caches: &mut [&mut KvCache],
    ) -> Result<Vec<Vec<f32>>> {
        let head = self.head.as_ref().ok_or_else(no_head)?;
        if ids.is_empty() || ids.len() != caches.len() {
            return Err(ExtractError::InvalidArgument(tr!(
                "forward_batch_step: {} tokens for {} caches",
                "forward_batch_step : {} tokens pour {} caches",
                ids.len(),
                caches.len()
            )));
        }
        if caches.iter().any(|c| c.layers.len() != self.layers.len()) {
            return Err(ExtractError::InvalidArgument(
                crate::i18n::pick(
                    "forward_batch_step: cache of another model",
                    "forward_batch_step : cache d'un autre modèle",
                )
                .into(),
            ));
        }
        let steps = caches
            .iter()
            .map(|cache| self.step(cache.len(), 1))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let input = Tensor::new(ids, &self.frame.device)?;
        let mut xs = self.embed(&input)?;
        for (i, layer) in self.layers.iter().enumerate() {
            let mut slots: Vec<&mut Option<(Tensor, Tensor)>> =
                caches.iter_mut().map(|c| &mut c.layers[i]).collect();
            xs = layer.forward_batch(&xs, &steps, &mut slots)?;
        }
        Ok(head.logits(&xs)?.to_dtype(DType::F32)?.to_vec2::<f32>()?)
    }

    /// Logits (f32, `vocab` entries) of the last position of `hidden` (`[1, seq, hidden]`),
    /// final norm and `lm_head` included. Needs [`Self::from_tensors_full`].
    pub fn logits_last(&self, hidden: &Tensor) -> Result<Vec<f32>> {
        let head = self.head.as_ref().ok_or_else(no_head)?;
        let (_, seq, _) = hidden.dims3()?;
        let last = hidden.narrow(1, seq - 1, 1)?;
        Ok(head
            .logits(&last)?
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?)
    }

    pub fn dtype(&self) -> DType {
        self.frame.dtype
    }

    /// Layers loaded (`up_to_layer + 1`, or all).
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    #[cfg(test)]
    fn residual_per_layer(&self, input_ids: &Tensor) -> Result<Vec<Tensor>> {
        let mut out = Vec::new();
        self.forward_hooked(input_ids, &mut |_, point, t| {
            if point == HookPoint::ResidPost {
                out.push(t.clone());
            }
            Ok(t)
        })?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_transformers::models::qwen2 as reference;

    /// Deterministic LCG in [-scale, scale].
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, scale: f32) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        }
    }

    fn cfg(num_kv_heads: usize) -> DecoderConfig {
        super::super::config::parse_config(&format!(
            r#"{{"model_type":"qwen2","vocab_size":64,"hidden_size":16,"intermediate_size":32,
            "num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":{num_kv_heads},
            "max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,
            "tie_word_embeddings":false,"sliding_window":128,"hidden_act":"silu"}}"#
        ))
        .unwrap()
    }

    fn reference_cfg(c: &DecoderConfig) -> reference::Config {
        reference::Config {
            vocab_size: c.vocab_size,
            hidden_size: c.hidden_size,
            intermediate_size: c.intermediate_size,
            num_hidden_layers: c.num_hidden_layers,
            num_attention_heads: c.num_attention_heads,
            num_key_value_heads: c.num_key_value_heads,
            max_position_embeddings: c.max_position_embeddings,
            sliding_window: c.sliding_window(),
            max_window_layers: c.num_hidden_layers,
            tie_word_embeddings: false,
            rope_theta: c.rope_theta,
            rms_norm_eps: c.rms_norm_eps,
            use_sliding_window: false,
            hidden_act: c.hidden_act,
        }
    }

    /// Every tensor of the full model, final norm and lm_head included.
    fn weights(c: &DecoderConfig, seed: u64) -> HashMap<String, Tensor> {
        let mut rng = Lcg(seed);
        let mut all = required_tensors(c, c.num_hidden_layers - 1);
        all.push(("model.norm.weight".into(), vec![c.hidden_size]));
        all.push(("lm_head.weight".into(), vec![c.vocab_size, c.hidden_size]));
        all.into_iter()
            .map(|(name, shape)| {
                let n: usize = shape.iter().product();
                let values: Vec<f32> = (0..n)
                    .map(|_| {
                        if name.contains("norm") {
                            1.0 + rng.next(0.2)
                        } else {
                            rng.next(0.3)
                        }
                    })
                    .collect();
                (name, Tensor::from_vec(values, shape, &Device::Cpu).unwrap())
            })
            .collect()
    }

    fn ids(values: &[u32]) -> Tensor {
        Tensor::new(values, &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    #[test]
    fn full_forward_matches_candle_reference_logits() {
        for kv in [2, 1] {
            let c = cfg(kv);
            let w = weights(&c, 7 + kv as u64);
            let input = ids(&[3, 17, 42, 5, 9, 60, 1]);
            let vb = VarBuilder::from_tensors(w.clone(), DType::F32, &Device::Cpu);
            let mut model = reference::ModelForCausalLM::new(&reference_cfg(&c), vb).unwrap();
            let expected = model
                .forward(&input, 0)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .squeeze(0)
                .unwrap();

            let hooked = HookedQwen2::from_tensors(
                w.clone(),
                &c,
                c.num_hidden_layers - 1,
                DType::F32,
                &Device::Cpu,
            )
            .unwrap();
            let hidden = hooked.forward_capture(&input, Site::ResidPost).unwrap();
            let norm = candle_nn::RmsNorm::new(w["model.norm.weight"].clone(), c.rms_norm_eps);
            let last = norm
                .forward(&hidden)
                .unwrap()
                .narrow(1, 6, 1)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .squeeze(0)
                .unwrap();
            let logits = w["lm_head.weight"]
                .matmul(&last.unsqueeze(1).unwrap())
                .unwrap()
                .squeeze(1)
                .unwrap();
            let diff = max_abs_diff(&logits, &expected);
            assert!(diff < 1e-4, "kv={kv}: max |Δlogit| = {diff}");
        }
    }

    #[test]
    fn early_exit_is_bit_identical_to_the_full_forward_layer() {
        let c = cfg(1);
        let w = weights(&c, 11);
        let input = ids(&[1, 2, 3, 4, 5]);
        let full = HookedQwen2::from_tensors(w.clone(), &c, 3, DType::F32, &Device::Cpu).unwrap();
        let per_layer = full.residual_per_layer(&input).unwrap();
        assert_eq!(per_layer.len(), c.num_hidden_layers);
        for (layer, recorded) in per_layer.iter().enumerate() {
            let early =
                HookedQwen2::from_tensors(w.clone(), &c, layer, DType::F32, &Device::Cpu).unwrap();
            let captured = early.forward_capture(&input, Site::ResidPost).unwrap();
            let a: Vec<u32> = captured
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let b: Vec<u32> = recorded
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(a, b, "layer {layer}");
        }
    }

    #[test]
    fn forward_logits_matches_the_reference_at_every_position() {
        for (kv, tied) in [(2, false), (1, true)] {
            let mut c = cfg(kv);
            c.tie_word_embeddings = tied;
            let mut w = weights(&c, 21 + kv as u64);
            if tied {
                w.remove("lm_head.weight");
            }
            let input = ids(&[3, 17, 42, 5, 9, 60, 1]);
            let vb = VarBuilder::from_tensors(w.clone(), DType::F32, &Device::Cpu);
            let mut rc = reference_cfg(&c);
            rc.tie_word_embeddings = tied;
            let mut reference = reference::Model::new(&rc, vb).unwrap();
            let hidden = reference
                .forward(&input, 0, None)
                .unwrap()
                .squeeze(0)
                .unwrap();
            let head = match tied {
                true => &w["model.embed_tokens.weight"],
                false => &w["lm_head.weight"],
            };
            let expected = hidden.matmul(&head.t().unwrap()).unwrap();

            let hooked = HookedQwen2::from_tensors_full(w, &c, DType::F32, &Device::Cpu).unwrap();
            let logits = hooked.forward_logits(&input).unwrap();
            assert_eq!(logits.dims(), [7, 64]);
            let diff = max_abs_diff(&logits, &expected);
            assert!(diff < 1e-4, "kv={kv} tied={tied}: max |Δlogit| = {diff}");
        }
        let c = cfg(2);
        let partial = HookedQwen2::from_tensors(weights(&c, 3), &c, 1, DType::F32, &Device::Cpu);
        assert!(partial.unwrap().forward_logits(&ids(&[1, 2])).is_err());
    }

    #[test]
    fn mlp_out_site_and_bf16_run() {
        let c = cfg(2);
        let w = weights(&c, 5);
        let model = HookedQwen2::from_tensors(w.clone(), &c, 1, DType::F32, &Device::Cpu).unwrap();
        let input = ids(&[4, 8]);
        let resid = model.forward_capture(&input, Site::ResidPost).unwrap();
        let mlp = model.forward_capture(&input, Site::MlpOut).unwrap();
        assert_eq!(resid.dims(), [1, 2, 16]);
        assert_eq!(mlp.dims(), [1, 2, 16]);
        assert!(max_abs_diff(&resid, &mlp) > 0.0);

        let bf16 = HookedQwen2::from_tensors(w, &c, 1, DType::BF16, &Device::Cpu).unwrap();
        let out = bf16
            .forward_capture(&input, Site::ResidPost)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        assert_eq!(bf16.dtype(), DType::BF16);
        assert!(max_abs_diff(&out, &resid) < 0.25, "bf16 stays close to f32");
        assert!(
            HookedQwen2::from_tensors(weights(&c, 1), &c, 4, DType::F32, &Device::Cpu).is_err(),
            "layer out of range"
        );
    }
}
