//! Swiss AI `Apertus` architecture recipe (`"apertus"`) with trainable `xIELU` activation,
//! per-head `QK-RMSNorm`, two-matrix FFN, and zero-copy streaming bypass for `70B` checkpoints.

use jero_core::{
    ArchRecipe, ExecutionContext, GgufArray, GgufFile, GgufValue, K3Error, KvGeometry,
    ModelMetadata, ModelWeights, QuantType, SafeTensorsFile,
};
#[cfg(feature = "with-kernels")]
use jero_kernels_rvv::PreQuantizedInput;

use crate::decode_gemv::{
    BlockQ8_0, BlockQ8K, DecodeQ8Scratch, ensure_global_layer_keys, gemv_decode_projection,
};
use crate::recipe::{
    EffectiveGeometry, LlamaRecipe, RopeType, add_optional_bias, apply_rope_compat,
    execute_layer_causal_gqa, fill_synthetic_proj, get_or_compute_inv_freq_vec, missing_tensor_err,
    project_batch_direct, rmsnorm_row,
};
use crate::repack_cache::{
    get_or_decode_1d_f32, is_oversized_dense, project_streaming_dense, resolve_2d_dims,
};

/// Default linear scaling term `beta` for `Apertus` `xIELU`.
pub const XIELU_DEFAULT_BETA: f32 = 0.5;
/// Default exponential upper clamp `eps` for `Apertus` `xIELU`.
pub const XIELU_DEFAULT_EPS: f32 = 1.0e-6;
/// Safe magnitude clamp applied prior to `exp_m1` to prevent `f32` overflow/denormal drift.
const XIELU_EXP_MAX_ARG: f32 = 88.0;

/// Minimum hidden width that enables automatic zero-copy `RepackedWeight` bypass (`70B` preset).
const OVERSIZED_HIDDEN_THRESHOLD: usize = 8192;
/// Minimum layer count that enables automatic zero-copy `RepackedWeight` bypass (`70B` preset).
const OVERSIZED_LAYER_THRESHOLD: usize = 64;

/// Numerically stable `softplus(t) = ln(1 + exp(t))` without intermediate overflow.
#[inline]
#[must_use]
pub fn softplus_f32(t: f32) -> f32 {
    t.max(0.0_f32) + (-t.abs()).exp().ln_1p()
}

/// Maps raw trainable `xIELU` parameters to `(alpha_p, alpha_n)` and rejects non-finite inputs.
///
/// Computes `alpha_p = softplus(alpha_p_raw)` and `alpha_n = beta + softplus(alpha_n_raw)`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if any parameter is non-finite or `eps < 0.0`.
#[expect(
    clippy::similar_names,
    reason = "canonical Apertus xIELU alpha_p / alpha_n parameter names"
)]
pub fn xielu_params_from_raw(
    alpha_p_raw: f32,
    alpha_n_raw: f32,
    beta: f32,
    eps: f32,
) -> Result<(f32, f32), K3Error> {
    if !alpha_p_raw.is_finite()
        || !alpha_n_raw.is_finite()
        || !beta.is_finite()
        || !eps.is_finite()
        || eps < 0.0
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "xielu".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!(
                "invalid xIELU parameters (alpha_p_raw={alpha_p_raw}, alpha_n_raw={alpha_n_raw}, beta={beta}, eps={eps})"
            ),
        });
    }
    let alpha_p = softplus_f32(alpha_p_raw);
    let alpha_n = beta + softplus_f32(alpha_n_raw);
    if !alpha_p.is_finite() || !alpha_n.is_finite() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "xielu".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!(
                "non-finite effective xIELU coefficients (alpha_p={alpha_p}, alpha_n={alpha_n})"
            ),
        });
    }
    Ok((alpha_p, alpha_n))
}

#[inline]
fn eval_xielu_scalar(
    x: f32,
    alpha_p: f32,
    alpha_n: f32,
    beta: f32,
    eps: f32,
) -> Result<f32, K3Error> {
    if !x.is_finite() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "xielu".to_owned(),
            offset: 0,
            byte_len: size_of::<f32>(),
            buffer_len: 0,
            reason: format!("non-finite xIELU input value: {x}"),
        });
    }
    let y = if x > 0.0_f32 {
        x * (alpha_p * x + beta)
    } else {
        let arg = x.min(eps).clamp(-XIELU_EXP_MAX_ARG, XIELU_EXP_MAX_ARG);
        alpha_n * arg.exp_m1() - alpha_n * x + beta * x
    };
    if !y.is_finite() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "xielu".to_owned(),
            offset: 0,
            byte_len: size_of::<f32>(),
            buffer_len: 0,
            reason: format!("non-finite xIELU output ({y}) for input {x}"),
        });
    }
    Ok(y)
}

/// Evaluates the Swiss AI `Apertus` `xIELU` activation from `input` into `out`.
///
/// Uses `alpha_p = softplus(alpha_p_raw)` and `alpha_n = beta + softplus(alpha_n_raw)`:
/// - `x > 0`: `x * (alpha_p * x + beta)`
/// - `x <= 0`: `alpha_n * (exp(min(x, eps)) - 1) - alpha_n * x + beta * x`
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slice lengths mismatch, any parameter or element is
/// non-finite, `eps < 0.0`, or evaluation overflows `f32`.
#[expect(
    clippy::similar_names,
    reason = "canonical Apertus xIELU alpha_p / alpha_n parameter names"
)]
pub fn xielu_f32(
    out: &mut [f32],
    input: &[f32],
    alpha_p_raw: f32,
    alpha_n_raw: f32,
    beta: f32,
    eps: f32,
) -> Result<(), K3Error> {
    if out.len() != input.len() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "xielu".to_owned(),
            offset: 0,
            byte_len: size_of_val(out),
            buffer_len: size_of_val(input),
            reason: format!(
                "xIELU slice mismatch: out len {} != input len {}",
                out.len(),
                input.len()
            ),
        });
    }
    let (alpha_p, alpha_n) = xielu_params_from_raw(alpha_p_raw, alpha_n_raw, beta, eps)?;
    for (&x, dst) in input.iter().zip(out.iter_mut()) {
        *dst = eval_xielu_scalar(x, alpha_p, alpha_n, beta, eps)?;
    }
    Ok(())
}

/// Evaluates `xIELU` in-place over `values` after validating all parameters and inputs.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if any parameter or element is non-finite, `eps < 0.0`,
/// or evaluation overflows `f32`. On error, `values` is left unmodified.
#[expect(
    clippy::similar_names,
    reason = "canonical Apertus xIELU alpha_p / alpha_n parameter names"
)]
pub fn xielu_inplace(
    values: &mut [f32],
    alpha_p_raw: f32,
    alpha_n_raw: f32,
    beta: f32,
    eps: f32,
) -> Result<(), K3Error> {
    let (alpha_p, alpha_n) = xielu_params_from_raw(alpha_p_raw, alpha_n_raw, beta, eps)?;
    for &x in &*values {
        let _ = eval_xielu_scalar(x, alpha_p, alpha_n, beta, eps)?;
    }
    for slot in values.iter_mut() {
        *slot = eval_xielu_scalar(*slot, alpha_p, alpha_n, beta, eps)?;
    }
    Ok(())
}

/// Applies per-head `RMSNorm` across all contiguous `[head_dim]` heads in `buf`.
pub(crate) fn apply_qk_head_rmsnorm(
    buf: &mut [f32],
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    if head_dim == 0 || buf.len() % head_dim != 0 || weight.len() != head_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "qk_rmsnorm".to_owned(),
            offset: 0,
            byte_len: size_of_val(buf),
            buffer_len: size_of_val(weight),
            reason: format!(
                "invalid QK-RMSNorm dims: buf len={}, head_dim={head_dim}, weight len={}",
                buf.len(),
                weight.len()
            ),
        });
    }
    let mut tmp = vec![0.0_f32; head_dim];
    for head in buf.chunks_exact_mut(head_dim) {
        rmsnorm_row(&mut tmp, head, weight, eps)?;
        head.copy_from_slice(&tmp);
    }
    Ok(())
}

/// Swiss AI `Apertus` architecture recipe (`"apertus"`).
#[derive(Debug, Clone)]
pub struct ApertusRecipe {
    /// Core transformer geometry and `RoPE` configuration (`architecture == "apertus"`).
    pub inner: LlamaRecipe,
    /// Per-layer raw positive-branch `xIELU` parameters prior to `softplus`.
    pub xielu_alpha_p_raw: Vec<f32>,
    /// Per-layer raw negative-branch `xIELU` parameters prior to `beta + softplus`.
    pub xielu_alpha_n_raw: Vec<f32>,
    /// Shared linear scaling term `beta` (default `0.5`).
    pub xielu_beta: f32,
    /// Exponential argument upper bound `eps` (default `1e-6`).
    pub xielu_eps: f32,
    /// Forces direct zero-copy streaming bypassing `RepackedWeight` (enabled for `70B` preset).
    pub stream_oversized_zero_copy: bool,
}

impl Default for ApertusRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl ApertusRecipe {
    /// Creates the `Apertus-8B` preset (`32` layers, `hidden=4096`, `ffn=21504`, `32/8` GQA).
    #[must_use]
    pub fn new() -> Self {
        let mut inner = LlamaRecipe::new();
        inner.architecture = "apertus";
        inner.num_layers = 32;
        inner.hidden_dim = 4096;
        inner.ffn_dim = 21_504;
        inner.n_heads_q = 32;
        inner.n_heads_kv = 8;
        inner.head_dim = 128;
        inner.vocab_size = 131_072;
        inner.rms_eps = 1.0e-5;
        inner.rope_theta = 12_000_000.0;
        inner.rope_type = RopeType::NeoX;
        Self {
            inner,
            xielu_alpha_p_raw: vec![0.0_f32; 32],
            xielu_alpha_n_raw: vec![0.0_f32; 32],
            xielu_beta: XIELU_DEFAULT_BETA,
            xielu_eps: XIELU_DEFAULT_EPS,
            stream_oversized_zero_copy: false,
        }
    }

    /// Creates the `Apertus-70B` preset (`80` layers, `hidden=8192`, `ffn=43008`, `64/8` GQA)
    /// with direct zero-copy streaming bypassing `RepackedWeight`.
    #[must_use]
    pub fn new_70b() -> Self {
        let mut recipe = Self::new();
        recipe.inner.num_layers = 80;
        recipe.inner.hidden_dim = 8192;
        recipe.inner.ffn_dim = 43_008;
        recipe.inner.n_heads_q = 64;
        recipe.inner.n_heads_kv = 8;
        recipe.inner.head_dim = 128;
        recipe.inner.vocab_size = 131_072;
        recipe.xielu_alpha_p_raw = vec![0.0_f32; 80];
        recipe.xielu_alpha_n_raw = vec![0.0_f32; 80];
        recipe.stream_oversized_zero_copy = true;
        recipe
    }

    /// Sets the `RoPE` pairing layout (`NeoX` or `Norm`).
    #[must_use]
    pub const fn with_rope_type(mut self, rope_type: RopeType) -> Self {
        self.inner.rope_type = rope_type;
        self
    }

    /// Enables or disables forced zero-copy streaming bypass of `RepackedWeight`.
    #[must_use]
    pub const fn with_stream_oversized_zero_copy(mut self, enabled: bool) -> Self {
        self.stream_oversized_zero_copy = enabled;
        self
    }

    /// Returns `true` when projections should bypass `RepackedWeight` and stream zero-copy.
    #[must_use]
    pub const fn should_bypass_repack(&self, quant: QuantType, rows: usize, cols: usize) -> bool {
        self.stream_oversized_zero_copy
            || self.inner.hidden_dim >= OVERSIZED_HIDDEN_THRESHOLD
            || self.inner.num_layers >= OVERSIZED_LAYER_THRESHOLD
            || is_oversized_dense(quant, rows, cols)
    }

    /// Hydrates an [`ApertusRecipe`] from parsed [`ModelMetadata`].
    #[must_use]
    pub fn from_metadata(meta: &ModelMetadata) -> Self {
        let mut recipe = Self::new();
        recipe.inner = LlamaRecipe::hydrate_from_metadata(recipe.inner, meta);
        recipe.inner.architecture = "apertus";
        recipe.xielu_alpha_p_raw = vec![0.0_f32; recipe.inner.num_layers.max(1)];
        recipe.xielu_alpha_n_raw = vec![0.0_f32; recipe.inner.num_layers.max(1)];
        recipe.stream_oversized_zero_copy = recipe.inner.hidden_dim >= OVERSIZED_HIDDEN_THRESHOLD
            || recipe.inner.num_layers >= OVERSIZED_LAYER_THRESHOLD;
        recipe
    }

    /// Hydrates an [`ApertusRecipe`] from a [`GgufFile`] (`apertus.*` and `xielu.*` keys).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the GGUF architecture is not `"apertus"` or
    /// metadata values (such as `xielu.*` arrays or `rope.scaling.*`) are malformed.
    #[expect(
        clippy::similar_names,
        reason = "canonical Apertus xIELU alpha_p / alpha_n parameter names"
    )]
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let defaults = Self::new();
        let inner = LlamaRecipe::from_gguf_for_arch(gguf, "apertus", defaults.inner)?;
        let num_layers = inner.num_layers;
        let rope_type = parse_gguf_rope_type(gguf, inner.rope_type)?;
        let xielu_beta = read_gguf_finite_f32(
            gguf,
            &["apertus.xielu.beta", "xielu.beta"],
            XIELU_DEFAULT_BETA,
        )?;
        let xielu_eps =
            read_gguf_finite_f32(gguf, &["apertus.xielu.eps", "xielu.eps"], XIELU_DEFAULT_EPS)?;
        if xielu_eps < 0.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "apertus".to_owned(),
                reason: format!("xielu.eps must be non-negative, got {xielu_eps}"),
            });
        }

        let alpha_p_raw = read_gguf_signed_f32_array(
            gguf,
            &[
                "apertus.xielu.alpha_p_raw",
                "xielu.alpha_p_raw",
                "apertus.xielu.alpha_p",
                "xielu.alpha_p",
            ],
            num_layers,
        )?;
        let alpha_n_raw = read_gguf_signed_f32_array(
            gguf,
            &[
                "apertus.xielu.alpha_n_raw",
                "xielu.alpha_n_raw",
                "apertus.xielu.alpha_n",
                "xielu.alpha_n",
            ],
            num_layers,
        )?;

        let mut inner = inner;
        inner.rope_type = rope_type;
        let stream_oversized_zero_copy = inner.hidden_dim >= OVERSIZED_HIDDEN_THRESHOLD
            || inner.num_layers >= OVERSIZED_LAYER_THRESHOLD;
        Ok(Self {
            inner,
            xielu_alpha_p_raw: alpha_p_raw,
            xielu_alpha_n_raw: alpha_n_raw,
            xielu_beta,
            xielu_eps,
            stream_oversized_zero_copy,
        })
    }

    /// Hydrates an [`ApertusRecipe`] from a [`SafeTensorsFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the architecture is not `"apertus"` or any
    /// `xielu.*` custom metadata entry is invalid.
    #[expect(
        clippy::similar_names,
        reason = "canonical Apertus xIELU alpha_p / alpha_n parameter names"
    )]
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let defaults = Self::new();
        let inner = LlamaRecipe::from_safetensors_for_arch(st, "apertus", defaults.inner)?;
        let num_layers = inner.num_layers;
        let xielu_beta = read_st_finite_f32(
            st,
            &["apertus.xielu.beta", "xielu.beta", "xielu_beta"],
            XIELU_DEFAULT_BETA,
        )?;
        let xielu_eps = read_st_finite_f32(
            st,
            &["apertus.xielu.eps", "xielu.eps", "xielu_eps"],
            XIELU_DEFAULT_EPS,
        )?;
        if xielu_eps < 0.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "apertus".to_owned(),
                reason: format!("xielu.eps must be non-negative, got {xielu_eps}"),
            });
        }
        let alpha_p_raw = read_st_signed_f32_array(
            st,
            &[
                "apertus.xielu.alpha_p_raw",
                "xielu.alpha_p_raw",
                "apertus.xielu.alpha_p",
                "xielu.alpha_p",
                "xielu_alpha_p",
            ],
            num_layers,
        )?;
        let alpha_n_raw = read_st_signed_f32_array(
            st,
            &[
                "apertus.xielu.alpha_n_raw",
                "xielu.alpha_n_raw",
                "apertus.xielu.alpha_n",
                "xielu.alpha_n",
                "xielu_alpha_n",
            ],
            num_layers,
        )?;
        let stream_oversized_zero_copy = inner.hidden_dim >= OVERSIZED_HIDDEN_THRESHOLD
            || inner.num_layers >= OVERSIZED_LAYER_THRESHOLD;
        Ok(Self {
            inner,
            xielu_alpha_p_raw: alpha_p_raw,
            xielu_alpha_n_raw: alpha_n_raw,
            xielu_beta,
            xielu_eps,
            stream_oversized_zero_copy,
        })
    }

    fn layer_xielu_raw(&self, layer: usize) -> Result<(f32, f32), K3Error> {
        let ap = if self.xielu_alpha_p_raw.is_empty() {
            0.0_f32
        } else {
            *self
                .xielu_alpha_p_raw
                .get(layer)
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "apertus".to_owned(),
                    reason: format!(
                        "missing xielu.alpha_p entry for layer {layer} (len={})",
                        self.xielu_alpha_p_raw.len()
                    ),
                })?
        };
        let an = if self.xielu_alpha_n_raw.is_empty() {
            0.0_f32
        } else {
            *self
                .xielu_alpha_n_raw
                .get(layer)
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "apertus".to_owned(),
                    reason: format!(
                        "missing xielu.alpha_n entry for layer {layer} (len={})",
                        self.xielu_alpha_n_raw.len()
                    ),
                })?
        };
        Ok((ap, an))
    }

    fn validate_xielu_config(&self, num_layers: usize) -> Result<(), K3Error> {
        let _ = xielu_params_from_raw(0.0, 0.0, self.xielu_beta, self.xielu_eps)?;
        for (label, vals) in [
            ("alpha_p_raw", self.xielu_alpha_p_raw.as_slice()),
            ("alpha_n_raw", self.xielu_alpha_n_raw.as_slice()),
        ] {
            if !vals.is_empty() && vals.len() < num_layers {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "apertus".to_owned(),
                    reason: format!(
                        "xielu.{label} length {} < num_layers {num_layers}",
                        vals.len()
                    ),
                });
            }
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "apertus".to_owned(),
                    reason: format!("non-finite entry in xielu.{label}"),
                });
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "shared prefill and decode forward path guaranteeing exact parity"
    )]
    fn execute_forward(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv_cache: &mut [f32],
        kv_geometry: Option<KvGeometry>,
        weights: &dyn ModelWeights,
        logits_len: usize,
        compute_logits: bool,
    ) -> Result<Vec<f32>, K3Error> {
        let m = tokens.len();
        let geom = self.inner.resolve_geometry(weights, logits_len)?;
        self.validate_xielu_config(geom.num_layers)?;
        if m == 0 {
            return Ok(if compute_logits {
                vec![0.0_f32; geom.hidden_dim]
            } else {
                Vec::new()
            });
        }

        let synthetic_mode = weights.tensor_count() == 0;
        let end_pos = start_pos + m;
        let mut hidden_batch = vec![0.0_f32; m * geom.hidden_dim];
        LlamaRecipe::embed_tokens(tokens, &mut hidden_batch, geom.hidden_dim, weights, false)?;

        let inv_freq = get_or_compute_inv_freq_vec(
            geom.rotary_dim,
            self.inner.rope_theta,
            self.inner.rope_scaling.as_ref(),
            end_pos,
        )?;
        let (mut small_q8, mut super_q8k) = alloc_q8_scratch(geom);
        let mut q8_scratch = DecodeQ8Scratch::new(&mut small_q8, &mut super_q8k);
        #[cfg(feature = "with-kernels")]
        let mut prequant = PreQuantizedInput::new();

        let mut bufs = ForwardScratch::new(m, geom, end_pos);
        let layer_keys = ensure_global_layer_keys(geom.num_layers);
        #[expect(clippy::cast_precision_loss, reason = "head_dim fits in f32")]
        let attn_scale = 1.0_f32 / (geom.head_d_even as f32).sqrt();
        let eps = self.inner.rms_eps.max(1.0e-7);

        for (layer, keys) in layer_keys
            .as_slice()
            .iter()
            .take(geom.num_layers)
            .enumerate()
        {
            self.inner.apply_rmsnorm_batch(
                &mut bufs.norm,
                &hidden_batch,
                &keys.attn_norm,
                None,
                geom.hidden_dim,
                m,
                weights,
            )?;

            self.project_qkv(
                keys,
                &bufs.norm,
                &mut bufs.q,
                &mut bufs.k,
                &mut bufs.v,
                geom,
                m,
                weights,
                &mut q8_scratch,
                #[cfg(feature = "with-kernels")]
                &mut prequant,
            )?;

            self.apply_layer_qk_norm(layer, &mut bufs.q, &mut bufs.k, geom, m, weights, eps)?;
            self.apply_layer_rope(&mut bufs.q, &mut bufs.k, geom, start_pos, m, &inv_freq)?;

            execute_layer_causal_gqa(
                layer,
                start_pos,
                m,
                geom,
                attn_scale,
                &bufs.q,
                &bufs.k,
                &bufs.v,
                kv_cache,
                kv_geometry,
                synthetic_mode,
                &mut bufs.attn_out,
                &mut bufs.scores,
            )?;

            self.project_o_and_add(
                keys,
                &bufs.attn_out,
                &mut bufs.proj_hidden,
                &mut hidden_batch,
                geom,
                m,
                weights,
                synthetic_mode,
                &mut q8_scratch,
                #[cfg(feature = "with-kernels")]
                &mut prequant,
            )?;

            self.inner.apply_rmsnorm_batch(
                &mut bufs.norm,
                &hidden_batch,
                &keys.ffn_norm,
                None,
                geom.hidden_dim,
                m,
                weights,
            )?;

            self.execute_layer_xielu_ffn(
                layer,
                keys,
                &bufs.norm,
                &mut bufs.up,
                &mut bufs.gate,
                &mut bufs.proj_hidden,
                &mut hidden_batch,
                geom,
                m,
                weights,
                synthetic_mode,
                &mut q8_scratch,
                #[cfg(feature = "with-kernels")]
                &mut prequant,
            )?;
        }

        if !compute_logits {
            return Ok(Vec::new());
        }
        let last_in = &hidden_batch[(m - 1) * geom.hidden_dim..m * geom.hidden_dim];
        let mut final_hidden = vec![0.0_f32; geom.hidden_dim];
        self.inner.apply_rmsnorm_batch(
            &mut final_hidden,
            last_in,
            "output_norm.weight",
            None,
            geom.hidden_dim,
            1,
            weights,
        )?;
        Ok(final_hidden)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "projects Q, K, and V with optional biases and repack bypass"
    )]
    fn project_qkv(
        &self,
        keys: &crate::decode_gemv::LayerTensorKeys,
        norm: &[f32],
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
        geom: EffectiveGeometry,
        m: usize,
        weights: &dyn ModelWeights,
        q8_scratch: &mut DecodeQ8Scratch<'_>,
        #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
    ) -> Result<(), K3Error> {
        #[cfg(feature = "with-kernels")]
        prequant.begin_batch(m, geom.hidden_dim);
        for (out, name, bias, rows) in [
            (q_out, &keys.attn_q, &keys.attn_q_bias, geom.total_q),
            (k_out, &keys.attn_k, &keys.attn_k_bias, geom.total_kv),
            (v_out, &keys.attn_v, &keys.attn_v_bias, geom.total_kv),
        ] {
            self.project_matrix(
                out,
                name,
                norm,
                rows,
                geom.hidden_dim,
                m,
                weights,
                q8_scratch,
                #[cfg(feature = "with-kernels")]
                prequant,
                1.0,
            )?;
            add_optional_bias(out, bias, None, None, rows, m, weights)?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "applies per-head QK-RMSNorm using layer q_norm and k_norm vectors"
    )]
    fn apply_layer_qk_norm(
        &self,
        layer: usize,
        q_batch: &mut [f32],
        k_batch: &mut [f32],
        geom: EffectiveGeometry,
        m: usize,
        weights: &dyn ModelWeights,
        eps: f32,
    ) -> Result<(), K3Error> {
        let _ = self;
        let q_name = format!("blk.{layer}.attn_q_norm.weight");
        let k_name = format!("blk.{layer}.attn_k_norm.weight");
        if weights.tensor_count() == 0 {
            if weights.contains_tensor(&q_name) {
                let qt = weights.tensor(&q_name)?;
                let qw = get_or_decode_1d_f32(&qt, geom.head_d_even, true)?;
                for tok in 0..m {
                    apply_qk_head_rmsnorm(
                        &mut q_batch[tok * geom.total_q..(tok + 1) * geom.total_q],
                        geom.head_d_even,
                        qw.as_slice(),
                        eps,
                    )?;
                }
            }
            if weights.contains_tensor(&k_name) {
                let kt = weights.tensor(&k_name)?;
                let kw = get_or_decode_1d_f32(&kt, geom.head_d_even, true)?;
                for tok in 0..m {
                    apply_qk_head_rmsnorm(
                        &mut k_batch[tok * geom.total_kv..(tok + 1) * geom.total_kv],
                        geom.head_d_even,
                        kw.as_slice(),
                        eps,
                    )?;
                }
            }
            return Ok(());
        }

        let qt = weights.tensor(&q_name)?;
        let kt = weights.tensor(&k_name)?;
        let qw = get_or_decode_1d_f32(&qt, geom.head_d_even, true)?;
        let kw = get_or_decode_1d_f32(&kt, geom.head_d_even, true)?;
        for tok in 0..m {
            apply_qk_head_rmsnorm(
                &mut q_batch[tok * geom.total_q..(tok + 1) * geom.total_q],
                geom.head_d_even,
                qw.as_slice(),
                eps,
            )?;
            apply_qk_head_rmsnorm(
                &mut k_batch[tok * geom.total_kv..(tok + 1) * geom.total_kv],
                geom.head_d_even,
                kw.as_slice(),
                eps,
            )?;
        }
        Ok(())
    }

    fn apply_layer_rope(
        &self,
        q_batch: &mut [f32],
        k_batch: &mut [f32],
        geom: EffectiveGeometry,
        start_pos: usize,
        m: usize,
        inv_freq: &[f32],
    ) -> Result<(), K3Error> {
        for tok in 0..m {
            let pos = start_pos + tok;
            apply_rope_compat(
                &mut q_batch[tok * geom.total_q..(tok + 1) * geom.total_q],
                geom.head_d_even,
                geom.rotary_dim,
                self.inner.rope_type,
                pos,
                inv_freq,
            )?;
            apply_rope_compat(
                &mut k_batch[tok * geom.total_kv..(tok + 1) * geom.total_kv],
                geom.head_d_even,
                geom.rotary_dim,
                self.inner.rope_type,
                pos,
                inv_freq,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "projects attention output with optional bias and adds residual"
    )]
    fn project_o_and_add(
        &self,
        keys: &crate::decode_gemv::LayerTensorKeys,
        attn_out: &[f32],
        proj_hidden: &mut [f32],
        hidden_batch: &mut [f32],
        geom: EffectiveGeometry,
        m: usize,
        weights: &dyn ModelWeights,
        synthetic_mode: bool,
        q8_scratch: &mut DecodeQ8Scratch<'_>,
        #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
    ) -> Result<(), K3Error> {
        if weights.contains_tensor(&keys.attn_output) || !synthetic_mode {
            #[cfg(feature = "with-kernels")]
            prequant.begin_batch(m, geom.total_q);
            self.project_matrix(
                proj_hidden,
                &keys.attn_output,
                attn_out,
                geom.hidden_dim,
                geom.total_q,
                m,
                weights,
                q8_scratch,
                #[cfg(feature = "with-kernels")]
                prequant,
                0.0,
            )?;
            add_optional_bias(
                proj_hidden,
                &keys.attn_output_bias,
                None,
                None,
                geom.hidden_dim,
                m,
                weights,
            )?;
            for (h, &p) in hidden_batch.iter_mut().zip(&*proj_hidden) {
                *h += p;
            }
        } else {
            for tok in 0..m {
                let h_row = &mut hidden_batch[tok * geom.hidden_dim..(tok + 1) * geom.hidden_dim];
                let a_row = &attn_out[tok * geom.total_q..(tok + 1) * geom.total_q];
                for (i, h) in h_row.iter_mut().enumerate() {
                    *h += a_row[i % geom.total_q] * 0.05;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "two-matrix Apertus xIELU FFN with optional ffn_gate multiplication"
    )]
    fn execute_layer_xielu_ffn(
        &self,
        layer: usize,
        keys: &crate::decode_gemv::LayerTensorKeys,
        norm: &[f32],
        up_buf: &mut [f32],
        gate_buf: &mut [f32],
        proj_hidden: &mut [f32],
        hidden_batch: &mut [f32],
        geom: EffectiveGeometry,
        m: usize,
        weights: &dyn ModelWeights,
        synthetic_mode: bool,
        q8_scratch: &mut DecodeQ8Scratch<'_>,
        #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
    ) -> Result<(), K3Error> {
        #[cfg(feature = "with-kernels")]
        prequant.begin_batch(m, geom.hidden_dim);
        self.project_matrix(
            up_buf,
            &keys.ffn_up,
            norm,
            geom.ffn_dim,
            geom.hidden_dim,
            m,
            weights,
            q8_scratch,
            #[cfg(feature = "with-kernels")]
            prequant,
            0.5,
        )?;
        let (pos_raw, neg_raw) = self.layer_xielu_raw(layer)?;
        xielu_inplace(up_buf, pos_raw, neg_raw, self.xielu_beta, self.xielu_eps)?;

        if weights.contains_tensor(&keys.ffn_gate) {
            self.project_matrix(
                gate_buf,
                &keys.ffn_gate,
                norm,
                geom.ffn_dim,
                geom.hidden_dim,
                m,
                weights,
                q8_scratch,
                #[cfg(feature = "with-kernels")]
                prequant,
                1.0,
            )?;
            for (u, &g) in up_buf.iter_mut().zip(&*gate_buf) {
                *u *= g;
            }
        }

        if weights.contains_tensor(&keys.ffn_down) || !synthetic_mode {
            #[cfg(feature = "with-kernels")]
            prequant.begin_batch(m, geom.ffn_dim);
            self.project_matrix(
                proj_hidden,
                &keys.ffn_down,
                up_buf,
                geom.hidden_dim,
                geom.ffn_dim,
                m,
                weights,
                q8_scratch,
                #[cfg(feature = "with-kernels")]
                prequant,
                0.0,
            )?;
            for (h, &p) in hidden_batch.iter_mut().zip(&*proj_hidden) {
                *h += p;
            }
        } else {
            for tok in 0..m {
                let h_row = &mut hidden_batch[tok * geom.hidden_dim..(tok + 1) * geom.hidden_dim];
                let f_row = &up_buf[tok * geom.ffn_dim..(tok + 1) * geom.ffn_dim];
                for (i, h) in h_row.iter_mut().enumerate() {
                    *h += f_row[i % geom.ffn_dim] * 0.01;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches zero-copy streaming bypass for oversized/70B checkpoints or direct projection"
    )]
    fn project_matrix(
        &self,
        out: &mut [f32],
        tensor_name: &str,
        input: &[f32],
        expected_rows: usize,
        expected_cols: usize,
        m: usize,
        weights: &dyn ModelWeights,
        q8_scratch: &mut DecodeQ8Scratch<'_>,
        #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
        synth_scale: f32,
    ) -> Result<(), K3Error> {
        if weights.tensor_count() == 0 && !weights.contains_tensor(tensor_name) {
            fill_synthetic_proj(out, input, expected_rows, expected_cols, m, synth_scale);
            return Ok(());
        }
        let tensor = weights.tensor(tensor_name)?;
        let (rows, cols) = resolve_2d_dims(&tensor, expected_cols)?;
        if rows != expected_rows {
            return Err(K3Error::TensorBoundsError {
                tensor_name: tensor_name.to_owned(),
                offset: tensor.offset(),
                byte_len: tensor.byte_len(),
                buffer_len: tensor.as_bytes().len(),
                reason: format!("{tensor_name} rows {rows} != expected {expected_rows}"),
            });
        }
        if self.should_bypass_repack(tensor.quant(), rows, cols) {
            if matches!(
                tensor.quant(),
                QuantType::F32 | QuantType::F16 | QuantType::BF16
            ) {
                project_streaming_dense(
                    out,
                    input,
                    tensor.as_bytes(),
                    tensor.quant(),
                    m,
                    rows,
                    cols,
                    !cfg!(miri),
                );
                return Ok(());
            }
            for tok in 0..m {
                q8_scratch.invalidate();
                gemv_decode_projection(
                    &mut out[tok * rows..(tok + 1) * rows],
                    &tensor,
                    &input[tok * cols..(tok + 1) * cols],
                    q8_scratch,
                )?;
            }
            return Ok(());
        }
        project_batch_direct(
            out,
            tensor_name,
            input,
            q8_scratch,
            #[cfg(feature = "with-kernels")]
            prequant,
            expected_rows,
            expected_cols,
            m,
            weights,
            synth_scale,
        )
    }

    fn project_lm_head(
        &self,
        ctx: &mut ExecutionContext<'_>,
        hidden: &[f32],
        weights: &dyn ModelWeights,
        synthetic_decode_tok: Option<u32>,
    ) -> Result<(), K3Error> {
        let lm_name = if weights.contains_tensor("output.weight") {
            Some("output.weight")
        } else if weights.contains_tensor("token_embd.weight") {
            Some("token_embd.weight")
        } else {
            None
        };
        if let Some(name) = lm_name {
            let t = weights.tensor(name)?;
            let (rows, cols) = resolve_2d_dims(&t, hidden.len())?;
            if self.should_bypass_repack(t.quant(), rows, cols) {
                if matches!(t.quant(), QuantType::F32 | QuantType::F16 | QuantType::BF16) {
                    project_streaming_dense(
                        ctx.logits_mut(),
                        hidden,
                        t.as_bytes(),
                        t.quant(),
                        1,
                        rows,
                        cols,
                        !cfg!(miri),
                    );
                    return Ok(());
                }
                let mut small = vec![BlockQ8_0::ZERO; cols / 32];
                let mut sup = vec![BlockQ8K::ZERO; cols / 256];
                let mut scratch = DecodeQ8Scratch::new(&mut small, &mut sup);
                return gemv_decode_projection(ctx.logits_mut(), &t, hidden, &mut scratch);
            }
        }
        LlamaRecipe::project_logits(ctx, hidden, weights, synthetic_decode_tok, None)
    }
}

impl ArchRecipe for ApertusRecipe {
    fn architecture_id(&self) -> &'static str {
        "apertus"
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        self.inner.target_layouts()
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        self.inner.supports_quant(quant)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "validates Apertus architecture, xIELU metadata, QK-norm, and optional ffn_gate"
    )]
    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let arch = metadata.architecture();
        if arch != "apertus" {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("ApertusRecipe supports 'apertus', got '{arch}'"),
            });
        }
        if self.inner.n_heads_kv == 0
            || self.inner.n_heads_q < self.inner.n_heads_kv
            || self.inner.n_heads_q % self.inner.n_heads_kv != 0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "invalid GQA head counts: n_heads_q={} must be divisible by non-zero n_heads_kv={}",
                    self.inner.n_heads_q, self.inner.n_heads_kv
                ),
            });
        }
        self.validate_xielu_config(self.inner.num_layers)?;

        for desc in metadata.tensors() {
            if !self.supports_quant(desc.quant()) {
                return Err(K3Error::unsupported_tensor_quant(
                    arch,
                    desc.name(),
                    desc.quant(),
                ));
            }
            if weights.tensor_count() > 0
                && let Ok(view) = weights.tensor(desc.name())
                && !self.supports_quant(view.quant())
            {
                return Err(K3Error::unsupported_tensor_quant(
                    arch,
                    view.name(),
                    view.quant(),
                ));
            }
        }
        if weights.tensor_count() == 0 {
            let hd = self.inner.head_dim.max(2);
            let hd_even = if hd % 2 == 0 { hd } else { hd - 1 };
            let _ = self.inner.resolve_rotary_dim(hd_even)?;
            return Ok(());
        }

        let geom = self.inner.resolve_geometry(weights, 0)?;
        self.validate_xielu_config(geom.num_layers)?;
        let check_quant = |name: &str| -> Result<(), K3Error> {
            let v = weights.tensor(name)?;
            if !self.supports_quant(v.quant()) {
                return Err(K3Error::unsupported_tensor_quant(arch, name, v.quant()));
            }
            Ok(())
        };
        let check_2d = |name: &str, exp_rows: usize, exp_cols: usize| -> Result<(), K3Error> {
            let v = weights.tensor(name)?;
            if !self.supports_quant(v.quant()) {
                return Err(K3Error::unsupported_tensor_quant(arch, name, v.quant()));
            }
            let (rows, _) = resolve_2d_dims(&v, exp_cols)?;
            if rows != exp_rows {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: v.offset(),
                    byte_len: v.byte_len(),
                    buffer_len: v.as_bytes().len(),
                    reason: format!("{name} rows {rows} != expected {exp_rows}"),
                });
            }
            Ok(())
        };
        let check_1d = |name: &str, exp_len: usize| -> Result<(), K3Error> {
            let v = weights.tensor(name)?;
            if !self.supports_quant(v.quant()) {
                return Err(K3Error::unsupported_tensor_quant(arch, name, v.quant()));
            }
            if v.num_elements() != exp_len {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: v.offset(),
                    byte_len: v.byte_len(),
                    buffer_len: v.as_bytes().len(),
                    reason: format!("{name} len {} != expected {exp_len}", v.num_elements()),
                });
            }
            Ok(())
        };

        check_quant("token_embd.weight")?;
        check_1d("output_norm.weight", geom.hidden_dim)?;
        if weights.contains_tensor("output.weight") {
            check_quant("output.weight")?;
        }
        let layer_keys = ensure_global_layer_keys(geom.num_layers);
        for (layer, keys) in layer_keys
            .as_slice()
            .iter()
            .take(geom.num_layers)
            .enumerate()
        {
            check_1d(&keys.attn_norm, geom.hidden_dim)?;
            check_2d(&keys.attn_q, geom.total_q, geom.hidden_dim)?;
            check_2d(&keys.attn_k, geom.total_kv, geom.hidden_dim)?;
            check_2d(&keys.attn_v, geom.total_kv, geom.hidden_dim)?;
            check_1d(&format!("blk.{layer}.attn_q_norm.weight"), geom.head_d_even)?;
            check_1d(&format!("blk.{layer}.attn_k_norm.weight"), geom.head_d_even)?;
            check_2d(&keys.attn_output, geom.hidden_dim, geom.total_q)?;
            check_1d(&keys.ffn_norm, geom.hidden_dim)?;
            check_2d(&keys.ffn_up, geom.ffn_dim, geom.hidden_dim)?;
            check_2d(&keys.ffn_down, geom.hidden_dim, geom.ffn_dim)?;
            if weights.contains_tensor(&keys.ffn_gate) {
                check_2d(&keys.ffn_gate, geom.ffn_dim, geom.hidden_dim)?;
            }
            for opt_bias in [
                &keys.attn_q_bias,
                &keys.attn_k_bias,
                &keys.attn_v_bias,
                &keys.attn_output_bias,
            ] {
                if weights.contains_tensor(opt_bias) {
                    check_quant(opt_bias)?;
                }
            }
        }
        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let tokens = ctx.prompt_tokens();
        let prompt_len = tokens.len();
        let start_pos = ctx.start_position();
        let end_pos = start_pos
            .checked_add(prompt_len)
            .ok_or(K3Error::ContextLengthExceeded {
                requested_tokens: usize::MAX,
                max_context_tokens: ctx.n_ctx(),
            })?;
        if end_pos > ctx.n_ctx() {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: ctx.n_ctx(),
            });
        }
        let compute_logits = ctx.compute_logits();
        let logits_len = if compute_logits {
            ctx.logits().len()
        } else {
            0
        };
        let kv_geometry = ctx.kv_geometry();
        let last_hidden = self.execute_forward(
            tokens,
            start_pos,
            ctx.kv_cache_mut(),
            kv_geometry,
            weights,
            logits_len,
            compute_logits,
        )?;
        ctx.advance_position(prompt_len)?;
        if compute_logits {
            self.project_lm_head(ctx, &last_hidden, weights, None)?;
        }
        Ok(())
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let token = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "apertus".to_owned(),
                reason: "decode_step called without a staged decode token".to_owned(),
            })?;
        let pos = ctx.position();
        let end_pos = pos.saturating_add(1);
        if end_pos > ctx.n_ctx() {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: ctx.n_ctx(),
            });
        }
        let logits_len = ctx.logits().len();
        let kv_geometry = ctx.kv_geometry();
        let last_hidden = self.execute_forward(
            &[token],
            pos,
            ctx.kv_cache_mut(),
            kv_geometry,
            weights,
            logits_len,
            true,
        )?;
        ctx.advance_position(1)?;
        if logits_len > 0 {
            self.project_lm_head(ctx, &last_hidden, weights, Some(token))?;
        } else if weights.tensor_count() > 0
            && !weights.contains_tensor("output.weight")
            && !weights.contains_tensor("token_embd.weight")
        {
            return Err(missing_tensor_err("output.weight"));
        }
        Ok(())
    }
}

struct ForwardScratch {
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_hidden: Vec<f32>,
    up: Vec<f32>,
    gate: Vec<f32>,
    scores: Vec<f32>,
}

impl ForwardScratch {
    fn new(m: usize, geom: EffectiveGeometry, end_pos: usize) -> Self {
        Self {
            norm: vec![0.0_f32; m * geom.hidden_dim],
            q: vec![0.0_f32; m * geom.total_q],
            k: vec![0.0_f32; m * geom.total_kv],
            v: vec![0.0_f32; m * geom.total_kv],
            attn_out: vec![0.0_f32; m * geom.total_q],
            proj_hidden: vec![0.0_f32; m * geom.hidden_dim],
            up: vec![0.0_f32; m * geom.ffn_dim],
            gate: vec![0.0_f32; m * geom.ffn_dim],
            scores: vec![0.0_f32; end_pos],
        }
    }
}

fn alloc_q8_scratch(geom: EffectiveGeometry) -> (Vec<BlockQ8_0>, Vec<BlockQ8K>) {
    let small_cols = [geom.hidden_dim, geom.total_q, geom.ffn_dim]
        .into_iter()
        .filter(|&c| c % 32 == 0)
        .max()
        .unwrap_or(0);
    let super_cols = [geom.hidden_dim, geom.total_q, geom.ffn_dim]
        .into_iter()
        .filter(|&c| c % 256 == 0)
        .max()
        .unwrap_or(0);
    (
        vec![BlockQ8_0::ZERO; small_cols / 32],
        vec![BlockQ8K::ZERO; super_cols / 256],
    )
}

fn parse_gguf_rope_type(gguf: &GgufFile<'_>, default: RopeType) -> Result<RopeType, K3Error> {
    let Some(val) = gguf.metadata_value("apertus.rope.type") else {
        return Ok(default);
    };
    let s = val.as_str().ok_or_else(|| K3Error::CapabilityMismatch {
        architecture: "apertus".to_owned(),
        reason: "expected string for 'apertus.rope.type'".to_owned(),
    })?;
    match s {
        "neox" | "NeoX" => Ok(RopeType::NeoX),
        "norm" | "Norm" => Ok(RopeType::Norm),
        other => Err(K3Error::CapabilityMismatch {
            architecture: "apertus".to_owned(),
            reason: format!("unsupported apertus.rope.type '{other}'"),
        }),
    }
}

fn read_gguf_finite_f32(gguf: &GgufFile<'_>, keys: &[&str], default: f32) -> Result<f32, K3Error> {
    for &key in keys {
        if let Some(val) = gguf.metadata_value(key) {
            let num = val.as_f32().ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "apertus".to_owned(),
                reason: format!("expected numeric GGUF value for '{key}'"),
            })?;
            if !num.is_finite() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "apertus".to_owned(),
                    reason: format!("non-finite GGUF value for '{key}': {num}"),
                });
            }
            return Ok(num);
        }
    }
    Ok(default)
}

fn read_gguf_signed_f32_array(
    gguf: &GgufFile<'_>,
    keys: &[&str],
    num_layers: usize,
) -> Result<Vec<f32>, K3Error> {
    for &key in keys {
        if let Some(val) = gguf.metadata_value(key) {
            let GgufValue::Array(arr) = val else {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "apertus".to_owned(),
                    reason: format!("expected array for GGUF key '{key}'"),
                });
            };
            let out = decode_signed_f32_gguf_array(arr, key)?;
            if out.len() != num_layers || out.iter().any(|v| !v.is_finite()) {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "apertus".to_owned(),
                    reason: format!(
                        "GGUF key '{key}' expected {num_layers} finite values, got len {}",
                        out.len()
                    ),
                });
            }
            return Ok(out);
        }
    }
    Ok(vec![0.0_f32; num_layers.max(1)])
}

fn decode_signed_f32_gguf_array(arr: &GgufArray<'_>, key: &str) -> Result<Vec<f32>, K3Error> {
    match arr {
        GgufArray::Float32(v) => Ok(v.clone()),
        GgufArray::Float64(v) =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "xIELU coefficients fit in f32"
            )]
            Ok(v.iter().map(|&x| x as f32).collect())
        }
        GgufArray::Int32(v) =>
        {
            #[expect(
                clippy::cast_precision_loss,
                reason = "small integer xIELU coefficients convert to f32"
            )]
            Ok(v.iter().map(|&x| x as f32).collect())
        }
        _ => Err(K3Error::CapabilityMismatch {
            architecture: "apertus".to_owned(),
            reason: format!("expected numeric array for GGUF key '{key}'"),
        }),
    }
}

fn read_st_finite_f32(
    st: &SafeTensorsFile<'_>,
    keys: &[&str],
    default: f32,
) -> Result<f32, K3Error> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            let num = raw
                .trim()
                .parse::<f32>()
                .map_err(|err| K3Error::CapabilityMismatch {
                    architecture: "apertus".to_owned(),
                    reason: format!("invalid f32 SafeTensors metadata '{key}': {err}"),
                })?;
            if !num.is_finite() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "apertus".to_owned(),
                    reason: format!("non-finite SafeTensors metadata '{key}': {num}"),
                });
            }
            return Ok(num);
        }
    }
    Ok(default)
}

fn read_st_signed_f32_array(
    st: &SafeTensorsFile<'_>,
    keys: &[&str],
    num_layers: usize,
) -> Result<Vec<f32>, K3Error> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
            let mut out = Vec::new();
            for part in trimmed.split(',').filter(|s| !s.trim().is_empty()) {
                let val =
                    part.trim()
                        .parse::<f32>()
                        .map_err(|err| K3Error::CapabilityMismatch {
                            architecture: "apertus".to_owned(),
                            reason: format!(
                                "invalid f32 entry in SafeTensors metadata '{key}': {err}"
                            ),
                        })?;
                if !val.is_finite() {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: "apertus".to_owned(),
                        reason: format!("non-finite entry in SafeTensors metadata '{key}': {val}"),
                    });
                }
                out.push(val);
            }
            if out.len() != num_layers {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "apertus".to_owned(),
                    reason: format!(
                        "SafeTensors key '{key}' expected {num_layers} entries, got {}",
                        out.len()
                    ),
                });
            }
            return Ok(out);
        }
    }
    Ok(vec![0.0_f32; num_layers.max(1)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repack_cache::{cached_matrix_count, clear_repack_cache};
    use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

    fn fill_f32_tensor(raw: &mut [u8], offset: usize, elems: usize, seed: usize, unit: bool) {
        for i in 0..elems {
            #[expect(clippy::cast_precision_loss, reason = "small bounded test fixture")]
            let val = if unit {
                0.9_f32 + ((i % 5) as f32) * 0.05
            } else {
                (((i * 7 + seed * 11) % 17) as f32 - 8.0) * 0.04
            };
            raw[offset + i * 4..offset + (i + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    fn build_apertus_gguf(
        with_gate: bool,
        omit: Option<&str>,
        hidden: usize,
        ffn: usize,
    ) -> Vec<u8> {
        let head_dim = 8_usize;
        let n_q = 2_usize;
        let n_kv = 1_usize;
        let vocab = 12_usize;
        #[expect(clippy::cast_possible_truncation, reason = "small test dimensions")]
        let kvs = [
            ("apertus.block_count", GgufValue::Uint32(1)),
            ("apertus.embedding_length", GgufValue::Uint32(hidden as u32)),
            ("apertus.feed_forward_length", GgufValue::Uint32(ffn as u32)),
            (
                "apertus.attention.head_count",
                GgufValue::Uint32(n_q as u32),
            ),
            (
                "apertus.attention.head_count_kv",
                GgufValue::Uint32(n_kv as u32),
            ),
            (
                "apertus.attention.key_length",
                GgufValue::Uint32(head_dim as u32),
            ),
            (
                "apertus.attention.layer_norm_rms_epsilon",
                GgufValue::Float32(1.0e-5),
            ),
            ("apertus.rope.freq_base", GgufValue::Float32(10_000.0)),
            (
                "xielu.alpha_p",
                GgufValue::Array(GgufArray::Float32(vec![0.4])),
            ),
            (
                "xielu.alpha_n",
                GgufValue::Array(GgufArray::Float32(vec![-0.2])),
            ),
            ("xielu.beta", GgufValue::Float32(0.5)),
            ("xielu.eps", GgufValue::Float32(1.0e-6)),
        ];
        let emb_shape = [hidden, vocab];
        let norm_shape = [hidden];
        let qk_norm_shape = [head_dim];
        let q_shape = [hidden, n_q * head_dim];
        let kv_shape = [hidden, n_kv * head_dim];
        let o_shape = [n_q * head_dim, hidden];
        let up_shape = [hidden, ffn];
        let down_shape = [ffn, hidden];

        let mut specs: Vec<(&str, QuantType, &[usize])> = vec![
            ("token_embd.weight", QuantType::F32, &emb_shape),
            ("blk.0.attn_norm.weight", QuantType::F32, &norm_shape),
            ("blk.0.attn_q.weight", QuantType::F32, &q_shape),
            ("blk.0.attn_k.weight", QuantType::F32, &kv_shape),
            ("blk.0.attn_v.weight", QuantType::F32, &kv_shape),
            ("blk.0.attn_q_norm.weight", QuantType::F32, &qk_norm_shape),
            ("blk.0.attn_k_norm.weight", QuantType::F32, &qk_norm_shape),
            ("blk.0.attn_output.weight", QuantType::F32, &o_shape),
            ("blk.0.ffn_norm.weight", QuantType::F32, &norm_shape),
            ("blk.0.ffn_up.weight", QuantType::F32, &up_shape),
            ("blk.0.ffn_down.weight", QuantType::F32, &down_shape),
            ("output_norm.weight", QuantType::F32, &norm_shape),
            ("output.weight", QuantType::F32, &emb_shape),
        ];
        if with_gate {
            specs.push(("blk.0.ffn_gate.weight", QuantType::F32, &up_shape));
        }
        specs.retain(|(name, _, _)| Some(*name) != omit);

        let mut raw = create_synthetic_gguf_v3_with_kvs("apertus", 32, &kvs, &specs);
        let ro = GgufFile::parse(&raw).unwrap();
        let descs = ro.metadata().tensors().to_vec();
        for (idx, desc) in descs.iter().enumerate() {
            let unit = desc.name().ends_with("norm.weight");
            fill_f32_tensor(
                &mut raw,
                desc.absolute_offset(),
                desc.num_elements(),
                idx + 1,
                unit,
            );
        }
        raw
    }

    #[expect(
        clippy::too_many_lines,
        reason = "constructs complete 1-layer synthetic SafeTensors fixture"
    )]
    fn build_apertus_safetensors() -> Vec<u8> {
        let hidden = 16_usize;
        let ffn = 24_usize;
        let head_dim = 8_usize;
        let n_q = 2_usize;
        let n_kv = 1_usize;
        let vocab = 12_usize;
        let mk = |n: usize, seed: usize, unit: bool| -> Vec<u8> {
            let mut buf = vec![0_u8; n * 4];
            fill_f32_tensor(&mut buf, 0, n, seed, unit);
            buf
        };
        let b_emb = mk(vocab * hidden, 1, false);
        let b_norm = mk(hidden, 2, true);
        let b_qknorm = mk(head_dim, 3, true);
        let b_q = mk(n_q * head_dim * hidden, 4, false);
        let b_kv = mk(n_kv * head_dim * hidden, 5, false);
        let b_o = mk(hidden * n_q * head_dim, 6, false);
        let b_up = mk(ffn * hidden, 7, false);
        let b_down = mk(hidden * ffn, 8, false);
        let meta = [
            ("general.architecture", "apertus"),
            ("num_hidden_layers", "1"),
            ("hidden_size", "16"),
            ("intermediate_size", "24"),
            ("num_attention_heads", "2"),
            ("num_key_value_heads", "1"),
            ("head_dim", "8"),
            ("vocab_size", "12"),
            ("rms_norm_eps", "1e-5"),
            ("rope_theta", "10000"),
            ("xielu_alpha_p", "[0.4]"),
            ("xielu_alpha_n", "[-0.2]"),
            ("xielu_beta", "0.5"),
            ("xielu_eps", "1e-6"),
        ];
        let tensors = [
            (
                "token_embd.weight",
                QuantType::F32,
                &[vocab, hidden][..],
                b_emb.as_slice(),
            ),
            (
                "blk.0.attn_norm.weight",
                QuantType::F32,
                &[hidden],
                b_norm.as_slice(),
            ),
            (
                "blk.0.attn_q.weight",
                QuantType::F32,
                &[n_q * head_dim, hidden],
                b_q.as_slice(),
            ),
            (
                "blk.0.attn_k.weight",
                QuantType::F32,
                &[n_kv * head_dim, hidden],
                b_kv.as_slice(),
            ),
            (
                "blk.0.attn_v.weight",
                QuantType::F32,
                &[n_kv * head_dim, hidden],
                b_kv.as_slice(),
            ),
            (
                "blk.0.attn_q_norm.weight",
                QuantType::F32,
                &[head_dim],
                b_qknorm.as_slice(),
            ),
            (
                "blk.0.attn_k_norm.weight",
                QuantType::F32,
                &[head_dim],
                b_qknorm.as_slice(),
            ),
            (
                "blk.0.attn_output.weight",
                QuantType::F32,
                &[hidden, n_q * head_dim],
                b_o.as_slice(),
            ),
            (
                "blk.0.ffn_norm.weight",
                QuantType::F32,
                &[hidden],
                b_norm.as_slice(),
            ),
            (
                "blk.0.ffn_up.weight",
                QuantType::F32,
                &[ffn, hidden],
                b_up.as_slice(),
            ),
            (
                "blk.0.ffn_down.weight",
                QuantType::F32,
                &[hidden, ffn],
                b_down.as_slice(),
            ),
            (
                "output_norm.weight",
                QuantType::F32,
                &[hidden],
                b_norm.as_slice(),
            ),
            (
                "output.weight",
                QuantType::F32,
                &[vocab, hidden],
                b_emb.as_slice(),
            ),
        ];
        jero_core::safetensors::test_helpers::create_synthetic_safetensors(&meta, &tensors)
    }

    #[test]
    fn test_xielu_piecewise_math_and_non_finite_rejection() {
        let (pos_raw, neg_raw) = (0.4_f32, -0.2_f32);
        let beta = XIELU_DEFAULT_BETA;
        let eps = XIELU_DEFAULT_EPS;
        let (ap, an) = xielu_params_from_raw(pos_raw, neg_raw, beta, eps).unwrap();
        assert!((ap - (1.0_f32 + pos_raw.exp()).ln()).abs() < 1.0e-6);
        assert!((an - (beta + (1.0_f32 + neg_raw.exp()).ln())).abs() < 1.0e-6);

        let inputs = [-100.0_f32, -1.5, -1.0e-5, 0.0, 1.0e-4, 2.0];
        let mut out = [0.0_f32; 6];
        xielu_f32(&mut out, &inputs, pos_raw, neg_raw, beta, eps).unwrap();
        for (&x, &y) in inputs.iter().zip(&out) {
            let expected = if x > 0.0 {
                x * (ap * x + beta)
            } else {
                let c = x.min(eps);
                an * (c.exp() - 1.0) - an * x + beta * x
            };
            assert!(
                (y - expected).abs() < 1.0e-4,
                "x={x}: got {y}, expected {expected}"
            );
        }
        assert_eq!(out[3], 0.0);

        let mut inplace = inputs;
        xielu_inplace(&mut inplace, pos_raw, neg_raw, beta, eps).unwrap();
        for (&a, &b) in inplace.iter().zip(&out) {
            assert!(
                (a - b).abs() <= 1.0e-4 * b.abs().max(1.0e-4),
                "inplace mismatch: {a} vs {b}"
            );
        }

        // NaN, Inf, negative eps, and quadratic/linear overflow fail closed atomically.
        let mut sentinel = [1.0_f32, f32::NAN];
        assert!(xielu_inplace(&mut sentinel, pos_raw, neg_raw, beta, eps).is_err());
        assert_eq!(sentinel[0], 1.0);
        assert!(xielu_f32(&mut out[..1], &[f32::INFINITY], pos_raw, neg_raw, beta, eps).is_err());
        assert!(xielu_f32(&mut out[..1], &[1.0e20], pos_raw, neg_raw, beta, eps).is_err());
        assert!(xielu_f32(&mut out[..1], &[-f32::MAX], pos_raw, neg_raw, beta, eps).is_err());
        assert!(xielu_f32(&mut out[..1], &[0.0], f32::NAN, neg_raw, beta, eps).is_err());
        assert!(xielu_f32(&mut out[..1], &[0.0], pos_raw, neg_raw, beta, -1.0e-6).is_err());
    }

    #[test]
    fn test_apertus_presets_and_70b_repack_bypass() {
        clear_repack_cache();
        let r8 = ApertusRecipe::new();
        assert_eq!(r8.architecture_id(), "apertus");
        assert_eq!(r8.inner.num_layers, 32);
        assert_eq!(r8.inner.hidden_dim, 4096);
        assert!(!r8.should_bypass_repack(QuantType::F32, 16, 16));
        assert!(r8.should_bypass_repack(QuantType::BF16, 131_072, 4096));

        let r70 = ApertusRecipe::new_70b();
        assert_eq!(r70.inner.num_layers, 80);
        assert_eq!(r70.inner.hidden_dim, 8192);
        assert!(r70.should_bypass_repack(QuantType::F32, 16, 16));
        assert!(r70.should_bypass_repack(QuantType::Q4_0, 16, 32));

        let raw = build_apertus_gguf(false, None, 16, 24);
        let gguf = GgufFile::parse(&raw).unwrap();
        let mut r70_compact = ApertusRecipe::from_gguf(&gguf)
            .unwrap()
            .with_stream_oversized_zero_copy(true);
        r70_compact.inner.rope_type = RopeType::NeoX;
        let before = cached_matrix_count();
        let mut logits = vec![0.0_f32; 12];
        let mut kv = vec![0.0_f32; 8 * 2 * 8];
        let mut ctx = ExecutionContext::new(&[1, 2], 8, &mut logits, &mut kv).unwrap();
        r70_compact.prefill_step(&mut ctx, &gguf).unwrap();
        ctx.prepare_decode(3).unwrap();
        r70_compact.decode_step(&mut ctx, &gguf).unwrap();
        assert_eq!(cached_matrix_count(), before);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_apertus_gguf_safetensors_hydration_parity_and_validation() {
        let raw_gguf = build_apertus_gguf(false, None, 16, 24);
        let gguf = GgufFile::parse(&raw_gguf).unwrap();
        let recipe = ApertusRecipe::from_gguf(&gguf).unwrap();
        assert_eq!(recipe.architecture_id(), "apertus");
        assert_eq!(recipe.xielu_alpha_p_raw, vec![0.4]);
        assert_eq!(recipe.xielu_alpha_n_raw, vec![-0.2]);
        recipe.validate_model(gguf.metadata(), &gguf).unwrap();

        let kv_geom = KvGeometry::new(1, 1, 8, 8, None).unwrap();
        let kv_len = kv_geom.required_f32_len().unwrap();
        let mut logits_a = vec![0.0_f32; 12];
        let mut kv_a = vec![0.0_f32; kv_len];
        let mut ctx_a = ExecutionContext::new(&[1, 3, 5], 8, &mut logits_a, &mut kv_a)
            .unwrap()
            .with_kv_geometry(kv_geom)
            .unwrap();
        recipe.prefill_step(&mut ctx_a, &gguf).unwrap();

        let mut logits_b = vec![0.0_f32; 12];
        let mut kv_b = vec![0.0_f32; kv_len];
        let mut ctx_b = ExecutionContext::new(&[1], 8, &mut logits_b, &mut kv_b)
            .unwrap()
            .with_kv_geometry(kv_geom)
            .unwrap();
        recipe.prefill_step(&mut ctx_b, &gguf).unwrap();
        for &tok in &[3_u32, 5] {
            ctx_b.prepare_decode(tok).unwrap();
            recipe.decode_step(&mut ctx_b, &gguf).unwrap();
        }
        for (&a, &b) in logits_a.iter().zip(&logits_b) {
            assert!(a.is_finite() && (a - b).abs() < 1.0e-5, "{a} vs {b}");
        }

        // Optional ffn_gate path works when present.
        let raw_gate = build_apertus_gguf(true, None, 16, 24);
        let gguf_gate = GgufFile::parse(&raw_gate).unwrap();
        let r_gate = ApertusRecipe::from_gguf(&gguf_gate).unwrap();
        r_gate
            .validate_model(gguf_gate.metadata(), &gguf_gate)
            .unwrap();
        let mut lg = vec![0.0_f32; 12];
        let mut kg = vec![0.0_f32; kv_len];
        let mut cg = ExecutionContext::new(&[1, 2], 8, &mut lg, &mut kg).unwrap();
        r_gate.prefill_step(&mut cg, &gguf_gate).unwrap();
        assert!(lg.iter().all(|v| v.is_finite()));

        // Missing required QK-norm fails closed.
        let raw_missing_qnorm = build_apertus_gguf(false, Some("blk.0.attn_q_norm.weight"), 16, 24);
        let gguf_missing = GgufFile::parse(&raw_missing_qnorm).unwrap();
        assert!(
            recipe
                .validate_model(gguf_missing.metadata(), &gguf_missing)
                .is_err()
        );

        // SafeTensors hydration and forward smoke.
        let raw_st = build_apertus_safetensors();
        let st = SafeTensorsFile::from_bytes(&raw_st).unwrap();
        let r_st = ApertusRecipe::from_safetensors(&st).unwrap();
        assert_eq!(r_st.xielu_alpha_p_raw, vec![0.4]);
        assert_eq!(r_st.xielu_alpha_n_raw, vec![-0.2]);
        r_st.validate_model(st.metadata(), &st).unwrap();
        let mut lst = vec![0.0_f32; 12];
        let mut kst = vec![0.0_f32; kv_len];
        let mut cst = ExecutionContext::new(&[1, 3], 8, &mut lst, &mut kst).unwrap();
        r_st.prefill_step(&mut cst, &st).unwrap();
        assert!(lst.iter().all(|v| v.is_finite()));

        // Mismatched architecture fails closed.
        let wrong_raw = create_synthetic_gguf_v3_with_kvs("llama", 32, &[], &[]);
        let wrong_gguf = GgufFile::parse(&wrong_raw).unwrap();
        assert!(matches!(
            ApertusRecipe::from_gguf(&wrong_gguf),
            Err(K3Error::CapabilityMismatch { .. })
        ));
    }

    #[test]
    fn test_apertus_bad_ffn_gate_shape_fails_closed() {
        let hidden = 16_usize;
        let ffn = 24_usize;
        let head_dim = 8_usize;
        let vocab = 12_usize;
        let kvs = [
            ("apertus.block_count", GgufValue::Uint32(1)),
            ("apertus.embedding_length", GgufValue::Uint32(16)),
            ("apertus.feed_forward_length", GgufValue::Uint32(24)),
            ("apertus.attention.head_count", GgufValue::Uint32(2)),
            ("apertus.attention.head_count_kv", GgufValue::Uint32(1)),
            ("apertus.attention.key_length", GgufValue::Uint32(8)),
        ];
        let specs: [(&str, QuantType, &[usize]); 14] = [
            ("token_embd.weight", QuantType::F32, &[hidden, vocab]),
            ("blk.0.attn_norm.weight", QuantType::F32, &[hidden]),
            (
                "blk.0.attn_q.weight",
                QuantType::F32,
                &[hidden, 2 * head_dim],
            ),
            ("blk.0.attn_k.weight", QuantType::F32, &[hidden, head_dim]),
            ("blk.0.attn_v.weight", QuantType::F32, &[hidden, head_dim]),
            ("blk.0.attn_q_norm.weight", QuantType::F32, &[head_dim]),
            ("blk.0.attn_k_norm.weight", QuantType::F32, &[head_dim]),
            (
                "blk.0.attn_output.weight",
                QuantType::F32,
                &[2 * head_dim, hidden],
            ),
            ("blk.0.ffn_norm.weight", QuantType::F32, &[hidden]),
            ("blk.0.ffn_up.weight", QuantType::F32, &[hidden, ffn]),
            ("blk.0.ffn_gate.weight", QuantType::F32, &[hidden, 12]),
            ("blk.0.ffn_down.weight", QuantType::F32, &[ffn, hidden]),
            ("output_norm.weight", QuantType::F32, &[hidden]),
            ("output.weight", QuantType::F32, &[hidden, vocab]),
        ];
        let raw = create_synthetic_gguf_v3_with_kvs("apertus", 32, &kvs, &specs);
        let gguf = GgufFile::parse(&raw).unwrap();
        let recipe = ApertusRecipe::from_gguf(&gguf).unwrap();
        assert!(matches!(
            recipe.validate_model(gguf.metadata(), &gguf),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }
}
