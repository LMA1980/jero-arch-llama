//! Compact causal architecture recipes reusing [`LlamaRecipe`] primitives.
//!
//! Covers:
//! - [`MellumRecipe`] (`"mellum"`) and [`LagunaRecipe`] (`"laguna"`), which stream `BF16`
//!   `ffn_down` projections directly from backing tensor bytes (bypassing eager dense `F32`
//!   repacking) and support optional per-head `QK-RMSNorm`.
//! - [`K2HorizonRecipe`] (`"k2-horizon"`), [`BeamRecipe`] (`"beam"`), [`ErgoRecipe`] (`"ergo"`),
//!   [`Bienenelfe1Recipe`] (`"bienenelfe1"`), and [`Kolibri1Recipe`] (`"kolibri1"`), causal GGUF and
//!   `SafeTensors` recipes delegating directly to [`LlamaRecipe`].

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, KvGeometry, ModelMetadata, ModelWeights,
    QuantType, SafeTensorsFile,
};
#[cfg(feature = "with-kernels")]
use jero_kernels_rvv::PreQuantizedInput;

use crate::apertus::apply_qk_head_rmsnorm;
use crate::decode_gemv::{BlockQ8_0, BlockQ8K, DecodeQ8Scratch, ensure_global_layer_keys};
use crate::recipe::{
    EffectiveGeometry, LlamaRecipe, add_optional_bias, apply_rope_compat, execute_layer_causal_gqa,
    fill_synthetic_proj, get_or_compute_inv_freq_vec, missing_tensor_err, project_batch_direct,
    swiglu_compat,
};
use crate::repack_cache::{get_or_decode_1d_f32, project_streaming_dense, resolve_2d_dims};

macro_rules! define_streaming_bf16_recipe {
    ($name:ident, $arch:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone)]
        pub struct $name {
            /// Underlying Llama-compatible geometry and `RoPE` configuration.
            pub inner: LlamaRecipe,
            /// Enables direct zero-copy `BF16` down-projection streaming (defaults to `true`).
            pub stream_bf16_down_proj: bool,
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// Creates a default recipe instance with `stream_bf16_down_proj = true`.
            #[must_use]
            pub const fn new() -> Self {
                let mut inner = LlamaRecipe::new();
                inner.architecture = $arch;
                Self {
                    inner,
                    stream_bf16_down_proj: true,
                }
            }

            /// Enables or disables direct zero-copy `BF16` `ffn_down` streaming.
            #[must_use]
            pub const fn with_stream_bf16_down_proj(mut self, enabled: bool) -> Self {
                self.stream_bf16_down_proj = enabled;
                self
            }

            /// Returns `true` when `ffn_down` bypasses eager dense `F32` repacking.
            #[must_use]
            pub const fn down_proj_bypasses_repack(&self, quant: QuantType) -> bool {
                self.stream_bf16_down_proj && matches!(quant, QuantType::BF16)
            }

            /// Hydrates from parsed [`ModelMetadata`].
            #[must_use]
            pub fn from_metadata(meta: &ModelMetadata) -> Self {
                let inner = LlamaRecipe::hydrate_from_metadata(Self::new().inner, meta);
                Self {
                    inner,
                    stream_bf16_down_proj: true,
                }
            }

            /// Hydrates from a [`GgufFile`] with exact architecture prefix matching.
            ///
            /// # Errors
            ///
            /// Returns [`K3Error::CapabilityMismatch`] if `gguf.architecture()` does not match
            /// `Self::architecture_id()` or metadata is malformed.
            pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
                let inner = LlamaRecipe::from_gguf_for_arch(gguf, $arch, Self::new().inner)?;
                Ok(Self {
                    inner,
                    stream_bf16_down_proj: true,
                })
            }

            /// Hydrates from a [`SafeTensorsFile`] with exact architecture matching.
            ///
            /// # Errors
            ///
            /// Returns [`K3Error::CapabilityMismatch`] if `st.architecture()` does not match.
            pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
                let inner = LlamaRecipe::from_safetensors_for_arch(st, $arch, Self::new().inner)?;
                Ok(Self {
                    inner,
                    stream_bf16_down_proj: true,
                })
            }
        }

        impl ArchRecipe for $name {
            fn architecture_id(&self) -> &'static str {
                $arch
            }

            fn target_layouts(&self) -> &'static [&'static str] {
                self.inner.target_layouts()
            }

            fn supports_quant(&self, quant: QuantType) -> bool {
                self.inner.supports_quant(quant)
            }

            fn validate_model(
                &self,
                metadata: &ModelMetadata,
                weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                self.inner
                    .validate_model_for_arch($arch, metadata, weights)?;
                validate_optional_qk_norms(&self.inner, $arch, weights)
            }

            fn prefill_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                run_streaming_compact_prefill(&self.inner, self.stream_bf16_down_proj, ctx, weights)
            }

            fn decode_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                run_streaming_compact_decode(
                    &self.inner,
                    $arch,
                    self.stream_bf16_down_proj,
                    ctx,
                    weights,
                )
            }
        }
    };
}

macro_rules! define_llama_compact_recipe {
    ($name:ident, $arch:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone)]
        pub struct $name {
            /// Underlying [`LlamaRecipe`] configuration reused for execution.
            pub inner: LlamaRecipe,
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// Creates a default recipe instance configured for this architecture identifier.
            #[must_use]
            pub const fn new() -> Self {
                let mut inner = LlamaRecipe::new();
                inner.architecture = $arch;
                Self { inner }
            }

            /// Hydrates from parsed [`ModelMetadata`].
            #[must_use]
            pub fn from_metadata(meta: &ModelMetadata) -> Self {
                Self {
                    inner: LlamaRecipe::hydrate_from_metadata(Self::new().inner, meta),
                }
            }

            /// Hydrates from a [`GgufFile`] matching this architecture identifier.
            ///
            /// # Errors
            ///
            /// Returns [`K3Error::CapabilityMismatch`] if `gguf.architecture()` does not match
            /// or metadata is malformed.
            pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
                Ok(Self {
                    inner: LlamaRecipe::from_gguf_for_arch(gguf, $arch, Self::new().inner)?,
                })
            }

            /// Hydrates from a [`SafeTensorsFile`] matching this architecture identifier.
            ///
            /// # Errors
            ///
            /// Returns [`K3Error::CapabilityMismatch`] if `st.architecture()` does not match.
            pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
                Ok(Self {
                    inner: LlamaRecipe::from_safetensors_for_arch(st, $arch, Self::new().inner)?,
                })
            }
        }

        impl ArchRecipe for $name {
            fn architecture_id(&self) -> &'static str {
                $arch
            }

            fn target_layouts(&self) -> &'static [&'static str] {
                self.inner.target_layouts()
            }

            fn supports_quant(&self, quant: QuantType) -> bool {
                self.inner.supports_quant(quant)
            }

            fn validate_model(
                &self,
                metadata: &ModelMetadata,
                weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                self.inner.validate_model_for_arch($arch, metadata, weights)
            }

            fn prefill_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                self.inner.prefill_step_inner(ctx, weights, None)
            }

            fn decode_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                self.inner.decode_step_inner(ctx, weights, None)
            }
        }
    };
}

define_streaming_bf16_recipe!(
    MellumRecipe,
    "mellum",
    "`JetBrains` `Mellum` recipe (`\"mellum\"`) with direct zero-copy `BF16` `ffn_down` streaming."
);
define_streaming_bf16_recipe!(
    LagunaRecipe,
    "laguna",
    "Poolside `Laguna` recipe (`\"laguna\"`) with direct zero-copy `BF16` `ffn_down` streaming."
);

define_llama_compact_recipe!(
    K2HorizonRecipe,
    "k2-horizon",
    "IFM `K2-Horizon` causal recipe (`\"k2-horizon\"`) reusing [`LlamaRecipe`]."
);
define_llama_compact_recipe!(
    BeamRecipe,
    "beam",
    "`Beam` causal recipe (`\"beam\"`) reusing [`LlamaRecipe`]."
);
define_llama_compact_recipe!(
    ErgoRecipe,
    "ergo",
    "`Ergo` causal recipe (`\"ergo\"`) reusing [`LlamaRecipe`]."
);
define_llama_compact_recipe!(
    Bienenelfe1Recipe,
    "bienenelfe1",
    "`Bienenelfe-1` causal recipe (`\"bienenelfe1\"`) reusing [`LlamaRecipe`]."
);
define_llama_compact_recipe!(
    Kolibri1Recipe,
    "kolibri1",
    "`Kolibri-1` causal recipe (`\"kolibri1\"`) reusing [`LlamaRecipe`]."
);

fn validate_optional_qk_norms(
    inner: &LlamaRecipe,
    arch: &str,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    if weights.tensor_count() == 0 {
        return Ok(());
    }
    let geom = inner.resolve_geometry(weights, 0)?;
    for layer in 0..geom.num_layers {
        for suffix in ["attn_q_norm.weight", "attn_k_norm.weight"] {
            let name = format!("blk.{layer}.{suffix}");
            if weights.contains_tensor(&name) {
                let t = weights.tensor(&name)?;
                if !inner.supports_quant(t.quant()) {
                    return Err(K3Error::unsupported_tensor_quant(arch, &name, t.quant()));
                }
                if t.num_elements() != geom.head_d_even {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: name,
                        offset: t.offset(),
                        byte_len: t.byte_len(),
                        buffer_len: t.as_bytes().len(),
                        reason: format!(
                            "QK-norm length {} != head_dim {}",
                            t.num_elements(),
                            geom.head_d_even
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

fn run_streaming_compact_prefill(
    inner: &LlamaRecipe,
    stream_bf16_down_proj: bool,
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
    let last_hidden = execute_streaming_compact_forward(
        inner,
        stream_bf16_down_proj,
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
        LlamaRecipe::project_logits(ctx, &last_hidden, weights, None, None)?;
    }
    Ok(())
}

fn run_streaming_compact_decode(
    inner: &LlamaRecipe,
    arch: &'static str,
    stream_bf16_down_proj: bool,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let token = ctx
        .decode_token()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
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
    let last_hidden = execute_streaming_compact_forward(
        inner,
        stream_bf16_down_proj,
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
        LlamaRecipe::project_logits(ctx, &last_hidden, weights, Some(token), None)?;
    } else if weights.tensor_count() > 0
        && !weights.contains_tensor("output.weight")
        && !weights.contains_tensor("token_embd.weight")
    {
        return Err(missing_tensor_err("output.weight"));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "shared streaming BF16 down-projection forward pass for Mellum and Laguna"
)]
fn execute_streaming_compact_forward(
    inner: &LlamaRecipe,
    stream_bf16_down_proj: bool,
    tokens: &[u32],
    start_pos: usize,
    kv_cache: &mut [f32],
    kv_geometry: Option<KvGeometry>,
    weights: &dyn ModelWeights,
    logits_len: usize,
    compute_logits: bool,
) -> Result<Vec<f32>, K3Error> {
    let m = tokens.len();
    let geom = inner.resolve_geometry(weights, logits_len)?;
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
        inner.rope_theta,
        inner.rope_scaling.as_ref(),
        end_pos,
    )?;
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
    let mut small_q8 = vec![BlockQ8_0::ZERO; small_cols / 32];
    let mut super_q8k = vec![BlockQ8K::ZERO; super_cols / 256];
    let mut q8_scratch = DecodeQ8Scratch::new(&mut small_q8, &mut super_q8k);
    #[cfg(feature = "with-kernels")]
    let mut prequant = PreQuantizedInput::new();

    let mut norm = vec![0.0_f32; m * geom.hidden_dim];
    let mut q = vec![0.0_f32; m * geom.total_q];
    let mut k = vec![0.0_f32; m * geom.total_kv];
    let mut v = vec![0.0_f32; m * geom.total_kv];
    let mut attn_out = vec![0.0_f32; m * geom.total_q];
    let mut proj_hidden = vec![0.0_f32; m * geom.hidden_dim];
    let mut gate = vec![0.0_f32; m * geom.ffn_dim];
    let mut up = vec![0.0_f32; m * geom.ffn_dim];
    let mut ffn_act = vec![0.0_f32; m * geom.ffn_dim];
    let mut scores = vec![0.0_f32; end_pos];

    let layer_keys = ensure_global_layer_keys(geom.num_layers);
    #[expect(clippy::cast_precision_loss, reason = "head_dim fits in f32")]
    let attn_scale = 1.0_f32 / (geom.head_d_even as f32).sqrt();
    let eps = inner.rms_eps.max(1.0e-7);

    for (layer, keys) in layer_keys
        .as_slice()
        .iter()
        .take(geom.num_layers)
        .enumerate()
    {
        inner.apply_rmsnorm_batch(
            &mut norm,
            &hidden_batch,
            &keys.attn_norm,
            None,
            geom.hidden_dim,
            m,
            weights,
        )?;
        #[cfg(feature = "with-kernels")]
        prequant.begin_batch(m, geom.hidden_dim);
        for (out, name, bias, rows) in [
            (&mut q, &keys.attn_q, &keys.attn_q_bias, geom.total_q),
            (&mut k, &keys.attn_k, &keys.attn_k_bias, geom.total_kv),
            (&mut v, &keys.attn_v, &keys.attn_v_bias, geom.total_kv),
        ] {
            project_batch_direct(
                out,
                name,
                &norm,
                &mut q8_scratch,
                #[cfg(feature = "with-kernels")]
                &mut prequant,
                rows,
                geom.hidden_dim,
                m,
                weights,
                1.0,
            )?;
            add_optional_bias(out, bias, None, None, rows, m, weights)?;
        }

        apply_optional_layer_qk_norm(layer, &mut q, &mut k, geom, m, weights, eps)?;
        for tok in 0..m {
            let pos = start_pos + tok;
            apply_rope_compat(
                &mut q[tok * geom.total_q..(tok + 1) * geom.total_q],
                geom.head_d_even,
                geom.rotary_dim,
                inner.rope_type,
                pos,
                &inv_freq,
            )?;
            apply_rope_compat(
                &mut k[tok * geom.total_kv..(tok + 1) * geom.total_kv],
                geom.head_d_even,
                geom.rotary_dim,
                inner.rope_type,
                pos,
                &inv_freq,
            )?;
        }

        execute_layer_causal_gqa(
            layer,
            start_pos,
            m,
            geom,
            attn_scale,
            &q,
            &k,
            &v,
            kv_cache,
            kv_geometry,
            synthetic_mode,
            &mut attn_out,
            &mut scores,
        )?;

        if weights.contains_tensor(&keys.attn_output) || !synthetic_mode {
            #[cfg(feature = "with-kernels")]
            prequant.begin_batch(m, geom.total_q);
            project_batch_direct(
                &mut proj_hidden,
                &keys.attn_output,
                &attn_out,
                &mut q8_scratch,
                #[cfg(feature = "with-kernels")]
                &mut prequant,
                geom.hidden_dim,
                geom.total_q,
                m,
                weights,
                0.0,
            )?;
            add_optional_bias(
                &mut proj_hidden,
                &keys.attn_output_bias,
                None,
                None,
                geom.hidden_dim,
                m,
                weights,
            )?;
            for (h, &p) in hidden_batch.iter_mut().zip(&proj_hidden) {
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

        inner.apply_rmsnorm_batch(
            &mut norm,
            &hidden_batch,
            &keys.ffn_norm,
            None,
            geom.hidden_dim,
            m,
            weights,
        )?;
        #[cfg(feature = "with-kernels")]
        prequant.begin_batch(m, geom.hidden_dim);
        project_batch_direct(
            &mut gate,
            &keys.ffn_gate,
            &norm,
            &mut q8_scratch,
            #[cfg(feature = "with-kernels")]
            &mut prequant,
            geom.ffn_dim,
            geom.hidden_dim,
            m,
            weights,
            1.0,
        )?;
        project_batch_direct(
            &mut up,
            &keys.ffn_up,
            &norm,
            &mut q8_scratch,
            #[cfg(feature = "with-kernels")]
            &mut prequant,
            geom.ffn_dim,
            geom.hidden_dim,
            m,
            weights,
            0.5,
        )?;
        swiglu_compat(&mut ffn_act, &gate, &up)?;

        project_down_proj_streaming(
            &mut proj_hidden,
            &keys.ffn_down,
            &ffn_act,
            geom,
            m,
            weights,
            stream_bf16_down_proj,
            synthetic_mode,
            &mut q8_scratch,
            #[cfg(feature = "with-kernels")]
            &mut prequant,
        )?;
        for (h, &p) in hidden_batch.iter_mut().zip(&proj_hidden) {
            *h += p;
        }
    }

    if !compute_logits {
        return Ok(Vec::new());
    }
    let last_in = &hidden_batch[(m - 1) * geom.hidden_dim..m * geom.hidden_dim];
    let mut final_hidden = vec![0.0_f32; geom.hidden_dim];
    inner.apply_rmsnorm_batch(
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

fn apply_optional_layer_qk_norm(
    layer: usize,
    q: &mut [f32],
    k: &mut [f32],
    geom: EffectiveGeometry,
    m: usize,
    weights: &dyn ModelWeights,
    eps: f32,
) -> Result<(), K3Error> {
    let q_name = format!("blk.{layer}.attn_q_norm.weight");
    let k_name = format!("blk.{layer}.attn_k_norm.weight");
    if weights.contains_tensor(&q_name) {
        let qt = weights.tensor(&q_name)?;
        let qw = get_or_decode_1d_f32(&qt, geom.head_d_even, true)?;
        for tok in 0..m {
            apply_qk_head_rmsnorm(
                &mut q[tok * geom.total_q..(tok + 1) * geom.total_q],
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
                &mut k[tok * geom.total_kv..(tok + 1) * geom.total_kv],
                geom.head_d_even,
                kw.as_slice(),
                eps,
            )?;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "bypasses RepackedWeight directly for BF16 ffn_down streaming"
)]
fn project_down_proj_streaming(
    out: &mut [f32],
    down_name: &str,
    ffn_act: &[f32],
    geom: EffectiveGeometry,
    m: usize,
    weights: &dyn ModelWeights,
    stream_bf16_down_proj: bool,
    synthetic_mode: bool,
    q8_scratch: &mut DecodeQ8Scratch<'_>,
    #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
) -> Result<(), K3Error> {
    if weights.tensor_count() == 0 && !weights.contains_tensor(down_name) {
        if synthetic_mode {
            fill_synthetic_proj(out, ffn_act, geom.hidden_dim, geom.ffn_dim, m, 0.01);
            return Ok(());
        }
        return Err(missing_tensor_err(down_name));
    }
    let tensor = weights.tensor(down_name)?;
    let (rows, cols) = resolve_2d_dims(&tensor, geom.ffn_dim)?;
    if rows != geom.hidden_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: down_name.to_owned(),
            offset: tensor.offset(),
            byte_len: tensor.byte_len(),
            buffer_len: tensor.as_bytes().len(),
            reason: format!("{down_name} rows {rows} != expected {}", geom.hidden_dim),
        });
    }
    if stream_bf16_down_proj && tensor.quant() == QuantType::BF16 {
        project_streaming_dense(
            out,
            ffn_act,
            tensor.as_bytes(),
            QuantType::BF16,
            m,
            rows,
            cols,
            !cfg!(miri),
        );
        return Ok(());
    }
    #[cfg(feature = "with-kernels")]
    prequant.begin_batch(m, geom.ffn_dim);
    project_batch_direct(
        out,
        down_name,
        ffn_act,
        q8_scratch,
        #[cfg(feature = "with-kernels")]
        prequant,
        geom.hidden_dim,
        geom.ffn_dim,
        m,
        weights,
        0.0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repack_cache::{cached_matrix_count, clear_repack_cache};
    use jero_core::GgufValue;
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

    fn f32_to_bf16_bytes(val: f32) -> [u8; 2] {
        let bits = val.to_bits();
        let rounded = (bits >> 16) as u16;
        rounded.to_le_bytes()
    }

    fn fill_tensor_bytes(
        raw: &mut [u8],
        quant: QuantType,
        offset: usize,
        elems: usize,
        seed: usize,
    ) {
        match quant {
            QuantType::F32 => {
                for i in 0..elems {
                    #[expect(clippy::cast_precision_loss, reason = "small bounded test fixture")]
                    let val = (((i * 7 + seed * 5) % 15) as f32 - 7.0) * 0.04;
                    raw[offset + i * 4..offset + (i + 1) * 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            QuantType::BF16 => {
                for i in 0..elems {
                    #[expect(clippy::cast_precision_loss, reason = "small bounded test fixture")]
                    let val = (((i * 5 + seed * 9) % 13) as f32 - 6.0) * 0.05;
                    let bytes = f32_to_bf16_bytes(val);
                    raw[offset + i * 2..offset + (i + 1) * 2].copy_from_slice(&bytes);
                }
            }
            _ => {}
        }
    }

    fn build_variant_gguf(arch: &str, bf16_down: bool) -> Vec<u8> {
        let hidden = 16_usize;
        let ffn = 24_usize;
        let head_dim = 8_usize;
        let n_q = 2_usize;
        let n_kv = 1_usize;
        let vocab = 12_usize;
        let k_blk = format!("{arch}.block_count");
        let k_emb = format!("{arch}.embedding_length");
        let k_ffn = format!("{arch}.feed_forward_length");
        let k_hq = format!("{arch}.attention.head_count");
        let k_hkv = format!("{arch}.attention.head_count_kv");
        let k_key_len = format!("{arch}.attention.key_length");
        let k_eps = format!("{arch}.attention.layer_norm_rms_epsilon");
        let k_theta = format!("{arch}.rope.freq_base");
        let kvs = [
            (k_blk.as_str(), GgufValue::Uint32(1)),
            (k_emb.as_str(), GgufValue::Uint32(16)),
            (k_ffn.as_str(), GgufValue::Uint32(24)),
            (k_hq.as_str(), GgufValue::Uint32(2)),
            (k_hkv.as_str(), GgufValue::Uint32(1)),
            (k_key_len.as_str(), GgufValue::Uint32(8)),
            (k_eps.as_str(), GgufValue::Float32(1.0e-5)),
            (k_theta.as_str(), GgufValue::Float32(10_000.0)),
        ];
        let emb_shape = [hidden, vocab];
        let norm_shape = [hidden];
        let q_shape = [hidden, n_q * head_dim];
        let kv_shape = [hidden, n_kv * head_dim];
        let o_shape = [n_q * head_dim, hidden];
        let up_shape = [hidden, ffn];
        let down_shape = [ffn, hidden];
        let down_q = if bf16_down {
            QuantType::BF16
        } else {
            QuantType::F32
        };
        let specs = [
            ("token_embd.weight", QuantType::F32, &emb_shape[..]),
            ("blk.0.attn_norm.weight", QuantType::F32, &norm_shape),
            ("blk.0.attn_q.weight", QuantType::F32, &q_shape),
            ("blk.0.attn_k.weight", QuantType::F32, &kv_shape),
            ("blk.0.attn_v.weight", QuantType::F32, &kv_shape),
            ("blk.0.attn_output.weight", QuantType::F32, &o_shape),
            ("blk.0.ffn_norm.weight", QuantType::F32, &norm_shape),
            ("blk.0.ffn_gate.weight", QuantType::F32, &up_shape),
            ("blk.0.ffn_up.weight", QuantType::F32, &up_shape),
            ("blk.0.ffn_down.weight", down_q, &down_shape),
            ("output_norm.weight", QuantType::F32, &norm_shape),
            ("output.weight", QuantType::F32, &emb_shape),
        ];
        let mut raw = create_synthetic_gguf_v3_with_kvs(arch, 32, &kvs, &specs);
        let ro = GgufFile::parse(&raw).unwrap();
        let descs = ro.metadata().tensors().to_vec();
        for (idx, desc) in descs.iter().enumerate() {
            fill_tensor_bytes(
                &mut raw,
                desc.quant(),
                desc.absolute_offset(),
                desc.num_elements(),
                idx + 1,
            );
        }
        raw
    }

    #[expect(
        clippy::too_many_lines,
        reason = "constructs complete 1-layer synthetic SafeTensors fixture"
    )]
    fn build_variant_safetensors(arch: &str) -> Vec<u8> {
        let hidden = 16_usize;
        let ffn = 24_usize;
        let head_dim = 8_usize;
        let n_q = 2_usize;
        let n_kv = 1_usize;
        let vocab = 12_usize;
        let mk = |elems: usize, quant: QuantType, seed: usize| -> Vec<u8> {
            let bpe = if quant == QuantType::BF16 { 2 } else { 4 };
            let mut buf = vec![0_u8; elems * bpe];
            fill_tensor_bytes(&mut buf, quant, 0, elems, seed);
            buf
        };
        let b_emb = mk(vocab * hidden, QuantType::F32, 1);
        let b_norm = mk(hidden, QuantType::F32, 2);
        let b_q = mk(n_q * head_dim * hidden, QuantType::F32, 3);
        let b_kv = mk(n_kv * head_dim * hidden, QuantType::F32, 4);
        let b_o = mk(hidden * n_q * head_dim, QuantType::F32, 5);
        let b_up = mk(ffn * hidden, QuantType::F32, 6);
        let b_down = mk(hidden * ffn, QuantType::BF16, 7);
        let meta = [
            ("general.architecture", arch),
            ("num_hidden_layers", "1"),
            ("hidden_size", "16"),
            ("intermediate_size", "24"),
            ("num_attention_heads", "2"),
            ("num_key_value_heads", "1"),
            ("head_dim", "8"),
            ("vocab_size", "12"),
            ("rms_norm_eps", "1e-5"),
            ("rope_theta", "10000"),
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
                "blk.0.ffn_gate.weight",
                QuantType::F32,
                &[ffn, hidden],
                b_up.as_slice(),
            ),
            (
                "blk.0.ffn_up.weight",
                QuantType::F32,
                &[ffn, hidden],
                b_up.as_slice(),
            ),
            (
                "blk.0.ffn_down.weight",
                QuantType::BF16,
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
        create_synthetic_safetensors(&meta, &tensors)
    }

    #[test]
    fn test_mellum_and_laguna_bf16_down_proj_streaming_bypass() {
        clear_repack_cache();
        for arch in ["mellum", "laguna"] {
            let raw_gguf = build_variant_gguf(arch, true);
            let gguf = GgufFile::parse(&raw_gguf).unwrap();
            let raw_st = build_variant_safetensors(arch);
            let st = SafeTensorsFile::from_bytes(&raw_st).unwrap();
            let before = cached_matrix_count();

            let mut logits = vec![0.0_f32; 12];
            let mut kv = vec![0.0_f32; 8 * 2 * 8];
            let mut ctx = ExecutionContext::new(&[1, 2], 8, &mut logits, &mut kv).unwrap();

            if arch == "mellum" {
                let r = MellumRecipe::from_gguf(&gguf).unwrap();
                assert_eq!(r.architecture_id(), "mellum");
                assert!(r.down_proj_bypasses_repack(QuantType::BF16));
                assert!(!r.down_proj_bypasses_repack(QuantType::F32));
                r.validate_model(gguf.metadata(), &gguf).unwrap();
                r.prefill_step(&mut ctx, &gguf).unwrap();
                ctx.prepare_decode(3).unwrap();
                r.decode_step(&mut ctx, &gguf).unwrap();
                assert!(MellumRecipe::from_safetensors(&st).is_ok());
            } else {
                let r = LagunaRecipe::from_gguf(&gguf).unwrap();
                assert_eq!(r.architecture_id(), "laguna");
                assert!(r.down_proj_bypasses_repack(QuantType::BF16));
                assert!(!r.down_proj_bypasses_repack(QuantType::F32));
                r.validate_model(gguf.metadata(), &gguf).unwrap();
                r.prefill_step(&mut ctx, &gguf).unwrap();
                ctx.prepare_decode(3).unwrap();
                r.decode_step(&mut ctx, &gguf).unwrap();
                assert!(LagunaRecipe::from_safetensors(&st).is_ok());
            }
            assert_eq!(cached_matrix_count(), before);
            assert!(logits.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn test_compact_llama_variants_hydration_smoke_and_negative_validation() {
        type VariantGgufCtor = fn(&GgufFile<'_>) -> Result<Box<dyn ArchRecipe>, K3Error>;
        type VariantStCtor = fn(&SafeTensorsFile<'_>) -> Result<Box<dyn ArchRecipe>, K3Error>;
        let cases: [(&str, VariantGgufCtor, VariantStCtor); 5] = [
            (
                "k2-horizon",
                |g| Ok(Box::new(K2HorizonRecipe::from_gguf(g)?)),
                |s| Ok(Box::new(K2HorizonRecipe::from_safetensors(s)?)),
            ),
            (
                "beam",
                |g| Ok(Box::new(BeamRecipe::from_gguf(g)?)),
                |s| Ok(Box::new(BeamRecipe::from_safetensors(s)?)),
            ),
            (
                "ergo",
                |g| Ok(Box::new(ErgoRecipe::from_gguf(g)?)),
                |s| Ok(Box::new(ErgoRecipe::from_safetensors(s)?)),
            ),
            (
                "bienenelfe1",
                |g| Ok(Box::new(Bienenelfe1Recipe::from_gguf(g)?)),
                |s| Ok(Box::new(Bienenelfe1Recipe::from_safetensors(s)?)),
            ),
            (
                "kolibri1",
                |g| Ok(Box::new(Kolibri1Recipe::from_gguf(g)?)),
                |s| Ok(Box::new(Kolibri1Recipe::from_safetensors(s)?)),
            ),
        ];
        let wrong_raw = build_variant_gguf("llama", false);
        let wrong_gguf = GgufFile::parse(&wrong_raw).unwrap();
        let wrong_st_raw = build_variant_safetensors("llama");
        let wrong_st = SafeTensorsFile::from_bytes(&wrong_st_raw).unwrap();

        for (arch, from_gguf, from_st) in cases {
            assert!(matches!(
                from_gguf(&wrong_gguf),
                Err(K3Error::CapabilityMismatch { .. })
            ));
            assert!(matches!(
                from_st(&wrong_st),
                Err(K3Error::CapabilityMismatch { .. })
            ));

            let raw_gguf = build_variant_gguf(arch, false);
            let gguf = GgufFile::parse(&raw_gguf).unwrap();
            let recipe = from_gguf(&gguf).unwrap();
            assert_eq!(recipe.architecture_id(), arch);
            recipe.validate_model(gguf.metadata(), &gguf).unwrap();
            assert!(
                recipe
                    .validate_model(wrong_gguf.metadata(), &wrong_gguf)
                    .is_err()
            );

            let mut logits = vec![0.0_f32; 12];
            let mut kv = vec![0.0_f32; 8 * 2 * 8];
            let mut ctx = ExecutionContext::new(&[1, 2], 8, &mut logits, &mut kv).unwrap();
            recipe.prefill_step(&mut ctx, &gguf).unwrap();
            ctx.prepare_decode(3).unwrap();
            recipe.decode_step(&mut ctx, &gguf).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));

            let raw_st = build_variant_safetensors(arch);
            let st = SafeTensorsFile::from_bytes(&raw_st).unwrap();
            let st_recipe = from_st(&st).unwrap();
            assert_eq!(st_recipe.architecture_id(), arch);
            st_recipe.validate_model(st.metadata(), &st).unwrap();
            let mut lst = vec![0.0_f32; 12];
            let mut kst = vec![0.0_f32; 8 * 2 * 8];
            let mut cst = ExecutionContext::new(&[1, 2], 8, &mut lst, &mut kst).unwrap();
            st_recipe.prefill_step(&mut cst, &st).unwrap();
            assert!(lst.iter().all(|v| v.is_finite()));
        }
    }
}
