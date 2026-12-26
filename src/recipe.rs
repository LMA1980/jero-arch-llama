//! `LlamaRecipe`: Architecture recipe for Meta Llama (`llama`, `llama4`) and Alibaba `Qwen2` (`qwen2`).
//!
//! Implements [`ArchRecipe`] supporting dynamic GGUF hyperparameter hydration, authentic
//! `token_embd.weight` lookup, Pre-RMSNorm, optional `Qwen2` QKV biases, Grouped-Query Attention
//! (`GQA`) over contiguous `0..=pos` KV-cache slices, smooth frequency-scaled `RoPE` on both `Q`
//! and `K`, `Llama-4` interleaved `iRoPE`, cached `128-byte`-aligned repacked weights, batched
//! multi-token `prefill_step` GEMMs, row-parallel multi-threading, and tied/untied `output.weight`.

use std::cell::RefCell;

use jero_core::{
    ArchRecipe, ExecutionContext, GgufArray, GgufFile, GgufValue, K3Error, KvCacheView, KvGeometry,
    ModelMetadata, ModelWeights, QuantType, SafeTensorsFile, ScratchScope, ScratchWorkspace,
    TensorDescriptor, TensorView,
};

#[cfg(feature = "with-kernels")]
use jero_kernels_rvv::{
    AttentionMaskConfig, BaselineKernel, PreQuantizedInput, VectorKernel, apply_rope_with_cos_sin,
    apply_rope_with_inv_freq_and_layout, compute_rope_cos_sin, gqa_causal_attention_prefill_f32,
    matmul_prequant_q8_parallel, precompute_rope_inv_freq, swiglu_f32,
};
#[cfg(feature = "with-kernels")]
pub use jero_kernels_rvv::{RopeScalingConfig, RopeType};

#[cfg(not(feature = "with-kernels"))]
/// Memory layout convention for paired Rotary Position Embedding (`RoPE`) dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeType {
    /// Interleaved adjacent pairs: `(v[2 * i], v[2 * i + 1])` (`LLAMA_ROPE_TYPE_NORM`).
    Norm,
    /// Split-half pairs: `(v[i], v[i + rotary_dim / 2])` (`LLAMA_ROPE_TYPE_NEOX`).
    #[default]
    NeoX,
}

#[cfg(not(feature = "with-kernels"))]
/// Rotary position embedding scaling configurations.
#[derive(Debug, Clone, PartialEq)]
pub enum RopeScalingConfig {
    /// Standard linear frequency interpolation.
    Linear {
        /// Scaling multiplier factor.
        factor: f32,
    },
    /// Llama-3 smooth frequency scaling with bounded wavelength bands.
    Llama3Smooth {
        /// Low-frequency scaling multiplier.
        factor: f32,
        /// Low frequency bound factor.
        low_freq_factor: f32,
        /// High frequency bound factor.
        high_freq_factor: f32,
        /// Context length used during base pre-training.
        original_max_position_embeddings: usize,
    },
    /// `LongRoPE` dual-factor dynamic position interpolation.
    LongRope {
        /// Per-dimension scaling factors for short context lengths.
        short_factor: Vec<f32>,
        /// Per-dimension scaling factors for extended context lengths.
        long_factor: Vec<f32>,
        /// Context length threshold separating short and long factor tables.
        original_max_position_embeddings: usize,
    },
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Clone, Copy)]
struct AttentionMaskConfig {
    start_pos: usize,
    sliding_window: Option<usize>,
    scale: f32,
}

#[cfg(not(feature = "with-kernels"))]
impl AttentionMaskConfig {
    const fn causal(start_pos: usize, scale: f32) -> Self {
        Self {
            start_pos,
            sliding_window: None,
            scale,
        }
    }

    const fn with_sliding_window(mut self, sliding_window: Option<usize>) -> Self {
        self.sliding_window = sliding_window;
        self
    }
}

use crate::decode_gemv::{
    BlockQ8_0, BlockQ8K, DecodeQ8Scratch, LayerKeyTable, LayerTensorKeys, bytes_as_q8_0_blocks_mut,
    bytes_as_q8_k_blocks_mut, ensure_global_layer_keys, gemv_decode_projection,
    probe_live_layer_count,
};
use crate::dispatch::{PhaseLayout, project_lm_head_row_split};
use crate::repack_cache::{
    Aligned128F32, CachedFallbackGeometry, CachedLayerBiasFlags, CachedMatrix, DecodeActQ8View,
    LayerRepackCache, LmHeadCache, ModelRepackCache, QuantizedBatchAct, decode_row_to_f32,
    get_or_decode_1d_f32, get_or_repack, lookup_fallback_geometry, lookup_fallback_layer_state,
    lookup_fallback_output_norm, quant_block_geometry, resolve_2d_dims, set_active_model_anchor,
    store_fallback_geometry,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CachedRopeScalingKey {
    None,
    Linear(u32),
    Llama3Smooth {
        factor: u32,
        low: u32,
        high: u32,
        orig_ctx: usize,
    },
    LongRope {
        is_long: bool,
        orig_ctx: usize,
        len: usize,
        fingerprint: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CachedInvFreqKey {
    rotary_dim: usize,
    theta_bits: u32,
    scaling: CachedRopeScalingKey,
}

impl CachedInvFreqKey {
    fn from_params(
        rotary_dim: usize,
        theta: f32,
        scaling: Option<&RopeScalingConfig>,
        seq_len: usize,
    ) -> Self {
        let scaling_key = match scaling {
            None => CachedRopeScalingKey::None,
            Some(RopeScalingConfig::Linear { factor }) => {
                CachedRopeScalingKey::Linear(factor.to_bits())
            }
            Some(RopeScalingConfig::Llama3Smooth {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            }) => CachedRopeScalingKey::Llama3Smooth {
                factor: factor.to_bits(),
                low: low_freq_factor.to_bits(),
                high: high_freq_factor.to_bits(),
                orig_ctx: *original_max_position_embeddings,
            },
            Some(RopeScalingConfig::LongRope {
                short_factor,
                long_factor,
                original_max_position_embeddings,
            }) => {
                let is_long = seq_len > *original_max_position_embeddings;
                let active = if is_long { long_factor } else { short_factor };
                let mut fp = 0xcbf2_9ce4_8422_2325_u64;
                for &v in active {
                    fp ^= u64::from(v.to_bits());
                    fp = fp.wrapping_mul(0x0100_0000_01b3);
                }
                CachedRopeScalingKey::LongRope {
                    is_long,
                    orig_ctx: *original_max_position_embeddings,
                    len: active.len(),
                    fingerprint: fp,
                }
            }
        };
        Self {
            rotary_dim,
            theta_bits: theta.to_bits(),
            scaling: scaling_key,
        }
    }
}

thread_local! {
    static FALLBACK_DECODE_SCRATCH: RefCell<Option<ScratchWorkspace>> = const { RefCell::new(None) };
    static LLAMA_INV_FREQ_CACHE: RefCell<Option<(CachedInvFreqKey, Vec<f32>)>> = const { RefCell::new(None) };
}

pub(crate) fn fill_inv_freq_cached(
    rotary_dim: usize,
    theta: f32,
    scaling: Option<&RopeScalingConfig>,
    seq_len: usize,
    out: &mut [f32],
) -> Result<(), K3Error> {
    let key = CachedInvFreqKey::from_params(rotary_dim, theta, scaling, seq_len);
    let hit = LLAMA_INV_FREQ_CACHE.with(|cell| {
        let borrow = cell.borrow();
        if let Some((k, cached)) = borrow.as_ref()
            && *k == key
            && cached.len() == out.len()
        {
            out.copy_from_slice(cached);
            true
        } else {
            false
        }
    });
    if hit {
        return Ok(());
    }
    fill_inv_freq_compat(rotary_dim, theta, scaling, seq_len, out)?;
    LLAMA_INV_FREQ_CACHE.with(|cell| {
        *cell.borrow_mut() = Some((key, out.to_vec()));
    });
    Ok(())
}

pub(crate) fn get_or_compute_inv_freq_vec(
    rotary_dim: usize,
    theta: f32,
    scaling: Option<&RopeScalingConfig>,
    seq_len: usize,
) -> Result<Vec<f32>, K3Error> {
    let key = CachedInvFreqKey::from_params(rotary_dim, theta, scaling, seq_len);
    if let Some(cached) = LLAMA_INV_FREQ_CACHE.with(|cell| {
        let borrow = cell.borrow();
        borrow
            .as_ref()
            .filter(|(k, _)| *k == key)
            .map(|(_, v)| v.clone())
    }) {
        return Ok(cached);
    }
    let computed = precompute_inv_freq_compat(rotary_dim, theta, scaling, seq_len)?;
    LLAMA_INV_FREQ_CACHE.with(|cell| {
        *cell.borrow_mut() = Some((key, computed.clone()));
    });
    Ok(computed)
}

/// Llama and Qwen2 architecture recipe implementation.
#[derive(Debug, Clone)]
pub struct LlamaRecipe {
    /// Exact architecture string (`"llama"`, `"llama4"`, or `"qwen2"`).
    pub architecture: &'static str,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Model hidden dimension ($d_{\text{model}}$).
    pub hidden_dim: usize,
    /// Feed-forward intermediate dimension ($d_{\text{ffn}}$).
    pub ffn_dim: usize,
    /// Number of query attention heads ($`H_q`$).
    pub n_heads_q: usize,
    /// Number of key-value attention heads ($`H_{kv}`$).
    pub n_heads_kv: usize,
    /// Attention head dimension ($d_{\text{head}}$).
    pub head_dim: usize,
    /// Vocabulary dimension.
    pub vocab_size: usize,
    /// RMS normalization epsilon constant.
    pub rms_eps: f32,
    /// Base rotary theta parameter ($\theta$).
    pub rope_theta: f32,
    /// Rotary embedding pair convention (`Norm` for `llama`/`llama4`, `NeoX` for `qwen2`).
    pub rope_type: RopeType,
    /// Optional partial rotary dimension count (`{arch}.rope.dimension_count`, defaults to `head_dim`).
    pub rotary_dim: Option<usize>,
    /// Optional rotary scaling configuration (e.g. Llama-3 Smooth `RoPE`).
    pub rope_scaling: Option<RopeScalingConfig>,
    /// Optional layer-by-layer boolean mask for Llama-4 iRoPE (skips `RoPE` on designated layers).
    pub irope_no_pos_mask: Option<Vec<bool>>,
    /// Number of routed `MoE` experts (`{arch}.expert_count`, `0` for dense models).
    pub expert_count: usize,
    /// Number of active routed `MoE` experts per token (`{arch}.expert_used_count`, `0` for dense models).
    pub expert_used_count: usize,
    /// Per-expert FFN intermediate dimension (`{arch}.expert_feed_forward_length`, `0` for dense models).
    pub expert_ffn_dim: usize,
}

impl Default for LlamaRecipe {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct EffectiveGeometry {
    pub(crate) num_layers: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) ffn_dim: usize,
    pub(crate) n_heads_q: usize,
    pub(crate) n_heads_kv: usize,
    pub(crate) head_d_even: usize,
    pub(crate) rotary_dim: usize,
    pub(crate) total_q: usize,
    pub(crate) total_kv: usize,
}

impl LlamaRecipe {
    /// Creates a new default Llama recipe (`"llama"`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "llama",
            num_layers: 32,
            hidden_dim: 4096,
            ffn_dim: 14336,
            n_heads_q: 32,
            n_heads_kv: 8,
            head_dim: 128,
            vocab_size: 128_256,
            rms_eps: 1e-5,
            rope_theta: 500_000.0,
            rope_type: RopeType::Norm,
            rotary_dim: None,
            rope_scaling: None,
            irope_no_pos_mask: None,
            expert_count: 0,
            expert_used_count: 0,
            expert_ffn_dim: 0,
        }
    }

    /// Creates a new Llama-4 recipe (`"llama4"`) with iRoPE interleaved attention support.
    #[must_use]
    pub const fn new_llama4() -> Self {
        Self {
            architecture: "llama4",
            num_layers: 32,
            hidden_dim: 4096,
            ffn_dim: 14336,
            n_heads_q: 32,
            n_heads_kv: 8,
            head_dim: 128,
            vocab_size: 128_256,
            rms_eps: 1e-5,
            rope_theta: 500_000.0,
            rope_type: RopeType::Norm,
            rotary_dim: None,
            rope_scaling: None,
            irope_no_pos_mask: None,
            expert_count: 0,
            expert_used_count: 0,
            expert_ffn_dim: 0,
        }
    }

    /// Creates a new Alibaba `Qwen2` / `Qwen2.5` recipe (`"qwen2"`).
    #[must_use]
    pub const fn new_qwen2() -> Self {
        Self {
            architecture: "qwen2",
            num_layers: 28,
            hidden_dim: 1536,
            ffn_dim: 8960,
            n_heads_q: 12,
            n_heads_kv: 2,
            head_dim: 128,
            vocab_size: 151_936,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_type: RopeType::NeoX,
            rotary_dim: None,
            rope_scaling: None,
            irope_no_pos_mask: None,
            expert_count: 0,
            expert_used_count: 0,
            expert_ffn_dim: 0,
        }
    }

    /// Hydrates a [`LlamaRecipe`] from parsed GGUF [`ModelMetadata`] and tensor descriptors.
    #[must_use]
    pub fn from_metadata(meta: &ModelMetadata) -> Self {
        let recipe = match meta.architecture() {
            "llama4" => Self::new_llama4(),
            "qwen2" => Self::new_qwen2(),
            _ => Self::new(),
        };
        Self::hydrate_from_metadata(recipe, meta)
    }

    pub(crate) fn hydrate_from_metadata(mut recipe: Self, meta: &ModelMetadata) -> Self {
        let hidden_dim = if meta.embedding_dim() > 0 {
            meta.embedding_dim()
        } else if let Some(norm) = meta
            .find_tensor("blk.0.attn_norm.weight")
            .or_else(|| meta.find_tensor("output_norm.weight"))
        {
            norm.num_elements().max(16)
        } else {
            recipe.hidden_dim
        };
        recipe.hidden_dim = hidden_dim;

        let probed_layers = probe_descriptor_layers(meta.tensors());
        if meta.layer_count() > 0 {
            recipe.num_layers = meta.layer_count();
        } else if probed_layers > 0 {
            recipe.num_layers = probed_layers;
        }

        if meta.head_count() > 0 {
            recipe.n_heads_q = meta.head_count();
        }
        if meta.head_count_kv() > 0 {
            recipe.n_heads_kv = meta.head_count_kv();
        } else if let Some(&first_kv) = meta.head_count_kv_per_layer().iter().find(|&&v| v > 0) {
            recipe.n_heads_kv = first_kv;
        }

        if let Some(kd) = meta.key_length().filter(|&kd| kd >= 2) {
            recipe.head_dim = kd;
            if meta.head_count() == 0
                && let Some(q_desc) = meta.find_tensor("blk.0.attn_q.weight")
                && let Some(q_rows) = infer_descriptor_rows(q_desc, hidden_dim)
                && q_rows % kd == 0
            {
                recipe.n_heads_q = q_rows / kd;
            }
        } else if let Some(q_desc) = meta.find_tensor("blk.0.attn_q.weight")
            && let Some(q_rows) = infer_descriptor_rows(q_desc, hidden_dim)
        {
            if meta.head_count() > 0 && q_rows % recipe.n_heads_q == 0 {
                recipe.head_dim = q_rows / recipe.n_heads_q;
            } else if recipe.head_dim > 0 && q_rows % recipe.head_dim == 0 {
                recipe.n_heads_q = q_rows / recipe.head_dim;
            }
        } else if recipe.n_heads_q > 0 && hidden_dim % recipe.n_heads_q == 0 {
            recipe.head_dim = hidden_dim / recipe.n_heads_q;
        }

        if meta.head_count_kv() == 0
            && let Some(k_desc) = meta.find_tensor("blk.0.attn_k.weight")
            && let Some(k_rows) = infer_descriptor_rows(k_desc, hidden_dim)
            && recipe.head_dim > 0
            && k_rows % recipe.head_dim == 0
        {
            recipe.n_heads_kv = k_rows / recipe.head_dim;
        }

        if let Some(ffn) = meta.feed_forward_length().filter(|&v| v > 0) {
            recipe.ffn_dim = ffn;
        } else if let Some(ffn_desc) = meta
            .find_tensor("blk.0.ffn_gate.weight")
            .or_else(|| meta.find_tensor("blk.0.ffn_up.weight"))
            .or_else(|| meta.find_tensor("blk.0.ffn_down.weight"))
            && let Some(ffn_dim) = infer_descriptor_rows(ffn_desc, hidden_dim)
        {
            recipe.ffn_dim = ffn_dim;
        }

        if let Some(vocab_desc) = meta
            .find_tensor("output.weight")
            .or_else(|| meta.find_tensor("token_embd.weight"))
            && let Some(vocab_rows) = infer_descriptor_rows(vocab_desc, hidden_dim)
        {
            recipe.vocab_size = vocab_rows;
        } else if let Some(vocab) = meta.vocab_size().filter(|&v| v > 0) {
            recipe.vocab_size = vocab;
        }

        if let Some(eps) = meta.rms_norm_eps().filter(|e| e.is_finite() && *e > 0.0) {
            recipe.rms_eps = eps;
        }

        if let Some(theta) = meta.rope_freq_base().filter(|t| t.is_finite() && *t > 0.0) {
            recipe.rope_theta = theta;
        }

        if let Some(rd) = meta.rope_dimension_count() {
            recipe.rotary_dim = Some(rd);
        }

        if let Some(ec) = meta.expert_count().filter(|&v| v > 0) {
            recipe.expert_count = ec;
        }
        if let Some(eu) = meta.expert_used_count().filter(|&v| v > 0) {
            recipe.expert_used_count = eu;
        }

        recipe
    }

    pub(crate) fn from_gguf_for_arch(
        gguf: &GgufFile<'_>,
        expected_arch: &'static str,
        defaults: Self,
    ) -> Result<Self, K3Error> {
        let arch = gguf.architecture();
        if arch != expected_arch {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("expected architecture '{expected_arch}', got '{arch}'"),
            });
        }
        let recipe = Self::hydrate_from_metadata(defaults, gguf.metadata());
        Self::hydrate_from_gguf_with_arch(recipe, gguf, arch)
    }

    pub(crate) fn from_safetensors_for_arch(
        st: &SafeTensorsFile<'_>,
        expected_arch: &'static str,
        defaults: Self,
    ) -> Result<Self, K3Error> {
        let arch = st.architecture();
        if arch != expected_arch {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("expected architecture '{expected_arch}', got '{arch}'"),
            });
        }
        Ok(Self::hydrate_from_metadata(defaults, st.metadata()))
    }

    /// Hydrates a [`LlamaRecipe`] from a full [`GgufFile`], reading architecture-prefixed KV
    /// entries (`feed_forward_length`, `attention.key_length`, `rope.freq_base`,
    /// `rope.dimension_count`, `attention.layer_norm_rms_epsilon`, `vocab_size`, `rope.scaling.*`)
    /// alongside tensor shapes.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `gguf.architecture()` is not `"llama"`,
    /// `"llama4"`, or `"qwen2"`, or if explicit `rope.scaling.*` metadata is malformed.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let arch = gguf.architecture();
        if !matches!(arch, "llama" | "llama4" | "qwen2") {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "LlamaRecipe supports 'llama', 'llama4', and 'qwen2', got '{arch}'"
                ),
            });
        }

        let recipe = Self::from_metadata(gguf.metadata());
        Self::hydrate_from_gguf_with_arch(recipe, gguf, arch)
    }

    fn hydrate_from_gguf_with_arch(
        mut recipe: Self,
        gguf: &GgufFile<'_>,
        arch: &str,
    ) -> Result<Self, K3Error> {
        let ffn_key = format!("{arch}.feed_forward_length");
        if let Some(ffn) = gguf.metadata_value(&ffn_key).and_then(GgufValue::as_usize)
            && ffn > 0
        {
            recipe.ffn_dim = ffn;
        }

        let key_len_key = format!("{arch}.attention.key_length");
        if let Some(hd) = gguf
            .metadata_value(&key_len_key)
            .and_then(GgufValue::as_usize)
            && hd >= 2
        {
            recipe.head_dim = hd;
        }

        let rope_key = format!("{arch}.rope.freq_base");
        if let Some(theta) = gguf.metadata_value(&rope_key).and_then(GgufValue::as_f32)
            && theta.is_finite()
            && theta > 0.0
        {
            recipe.rope_theta = theta;
        }

        let rot_dim_key = format!("{arch}.rope.dimension_count");
        if let Some(rd) = gguf
            .metadata_value(&rot_dim_key)
            .and_then(GgufValue::as_usize)
        {
            recipe.rotary_dim = Some(rd);
        }

        let eps_key = format!("{arch}.attention.layer_norm_rms_epsilon");
        if let Some(eps) = gguf.metadata_value(&eps_key).and_then(GgufValue::as_f32)
            && eps.is_finite()
            && eps > 0.0
        {
            recipe.rms_eps = eps;
        }

        let vocab_key = format!("{arch}.vocab_size");
        if let Some(v) = gguf
            .metadata_value(&vocab_key)
            .and_then(GgufValue::as_usize)
            && v > 0
        {
            recipe.vocab_size = v;
        } else if gguf.metadata().find_tensor("output.weight").is_none()
            && gguf.metadata().find_tensor("token_embd.weight").is_none()
            && let Some(GgufValue::Array(arr)) = gguf.metadata_value("tokenizer.ggml.tokens")
        {
            let tok_len = gguf_array_len(arr);
            if tok_len > 0 {
                recipe.vocab_size = tok_len;
            }
        }

        recipe.rope_scaling = parse_rope_scaling_from_gguf(gguf, arch)?;

        let no_rope_step_key = format!("{arch}.attention.no_rope_layer_step");
        if let Some(step) = gguf
            .metadata_value(&no_rope_step_key)
            .and_then(GgufValue::as_usize)
            && step > 0
            && recipe.num_layers > 0
        {
            let mask = (0..recipe.num_layers)
                .map(|l| (l + 1) % step == 0)
                .collect();
            recipe.irope_no_pos_mask = Some(mask);
        }

        let exp_cnt_key = format!("{arch}.expert_count");
        if let Some(ec) = gguf
            .metadata_value(&exp_cnt_key)
            .and_then(GgufValue::as_usize)
        {
            recipe.expert_count = ec;
        }
        let exp_used_key = format!("{arch}.expert_used_count");
        if let Some(eu) = gguf
            .metadata_value(&exp_used_key)
            .and_then(GgufValue::as_usize)
        {
            recipe.expert_used_count = eu;
        }
        let exp_ffn_key = format!("{arch}.expert_feed_forward_length");
        if let Some(ef) = gguf
            .metadata_value(&exp_ffn_key)
            .and_then(GgufValue::as_usize)
            && ef > 0
        {
            recipe.expert_ffn_dim = ef;
        }

        Ok(recipe)
    }

    /// Configures the `RoPE` pairing convention (`Norm` or `NeoX`).
    #[must_use]
    pub const fn with_rope_type(mut self, rope_type: RopeType) -> Self {
        self.rope_type = rope_type;
        self
    }

    /// Configures a partial or explicit rotary dimension count (`<= head_dim`).
    #[must_use]
    pub const fn with_rotary_dim(mut self, rotary_dim: usize) -> Self {
        self.rotary_dim = Some(rotary_dim);
        self
    }

    /// Returns the effective rotary dimension (`rotary_dim` if set, otherwise `head_dim`).
    #[must_use]
    pub const fn effective_rotary_dim(&self) -> usize {
        match self.rotary_dim {
            Some(rd) => rd,
            None => self.head_dim,
        }
    }

    /// Configures the Llama-4 iRoPE layer-by-layer positional embedding mask.
    ///
    /// For layers where `mask[layer_idx] == true`, rotary position embeddings are skipped,
    /// preserving token identity representations for long-context stability.
    #[must_use]
    pub fn with_irope_mask(mut self, mask: Vec<bool>) -> Self {
        self.irope_no_pos_mask = Some(mask);
        self
    }

    /// Configures the `RoPE` scaling parameters (e.g. Llama-3 Smooth `RoPE`).
    #[must_use]
    pub fn with_rope_scaling(mut self, scaling: RopeScalingConfig) -> Self {
        self.rope_scaling = Some(scaling);
        self
    }

    /// Returns `true` if `RoPE` should be skipped on `layer_idx` under Llama-4 iRoPE.
    #[must_use]
    pub fn should_skip_rope(&self, layer_idx: usize) -> bool {
        self.irope_no_pos_mask
            .as_deref()
            .and_then(|m| m.get(layer_idx))
            .copied()
            .unwrap_or(false)
    }

    /// Pre-repacks layer projections and pre-decodes `128-byte`-aligned 1D `RMSNorm` / `qwen2`
    /// bias vectors once into a model-scoped [`ModelRepackCache`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] or [`K3Error::TensorBoundsError`] when required
    /// weights are missing, un-admitted, or shape-mismatched.
    pub fn build_repack_cache(
        &self,
        weights: &dyn ModelWeights,
    ) -> Result<ModelRepackCache, K3Error> {
        if weights.tensor_count() == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.architecture_id().to_owned(),
                reason: "build_repack_cache requires resident model tensors".to_owned(),
            });
        }
        let geom = self.resolve_geometry(weights, 0)?;
        let lm_name = if weights.contains_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_tensor = weights.tensor(lm_name)?;
        let (vocab_size, _) = resolve_2d_dims(&lm_tensor, geom.hidden_dim)?;
        ModelRepackCache::build(
            self.architecture,
            geom.num_layers,
            geom.hidden_dim,
            geom.ffn_dim,
            geom.total_q,
            geom.total_kv,
            vocab_size,
            weights,
        )
    }

    /// Executes batched prefill using a caller-owned model-scoped [`ModelRepackCache`],
    /// eliminating per-step `decode_1d_f32` allocations and global cache lookups.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on context overflow, cache geometry mismatch, or tensor errors.
    pub fn prefill_step_with_cache(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        cache: &ModelRepackCache,
    ) -> Result<(), K3Error> {
        self.prefill_step_inner(ctx, weights, Some(cache))
    }

    /// Resolves total heap bytes required by a caller-supplied [`ScratchWorkspace`] for zero-alloc
    /// `M = 1` autoregressive decode up to `seq_len_upper_bound` total context positions.
    #[must_use]
    pub fn decode_scratch_bytes(&self, seq_len_upper_bound: usize) -> usize {
        let hd = self.head_dim.max(2);
        let head_d_even = if hd % 2 == 0 { hd } else { hd - 1 };
        let rotary_dim = self
            .rotary_dim
            .filter(|&r| r >= 2 && r % 2 == 0 && r <= head_d_even)
            .unwrap_or(head_d_even);
        let total_q = self.n_heads_q.max(1).saturating_mul(head_d_even);
        let total_kv = self.n_heads_kv.max(1).saturating_mul(head_d_even);
        compute_decode_scratch_bytes(
            self.num_layers.max(1),
            self.hidden_dim.max(2),
            self.ffn_dim.max(2),
            total_q,
            total_kv,
            rotary_dim,
            seq_len_upper_bound.max(1),
        )
    }

    /// Executes single-token autoregressive decode using a caller-owned [`ModelRepackCache`],
    /// eliminating per-step `decode_1d_f32` allocations and global cache lookups.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if no decode token is staged, context overflows, or tensors mismatch.
    pub fn decode_step_with_cache(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        cache: &ModelRepackCache,
    ) -> Result<(), K3Error> {
        self.decode_step_inner(ctx, weights, Some(cache))
    }

    pub(crate) fn prefill_step_inner(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        cache: Option<&ModelRepackCache>,
    ) -> Result<(), K3Error> {
        let prompt_tokens = ctx.prompt_tokens();
        let prompt_len = prompt_tokens.len();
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
        let last_hidden = self.execute_batch_forward(
            prompt_tokens,
            start_pos,
            ctx.kv_cache_mut(),
            kv_geometry,
            weights,
            logits_len,
            compute_logits,
            cache,
        )?;
        ctx.advance_position(prompt_len)?;
        if compute_logits {
            Self::project_logits(ctx, &last_hidden, weights, None, cache)?;
        }
        Ok(())
    }

    #[expect(
        clippy::type_complexity,
        reason = "internal decode geometry and anchor tuple"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "resolve_decode_geometry computes effective dims, RoPE, and fallback flags"
    )]
    fn resolve_decode_geometry(
        &self,
        weights: &dyn ModelWeights,
        logits_len: usize,
        cache: Option<&ModelRepackCache>,
    ) -> Result<(EffectiveGeometry, Option<(bool, (usize, u64))>), K3Error> {
        if let Some(c) = cache
            && c.num_layers() > 0
            && weights.tensor_count() > 0
            && c.source_tensor_count() == weights.tensor_count()
            && let Ok(norm0) = weights.tensor("blk.0.attn_norm.weight")
            && norm0.num_elements() == c.hidden_dim()
            && let Ok(q0) = weights.tensor("blk.0.attn_q.weight")
            && resolve_2d_dims(&q0, c.hidden_dim()).ok().map(|d| d.0) == Some(c.total_q())
            && let Ok(k0) = weights.tensor("blk.0.attn_k.weight")
            && resolve_2d_dims(&k0, c.hidden_dim()).ok().map(|d| d.0) == Some(c.total_kv())
            && c.layer_keys()
                .get(c.num_layers() - 1)
                .is_some_and(|keys| weights.tensor(&keys.attn_norm).is_ok())
        {
            let (n_heads_q, n_heads_kv, head_d_even) =
                self.resolve_heads_from_totals(c.total_q(), c.total_kv())?;
            let rotary_dim = self.resolve_rotary_dim(head_d_even)?;
            return Ok((
                EffectiveGeometry {
                    num_layers: c.num_layers(),
                    hidden_dim: c.hidden_dim(),
                    ffn_dim: c.ffn_dim(),
                    n_heads_q,
                    n_heads_kv,
                    head_d_even,
                    rotary_dim,
                    total_q: c.total_q(),
                    total_kv: c.total_kv(),
                },
                None,
            ));
        }

        if cache.is_none()
            && weights.tensor_count() > 0
            && let Ok(emb_tensor) = weights.tensor("token_embd.weight")
        {
            set_active_model_anchor(&emb_tensor);
            if let Some((meta, anchor_tok)) = lookup_fallback_geometry(
                &emb_tensor,
                self.architecture_id(),
                self.rotary_dim,
                logits_len,
            ) {
                return Ok((
                    EffectiveGeometry {
                        num_layers: meta.num_layers,
                        hidden_dim: meta.hidden_dim,
                        ffn_dim: meta.ffn_dim,
                        n_heads_q: meta.n_heads_q,
                        n_heads_kv: meta.n_heads_kv,
                        head_d_even: meta.head_d_even,
                        rotary_dim: meta.rotary_dim,
                        total_q: meta.total_q,
                        total_kv: meta.total_kv,
                    },
                    Some((meta.has_output_weight, anchor_tok)),
                ));
            }
            let geom = self.resolve_geometry(weights, logits_len)?;
            let has_output_weight = weights.contains_tensor("output.weight");
            let key_table = ensure_global_layer_keys(geom.num_layers);
            let mut layer_biases = Vec::with_capacity(geom.num_layers);
            let mut layer_norms = Vec::with_capacity(geom.num_layers);
            for keys in key_table.as_slice().iter().take(geom.num_layers) {
                layer_biases.push(CachedLayerBiasFlags::from_qkvo([
                    weights.contains_tensor(&keys.attn_q_bias),
                    weights.contains_tensor(&keys.attn_k_bias),
                    weights.contains_tensor(&keys.attn_v_bias),
                    weights.contains_tensor(&keys.attn_output_bias),
                ]));
                let attn_n = weights
                    .tensor(&keys.attn_norm)
                    .ok()
                    .and_then(|t| Aligned128F32::from_tensor(&t, geom.hidden_dim, true).ok())
                    .map(std::sync::Arc::new);
                let ffn_n = weights
                    .tensor(&keys.ffn_norm)
                    .ok()
                    .and_then(|t| Aligned128F32::from_tensor(&t, geom.hidden_dim, true).ok())
                    .map(std::sync::Arc::new);
                layer_norms.push((attn_n, ffn_n));
            }
            let output_norm = weights
                .tensor("output_norm.weight")
                .ok()
                .and_then(|t| Aligned128F32::from_tensor(&t, geom.hidden_dim, true).ok())
                .map(std::sync::Arc::new);
            let anchor_tok = store_fallback_geometry(
                &emb_tensor,
                CachedFallbackGeometry {
                    architecture: self.architecture_id(),
                    rotary_dim_cfg: self.rotary_dim,
                    logits_len,
                    num_layers: geom.num_layers,
                    hidden_dim: geom.hidden_dim,
                    ffn_dim: geom.ffn_dim,
                    n_heads_q: geom.n_heads_q,
                    n_heads_kv: geom.n_heads_kv,
                    head_d_even: geom.head_d_even,
                    rotary_dim: geom.rotary_dim,
                    total_q: geom.total_q,
                    total_kv: geom.total_kv,
                    has_output_weight,
                },
                layer_biases,
                layer_norms,
                output_norm,
            );
            return Ok((geom, Some((has_output_weight, anchor_tok))));
        }

        let geom = self.resolve_geometry(weights, logits_len)?;
        validate_cache_geometry(geom, cache)?;
        Ok((geom, None))
    }

    pub(crate) fn decode_step_inner(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        cache: Option<&ModelRepackCache>,
    ) -> Result<(), K3Error> {
        let token = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: self.architecture_id().to_owned(),
                reason: "decode_step called without a staged decode token".to_owned(),
            })?;

        let pos = ctx.position();
        let n_ctx = ctx.n_ctx();
        let end_pos = pos.saturating_add(1);
        if end_pos > n_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: n_ctx,
            });
        }

        let kv_geometry = ctx.kv_geometry();
        let (logits, kv_cache, scratch_opt) = ctx.buffers_and_scratch_mut();
        let (geom, fallback_meta) = self.resolve_decode_geometry(weights, logits.len(), cache)?;

        if let Some(ws) = scratch_opt {
            let scope = ws.scope();
            self.execute_decode_in_scope(
                &scope,
                token,
                pos,
                kv_cache,
                kv_geometry,
                logits,
                weights,
                geom,
                cache,
                fallback_meta,
            )?;
        } else {
            let needed = compute_decode_scratch_bytes(
                geom.num_layers.max(1),
                geom.hidden_dim,
                geom.ffn_dim,
                geom.total_q,
                geom.total_kv,
                geom.rotary_dim,
                n_ctx.max(end_pos),
            );
            FALLBACK_DECODE_SCRATCH.with(|cell| {
                let mut guard = cell.borrow_mut();
                let needs_alloc = guard.as_ref().is_none_or(|ws| ws.capacity_bytes() < needed);
                if needs_alloc {
                    *guard = Some(ScratchWorkspace::new(needed)?);
                }
                let Some(ws) = guard.as_mut() else {
                    return Ok(());
                };
                ws.reset();
                let scope = ws.scope();
                self.execute_decode_in_scope(
                    &scope,
                    token,
                    pos,
                    kv_cache,
                    kv_geometry,
                    logits,
                    weights,
                    geom,
                    cache,
                    fallback_meta,
                )
            })?;
        }

        ctx.advance_position(1)?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "orchestrates zero-allocation M=1 transformer block directly inside caller or fallback ScratchScope"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "keeps M=1 RMSNorm, multi-row RVV GEMV projections, RoPE, causal GQA, and LM head linearly verifiable"
    )]
    fn execute_decode_in_scope(
        &self,
        scope: &ScratchScope<'_>,
        token: u32,
        pos: usize,
        kv_cache: &mut [f32],
        kv_geometry: Option<KvGeometry>,
        logits: &mut [f32],
        weights: &dyn ModelWeights,
        geom: EffectiveGeometry,
        cache: Option<&ModelRepackCache>,
        fallback_meta: Option<(bool, (usize, u64))>,
    ) -> Result<(), K3Error> {
        let fallback_has_output = fallback_meta.map(|(has_out, _)| has_out);
        let key_table_arc: std::sync::Arc<LayerKeyTable>;
        let layer_keys = if let Some(c) = cache {
            c.layer_keys().as_slice()
        } else {
            key_table_arc = ensure_global_layer_keys(geom.num_layers);
            key_table_arc.as_slice()
        };

        let end_pos = pos + 1;
        let synthetic_mode = weights.tensor_count() == 0;
        let hidden = scope.alloc_f32_zeroed(geom.hidden_dim)?;
        Self::embed_tokens(&[token], hidden, geom.hidden_dim, weights, cache.is_none())?;

        let norm = scope.alloc_f32(geom.hidden_dim)?;
        let q = scope.alloc_f32(geom.total_q)?;
        let k = scope.alloc_f32(geom.total_kv)?;
        let v = scope.alloc_f32(geom.total_kv)?;
        let attn_out = scope.alloc_f32(geom.total_q)?;
        let proj_hidden = scope.alloc_f32(geom.hidden_dim)?;
        let gate = scope.alloc_f32(geom.ffn_dim)?;
        let up = scope.alloc_f32(geom.ffn_dim)?;
        let ffn_act = scope.alloc_f32(geom.ffn_dim)?;
        let final_hidden = scope.alloc_f32_zeroed(geom.hidden_dim)?;
        let scores_scratch = scope.alloc_f32(end_pos)?;

        let half_rotary = geom.rotary_dim / 2;
        let inv_freq = scope.alloc_f32(half_rotary)?;
        let rope_cos = scope.alloc_f32(half_rotary)?;
        let rope_sin = scope.alloc_f32(half_rotary)?;
        fill_inv_freq_cached(
            geom.rotary_dim,
            self.rope_theta,
            self.rope_scaling.as_ref(),
            end_pos,
            inv_freq,
        )?;
        if pos > 0 {
            compute_rope_cos_sin_compat(pos, geom.rotary_dim, inv_freq, rope_cos, rope_sin)?;
        }

        let max_q8_cols = geom
            .hidden_dim
            .max(geom.total_q)
            .max(geom.ffn_dim)
            .max(self.expert_ffn_dim);
        let small_blocks = max_q8_cols / 32;
        let super_blocks = max_q8_cols / 256;
        let small_raw = scope.alloc_u8(small_blocks.saturating_mul(size_of::<BlockQ8_0>()))?;
        let small_buf = bytes_as_q8_0_blocks_mut(small_raw, small_blocks)?;
        let super_raw = scope.alloc_u8(super_blocks.saturating_mul(size_of::<BlockQ8K>()))?;
        let super_buf = bytes_as_q8_k_blocks_mut(super_raw, super_blocks)?;
        let mut q8_scratch = DecodeQ8Scratch::new(small_buf, super_buf);

        #[expect(
            clippy::cast_precision_loss,
            reason = "head_dim fits comfortably in f32"
        )]
        let attn_scale = 1.0_f32 / (geom.head_d_even as f32).sqrt();

        for (layer, keys) in layer_keys.iter().take(geom.num_layers).enumerate() {
            let layer_cache = cache.and_then(|c| c.layer(layer));
            let (fallback_biases, fb_attn_norm, fb_ffn_norm) =
                if let (None, Some((_, anchor_tok))) = (layer_cache, fallback_meta) {
                    match lookup_fallback_layer_state(anchor_tok, layer) {
                        Some((b, an, fn_)) => (Some(b), an, fn_),
                        None => (None, None, None),
                    }
                } else {
                    (None, None, None)
                };

            self.apply_rmsnorm_batch(
                norm,
                hidden,
                &keys.attn_norm,
                layer_cache
                    .map(|lc| &lc.attn_norm)
                    .or(fb_attn_norm.as_deref()),
                geom.hidden_dim,
                1,
                weights,
            )?;

            if let Some(lc) = layer_cache {
                q8_scratch.invalidate();
                let qkv_act = DecodeActQ8View::quantize_row_in_scope(norm, scope)?;
                project_decode_step_matrix(
                    q,
                    &keys.attn_q,
                    &qkv_act,
                    &mut q8_scratch,
                    geom.total_q,
                    geom.hidden_dim,
                    weights,
                    Some(&*lc.wq),
                    synthetic_mode,
                    1.0,
                )?;
                let q_bias = lc.attn_q_bias.as_ref();
                add_optional_bias(
                    q,
                    &keys.attn_q_bias,
                    q_bias,
                    Some(q_bias.is_some()),
                    geom.total_q,
                    1,
                    weights,
                )?;

                project_decode_step_matrix(
                    k,
                    &keys.attn_k,
                    &qkv_act,
                    &mut q8_scratch,
                    geom.total_kv,
                    geom.hidden_dim,
                    weights,
                    Some(&*lc.wk),
                    synthetic_mode,
                    1.0,
                )?;
                let k_bias = lc.attn_k_bias.as_ref();
                add_optional_bias(
                    k,
                    &keys.attn_k_bias,
                    k_bias,
                    Some(k_bias.is_some()),
                    geom.total_kv,
                    1,
                    weights,
                )?;

                project_decode_step_matrix(
                    v,
                    &keys.attn_v,
                    &qkv_act,
                    &mut q8_scratch,
                    geom.total_kv,
                    geom.hidden_dim,
                    weights,
                    Some(&*lc.wv),
                    synthetic_mode,
                    1.0,
                )?;
                let v_bias = lc.attn_v_bias.as_ref();
                add_optional_bias(
                    v,
                    &keys.attn_v_bias,
                    v_bias,
                    Some(v_bias.is_some()),
                    geom.total_kv,
                    1,
                    weights,
                )?;
            } else {
                // Pre-quantize `norm` lazily once in `q8_scratch` and share across Q, K, and V.
                q8_scratch.invalidate();
                #[cfg(all(feature = "with-kernels", not(miri)))]
                let fused_qkv_ok = try_project_decode_qkv_group_q8_0(
                    q,
                    k,
                    v,
                    &keys.attn_q,
                    &keys.attn_k,
                    &keys.attn_v,
                    norm,
                    &mut q8_scratch,
                    geom.total_q,
                    geom.total_kv,
                    geom.hidden_dim,
                    weights,
                )?;
                #[cfg(not(all(feature = "with-kernels", not(miri))))]
                let fused_qkv_ok = false;
                if !fused_qkv_ok {
                    project_decode_direct(
                        q,
                        &keys.attn_q,
                        norm,
                        &mut q8_scratch,
                        geom.total_q,
                        geom.hidden_dim,
                        weights,
                        synthetic_mode,
                        1.0,
                    )?;
                    project_decode_direct(
                        k,
                        &keys.attn_k,
                        norm,
                        &mut q8_scratch,
                        geom.total_kv,
                        geom.hidden_dim,
                        weights,
                        synthetic_mode,
                        1.0,
                    )?;
                    project_decode_direct(
                        v,
                        &keys.attn_v,
                        norm,
                        &mut q8_scratch,
                        geom.total_kv,
                        geom.hidden_dim,
                        weights,
                        synthetic_mode,
                        1.0,
                    )?;
                }
                add_optional_bias(
                    q,
                    &keys.attn_q_bias,
                    None,
                    fallback_biases.map(CachedLayerBiasFlags::has_q),
                    geom.total_q,
                    1,
                    weights,
                )?;
                add_optional_bias(
                    k,
                    &keys.attn_k_bias,
                    None,
                    fallback_biases.map(CachedLayerBiasFlags::has_k),
                    geom.total_kv,
                    1,
                    weights,
                )?;
                add_optional_bias(
                    v,
                    &keys.attn_v_bias,
                    None,
                    fallback_biases.map(CachedLayerBiasFlags::has_v),
                    geom.total_kv,
                    1,
                    weights,
                )?;
            }

            if !self.should_skip_rope(layer) && pos > 0 {
                apply_rope_with_cos_sin_compat(
                    q,
                    geom.head_d_even,
                    geom.rotary_dim,
                    self.rope_type,
                    rope_cos,
                    rope_sin,
                )?;
                apply_rope_with_cos_sin_compat(
                    k,
                    geom.head_d_even,
                    geom.rotary_dim,
                    self.rope_type,
                    rope_cos,
                    rope_sin,
                )?;
            }

            execute_layer_causal_gqa(
                layer,
                pos,
                1,
                geom,
                attn_scale,
                q,
                k,
                v,
                kv_cache,
                kv_geometry,
                synthetic_mode,
                attn_out,
                scores_scratch,
            )?;

            if let Some(lc) = layer_cache {
                q8_scratch.invalidate();
                let o_act = DecodeActQ8View::quantize_row_in_scope(attn_out, scope)?;
                project_decode_step_matrix(
                    proj_hidden,
                    &keys.attn_output,
                    &o_act,
                    &mut q8_scratch,
                    geom.hidden_dim,
                    geom.total_q,
                    weights,
                    Some(&*lc.wo),
                    false,
                    0.0,
                )?;
                let o_bias = lc.attn_output_bias.as_ref();
                add_optional_bias(
                    proj_hidden,
                    &keys.attn_output_bias,
                    o_bias,
                    Some(o_bias.is_some()),
                    geom.hidden_dim,
                    1,
                    weights,
                )?;
                for (h, &p) in hidden.iter_mut().zip(&*proj_hidden) {
                    *h += p;
                }
            } else if !synthetic_mode || weights.contains_tensor(&keys.attn_output) {
                q8_scratch.invalidate();
                project_decode_direct(
                    proj_hidden,
                    &keys.attn_output,
                    attn_out,
                    &mut q8_scratch,
                    geom.hidden_dim,
                    geom.total_q,
                    weights,
                    false,
                    0.0,
                )?;
                add_optional_bias(
                    proj_hidden,
                    &keys.attn_output_bias,
                    None,
                    fallback_biases.map(CachedLayerBiasFlags::has_o),
                    geom.hidden_dim,
                    1,
                    weights,
                )?;
                for (h, &p) in hidden.iter_mut().zip(&*proj_hidden) {
                    *h += p;
                }
            } else {
                for (i, h) in hidden.iter_mut().enumerate() {
                    *h += attn_out[i % geom.total_q] * 0.05;
                }
            }

            self.apply_rmsnorm_batch(
                norm,
                hidden,
                &keys.ffn_norm,
                layer_cache
                    .map(|lc| &lc.ffn_norm)
                    .or(fb_ffn_norm.as_deref()),
                geom.hidden_dim,
                1,
                weights,
            )?;

            if let Some(lc) = layer_cache {
                q8_scratch.invalidate();
                if let Some(ref moe) = lc.moe {
                    execute_moe_ffn_token(
                        hidden,
                        norm,
                        gate,
                        up,
                        ffn_act,
                        proj_hidden,
                        keys,
                        geom.hidden_dim,
                        moe.expert_ffn_dim,
                        moe.expert_count,
                        self.expert_used_count.max(1).min(moe.expert_count),
                        weights,
                        Some(&*moe.router),
                        moe.has_shared_expert
                            .then_some((&*lc.wgate, &*lc.wup, &*lc.wdown)),
                        &mut q8_scratch,
                    )?;
                } else {
                    let ffn_act_view = DecodeActQ8View::quantize_row_in_scope(norm, scope)?;
                    project_decode_step_matrix(
                        gate,
                        &keys.ffn_gate,
                        &ffn_act_view,
                        &mut q8_scratch,
                        geom.ffn_dim,
                        geom.hidden_dim,
                        weights,
                        Some(&*lc.wgate),
                        synthetic_mode,
                        1.0,
                    )?;
                    project_decode_step_matrix(
                        up,
                        &keys.ffn_up,
                        &ffn_act_view,
                        &mut q8_scratch,
                        geom.ffn_dim,
                        geom.hidden_dim,
                        weights,
                        Some(&*lc.wup),
                        synthetic_mode,
                        0.5,
                    )?;
                    swiglu_compat(ffn_act, gate, up)?;

                    q8_scratch.invalidate();
                    let down_act = DecodeActQ8View::quantize_row_in_scope(ffn_act, scope)?;
                    project_decode_step_matrix(
                        proj_hidden,
                        &keys.ffn_down,
                        &down_act,
                        &mut q8_scratch,
                        geom.hidden_dim,
                        geom.ffn_dim,
                        weights,
                        Some(&*lc.wdown),
                        false,
                        0.0,
                    )?;
                    for (h, &p) in hidden.iter_mut().zip(&*proj_hidden) {
                        *h += p;
                    }
                }
            } else if self.expert_count > 0 && weights.contains_tensor(&keys.ffn_gate_exps) {
                let gate_exps = weights.tensor(&keys.ffn_gate_exps)?;
                let (exp_ffn, exp_count) = resolve_3d_expert_dims(&gate_exps, geom.hidden_dim)?;
                q8_scratch.invalidate();
                execute_moe_ffn_token(
                    hidden,
                    norm,
                    gate,
                    up,
                    ffn_act,
                    proj_hidden,
                    keys,
                    geom.hidden_dim,
                    exp_ffn,
                    exp_count,
                    self.expert_used_count.max(1).min(exp_count),
                    weights,
                    None,
                    None,
                    &mut q8_scratch,
                )?;
            } else {
                q8_scratch.invalidate();
                #[cfg(all(feature = "with-kernels", not(miri)))]
                let fused_gu_ok = if !synthetic_mode || weights.contains_tensor(&keys.ffn_down) {
                    try_project_decode_swiglu_q8_0(
                        ffn_act,
                        &keys.ffn_gate,
                        &keys.ffn_up,
                        norm,
                        &mut q8_scratch,
                        geom.ffn_dim,
                        geom.hidden_dim,
                        weights,
                    )?
                } else {
                    false
                };
                #[cfg(not(all(feature = "with-kernels", not(miri))))]
                let fused_gu_ok = false;
                if !fused_gu_ok {
                    #[cfg(all(feature = "with-kernels", not(miri)))]
                    let pair_ok = try_project_decode_pair_q8_0(
                        gate,
                        up,
                        &keys.ffn_gate,
                        &keys.ffn_up,
                        norm,
                        &mut q8_scratch,
                        geom.ffn_dim,
                        geom.hidden_dim,
                        weights,
                    )?;
                    #[cfg(not(all(feature = "with-kernels", not(miri))))]
                    let pair_ok = false;
                    if !pair_ok {
                        project_decode_direct(
                            gate,
                            &keys.ffn_gate,
                            norm,
                            &mut q8_scratch,
                            geom.ffn_dim,
                            geom.hidden_dim,
                            weights,
                            synthetic_mode,
                            1.0,
                        )?;
                        project_decode_direct(
                            up,
                            &keys.ffn_up,
                            norm,
                            &mut q8_scratch,
                            geom.ffn_dim,
                            geom.hidden_dim,
                            weights,
                            synthetic_mode,
                            0.5,
                        )?;
                    }
                    swiglu_compat(ffn_act, gate, up)?;
                }

                if !synthetic_mode || weights.contains_tensor(&keys.ffn_down) {
                    q8_scratch.invalidate();
                    project_decode_direct(
                        proj_hidden,
                        &keys.ffn_down,
                        ffn_act,
                        &mut q8_scratch,
                        geom.hidden_dim,
                        geom.ffn_dim,
                        weights,
                        false,
                        0.0,
                    )?;
                    for (h, &p) in hidden.iter_mut().zip(&*proj_hidden) {
                        *h += p;
                    }
                } else {
                    for (i, h) in hidden.iter_mut().enumerate() {
                        *h += ffn_act[i % geom.ffn_dim] * 0.01;
                    }
                }
            }
        }

        let fb_out_norm = if let (None, Some((_, anchor_tok))) = (cache, fallback_meta) {
            lookup_fallback_output_norm(anchor_tok)
        } else {
            None
        };
        self.apply_rmsnorm_batch(
            final_hidden,
            hidden,
            "output_norm.weight",
            cache
                .map(ModelRepackCache::output_norm)
                .or(fb_out_norm.as_deref()),
            geom.hidden_dim,
            1,
            weights,
        )?;

        if logits.is_empty() {
            if weights.tensor_count() > 0
                && cache.is_none()
                && fallback_has_output.is_none()
                && !weights.contains_tensor("output.weight")
                && !weights.contains_tensor("token_embd.weight")
            {
                return Err(missing_tensor_err("output.weight"));
            }
            return Ok(());
        }

        if let Some(c) = cache {
            return match c.lm_head() {
                LmHeadCache::Repacked(cached) => {
                    let lm_act = DecodeActQ8View::quantize_row_in_scope(final_hidden, scope)?;
                    cached.gemv_with_act_view(logits, &lm_act, true)
                }
                LmHeadCache::StreamingUntied => {
                    let output_weight = weights.tensor("output.weight")?;
                    q8_scratch.invalidate();
                    gemv_decode_projection(logits, &output_weight, final_hidden, &mut q8_scratch)
                }
                LmHeadCache::StreamingTied => {
                    let tied_weight = weights.tensor("token_embd.weight")?;
                    q8_scratch.invalidate();
                    gemv_decode_projection(logits, &tied_weight, final_hidden, &mut q8_scratch)
                }
            };
        }

        let has_output =
            fallback_has_output.unwrap_or_else(|| weights.contains_tensor("output.weight"));
        if has_output {
            let output_weight = weights.tensor("output.weight")?;
            q8_scratch.invalidate();
            return gemv_decode_projection(logits, &output_weight, final_hidden, &mut q8_scratch);
        }
        if fallback_has_output == Some(false) || weights.contains_tensor("token_embd.weight") {
            let tied_weight = weights.tensor("token_embd.weight")?;
            q8_scratch.invalidate();
            return gemv_decode_projection(logits, &tied_weight, final_hidden, &mut q8_scratch);
        }
        if weights.tensor_count() > 0 {
            return Err(missing_tensor_err("output.weight"));
        }

        logits.fill(0.0);
        let bias = (final_hidden.first().copied().unwrap_or(0.0).abs() % 0.25) * 0.01;
        let next_slot = (usize::try_from(token).unwrap_or(0) + 1) % logits.len();
        logits[next_slot] = 2.0 + bias;
        Ok(())
    }

    pub(crate) fn resolve_rotary_dim(&self, head_d_even: usize) -> Result<usize, K3Error> {
        let Some(rd) = self.rotary_dim else {
            return Ok(head_d_even);
        };
        if rd < 2 || rd % 2 != 0 || rd > head_d_even {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.architecture_id().to_owned(),
                reason: format!(
                    "invalid rotary_dim {rd} for head_dim {head_d_even} (must be even and within 2..={head_d_even})"
                ),
            });
        }
        Ok(rd)
    }

    pub(crate) fn resolve_geometry(
        &self,
        weights: &dyn ModelWeights,
        logits_len: usize,
    ) -> Result<EffectiveGeometry, K3Error> {
        if weights.tensor_count() == 0 {
            let hidden_dim = self.hidden_dim.max(16);
            let ffn_dim = self.ffn_dim.max(16);
            let n_heads_q = self.n_heads_q.max(1);
            let n_heads_kv = self.n_heads_kv.max(1);
            let hd = self.head_dim.max(2);
            let head_d_even = if hd % 2 == 0 { hd } else { hd - 1 };
            let rotary_dim = self.resolve_rotary_dim(head_d_even)?;
            return Ok(EffectiveGeometry {
                num_layers: self.num_layers,
                hidden_dim,
                ffn_dim,
                n_heads_q,
                n_heads_kv,
                head_d_even,
                rotary_dim,
                total_q: n_heads_q * head_d_even,
                total_kv: n_heads_kv * head_d_even,
            });
        }

        let hidden_dim = self.resolve_live_hidden_dim(weights, logits_len)?;
        let num_layers = Self::resolve_live_num_layers(weights)?;
        let (n_heads_q, n_heads_kv, head_d_even) = self.resolve_live_heads(weights, hidden_dim)?;
        let rotary_dim = self.resolve_rotary_dim(head_d_even)?;

        let ffn_dim = if weights.contains_tensor("blk.0.ffn_gate.weight") {
            let t = weights.tensor("blk.0.ffn_gate.weight")?;
            resolve_2d_dims(&t, hidden_dim)?.0
        } else if weights.contains_tensor("blk.0.ffn_up.weight") {
            let t = weights.tensor("blk.0.ffn_up.weight")?;
            resolve_2d_dims(&t, hidden_dim)?.0
        } else if weights.contains_tensor("blk.0.ffn_down.weight") {
            let t = weights.tensor("blk.0.ffn_down.weight")?;
            let shape = t.shape();
            if shape.len() == 2 {
                if shape[0] == hidden_dim {
                    shape[1]
                } else if shape[1] == hidden_dim {
                    shape[0]
                } else {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: "blk.0.ffn_down.weight".to_owned(),
                        offset: t.offset(),
                        byte_len: t.byte_len(),
                        buffer_len: t.as_bytes().len(),
                        reason: format!(
                            "ffn_down shape {shape:?} does not match hidden_dim {hidden_dim}"
                        ),
                    });
                }
            } else {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "blk.0.ffn_down.weight".to_owned(),
                    offset: t.offset(),
                    byte_len: t.byte_len(),
                    buffer_len: t.as_bytes().len(),
                    reason: format!("expected 2D tensor for blk.0.ffn_down.weight, got {shape:?}"),
                });
            }
        } else if weights.contains_tensor("blk.0.ffn_gate_exps.weight") {
            let t = weights.tensor("blk.0.ffn_gate_exps.weight")?;
            resolve_3d_expert_dims(&t, hidden_dim)?.0
        } else if weights.contains_tensor("blk.0.ffn_up_exps.weight") {
            let t = weights.tensor("blk.0.ffn_up_exps.weight")?;
            resolve_3d_expert_dims(&t, hidden_dim)?.0
        } else if weights.contains_tensor("blk.0.ffn_gate_shexp.weight") {
            let t = weights.tensor("blk.0.ffn_gate_shexp.weight")?;
            resolve_2d_dims(&t, hidden_dim)?.0
        } else {
            return Err(missing_tensor_err("blk.0.ffn_gate.weight"));
        };

        Ok(EffectiveGeometry {
            num_layers,
            hidden_dim,
            ffn_dim,
            n_heads_q,
            n_heads_kv,
            head_d_even,
            rotary_dim,
            total_q: n_heads_q * head_d_even,
            total_kv: n_heads_kv * head_d_even,
        })
    }

    fn resolve_live_hidden_dim(
        &self,
        weights: &dyn ModelWeights,
        logits_len: usize,
    ) -> Result<usize, K3Error> {
        if weights.contains_tensor("blk.0.attn_norm.weight") {
            return Ok(weights.tensor("blk.0.attn_norm.weight")?.num_elements());
        }
        if weights.contains_tensor("output_norm.weight") {
            return Ok(weights.tensor("output_norm.weight")?.num_elements());
        }
        if weights.contains_tensor("token_embd.weight") {
            let emb = weights.tensor("token_embd.weight")?;
            let shape = emb.shape();
            if shape.len() == 2 {
                if logits_len > 0 && shape[1] == logits_len && shape[0] != logits_len {
                    return Ok(shape[0]);
                }
                if logits_len > 0 && shape[0] == logits_len && shape[1] != logits_len {
                    return Ok(shape[1]);
                }
                if shape[0] == self.hidden_dim || shape[1] == self.hidden_dim {
                    return Ok(self.hidden_dim);
                }
                return Ok(shape[0]);
            }
        }
        if weights.contains_tensor("blk.0.attn_q.weight") {
            let q = weights.tensor("blk.0.attn_q.weight")?;
            let shape = q.shape();
            if shape.len() == 2 {
                if shape[0] == self.hidden_dim || shape[1] == self.hidden_dim {
                    return Ok(self.hidden_dim);
                }
                if let Some((blk_elems, _)) = quant_block_geometry(q.quant())
                    && blk_elems > 1
                {
                    if shape[0] % blk_elems == 0 && shape[1] % blk_elems != 0 {
                        return Ok(shape[0]);
                    }
                    if shape[1] % blk_elems == 0 && shape[0] % blk_elems != 0 {
                        return Ok(shape[1]);
                    }
                }
                return Ok(shape[0]);
            }
        }
        Err(missing_tensor_err("blk.0.attn_norm.weight"))
    }

    fn resolve_live_num_layers(weights: &dyn ModelWeights) -> Result<usize, K3Error> {
        let probed = probe_live_layer_count(weights, 512);
        if probed > 0 {
            Ok(probed)
        } else {
            Err(missing_tensor_err("blk.0.attn_norm.weight"))
        }
    }

    fn resolve_heads_from_totals(
        &self,
        q_rows: usize,
        k_rows: usize,
    ) -> Result<(usize, usize, usize), K3Error> {
        let hd_default = {
            let d = self.head_dim.max(2);
            if d % 2 == 0 { d } else { d - 1 }
        };
        let cur_q = self.n_heads_q.max(1);
        let cur_kv = self.n_heads_kv.max(1);
        if cur_q * hd_default == q_rows && cur_kv * hd_default == k_rows && cur_q % cur_kv == 0 {
            return Ok((cur_q, cur_kv, hd_default));
        }

        let g = gcd_usize(q_rows, k_rows);
        let candidates = [
            hd_default,
            128,
            64,
            96,
            80,
            48,
            32,
            16,
            8,
            4,
            if g >= 2 && g % 2 == 0 { g } else { 2 },
            2,
        ];
        for cand in candidates {
            if cand >= 2
                && cand % 2 == 0
                && q_rows >= cand
                && k_rows >= cand
                && q_rows % cand == 0
                && k_rows % cand == 0
            {
                let nq = q_rows / cand;
                let nkv = k_rows / cand;
                if nkv > 0 && nq % nkv == 0 {
                    return Ok((nq, nkv, cand));
                }
            }
        }

        Err(K3Error::CapabilityMismatch {
            architecture: self.architecture_id().to_owned(),
            reason: format!(
                "unable to resolve valid even head_dim for q_rows={q_rows}, k_rows={k_rows}"
            ),
        })
    }

    fn resolve_live_heads(
        &self,
        weights: &dyn ModelWeights,
        hidden_dim: usize,
    ) -> Result<(usize, usize, usize), K3Error> {
        if !weights.contains_tensor("blk.0.attn_q.weight") {
            return Err(missing_tensor_err("blk.0.attn_q.weight"));
        }
        if !weights.contains_tensor("blk.0.attn_k.weight") {
            return Err(missing_tensor_err("blk.0.attn_k.weight"));
        }

        let q_tensor = weights.tensor("blk.0.attn_q.weight")?;
        let q_rows = resolve_2d_dims(&q_tensor, hidden_dim)?.0;
        let k_tensor = weights.tensor("blk.0.attn_k.weight")?;
        let k_rows = resolve_2d_dims(&k_tensor, hidden_dim)?.0;

        self.resolve_heads_from_totals(q_rows, k_rows)
    }

    pub(crate) fn embed_tokens(
        tokens: &[u32],
        hidden_batch: &mut [f32],
        hidden_dim: usize,
        weights: &dyn ModelWeights,
        bind_fallback_anchor: bool,
    ) -> Result<(), K3Error> {
        if weights.contains_tensor("token_embd.weight") {
            let emb_tensor = weights.tensor("token_embd.weight")?;
            if bind_fallback_anchor {
                set_active_model_anchor(&emb_tensor);
            }
            let (vocab_rows, _) = resolve_2d_dims(&emb_tensor, hidden_dim)?;
            for (t_idx, &tok_id) in tokens.iter().enumerate() {
                let row_idx = usize::try_from(tok_id).map_err(|_| K3Error::TensorBoundsError {
                    tensor_name: "token_embd.weight".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: emb_tensor.byte_len(),
                    reason: format!("token_id {tok_id} overflows usize"),
                })?;
                if row_idx >= vocab_rows {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: "token_embd.weight".to_owned(),
                        offset: row_idx,
                        byte_len: hidden_dim,
                        buffer_len: vocab_rows,
                        reason: format!(
                            "token_id {tok_id} out of vocabulary bounds [0..{vocab_rows})"
                        ),
                    });
                }
                let dst = &mut hidden_batch[t_idx * hidden_dim..(t_idx + 1) * hidden_dim];
                decode_row_to_f32(&emb_tensor, row_idx, hidden_dim, dst)?;
            }
        } else if weights.tensor_count() == 0 {
            for (t_idx, &tok_id) in tokens.iter().enumerate() {
                #[expect(clippy::cast_precision_loss, reason = "token_id modulo 17 fits in f32")]
                let base_val = ((tok_id % 17) as f32) * 0.1 + 0.5;
                hidden_batch[t_idx * hidden_dim..(t_idx + 1) * hidden_dim].fill(base_val);
            }
        } else {
            return Err(missing_tensor_err("token_embd.weight"));
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "passes explicit cached 1D norm or fallback tensor name alongside batch dimensions"
    )]
    pub(crate) fn apply_rmsnorm_batch(
        &self,
        output: &mut [f32],
        input: &[f32],
        norm_name: &str,
        cached_norm: Option<&Aligned128F32>,
        dim: usize,
        m: usize,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let owned_fallback;
        let w_f32: &[f32] = if let Some(cached) = cached_norm {
            cached.as_slice()
        } else {
            if !weights.contains_tensor(norm_name) {
                if weights.tensor_count() == 0 {
                    output.copy_from_slice(input);
                    return Ok(());
                }
                return Err(missing_tensor_err(norm_name));
            }
            let norm_tensor = weights.tensor(norm_name)?;
            owned_fallback = get_or_decode_1d_f32(&norm_tensor, dim, true)?;
            owned_fallback.as_slice()
        };
        let eps = self.rms_eps.max(1.0e-7);

        #[cfg(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        ))]
        {
            if m.saturating_mul(dim) < 524_288 {
                for tok in 0..m {
                    let in_row = &input[tok * dim..(tok + 1) * dim];
                    let out_row = &mut output[tok * dim..(tok + 1) * dim];
                    rmsnorm_row(out_row, in_row, w_f32, eps)?;
                }
                return Ok(());
            }
            let out_addr = output.as_mut_ptr() as usize;
            let has_err = core::sync::atomic::AtomicBool::new(false);
            if jero_kernels_rvv::try_parallel_for_m5(m, |tok| {
                if has_err.load(core::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let start = tok * dim;
                // SAFETY: Each `tok` writes a disjoint `[start..start + dim]` row.
                let out_row = unsafe {
                    core::slice::from_raw_parts_mut((out_addr as *mut f32).add(start), dim)
                };
                if rmsnorm_row(out_row, &input[start..start + dim], w_f32, eps).is_err() {
                    has_err.store(true, core::sync::atomic::Ordering::Release);
                }
            }) {
                if has_err.load(core::sync::atomic::Ordering::Acquire) {
                    return Err(missing_tensor_err(norm_name));
                }
                return Ok(());
            }
        }

        #[cfg(all(
            not(miri),
            not(all(feature = "with-kernels", target_os = "macos", target_arch = "aarch64"))
        ))]
        if m >= 2 && dim > 0 {
            use rayon::prelude::*;
            return output[..m * dim]
                .par_chunks_exact_mut(dim)
                .zip(input[..m * dim].par_chunks_exact(dim))
                .try_for_each(|(out_row, in_row)| rmsnorm_row(out_row, in_row, w_f32, eps));
        }

        for tok in 0..m {
            let in_row = &input[tok * dim..(tok + 1) * dim];
            let out_row = &mut output[tok * dim..(tok + 1) * dim];
            rmsnorm_row(out_row, in_row, w_f32, eps)?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates full batched transformer block across QKV, biases, RoPE, KV-cache GQA, and SwiGLU"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal batched forward accepts explicit optional model-scoped cache"
    )]
    fn execute_batch_forward(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv_cache: &mut [f32],
        kv_geometry: Option<KvGeometry>,
        weights: &dyn ModelWeights,
        logits_len: usize,
        compute_logits: bool,
        cache: Option<&ModelRepackCache>,
    ) -> Result<Vec<f32>, K3Error> {
        let m = tokens.len();
        let geom = self.resolve_geometry(weights, logits_len)?;
        validate_cache_geometry(geom, cache)?;
        if m == 0 {
            return Ok(if compute_logits {
                vec![0.0_f32; geom.hidden_dim]
            } else {
                Vec::new()
            });
        }

        let key_table_arc: std::sync::Arc<LayerKeyTable>;
        let layer_keys = if let Some(c) = cache {
            c.layer_keys().as_slice()
        } else {
            key_table_arc = ensure_global_layer_keys(geom.num_layers);
            key_table_arc.as_slice()
        };

        let synthetic_mode = weights.tensor_count() == 0;
        let end_pos = start_pos + m;
        let mut hidden_batch = vec![0.0_f32; m * geom.hidden_dim];
        Self::embed_tokens(
            tokens,
            &mut hidden_batch,
            geom.hidden_dim,
            weights,
            cache.is_none(),
        )?;

        let inv_freq = get_or_compute_inv_freq_vec(
            geom.rotary_dim,
            self.rope_theta,
            self.rope_scaling.as_ref(),
            end_pos,
        )?;

        let mut norm_batch = vec![0.0_f32; m * geom.hidden_dim];
        let mut q_batch = vec![0.0_f32; m * geom.total_q];
        let mut k_batch = vec![0.0_f32; m * geom.total_kv];
        let mut v_batch = vec![0.0_f32; m * geom.total_kv];
        let mut attn_out_batch = vec![0.0_f32; m * geom.total_q];
        let mut proj_hidden_batch = vec![0.0_f32; m * geom.hidden_dim];
        let mut gate_batch = vec![0.0_f32; m * geom.ffn_dim];
        let mut up_batch = vec![0.0_f32; m * geom.ffn_dim];
        let mut ffn_act_batch = vec![0.0_f32; m * geom.ffn_dim];
        let mut scores_scratch = vec![0.0_f32; end_pos];
        let mut shared_hidden_act = QuantizedBatchAct::new();
        let mut shared_q_act = QuantizedBatchAct::new();
        let mut shared_ffn_act = QuantizedBatchAct::new();
        #[cfg(feature = "with-kernels")]
        let mut shared_prequant = PreQuantizedInput::new();
        let cached_exp_ffn = cache
            .and_then(|c| {
                (0..geom.num_layers)
                    .filter_map(|l| c.layer(l)?.moe.as_ref().map(|m| m.expert_ffn_dim))
                    .max()
            })
            .unwrap_or(0);
        let has_moe = self.expert_count > 0
            || cached_exp_ffn > 0
            || (cache.is_none() && weights.contains_tensor("blk.0.ffn_gate_exps.weight"));
        let (mut small_q8_buf, mut super_q8k_buf) = if (m < 4 && cache.is_none()) || has_moe {
            let max_exp_ffn = self.expert_ffn_dim.max(cached_exp_ffn);
            let small_cols = [geom.hidden_dim, geom.total_q, geom.ffn_dim, max_exp_ffn]
                .into_iter()
                .filter(|&c| c % 32 == 0)
                .max()
                .unwrap_or(0);
            let super_cols = [geom.hidden_dim, geom.total_q, geom.ffn_dim, max_exp_ffn]
                .into_iter()
                .filter(|&c| c % 256 == 0)
                .max()
                .unwrap_or(0);
            (
                vec![BlockQ8_0::ZERO; small_cols / 32],
                vec![BlockQ8K::ZERO; super_cols / 256],
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut direct_q8_scratch = DecodeQ8Scratch::new(&mut small_q8_buf, &mut super_q8k_buf);

        #[expect(
            clippy::cast_precision_loss,
            reason = "head_dim fits comfortably in f32"
        )]
        let attn_scale = 1.0_f32 / (geom.head_d_even as f32).sqrt();

        for (layer, keys) in layer_keys.iter().enumerate().take(geom.num_layers) {
            let layer_cache = cache.and_then(|c| c.layer(layer));

            // 1. Pre-Attention RMSNorm
            self.apply_rmsnorm_batch(
                &mut norm_batch,
                &hidden_batch,
                &keys.attn_norm,
                layer_cache.map(|lc| &lc.attn_norm),
                geom.hidden_dim,
                m,
                weights,
            )?;

            // 2. Batched Q, K, V projections sharing reusable pre-quantized activation scratch
            project_qkv_layer(
                keys,
                &norm_batch,
                &mut q_batch,
                &mut k_batch,
                &mut v_batch,
                geom,
                m,
                weights,
                layer_cache,
                &mut shared_hidden_act,
                #[cfg(feature = "with-kernels")]
                &mut shared_prequant,
                &mut direct_q8_scratch,
            )?;

            // 3. Rotary Position Embeddings on BOTH Q and K
            if !self.should_skip_rope(layer) {
                for tok in 0..m {
                    let pos = start_pos + tok;
                    apply_rope_compat(
                        &mut q_batch[tok * geom.total_q..(tok + 1) * geom.total_q],
                        geom.head_d_even,
                        geom.rotary_dim,
                        self.rope_type,
                        pos,
                        &inv_freq,
                    )?;
                    apply_rope_compat(
                        &mut k_batch[tok * geom.total_kv..(tok + 1) * geom.total_kv],
                        geom.head_d_even,
                        geom.rotary_dim,
                        self.rope_type,
                        pos,
                        &inv_freq,
                    )?;
                }
            }

            // 4. Batched KV Cache Append (`[start_pos..end_pos]`) & Causal GQA Attention
            execute_layer_causal_gqa(
                layer,
                start_pos,
                m,
                geom,
                attn_scale,
                &q_batch,
                &k_batch,
                &v_batch,
                kv_cache,
                kv_geometry,
                synthetic_mode,
                &mut attn_out_batch,
                &mut scores_scratch,
            )?;

            // 5. Batched Attention Output Projection & Residual Connection
            #[cfg(feature = "with-kernels")]
            shared_prequant.begin_batch(m, geom.total_q);
            if let Some(lc) = layer_cache {
                let wo_act = if lc.wo.uses_repacked_storage() {
                    shared_q_act.quantize_into(&attn_out_batch, m, geom.total_q)?;
                    Some(&shared_q_act)
                } else {
                    None
                };
                #[cfg(feature = "with-kernels")]
                lc.wo.project_batch_with_act_and_prequant(
                    &mut proj_hidden_batch,
                    &attn_out_batch,
                    wo_act,
                    Some(&mut shared_prequant),
                    m,
                    true,
                )?;
                #[cfg(not(feature = "with-kernels"))]
                lc.wo.project_batch_with_act(
                    &mut proj_hidden_batch,
                    &attn_out_batch,
                    wo_act,
                    m,
                    true,
                )?;
                add_optional_bias(
                    &mut proj_hidden_batch,
                    &keys.attn_output_bias,
                    lc.attn_output_bias.as_ref(),
                    Some(lc.attn_output_bias.is_some()),
                    geom.hidden_dim,
                    m,
                    weights,
                )?;
                for (h, &p) in hidden_batch.iter_mut().zip(&proj_hidden_batch) {
                    *h += p;
                }
            } else {
                let attn_out_name = &keys.attn_output;
                if weights.contains_tensor(attn_out_name) {
                    project_batch_direct(
                        &mut proj_hidden_batch,
                        attn_out_name,
                        &attn_out_batch,
                        &mut direct_q8_scratch,
                        #[cfg(feature = "with-kernels")]
                        &mut shared_prequant,
                        geom.hidden_dim,
                        geom.total_q,
                        m,
                        weights,
                        0.0,
                    )?;
                    add_optional_bias(
                        &mut proj_hidden_batch,
                        &keys.attn_output_bias,
                        None,
                        None,
                        geom.hidden_dim,
                        m,
                        weights,
                    )?;
                    for (h, &p) in hidden_batch.iter_mut().zip(&proj_hidden_batch) {
                        *h += p;
                    }
                } else if synthetic_mode {
                    for tok in 0..m {
                        let h_row =
                            &mut hidden_batch[tok * geom.hidden_dim..(tok + 1) * geom.hidden_dim];
                        let a_row = &attn_out_batch[tok * geom.total_q..(tok + 1) * geom.total_q];
                        for (i, h) in h_row.iter_mut().enumerate() {
                            *h += a_row[i % geom.total_q] * 0.05;
                        }
                    }
                } else {
                    return Err(missing_tensor_err(attn_out_name));
                }
            }

            // 6. Pre-FFN RMSNorm
            self.apply_rmsnorm_batch(
                &mut norm_batch,
                &hidden_batch,
                &keys.ffn_norm,
                layer_cache.map(|lc| &lc.ffn_norm),
                geom.hidden_dim,
                m,
                weights,
            )?;

            // 7. Batched SwiGLU FFN & Residual Connection
            execute_layer_swiglu_ffn(
                keys,
                &norm_batch,
                &mut gate_batch,
                &mut up_batch,
                &mut ffn_act_batch,
                &mut proj_hidden_batch,
                &mut hidden_batch,
                geom,
                m,
                weights,
                layer_cache,
                self.expert_used_count,
                &mut shared_hidden_act,
                &mut shared_ffn_act,
                #[cfg(feature = "with-kernels")]
                &mut shared_prequant,
                &mut direct_q8_scratch,
            )?;
        }

        if !compute_logits {
            return Ok(Vec::new());
        }

        // Final output RMSNorm is only required for the last token row (m - 1)
        let last_in = &hidden_batch[(m - 1) * geom.hidden_dim..m * geom.hidden_dim];
        let mut final_hidden = vec![0.0_f32; geom.hidden_dim];
        self.apply_rmsnorm_batch(
            &mut final_hidden,
            last_in,
            "output_norm.weight",
            cache.map(ModelRepackCache::output_norm),
            geom.hidden_dim,
            1,
            weights,
        )?;

        Ok(final_hidden)
    }

    pub(crate) fn project_logits(
        ctx: &mut ExecutionContext<'_>,
        hidden: &[f32],
        weights: &dyn ModelWeights,
        synthetic_decode_tok: Option<u32>,
        cache: Option<&ModelRepackCache>,
    ) -> Result<(), K3Error> {
        if let Some(c) = cache {
            return match c.lm_head() {
                LmHeadCache::Repacked(cached) => cached.gemv_rows(ctx.logits_mut(), hidden, true),
                LmHeadCache::StreamingUntied => {
                    let output_weight = weights.tensor("output.weight")?;
                    let layout = PhaseLayout::default();
                    project_lm_head_row_split(ctx.logits_mut(), hidden, &output_weight, &layout)
                }
                LmHeadCache::StreamingTied => {
                    let tied_weight = weights.tensor("token_embd.weight")?;
                    let layout = PhaseLayout::default();
                    project_lm_head_row_split(ctx.logits_mut(), hidden, &tied_weight, &layout)
                }
            };
        }
        if weights.contains_tensor("output.weight") {
            let output_weight = weights.tensor("output.weight")?;
            let layout = PhaseLayout::default();
            return project_lm_head_row_split(ctx.logits_mut(), hidden, &output_weight, &layout);
        }
        if weights.contains_tensor("token_embd.weight") {
            let tied_weight = weights.tensor("token_embd.weight")?;
            let layout = PhaseLayout::default();
            return project_lm_head_row_split(ctx.logits_mut(), hidden, &tied_weight, &layout);
        }
        if weights.tensor_count() > 0 {
            return Err(missing_tensor_err("output.weight"));
        }

        let logits = ctx.logits_mut();
        if !logits.is_empty() {
            logits.fill(0.0);
            let bias = (hidden.first().copied().unwrap_or(0.0).abs() % 0.25) * 0.01;
            if let Some(tok) = synthetic_decode_tok {
                let next_slot = (usize::try_from(tok).unwrap_or(0) + 1) % logits.len();
                logits[next_slot] = 2.0 + bias;
            } else {
                let target_slot = if logits.len() > 9 { 9 } else { 0 };
                logits[target_slot] = 1.0 + bias;
            }
        }
        Ok(())
    }

    pub(crate) fn validate_model_for_arch(
        &self,
        expected_arch: &'static str,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let arch = metadata.architecture();
        if arch != expected_arch {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("expected architecture '{expected_arch}', got '{arch}'"),
            });
        }
        self.validate_model_body(arch, metadata, weights)
    }

    pub(crate) fn validate_model_body(
        &self,
        arch: &str,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        if self.n_heads_kv == 0
            || self.n_heads_q < self.n_heads_kv
            || self.n_heads_q % self.n_heads_kv != 0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "invalid GQA head counts: n_heads_q={} must be divisible by non-zero n_heads_kv={}",
                    self.n_heads_q, self.n_heads_kv
                ),
            });
        }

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
            let hd = self.head_dim.max(2);
            let hd_even = if hd % 2 == 0 { hd } else { hd - 1 };
            let _ = self.resolve_rotary_dim(hd_even)?;
            return Ok(());
        }

        let geom = self.resolve_geometry(weights, 0)?;
        let check_resident = |name: &str| -> Result<(), K3Error> {
            let view = weights.tensor(name)?;
            if !self.supports_quant(view.quant()) {
                return Err(K3Error::unsupported_tensor_quant(arch, name, view.quant()));
            }
            Ok(())
        };

        check_resident("token_embd.weight")?;
        check_resident("output_norm.weight")?;
        if weights.contains_tensor("output.weight") {
            check_resident("output.weight")?;
        }

        let layer_keys = ensure_global_layer_keys(geom.num_layers);
        for keys in layer_keys.as_slice().iter().take(geom.num_layers) {
            for required in [
                &keys.attn_norm,
                &keys.attn_q,
                &keys.attn_k,
                &keys.attn_v,
                &keys.attn_output,
                &keys.ffn_norm,
            ] {
                check_resident(required)?;
            }
            validate_layer_ffn(keys, weights, &check_resident)?;
            for opt_bias in [
                &keys.attn_q_bias,
                &keys.attn_k_bias,
                &keys.attn_v_bias,
                &keys.attn_output_bias,
            ] {
                if weights.contains_tensor(opt_bias) {
                    check_resident(opt_bias)?;
                }
            }
        }

        Ok(())
    }
}

impl ArchRecipe for LlamaRecipe {
    fn architecture_id(&self) -> &'static str {
        self.architecture
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        matches!(
            quant,
            QuantType::F32
                | QuantType::F16
                | QuantType::BF16
                | QuantType::Q4_0
                | QuantType::Q5_0
                | QuantType::Q8_0
                | QuantType::Q4_K_M
                | QuantType::Q5_K
                | QuantType::Q6_K
        ) || (cfg!(feature = "with-kernels")
            && matches!(
                quant,
                QuantType::Q4_1
                    | QuantType::Q5_1
                    | QuantType::Q2_K
                    | QuantType::Q3_K
                    | QuantType::IQ4_NL
                    | QuantType::IQ2_XXS
                    | QuantType::IQ2_XS
                    | QuantType::IQ2_S
                    | QuantType::IQ1_S
                    | QuantType::IQ1_M
                    | QuantType::IQ3_XXS
                    | QuantType::IQ3_S
                    | QuantType::IQ4_XS
            ))
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let arch = metadata.architecture();
        if !matches!(arch, "llama" | "llama4" | "qwen2") {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "LlamaRecipe supports 'llama', 'llama4', and 'qwen2', got '{arch}'"
                ),
            });
        }
        self.validate_model_body(arch, metadata, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.prefill_step_inner(ctx, weights, None)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.decode_step_inner(ctx, weights, None)
    }
}

fn validate_layer_ffn(
    keys: &LayerTensorKeys,
    weights: &dyn ModelWeights,
    check_resident: &impl Fn(&str) -> Result<(), K3Error>,
) -> Result<(), K3Error> {
    if weights.contains_tensor(&keys.ffn_gate_exps) {
        for required_moe in [
            &keys.ffn_gate_inp,
            &keys.ffn_gate_exps,
            &keys.ffn_up_exps,
            &keys.ffn_down_exps,
        ] {
            check_resident(required_moe)?;
        }
        for opt_shexp in [
            &keys.ffn_gate_shexp,
            &keys.ffn_up_shexp,
            &keys.ffn_down_shexp,
        ] {
            if weights.contains_tensor(opt_shexp) {
                check_resident(opt_shexp)?;
            }
        }
    } else {
        for required_dense in [&keys.ffn_gate, &keys.ffn_up, &keys.ffn_down] {
            check_resident(required_dense)?;
        }
    }
    Ok(())
}

fn validate_cache_geometry(
    geom: EffectiveGeometry,
    cache: Option<&ModelRepackCache>,
) -> Result<(), K3Error> {
    if let Some(c) = cache
        && (c.num_layers() != geom.num_layers
            || c.hidden_dim() != geom.hidden_dim
            || c.ffn_dim() != geom.ffn_dim
            || c.total_q() != geom.total_q
            || c.total_kv() != geom.total_kv)
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "ModelRepackCache".to_owned(),
            offset: 0,
            byte_len: c.hidden_dim(),
            buffer_len: geom.hidden_dim,
            reason: format!(
                "ModelRepackCache geometry (layers={}, hidden={}, ffn={}, q={}, kv={}) mismatches model ({}, {}, {}, {}, {})",
                c.num_layers(),
                c.hidden_dim(),
                c.ffn_dim(),
                c.total_q(),
                c.total_kv(),
                geom.num_layers,
                geom.hidden_dim,
                geom.ffn_dim,
                geom.total_q,
                geom.total_kv,
            ),
        });
    }
    Ok(())
}

pub(crate) fn compute_decode_scratch_bytes(
    num_layers: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    total_q: usize,
    total_kv: usize,
    rotary_dim: usize,
    seq_len_upper_bound: usize,
) -> usize {
    const fn a128(bytes: usize) -> usize {
        bytes.next_multiple_of(128)
    }
    let f32_b = size_of::<f32>();
    let half_rotary = rotary_dim / 2;
    let max_q8_cols = hidden_dim.max(total_q).max(ffn_dim);
    let small_bytes = (max_q8_cols / 32).saturating_mul(size_of::<BlockQ8_0>());
    let super_bytes = (max_q8_cols / 256).saturating_mul(size_of::<BlockQ8K>());
    let view_hidden = DecodeActQ8View::scratch_bytes_for_row(hidden_dim);
    let view_q = DecodeActQ8View::scratch_bytes_for_row(total_q);
    let view_ffn = DecodeActQ8View::scratch_bytes_for_row(ffn_dim);
    let per_layer_views = view_hidden
        .saturating_mul(2)
        .saturating_add(view_q)
        .saturating_add(view_ffn);
    let total_views = num_layers
        .max(1)
        .saturating_mul(per_layer_views)
        .saturating_add(view_hidden);
    // Account for initial cursor alignment plus every ScratchScope and DecodeActQ8View allocation.
    128_usize
        .saturating_add(a128(hidden_dim.saturating_mul(f32_b)).saturating_mul(5))
        .saturating_add(a128(total_q.saturating_mul(f32_b)).saturating_mul(2))
        .saturating_add(a128(total_kv.saturating_mul(f32_b)).saturating_mul(2))
        .saturating_add(a128(ffn_dim.saturating_mul(f32_b)).saturating_mul(3))
        .saturating_add(a128(seq_len_upper_bound.max(1).saturating_mul(f32_b)))
        .saturating_add(a128(half_rotary.saturating_mul(f32_b)).saturating_mul(3))
        .saturating_add(a128(small_bytes))
        .saturating_add(a128(super_bytes))
        .saturating_add(total_views)
}

#[cfg(all(feature = "with-kernels", not(miri)))]
#[expect(
    clippy::too_many_arguments,
    reason = "single-barrier streaming QKV GEMV shares one Q8_0 activation across three raw tensors"
)]
fn try_project_decode_qkv_group_q8_0(
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    q_name: &str,
    k_name: &str,
    v_name: &str,
    norm: &[f32],
    q8_scratch: &mut DecodeQ8Scratch<'_>,
    total_q: usize,
    total_kv: usize,
    hidden_dim: usize,
    weights: &dyn ModelWeights,
) -> Result<bool, K3Error> {
    if weights.tensor_count() == 0 || hidden_dim % 32 != 0 {
        return Ok(false);
    }
    let (Ok(wq), Ok(wk), Ok(wv)) = (
        weights.tensor(q_name),
        weights.tensor(k_name),
        weights.tensor(v_name),
    ) else {
        return Ok(false);
    };
    let quant = wq.quant();
    if !matches!(quant, QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q5_0)
        || wk.quant() != quant
        || wv.quant() != quant
    {
        return Ok(false);
    }
    if resolve_2d_dims(&wq, hidden_dim)?.0 != total_q
        || resolve_2d_dims(&wk, hidden_dim)?.0 != total_kv
        || resolve_2d_dims(&wv, hidden_dim)?.0 != total_kv
    {
        return Ok(false);
    }
    let x_q8 = q8_scratch.ensure_q8_0(norm)?;
    let mut specs = [
        (q, wq.as_bytes(), total_q),
        (k, wk.as_bytes(), total_kv),
        (v, wv.as_bytes(), total_kv),
    ];
    jero_kernels_rvv::gemv_prequant_group_q8_0(&mut specs, quant, x_q8)?;
    Ok(true)
}

#[cfg(all(feature = "with-kernels", not(miri)))]
#[expect(
    clippy::too_many_arguments,
    reason = "single-barrier streaming fused gate+up+SwiGLU GEMV over two raw Q4_0/Q8_0/Q5_0 tensors"
)]
fn try_project_decode_swiglu_q8_0(
    ffn_act: &mut [f32],
    gate_name: &str,
    up_name: &str,
    norm: &[f32],
    q8_scratch: &mut DecodeQ8Scratch<'_>,
    ffn_dim: usize,
    hidden_dim: usize,
    weights: &dyn ModelWeights,
) -> Result<bool, K3Error> {
    if weights.tensor_count() == 0 || hidden_dim % 32 != 0 {
        return Ok(false);
    }
    let (Ok(wg), Ok(wu)) = (weights.tensor(gate_name), weights.tensor(up_name)) else {
        return Ok(false);
    };
    let quant = wg.quant();
    if !matches!(quant, QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q5_0) || wu.quant() != quant
    {
        return Ok(false);
    }
    if resolve_2d_dims(&wg, hidden_dim)?.0 != ffn_dim
        || resolve_2d_dims(&wu, hidden_dim)?.0 != ffn_dim
    {
        return Ok(false);
    }
    let x_q8 = q8_scratch.ensure_q8_0(norm)?;
    jero_kernels_rvv::gemv_swiglu_pair_q8_0(
        ffn_act,
        wg.as_bytes(),
        wu.as_bytes(),
        ffn_dim,
        quant,
        x_q8,
    )?;
    Ok(true)
}

#[cfg(all(feature = "with-kernels", not(miri)))]
#[expect(
    clippy::too_many_arguments,
    reason = "single-barrier streaming gate+up GEMV shares one Q8_0 activation across two raw tensors"
)]
fn try_project_decode_pair_q8_0(
    gate: &mut [f32],
    up: &mut [f32],
    gate_name: &str,
    up_name: &str,
    norm: &[f32],
    q8_scratch: &mut DecodeQ8Scratch<'_>,
    ffn_dim: usize,
    hidden_dim: usize,
    weights: &dyn ModelWeights,
) -> Result<bool, K3Error> {
    if weights.tensor_count() == 0 || hidden_dim % 32 != 0 {
        return Ok(false);
    }
    let (Ok(wg), Ok(wu)) = (weights.tensor(gate_name), weights.tensor(up_name)) else {
        return Ok(false);
    };
    let quant = wg.quant();
    if !matches!(quant, QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q5_0) || wu.quant() != quant
    {
        return Ok(false);
    }
    if resolve_2d_dims(&wg, hidden_dim)?.0 != ffn_dim
        || resolve_2d_dims(&wu, hidden_dim)?.0 != ffn_dim
    {
        return Ok(false);
    }
    let x_q8 = q8_scratch.ensure_q8_0(norm)?;
    let mut specs = [(gate, wg.as_bytes(), ffn_dim), (up, wu.as_bytes(), ffn_dim)];
    jero_kernels_rvv::gemv_prequant_group_q8_0(&mut specs, quant, x_q8)?;
    Ok(true)
}

#[expect(
    clippy::too_many_arguments,
    reason = "direct decode projection passes scratch, shape bounds, weights, and synthetic flags"
)]
pub(crate) fn project_decode_direct(
    out: &mut [f32],
    tensor_name: &str,
    x_f32: &[f32],
    q8_scratch: &mut DecodeQ8Scratch<'_>,
    expected_rows: usize,
    expected_cols: usize,
    weights: &dyn ModelWeights,
    synthetic_mode: bool,
    synth_scale: f32,
) -> Result<(), K3Error> {
    if weights.tensor_count() > 0 || weights.contains_tensor(tensor_name) {
        let tensor = weights.tensor(tensor_name)?;
        let (rows, _cols) = resolve_2d_dims(&tensor, expected_cols)?;
        if rows != expected_rows {
            return Err(K3Error::TensorBoundsError {
                tensor_name: tensor_name.to_owned(),
                offset: tensor.offset(),
                byte_len: tensor.byte_len(),
                buffer_len: tensor.as_bytes().len(),
                reason: format!("{tensor_name} rows {rows} != expected {expected_rows}"),
            });
        }
        return gemv_decode_projection(out, &tensor, x_f32, q8_scratch);
    }
    if synthetic_mode {
        fill_synthetic_proj(out, x_f32, expected_rows, expected_cols, 1, synth_scale);
        return Ok(());
    }
    Err(missing_tensor_err(tensor_name))
}

#[expect(
    clippy::too_many_arguments,
    reason = "direct prefill projection without cold RepackedWeight repacking"
)]
pub(crate) fn project_batch_direct(
    out: &mut [f32],
    tensor_name: &str,
    x_batch: &[f32],
    q8_scratch: &mut DecodeQ8Scratch<'_>,
    #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
    expected_rows: usize,
    expected_cols: usize,
    m: usize,
    weights: &dyn ModelWeights,
    synth_scale: f32,
) -> Result<(), K3Error> {
    if weights.tensor_count() > 0 || weights.contains_tensor(tensor_name) {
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
        if m < 4 {
            for tok in 0..m {
                q8_scratch.invalidate();
                let x_row = &x_batch[tok * cols..(tok + 1) * cols];
                let out_row = &mut out[tok * rows..(tok + 1) * rows];
                gemv_decode_projection(out_row, &tensor, x_row, q8_scratch)?;
            }
            return Ok(());
        }
        #[cfg(all(feature = "with-kernels", not(miri)))]
        if tensor.quant() != QuantType::F32 {
            return matmul_prequant_q8_parallel(out, &tensor, x_batch, prequant, m);
        }
        #[cfg(all(feature = "with-kernels", miri))]
        let _ = prequant;
        let cached = CachedMatrix::repack(&tensor, rows, cols)?;
        return cached.project_batch_with_act(out, x_batch, None, m, true);
    }
    #[cfg(feature = "with-kernels")]
    let _ = prequant;
    if weights.tensor_count() == 0 {
        fill_synthetic_proj(out, x_batch, expected_rows, expected_cols, m, synth_scale);
        return Ok(());
    }
    Err(missing_tensor_err(tensor_name))
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-token zero-allocation decode projection sharing DecodeActQ8View"
)]
fn project_decode_step_matrix(
    out: &mut [f32],
    tensor_name: &str,
    act_view: &DecodeActQ8View<'_>,
    q8_scratch: &mut DecodeQ8Scratch<'_>,
    expected_rows: usize,
    expected_cols: usize,
    weights: &dyn ModelWeights,
    cached_matrix: Option<&CachedMatrix>,
    synthetic_mode: bool,
    synth_scale: f32,
) -> Result<(), K3Error> {
    if let Some(cached) = cached_matrix {
        if cached.rows() != expected_rows || cached.cols() != expected_cols {
            return Err(K3Error::TensorBoundsError {
                tensor_name: tensor_name.to_owned(),
                offset: 0,
                byte_len: out.len(),
                buffer_len: expected_rows,
                reason: format!(
                    "{tensor_name} cached dims ({}, {}) != expected ({expected_rows}, {expected_cols})",
                    cached.rows(),
                    cached.cols()
                ),
            });
        }
        return cached.gemv_with_act_view_and_q8_scratch(out, act_view, Some(q8_scratch), true);
    }
    if weights.tensor_count() > 0 || weights.contains_tensor(tensor_name) {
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
        let cached = get_or_repack(&tensor, rows, cols)?;
        return cached.gemv_with_act_view_and_q8_scratch(out, act_view, Some(q8_scratch), true);
    }
    if synthetic_mode {
        fill_synthetic_proj(
            out,
            act_view.raw_f32(),
            expected_rows,
            expected_cols,
            1,
            synth_scale,
        );
        return Ok(());
    }
    Err(missing_tensor_err(tensor_name))
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "direct QKV batched projection without cold RepackedWeight repacking"
)]
fn project_qkv_direct(
    keys: &LayerTensorKeys,
    norm_batch: &[f32],
    q_batch: &mut [f32],
    k_batch: &mut [f32],
    v_batch: &mut [f32],
    geom: EffectiveGeometry,
    m: usize,
    weights: &dyn ModelWeights,
    #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
    direct_q8_scratch: &mut DecodeQ8Scratch<'_>,
) -> Result<(), K3Error> {
    if m < 4 {
        let h_dim = geom.hidden_dim;
        for tok in 0..m {
            direct_q8_scratch.invalidate();
            let norm_tok = &norm_batch[tok * h_dim..(tok + 1) * h_dim];
            for (out_batch, name, bias_name, rows) in [
                (&mut *q_batch, &keys.attn_q, &keys.attn_q_bias, geom.total_q),
                (
                    &mut *k_batch,
                    &keys.attn_k,
                    &keys.attn_k_bias,
                    geom.total_kv,
                ),
                (
                    &mut *v_batch,
                    &keys.attn_v,
                    &keys.attn_v_bias,
                    geom.total_kv,
                ),
            ] {
                let out_tok = &mut out_batch[tok * rows..(tok + 1) * rows];
                project_batch_direct(
                    out_tok,
                    name,
                    norm_tok,
                    direct_q8_scratch,
                    #[cfg(feature = "with-kernels")]
                    prequant,
                    rows,
                    h_dim,
                    1,
                    weights,
                    1.0,
                )?;
                add_optional_bias(out_tok, bias_name, None, None, rows, 1, weights)?;
            }
        }
        return Ok(());
    }
    #[cfg(feature = "with-kernels")]
    prequant.begin_batch(m, geom.hidden_dim);
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    if weights.tensor_count() > 0
        && let (Ok(wq), Ok(wk), Ok(wv)) = (
            weights.tensor(&keys.attn_q),
            weights.tensor(&keys.attn_k),
            weights.tensor(&keys.attn_v),
        )
        && wq.quant() != QuantType::Q4_0
        && wk.quant() != QuantType::Q4_0
        && wv.quant() != QuantType::Q4_0
        && resolve_2d_dims(&wq, geom.hidden_dim)?.0 == geom.total_q
        && resolve_2d_dims(&wk, geom.hidden_dim)?.0 == geom.total_kv
        && resolve_2d_dims(&wv, geom.hidden_dim)?.0 == geom.total_kv
    {
        let mut specs = [
            (&wq, &mut q_batch[..m * geom.total_q]),
            (&wk, &mut k_batch[..m * geom.total_kv]),
            (&wv, &mut v_batch[..m * geom.total_kv]),
        ];
        if jero_kernels_rvv::try_mps_gemm_quant_group_nt(m, geom.hidden_dim, norm_batch, &mut specs)
        {
            add_optional_bias(
                q_batch,
                &keys.attn_q_bias,
                None,
                None,
                geom.total_q,
                m,
                weights,
            )?;
            add_optional_bias(
                k_batch,
                &keys.attn_k_bias,
                None,
                None,
                geom.total_kv,
                m,
                weights,
            )?;
            add_optional_bias(
                v_batch,
                &keys.attn_v_bias,
                None,
                None,
                geom.total_kv,
                m,
                weights,
            )?;
            return Ok(());
        }
    }
    for (out, name, bias_name, rows) in [
        (&mut *q_batch, &keys.attn_q, &keys.attn_q_bias, geom.total_q),
        (
            &mut *k_batch,
            &keys.attn_k,
            &keys.attn_k_bias,
            geom.total_kv,
        ),
        (
            &mut *v_batch,
            &keys.attn_v,
            &keys.attn_v_bias,
            geom.total_kv,
        ),
    ] {
        project_batch_direct(
            out,
            name,
            norm_batch,
            direct_q8_scratch,
            #[cfg(feature = "with-kernels")]
            prequant,
            rows,
            geom.hidden_dim,
            m,
            weights,
            1.0,
        )?;
        add_optional_bias(out, bias_name, None, None, rows, m, weights)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "projects Q, K, and V batches with reusable pre-quantized activation scratch"
)]
fn project_qkv_layer(
    keys: &LayerTensorKeys,
    norm_batch: &[f32],
    q_batch: &mut [f32],
    k_batch: &mut [f32],
    v_batch: &mut [f32],
    geom: EffectiveGeometry,
    m: usize,
    weights: &dyn ModelWeights,
    layer_cache: Option<&LayerRepackCache>,
    shared_act_buf: &mut QuantizedBatchAct,
    #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
    direct_q8_scratch: &mut DecodeQ8Scratch<'_>,
) -> Result<(), K3Error> {
    let Some(lc) = layer_cache else {
        return project_qkv_direct(
            keys,
            norm_batch,
            q_batch,
            k_batch,
            v_batch,
            geom,
            m,
            weights,
            #[cfg(feature = "with-kernels")]
            prequant,
            direct_q8_scratch,
        );
    };
    let (q_mat, k_mat, v_mat) = (
        Some(std::sync::Arc::clone(&lc.wq)),
        Some(std::sync::Arc::clone(&lc.wk)),
        Some(std::sync::Arc::clone(&lc.wv)),
    );

    let needs_repacked_act = q_mat
        .as_ref()
        .is_some_and(|mat| mat.uses_repacked_storage())
        || k_mat
            .as_ref()
            .is_some_and(|mat| mat.uses_repacked_storage())
        || v_mat
            .as_ref()
            .is_some_and(|mat| mat.uses_repacked_storage());
    let shared_act = if needs_repacked_act {
        shared_act_buf.quantize_into(norm_batch, m, geom.hidden_dim)?;
        Some(&*shared_act_buf)
    } else {
        None
    };
    #[cfg(feature = "with-kernels")]
    prequant.begin_batch(m, geom.hidden_dim);

    if let Some(mat) = q_mat {
        #[cfg(feature = "with-kernels")]
        mat.project_batch_with_act_and_prequant(
            q_batch,
            norm_batch,
            shared_act,
            Some(prequant),
            m,
            true,
        )?;
        #[cfg(not(feature = "with-kernels"))]
        mat.project_batch_with_act(q_batch, norm_batch, shared_act, m, true)?;
    } else {
        fill_synthetic_proj(q_batch, norm_batch, geom.total_q, geom.hidden_dim, m, 1.0);
    }
    add_optional_bias(
        q_batch,
        &keys.attn_q_bias,
        layer_cache.and_then(|lc| lc.attn_q_bias.as_ref()),
        layer_cache.map(|lc| lc.attn_q_bias.is_some()),
        geom.total_q,
        m,
        weights,
    )?;

    if let Some(mat) = k_mat {
        #[cfg(feature = "with-kernels")]
        mat.project_batch_with_act_and_prequant(
            k_batch,
            norm_batch,
            shared_act,
            Some(prequant),
            m,
            true,
        )?;
        #[cfg(not(feature = "with-kernels"))]
        mat.project_batch_with_act(k_batch, norm_batch, shared_act, m, true)?;
    } else {
        fill_synthetic_proj(k_batch, norm_batch, geom.total_kv, geom.hidden_dim, m, 1.0);
    }
    add_optional_bias(
        k_batch,
        &keys.attn_k_bias,
        layer_cache.and_then(|lc| lc.attn_k_bias.as_ref()),
        layer_cache.map(|lc| lc.attn_k_bias.is_some()),
        geom.total_kv,
        m,
        weights,
    )?;

    if let Some(mat) = v_mat {
        #[cfg(feature = "with-kernels")]
        mat.project_batch_with_act_and_prequant(
            v_batch,
            norm_batch,
            shared_act,
            Some(prequant),
            m,
            true,
        )?;
        #[cfg(not(feature = "with-kernels"))]
        mat.project_batch_with_act(v_batch, norm_batch, shared_act, m, true)?;
    } else {
        fill_synthetic_proj(v_batch, norm_batch, geom.total_kv, geom.hidden_dim, m, 1.0);
    }
    add_optional_bias(
        v_batch,
        &keys.attn_v_bias,
        layer_cache.and_then(|lc| lc.attn_v_bias.as_ref()),
        layer_cache.map(|lc| lc.attn_v_bias.is_some()),
        geom.total_kv,
        m,
        weights,
    )?;

    Ok(())
}

fn resolve_kv_geometry(
    geom: EffectiveGeometry,
    end_pos: usize,
    kv_cache_len: usize,
    kv_cache_bytes: usize,
    kv_geometry: Option<KvGeometry>,
    synthetic_mode: bool,
) -> Result<Option<KvGeometry>, K3Error> {
    if let Some(ctx_geom) = kv_geometry {
        if ctx_geom.num_layers != geom.num_layers
            || ctx_geom.n_heads_kv != geom.n_heads_kv
            || ctx_geom.head_dim != geom.head_d_even
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "kv_cache".to_owned(),
                reason: format!(
                    "ExecutionContext KvGeometry ({}, {}, {}) does not match model geometry ({}, {}, {})",
                    ctx_geom.num_layers,
                    ctx_geom.n_heads_kv,
                    ctx_geom.head_dim,
                    geom.num_layers,
                    geom.n_heads_kv,
                    geom.head_d_even
                ),
            });
        }
        return Ok(Some(ctx_geom));
    }

    let per_tok_all_layers = 2_usize
        .checked_mul(geom.num_layers)
        .and_then(|v| v.checked_mul(geom.total_kv))
        .unwrap_or(0);
    let required = end_pos.saturating_mul(per_tok_all_layers);
    if per_tok_all_layers > 0 && kv_cache_len >= required {
        let seq_cap = kv_cache_len / per_tok_all_layers;
        Ok(Some(KvGeometry::new(
            geom.num_layers,
            geom.n_heads_kv,
            geom.head_d_even,
            seq_cap,
            None,
        )?))
    } else if !synthetic_mode {
        Err(K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: required.saturating_mul(size_of::<f32>()),
            buffer_len: kv_cache_bytes,
            reason: format!(
                "kv_cache length {kv_cache_len} f32 elements is smaller than required {required} for end_pos={end_pos}"
            ),
        })
    } else {
        Ok(None)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "manages layer KV cache append and batched causal GQA execution with caller scratch"
)]
pub(crate) fn execute_layer_causal_gqa(
    layer: usize,
    start_pos: usize,
    m: usize,
    geom: EffectiveGeometry,
    attn_scale: f32,
    q_batch: &[f32],
    k_batch: &[f32],
    v_batch: &[f32],
    kv_cache: &mut [f32],
    kv_geometry: Option<KvGeometry>,
    synthetic_mode: bool,
    attn_out_batch: &mut [f32],
    scores_scratch: &mut [f32],
) -> Result<(), K3Error> {
    let end_pos = start_pos + m;
    let resolved_geom = resolve_kv_geometry(
        geom,
        end_pos,
        kv_cache.len(),
        size_of_val(kv_cache),
        kv_geometry,
        synthetic_mode,
    )?;

    if let Some(view_geom) = resolved_geom {
        let mut kv_view = KvCacheView::new(kv_cache, view_geom)?;
        if end_pos > view_geom.seq_capacity {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: view_geom.seq_capacity,
            });
        }
        let dst_start = start_pos * geom.total_kv;
        let dst_end = end_pos * geom.total_kv;
        let batch_kv_elems = m * geom.total_kv;
        {
            let (k_plane, v_plane) = kv_view.layer_kv_mut(layer)?;
            k_plane[dst_start..dst_end].copy_from_slice(&k_batch[..batch_kv_elems]);
            v_plane[dst_start..dst_end].copy_from_slice(&v_batch[..batch_kv_elems]);
        }

        let (k_plane, v_plane) = kv_view.layer_kv(layer)?;
        let active_kv_elems = end_pos * geom.total_kv;
        let mask_cfg = AttentionMaskConfig::causal(start_pos, attn_scale)
            .with_sliding_window(view_geom.sliding_window);
        return gqa_attention_prefill_compat(
            attn_out_batch,
            q_batch,
            &k_plane[..active_kv_elems],
            &v_plane[..active_kv_elems],
            m,
            geom.n_heads_q,
            geom.n_heads_kv,
            geom.head_d_even,
            end_pos,
            mask_cfg,
            scores_scratch,
        );
    }

    // Fallback when a synthetic unit test supplies a tiny scratch `kv_cache`
    let layer_stride = kv_cache
        .len()
        .checked_div(geom.num_layers.max(1))
        .unwrap_or(0);
    if layer_stride > 0 {
        let layer_start = layer * layer_stride;
        let layer_end = (layer_start + layer_stride).min(kv_cache.len());
        let layer_buf = &mut kv_cache[layer_start..layer_end];
        let half_stride = layer_buf.len() / 2;
        if half_stride > 0 {
            let last_k = &k_batch[(m - 1) * geom.total_kv..m * geom.total_kv];
            let last_v = &v_batch[(m - 1) * geom.total_kv..m * geom.total_kv];
            let copy_len = geom.total_kv.min(half_stride);
            layer_buf[..copy_len].copy_from_slice(&last_k[..copy_len]);
            layer_buf[half_stride..half_stride + copy_len].copy_from_slice(&last_v[..copy_len]);
        }
    }

    gqa_attention_prefill_compat(
        attn_out_batch,
        q_batch,
        k_batch,
        v_batch,
        m,
        geom.n_heads_q,
        geom.n_heads_kv,
        geom.head_d_even,
        m,
        AttentionMaskConfig::causal(0, attn_scale),
        scores_scratch,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "direct SwiGLU FFN batched execution without cold RepackedWeight repacking"
)]
fn execute_layer_swiglu_direct(
    keys: &LayerTensorKeys,
    norm_batch: &[f32],
    gate_batch: &mut [f32],
    up_batch: &mut [f32],
    ffn_act_batch: &mut [f32],
    proj_hidden_batch: &mut [f32],
    hidden_batch: &mut [f32],
    geom: EffectiveGeometry,
    m: usize,
    weights: &dyn ModelWeights,
    #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
    direct_q8_scratch: &mut DecodeQ8Scratch<'_>,
) -> Result<(), K3Error> {
    if m < 4 {
        let h_dim = geom.hidden_dim;
        let f_dim = geom.ffn_dim;
        for tok in 0..m {
            direct_q8_scratch.invalidate();
            let norm_tok = &norm_batch[tok * h_dim..(tok + 1) * h_dim];
            let gate_tok = &mut gate_batch[tok * f_dim..(tok + 1) * f_dim];
            let up_tok = &mut up_batch[tok * f_dim..(tok + 1) * f_dim];
            project_batch_direct(
                gate_tok,
                &keys.ffn_gate,
                norm_tok,
                direct_q8_scratch,
                #[cfg(feature = "with-kernels")]
                prequant,
                f_dim,
                h_dim,
                1,
                weights,
                1.0,
            )?;
            project_batch_direct(
                up_tok,
                &keys.ffn_up,
                norm_tok,
                direct_q8_scratch,
                #[cfg(feature = "with-kernels")]
                prequant,
                f_dim,
                h_dim,
                1,
                weights,
                0.5,
            )?;
        }
    } else {
        #[cfg(feature = "with-kernels")]
        prequant.begin_batch(m, geom.hidden_dim);
        #[cfg(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        ))]
        let gu_mps_ok = if weights.tensor_count() > 0
            && let (Ok(wg), Ok(wu)) = (weights.tensor(&keys.ffn_gate), weights.tensor(&keys.ffn_up))
            && wg.quant() != QuantType::Q4_0
            && wu.quant() != QuantType::Q4_0
            && resolve_2d_dims(&wg, geom.hidden_dim)?.0 == geom.ffn_dim
            && resolve_2d_dims(&wu, geom.hidden_dim)?.0 == geom.ffn_dim
        {
            let mut specs = [
                (&wg, &mut gate_batch[..m * geom.ffn_dim]),
                (&wu, &mut up_batch[..m * geom.ffn_dim]),
            ];
            jero_kernels_rvv::try_mps_gemm_quant_group_nt(
                m,
                geom.hidden_dim,
                norm_batch,
                &mut specs,
            )
        } else {
            false
        };
        #[cfg(not(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        )))]
        let gu_mps_ok = false;
        if !gu_mps_ok {
            project_batch_direct(
                gate_batch,
                &keys.ffn_gate,
                norm_batch,
                direct_q8_scratch,
                #[cfg(feature = "with-kernels")]
                prequant,
                geom.ffn_dim,
                geom.hidden_dim,
                m,
                weights,
                1.0,
            )?;
            project_batch_direct(
                up_batch,
                &keys.ffn_up,
                norm_batch,
                direct_q8_scratch,
                #[cfg(feature = "with-kernels")]
                prequant,
                geom.ffn_dim,
                geom.hidden_dim,
                m,
                weights,
                0.5,
            )?;
        }
    }
    swiglu_compat(ffn_act_batch, gate_batch, up_batch)?;

    if weights.tensor_count() > 0 || weights.contains_tensor(&keys.ffn_down) {
        #[cfg(feature = "with-kernels")]
        prequant.begin_batch(m, geom.ffn_dim);
        project_batch_direct(
            proj_hidden_batch,
            &keys.ffn_down,
            ffn_act_batch,
            direct_q8_scratch,
            #[cfg(feature = "with-kernels")]
            prequant,
            geom.hidden_dim,
            geom.ffn_dim,
            m,
            weights,
            0.0,
        )?;
        for (h, &p) in hidden_batch.iter_mut().zip(&*proj_hidden_batch) {
            *h += p;
        }
    } else {
        for tok in 0..m {
            let h_row = &mut hidden_batch[tok * geom.hidden_dim..(tok + 1) * geom.hidden_dim];
            let f_row = &ffn_act_batch[tok * geom.ffn_dim..(tok + 1) * geom.ffn_dim];
            for (i, h) in h_row.iter_mut().enumerate() {
                *h += f_row[i % geom.ffn_dim] * 0.01;
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "computes SwiGLU gate, up, and down projections with shared activation scratch"
)]
fn execute_layer_swiglu_ffn(
    keys: &LayerTensorKeys,
    norm_batch: &[f32],
    gate_batch: &mut [f32],
    up_batch: &mut [f32],
    ffn_act_batch: &mut [f32],
    proj_hidden_batch: &mut [f32],
    hidden_batch: &mut [f32],
    geom: EffectiveGeometry,
    m: usize,
    weights: &dyn ModelWeights,
    layer_cache: Option<&LayerRepackCache>,
    expert_used_count: usize,
    shared_hidden_act: &mut QuantizedBatchAct,
    shared_ffn_act: &mut QuantizedBatchAct,
    #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
    direct_q8_scratch: &mut DecodeQ8Scratch<'_>,
) -> Result<(), K3Error> {
    if let Some(moe) = layer_cache.and_then(|lc| lc.moe.as_ref()) {
        let lc = layer_cache.expect("checked Some");
        let h_dim = geom.hidden_dim;
        let f_dim = geom.ffn_dim;
        let mut norm_tok = vec![0.0_f32; h_dim];
        for tok in 0..m {
            norm_tok.copy_from_slice(&norm_batch[tok * h_dim..(tok + 1) * h_dim]);
            execute_moe_ffn_token(
                &mut hidden_batch[tok * h_dim..(tok + 1) * h_dim],
                &mut norm_tok,
                &mut gate_batch[tok * f_dim..(tok + 1) * f_dim],
                &mut up_batch[tok * f_dim..(tok + 1) * f_dim],
                &mut ffn_act_batch[tok * f_dim..(tok + 1) * f_dim],
                &mut proj_hidden_batch[tok * h_dim..(tok + 1) * h_dim],
                keys,
                h_dim,
                moe.expert_ffn_dim,
                moe.expert_count,
                expert_used_count.max(1).min(moe.expert_count),
                weights,
                Some(&*moe.router),
                moe.has_shared_expert
                    .then_some((&*lc.wgate, &*lc.wup, &*lc.wdown)),
                direct_q8_scratch,
            )?;
        }
        return Ok(());
    }
    if layer_cache.is_none() && weights.contains_tensor(&keys.ffn_gate_exps) {
        let gate_exps = weights.tensor(&keys.ffn_gate_exps)?;
        let (exp_ffn, exp_count) = resolve_3d_expert_dims(&gate_exps, geom.hidden_dim)?;
        let h_dim = geom.hidden_dim;
        let f_dim = geom.ffn_dim;
        let mut norm_tok = vec![0.0_f32; h_dim];
        for tok in 0..m {
            norm_tok.copy_from_slice(&norm_batch[tok * h_dim..(tok + 1) * h_dim]);
            execute_moe_ffn_token(
                &mut hidden_batch[tok * h_dim..(tok + 1) * h_dim],
                &mut norm_tok,
                &mut gate_batch[tok * f_dim..(tok + 1) * f_dim],
                &mut up_batch[tok * f_dim..(tok + 1) * f_dim],
                &mut ffn_act_batch[tok * f_dim..(tok + 1) * f_dim],
                &mut proj_hidden_batch[tok * h_dim..(tok + 1) * h_dim],
                keys,
                h_dim,
                exp_ffn,
                exp_count,
                expert_used_count.max(1).min(exp_count),
                weights,
                None,
                None,
                direct_q8_scratch,
            )?;
        }
        return Ok(());
    }
    let Some(lc) = layer_cache else {
        return execute_layer_swiglu_direct(
            keys,
            norm_batch,
            gate_batch,
            up_batch,
            ffn_act_batch,
            proj_hidden_batch,
            hidden_batch,
            geom,
            m,
            weights,
            #[cfg(feature = "with-kernels")]
            prequant,
            direct_q8_scratch,
        );
    };
    let (gate_mat, up_mat, down_mat) = (
        Some(std::sync::Arc::clone(&lc.wgate)),
        Some(std::sync::Arc::clone(&lc.wup)),
        Some(std::sync::Arc::clone(&lc.wdown)),
    );

    let needs_hidden_act = gate_mat
        .as_ref()
        .is_some_and(|mat| mat.uses_repacked_storage())
        || up_mat
            .as_ref()
            .is_some_and(|mat| mat.uses_repacked_storage());
    let hidden_act = if needs_hidden_act {
        shared_hidden_act.quantize_into(norm_batch, m, geom.hidden_dim)?;
        Some(&*shared_hidden_act)
    } else {
        None
    };
    #[cfg(feature = "with-kernels")]
    prequant.begin_batch(m, geom.hidden_dim);

    if let Some(mat) = gate_mat {
        #[cfg(feature = "with-kernels")]
        mat.project_batch_with_act_and_prequant(
            gate_batch,
            norm_batch,
            hidden_act,
            Some(prequant),
            m,
            true,
        )?;
        #[cfg(not(feature = "with-kernels"))]
        mat.project_batch_with_act(gate_batch, norm_batch, hidden_act, m, true)?;
    } else {
        fill_synthetic_proj(
            gate_batch,
            norm_batch,
            geom.ffn_dim,
            geom.hidden_dim,
            m,
            1.0,
        );
    }

    if let Some(mat) = up_mat {
        #[cfg(feature = "with-kernels")]
        mat.project_batch_with_act_and_prequant(
            up_batch,
            norm_batch,
            hidden_act,
            Some(prequant),
            m,
            true,
        )?;
        #[cfg(not(feature = "with-kernels"))]
        mat.project_batch_with_act(up_batch, norm_batch, hidden_act, m, true)?;
    } else {
        fill_synthetic_proj(up_batch, norm_batch, geom.ffn_dim, geom.hidden_dim, m, 0.5);
    }

    swiglu_compat(ffn_act_batch, gate_batch, up_batch)?;

    if let Some(cached) = down_mat {
        let down_act = if cached.uses_repacked_storage() {
            shared_ffn_act.quantize_into(ffn_act_batch, m, geom.ffn_dim)?;
            Some(&*shared_ffn_act)
        } else {
            None
        };
        #[cfg(feature = "with-kernels")]
        {
            prequant.begin_batch(m, geom.ffn_dim);
            cached.project_batch_with_act_and_prequant(
                proj_hidden_batch,
                ffn_act_batch,
                down_act,
                Some(prequant),
                m,
                true,
            )?;
        }
        #[cfg(not(feature = "with-kernels"))]
        cached.project_batch_with_act(proj_hidden_batch, ffn_act_batch, down_act, m, true)?;
        for (h, &p) in hidden_batch.iter_mut().zip(&*proj_hidden_batch) {
            *h += p;
        }
    } else {
        for tok in 0..m {
            let h_row = &mut hidden_batch[tok * geom.hidden_dim..(tok + 1) * geom.hidden_dim];
            let f_row = &ffn_act_batch[tok * geom.ffn_dim..(tok + 1) * geom.ffn_dim];
            for (i, h) in h_row.iter_mut().enumerate() {
                *h += f_row[i % geom.ffn_dim] * 0.01;
            }
        }
    }

    Ok(())
}

fn resolve_3d_expert_dims(
    tensor: &TensorView<'_>,
    expected_in: usize,
) -> Result<(usize, usize), K3Error> {
    let shape = tensor.shape();
    if shape.len() != 3 || shape[0] != expected_in || shape[1] == 0 || shape[2] == 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: tensor.name().to_owned(),
            offset: tensor.offset(),
            byte_len: tensor.byte_len(),
            buffer_len: tensor.as_bytes().len(),
            reason: format!(
                "expected 3D expert tensor [{expected_in}, out, n_exps] for '{}', got {shape:?}",
                tensor.name()
            ),
        });
    }
    Ok((shape[1], shape[2]))
}

#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy sliced 2D projection from a 3D stacked MoE expert tensor"
)]
fn project_expert_slice(
    out: &mut [f32],
    tensor: &TensorView<'_>,
    expert_idx: usize,
    expert_count: usize,
    expected_in: usize,
    expected_out: usize,
    x_f32: &[f32],
    q8_scratch: &mut DecodeQ8Scratch<'_>,
) -> Result<(), K3Error> {
    let raw = tensor.as_bytes();
    if expert_count == 0 || expert_idx >= expert_count || raw.len() % expert_count != 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: tensor.name().to_owned(),
            offset: tensor.offset(),
            byte_len: tensor.byte_len(),
            buffer_len: raw.len(),
            reason: format!(
                "invalid expert slice {expert_idx}/{expert_count} for '{}' (bytes={})",
                tensor.name(),
                raw.len()
            ),
        });
    }
    let expert_bytes = raw.len() / expert_count;
    let start = expert_idx * expert_bytes;
    let slice = &raw[start..start + expert_bytes];
    let dims = [expected_in, expected_out];
    let view = TensorView::from_bytes(tensor.name(), tensor.quant(), &dims, 0, slice)?;
    gemv_decode_projection(out, &view, x_f32, q8_scratch)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "executes Llama4TextMoe sigmoid-gated top-k routed experts plus optional shared expert"
)]
fn execute_moe_ffn_token(
    hidden: &mut [f32],
    norm: &mut [f32],
    gate: &mut [f32],
    up: &mut [f32],
    ffn_act: &mut [f32],
    proj_hidden: &mut [f32],
    keys: &LayerTensorKeys,
    hidden_dim: usize,
    exp_ffn_dim: usize,
    expert_count: usize,
    top_k: usize,
    weights: &dyn ModelWeights,
    cached_router: Option<&CachedMatrix>,
    cached_shexp: Option<(&CachedMatrix, &CachedMatrix, &CachedMatrix)>,
    q8_scratch: &mut DecodeQ8Scratch<'_>,
) -> Result<(), K3Error> {
    // 1. Router logits: W_gate_inp @ norm
    let mut stack_logits = [0.0_f32; 64];
    let mut heap_logits = Vec::new();
    let router_logits: &mut [f32] = if expert_count <= stack_logits.len() {
        &mut stack_logits[..expert_count]
    } else {
        heap_logits.resize(expert_count, 0.0_f32);
        heap_logits.as_mut_slice()
    };
    q8_scratch.invalidate();
    if let Some(router) = cached_router {
        router.gemv_rows(router_logits, norm, true)?;
    } else {
        let router_t = weights.tensor(&keys.ffn_gate_inp)?;
        gemv_decode_projection(router_logits, &router_t, norm, q8_scratch)?;
    }
    if router_logits.iter().any(|v| !v.is_finite()) {
        return Err(K3Error::TensorBoundsError {
            tensor_name: keys.ffn_gate_inp.clone(),
            offset: 0,
            byte_len: router_logits.len(),
            buffer_len: expert_count,
            reason: "non-finite MoE router logits".to_owned(),
        });
    }

    // 2. Top-k expert selection with Llama 4 sigmoid gating.
    let mut stack_top = [(0_usize, 0.0_f32); 16];
    let mut heap_top = Vec::new();
    let selected: &mut [(usize, f32)] = if top_k <= stack_top.len() {
        &mut stack_top[..top_k]
    } else {
        heap_top.resize(top_k, (0_usize, 0.0_f32));
        heap_top.as_mut_slice()
    };
    let mut chosen_mask = 0_u64;
    let mut chosen_heap = Vec::new();
    if expert_count > 64 {
        chosen_heap.resize(expert_count, false);
    }
    for slot in selected.iter_mut() {
        let mut best_idx = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &logit) in router_logits.iter().enumerate() {
            let taken = if expert_count <= 64 {
                (chosen_mask & (1_u64 << idx)) != 0
            } else {
                chosen_heap[idx]
            };
            if !taken && logit > best_val {
                best_val = logit;
                best_idx = idx;
            }
        }
        if expert_count <= 64 {
            chosen_mask |= 1_u64 << best_idx;
        } else {
            chosen_heap[best_idx] = true;
        }
        let score = 1.0_f32 / (1.0_f32 + (-best_val).exp());
        *slot = (best_idx, score);
    }

    // 3. Shared expert (uses unmodified `norm`) added to residual.
    if let Some((sg, su, sd)) = cached_shexp {
        let sg_rows = sg.rows();
        q8_scratch.invalidate();
        sg.gemv_rows(&mut gate[..sg_rows], norm, true)?;
        su.gemv_rows(&mut up[..sg_rows], norm, true)?;
        swiglu_compat(&mut ffn_act[..sg_rows], &gate[..sg_rows], &up[..sg_rows])?;
        q8_scratch.invalidate();
        sd.gemv_rows(proj_hidden, &ffn_act[..sg_rows], true)?;
        for (h, &p) in hidden.iter_mut().zip(&*proj_hidden) {
            *h += p;
        }
    } else if weights.contains_tensor(&keys.ffn_gate_shexp) {
        let shexp_gate = weights.tensor(&keys.ffn_gate_shexp)?;
        let (sg_rows, _) = resolve_2d_dims(&shexp_gate, hidden_dim)?;
        let shexp_up = weights.tensor(&keys.ffn_up_shexp)?;
        let shexp_down = weights.tensor(&keys.ffn_down_shexp)?;
        q8_scratch.invalidate();
        gemv_decode_projection(&mut gate[..sg_rows], &shexp_gate, norm, q8_scratch)?;
        gemv_decode_projection(&mut up[..sg_rows], &shexp_up, norm, q8_scratch)?;
        swiglu_compat(&mut ffn_act[..sg_rows], &gate[..sg_rows], &up[..sg_rows])?;
        q8_scratch.invalidate();
        gemv_decode_projection(proj_hidden, &shexp_down, &ffn_act[..sg_rows], q8_scratch)?;
        for (h, &p) in hidden.iter_mut().zip(&*proj_hidden) {
            *h += p;
        }
    }

    // 4. Routed experts with Llama 4 pre-scaling (`routed_in = norm * sigmoid(logit)`).
    let gate_exps = weights.tensor(&keys.ffn_gate_exps)?;
    let up_exps = weights.tensor(&keys.ffn_up_exps)?;
    let down_exps = weights.tensor(&keys.ffn_down_exps)?;
    if selected.len() == 1 {
        let (exp_idx, score) = selected[0];
        for n in norm.iter_mut() {
            *n *= score;
        }
        q8_scratch.invalidate();
        project_expert_slice(
            &mut gate[..exp_ffn_dim],
            &gate_exps,
            exp_idx,
            expert_count,
            hidden_dim,
            exp_ffn_dim,
            norm,
            q8_scratch,
        )?;
        project_expert_slice(
            &mut up[..exp_ffn_dim],
            &up_exps,
            exp_idx,
            expert_count,
            hidden_dim,
            exp_ffn_dim,
            norm,
            q8_scratch,
        )?;
        swiglu_compat(
            &mut ffn_act[..exp_ffn_dim],
            &gate[..exp_ffn_dim],
            &up[..exp_ffn_dim],
        )?;
        q8_scratch.invalidate();
        project_expert_slice(
            proj_hidden,
            &down_exps,
            exp_idx,
            expert_count,
            exp_ffn_dim,
            hidden_dim,
            &ffn_act[..exp_ffn_dim],
            q8_scratch,
        )?;
        for (h, &p) in hidden.iter_mut().zip(&*proj_hidden) {
            *h += p;
        }
    } else {
        let mut routed_in = vec![0.0_f32; hidden_dim];
        for &(exp_idx, score) in selected.iter() {
            for (dst, &src) in routed_in.iter_mut().zip(norm.iter()) {
                *dst = src * score;
            }
            q8_scratch.invalidate();
            project_expert_slice(
                &mut gate[..exp_ffn_dim],
                &gate_exps,
                exp_idx,
                expert_count,
                hidden_dim,
                exp_ffn_dim,
                &routed_in,
                q8_scratch,
            )?;
            project_expert_slice(
                &mut up[..exp_ffn_dim],
                &up_exps,
                exp_idx,
                expert_count,
                hidden_dim,
                exp_ffn_dim,
                &routed_in,
                q8_scratch,
            )?;
            swiglu_compat(
                &mut ffn_act[..exp_ffn_dim],
                &gate[..exp_ffn_dim],
                &up[..exp_ffn_dim],
            )?;
            q8_scratch.invalidate();
            project_expert_slice(
                proj_hidden,
                &down_exps,
                exp_idx,
                expert_count,
                exp_ffn_dim,
                hidden_dim,
                &ffn_act[..exp_ffn_dim],
                q8_scratch,
            )?;
            for (h, &p) in hidden.iter_mut().zip(&*proj_hidden) {
                *h += p;
            }
        }
    }
    Ok(())
}

pub(crate) fn add_optional_bias(
    batch: &mut [f32],
    bias_name: &str,
    cached_bias: Option<&Aligned128F32>,
    bias_known_present: Option<bool>,
    dim: usize,
    m: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let owned_fallback;
    let bias: &[f32] = if let Some(cached) = cached_bias {
        cached.as_slice()
    } else if bias_known_present == Some(false)
        || (bias_known_present.is_none() && !weights.contains_tensor(bias_name))
    {
        return Ok(());
    } else {
        let bias_tensor = weights.tensor(bias_name)?;
        owned_fallback = get_or_decode_1d_f32(&bias_tensor, dim, false)?;
        owned_fallback.as_slice()
    };
    for tok in 0..m {
        let row = &mut batch[tok * dim..(tok + 1) * dim];
        for (slot, &b) in row.iter_mut().zip(bias) {
            *slot += b;
        }
    }
    Ok(())
}

pub(crate) fn fill_synthetic_proj(
    out: &mut [f32],
    input: &[f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
    scale: f32,
) {
    for tok in 0..m {
        let base = input[tok * in_dim] * scale;
        out[tok * out_dim..(tok + 1) * out_dim].fill(base);
    }
}

pub(crate) fn rmsnorm_row(
    output: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        BaselineKernel::new().rmsnorm(output, input, weight, eps)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        if input.is_empty() || output.len() != input.len() || weight.len() != input.len() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "rmsnorm".to_owned(),
                offset: 0,
                byte_len: size_of_val(output),
                buffer_len: size_of_val(input),
                reason: "rmsnorm slice mismatch".to_owned(),
            });
        }
        let sum_sq: f32 = input.iter().map(|&x| x * x).sum();
        #[expect(clippy::cast_precision_loss, reason = "dim fits in f32")]
        let inv = 1.0_f32 / (sum_sq / (input.len() as f32) + eps).sqrt();
        for i in 0..input.len() {
            output[i] = input[i] * inv * weight[i];
        }
        Ok(())
    }
}

pub(crate) fn fill_inv_freq_compat(
    head_dim: usize,
    theta: f32,
    scaling: Option<&RopeScalingConfig>,
    seq_len: usize,
    out: &mut [f32],
) -> Result<(), K3Error> {
    if head_dim == 0 || head_dim % 2 != 0 || !theta.is_finite() || theta <= 0.0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "rope".to_owned(),
            reason: "invalid RoPE parameters".to_owned(),
        });
    }
    let half = head_dim / 2;
    if out.len() != half {
        return Err(K3Error::CapabilityMismatch {
            architecture: "rope".to_owned(),
            reason: format!("inv_freq output len {} != half head_dim {half}", out.len()),
        });
    }
    #[expect(clippy::cast_precision_loss, reason = "head_dim fits in f32")]
    let hd_f32 = head_dim as f32;
    for (i, slot) in out.iter_mut().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "index fits in f32")]
        let exp = (2 * i) as f32 / hd_f32;
        *slot = 1.0_f32 / theta.powf(exp);
    }

    match scaling {
        None => {}
        Some(RopeScalingConfig::Linear { factor }) => {
            if !factor.is_finite() || *factor <= 0.0 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "rope".to_owned(),
                    reason: "invalid linear RoPE scaling factor".to_owned(),
                });
            }
            for freq in &mut *out {
                *freq /= *factor;
            }
        }
        Some(RopeScalingConfig::Llama3Smooth {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        }) => {
            if !factor.is_finite()
                || *factor <= 0.0
                || !low_freq_factor.is_finite()
                || *low_freq_factor <= 0.0
                || !high_freq_factor.is_finite()
                || *high_freq_factor <= *low_freq_factor
                || *original_max_position_embeddings == 0
            {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "rope".to_owned(),
                    reason: "invalid Llama-3 smooth RoPE scaling parameters".to_owned(),
                });
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "context length fits accurately enough in f32 for wavelength band"
            )]
            let orig_ctx = *original_max_position_embeddings as f32;
            let low_freq_wavelen = orig_ctx / *low_freq_factor;
            let high_freq_wavelen = orig_ctx / *high_freq_factor;
            for freq in &mut *out {
                let wavelen = core::f32::consts::TAU / *freq;
                if wavelen > low_freq_wavelen {
                    *freq /= *factor;
                } else if wavelen >= high_freq_wavelen {
                    let smooth = (orig_ctx / wavelen - *low_freq_factor)
                        / (*high_freq_factor - *low_freq_factor);
                    *freq = (1.0_f32 - smooth) * (*freq / *factor) + smooth * (*freq);
                }
            }
        }
        Some(RopeScalingConfig::LongRope {
            short_factor,
            long_factor,
            original_max_position_embeddings,
        }) => {
            let factors = if seq_len > *original_max_position_embeddings {
                long_factor
            } else {
                short_factor
            };
            if factors.len() != half || factors.iter().any(|f| !f.is_finite() || *f <= 0.0) {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "rope".to_owned(),
                    reason: "invalid LongRoPE per-dimension scaling factor table".to_owned(),
                });
            }
            for (freq, &factor) in out.iter_mut().zip(factors) {
                *freq /= factor;
            }
        }
    }
    Ok(())
}

pub(crate) fn precompute_inv_freq_compat(
    head_dim: usize,
    theta: f32,
    scaling: Option<&RopeScalingConfig>,
    seq_len: usize,
) -> Result<Vec<f32>, K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        precompute_rope_inv_freq(head_dim, theta, scaling, seq_len.max(1))
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let mut out = vec![0.0_f32; head_dim / 2];
        fill_inv_freq_compat(head_dim, theta, scaling, seq_len, &mut out)?;
        Ok(out)
    }
}

pub(crate) fn compute_rope_cos_sin_compat(
    pos: usize,
    rotary_dim: usize,
    inv_freq: &[f32],
    cos_out: &mut [f32],
    sin_out: &mut [f32],
) -> Result<(), K3Error> {
    if rotary_dim < 2 || rotary_dim % 2 != 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "rope".to_owned(),
            reason: "rotary_dim must be positive and even".to_owned(),
        });
    }
    let half = rotary_dim / 2;
    if inv_freq.len() != half || cos_out.len() != half || sin_out.len() != half {
        return Err(K3Error::CapabilityMismatch {
            architecture: "rope".to_owned(),
            reason: "RoPE cos/sin scratch slice length mismatch".to_owned(),
        });
    }
    #[cfg(feature = "with-kernels")]
    {
        compute_rope_cos_sin(pos, 10_000.0, 1.0, Some(inv_freq), cos_out, sin_out)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        #[expect(clippy::cast_precision_loss, reason = "pos fits in f32")]
        let pos_f32 = pos as f32;
        for i in 0..half {
            let (s, c) = (pos_f32 * inv_freq[i]).sin_cos();
            cos_out[i] = c;
            sin_out[i] = s;
        }
        Ok(())
    }
}

pub(crate) fn apply_rope_with_cos_sin_compat(
    qk: &mut [f32],
    head_dim: usize,
    rotary_dim: usize,
    rope_type: RopeType,
    cos: &[f32],
    sin: &[f32],
) -> Result<(), K3Error> {
    if head_dim < 2
        || head_dim % 2 != 0
        || rotary_dim < 2
        || rotary_dim % 2 != 0
        || rotary_dim > head_dim
        || qk.len() % head_dim != 0
        || cos.len() != rotary_dim / 2
        || sin.len() != rotary_dim / 2
    {
        return Err(K3Error::CapabilityMismatch {
            architecture: "rope".to_owned(),
            reason: "invalid RoPE cos/sin slice bounds".to_owned(),
        });
    }
    #[cfg(feature = "with-kernels")]
    {
        let num_heads = qk.len() / head_dim;
        apply_rope_with_cos_sin(qk, num_heads, head_dim, rotary_dim, rope_type, cos, sin)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let half = rotary_dim / 2;
        for head in qk.chunks_exact_mut(head_dim) {
            match rope_type {
                RopeType::Norm => {
                    for i in 0..half {
                        let c = cos[i];
                        let s = sin[i];
                        let x0 = head[2 * i];
                        let x1 = head[2 * i + 1];
                        head[2 * i] = x0 * c - x1 * s;
                        head[2 * i + 1] = x0 * s + x1 * c;
                    }
                }
                RopeType::NeoX => {
                    for i in 0..half {
                        let c = cos[i];
                        let s = sin[i];
                        let x0 = head[i];
                        let x1 = head[i + half];
                        head[i] = x0 * c - x1 * s;
                        head[i + half] = x0 * s + x1 * c;
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn apply_rope_compat(
    qk: &mut [f32],
    head_dim: usize,
    rotary_dim: usize,
    rope_type: RopeType,
    pos: usize,
    inv_freq: &[f32],
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        apply_rope_with_inv_freq_and_layout(qk, head_dim, rotary_dim, rope_type, pos, inv_freq)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        if head_dim < 2
            || head_dim % 2 != 0
            || rotary_dim < 2
            || rotary_dim % 2 != 0
            || rotary_dim > head_dim
            || qk.len() % head_dim != 0
            || inv_freq.len() != rotary_dim / 2
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "rope".to_owned(),
                reason: "invalid RoPE slice bounds".to_owned(),
            });
        }
        if pos == 0 {
            return Ok(());
        }
        let half = rotary_dim / 2;
        #[expect(clippy::cast_precision_loss, reason = "pos fits in f32")]
        let pos_f32 = pos as f32;
        for head in qk.chunks_exact_mut(head_dim) {
            match rope_type {
                RopeType::Norm => {
                    for i in 0..half {
                        let angle = pos_f32 * inv_freq[i];
                        let (s, c) = angle.sin_cos();
                        let x0 = head[2 * i];
                        let x1 = head[2 * i + 1];
                        head[2 * i] = x0 * c - x1 * s;
                        head[2 * i + 1] = x0 * s + x1 * c;
                    }
                }
                RopeType::NeoX => {
                    for i in 0..half {
                        let angle = pos_f32 * inv_freq[i];
                        let (s, c) = angle.sin_cos();
                        let x0 = head[i];
                        let x1 = head[i + half];
                        head[i] = x0 * c - x1 * s;
                        head[i + half] = x0 * s + x1 * c;
                    }
                }
            }
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches gqa_causal_attention_prefill_f32 signature"
)]
fn gqa_attention_prefill_compat(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    m: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    total_seq_len: usize,
    config: AttentionMaskConfig,
    scores_scratch: &mut [f32],
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        gqa_causal_attention_prefill_f32(
            out,
            q,
            k_cache,
            v_cache,
            m,
            n_heads_q,
            n_heads_kv,
            head_dim,
            total_seq_len,
            config,
            scores_scratch,
        )
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        gqa_attention_prefill_portable(
            out,
            q,
            k_cache,
            v_cache,
            m,
            n_heads_q,
            n_heads_kv,
            head_dim,
            total_seq_len,
            config,
            scores_scratch,
        )
    }
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::too_many_arguments,
    reason = "portable GQA prefill mirrors gqa_causal_attention_prefill_f32 signature"
)]
fn validate_gqa_prefill_portable(
    out_len: usize,
    q_len: usize,
    k_len: usize,
    v_len: usize,
    scratch_len: usize,
    m: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    total_seq_len: usize,
    config: AttentionMaskConfig,
) -> Result<(), K3Error> {
    let query_end = config.start_pos.saturating_add(m);
    let min_scratch = config
        .sliding_window
        .map_or(query_end, |w| w.min(query_end));
    let kv_stride = n_heads_kv.saturating_mul(head_dim);
    let expected_q = m.saturating_mul(n_heads_q).saturating_mul(head_dim);
    let min_kv = total_seq_len.saturating_mul(kv_stride);
    if m == 0
        || n_heads_kv == 0
        || n_heads_q == 0
        || head_dim == 0
        || total_seq_len == 0
        || n_heads_q % n_heads_kv != 0
        || !config.scale.is_finite()
        || config.sliding_window == Some(0)
        || query_end > total_seq_len
    {
        return Err(K3Error::CapabilityMismatch {
            architecture: "attention".to_owned(),
            reason: "invalid GQA prefill dimensions or mask config".to_owned(),
        });
    }
    if out_len != expected_q
        || q_len != expected_q
        || k_len < min_kv
        || v_len < min_kv
        || scratch_len < min_scratch
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "gqa_prefill".to_owned(),
            offset: 0,
            byte_len: out_len,
            buffer_len: expected_q,
            reason: "GQA prefill slice or scratch length mismatch".to_owned(),
        });
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::too_many_arguments,
    reason = "portable GQA prefill mirrors gqa_causal_attention_prefill_f32 signature"
)]
fn gqa_attention_prefill_portable(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    m: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    total_seq_len: usize,
    config: AttentionMaskConfig,
    scores_scratch: &mut [f32],
) -> Result<(), K3Error> {
    validate_gqa_prefill_portable(
        out.len(),
        q.len(),
        k_cache.len(),
        v_cache.len(),
        scores_scratch.len(),
        m,
        n_heads_q,
        n_heads_kv,
        head_dim,
        total_seq_len,
        config,
    )?;

    let kv_stride = n_heads_kv * head_dim;
    let group = n_heads_q / n_heads_kv;
    for hkv in 0..n_heads_kv {
        let kv_head_off = hkv * head_dim;
        for tok in 0..m {
            let query_pos = config.start_pos + tok;
            let valid_end = (query_pos + 1).min(total_seq_len);
            let valid_start = config
                .sliding_window
                .map_or(0, |w| query_pos.saturating_add(1).saturating_sub(w));
            let active_len = valid_end.saturating_sub(valid_start);
            let score_buf = &mut scores_scratch[..active_len];

            for g in 0..group {
                let hq = hkv * group + g;
                let q_head = &q[(tok * n_heads_q + hq) * head_dim..][..head_dim];
                let mut max_score = f32::NEG_INFINITY;
                for (slot, s) in score_buf.iter_mut().zip(valid_start..valid_end) {
                    let k_head = &k_cache[s * kv_stride + kv_head_off..][..head_dim];
                    let score =
                        q_head.iter().zip(k_head).map(|(&a, &b)| a * b).sum::<f32>() * config.scale;
                    *slot = score;
                    if score > max_score {
                        max_score = score;
                    }
                }

                let mut denom = 0.0_f32;
                for s in score_buf.iter_mut() {
                    *s = (*s - max_score).exp();
                    denom += *s;
                }
                let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let out_head = &mut out[(tok * n_heads_q + hq) * head_dim..][..head_dim];
                out_head.fill(0.0);
                for (s, &w_unnorm) in (valid_start..valid_end).zip(score_buf.iter()) {
                    let w = w_unnorm * inv_denom;
                    let v_head = &v_cache[s * kv_stride + kv_head_off..][..head_dim];
                    for (o, &v_val) in out_head.iter_mut().zip(v_head) {
                        *o += w * v_val;
                    }
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn swiglu_compat(out: &mut [f32], gate: &[f32], up: &[f32]) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        swiglu_f32(out, gate, up)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        if out.len() != gate.len() || out.len() != up.len() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "swiglu".to_owned(),
                reason: "SwiGLU slice length mismatch".to_owned(),
            });
        }
        for i in 0..out.len() {
            let g = gate[i];
            let sig = if g <= -20.0 {
                0.0
            } else if g >= 20.0 {
                1.0
            } else {
                1.0 / (1.0 + (-g).exp())
            };
            out[i] = (g * sig) * up[i];
        }
        Ok(())
    }
}

fn probe_descriptor_layers(tensors: &[TensorDescriptor]) -> usize {
    let mut max_layer = 0_usize;
    for desc in tensors {
        if let Some(rest) = desc.name().strip_prefix("blk.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            max_layer = max_layer.max(idx + 1);
        }
    }
    max_layer
}

fn infer_descriptor_rows(desc: &TensorDescriptor, expected_cols: usize) -> Option<usize> {
    let shape = desc.shape();
    if shape.len() != 2 {
        return None;
    }
    if shape[0] == expected_cols {
        Some(shape[1])
    } else if shape[1] == expected_cols {
        Some(shape[0])
    } else {
        None
    }
}

fn gguf_array_len(arr: &GgufArray<'_>) -> usize {
    match arr {
        GgufArray::Uint8(v) => v.len(),
        GgufArray::Int8(v) => v.len(),
        GgufArray::Uint16(v) => v.len(),
        GgufArray::Int16(v) => v.len(),
        GgufArray::Uint32(v) => v.len(),
        GgufArray::Int32(v) => v.len(),
        GgufArray::Float32(v) => v.len(),
        GgufArray::Bool(v) => v.len(),
        GgufArray::String(v) => v.len(),
        GgufArray::Uint64(v) => v.len(),
        GgufArray::Int64(v) => v.len(),
        GgufArray::Float64(v) => v.len(),
    }
}

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

pub(crate) fn missing_tensor_err(tensor_name: &str) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: tensor_name.to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: format!("missing required tensor '{tensor_name}'"),
    }
}

fn read_positive_f32_meta(gguf: &GgufFile<'_>, key: &str) -> Result<Option<f32>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    let Some(num) = val.as_f32() else {
        return Err(K3Error::CapabilityMismatch {
            architecture: gguf.architecture().to_owned(),
            reason: format!("expected numeric GGUF metadata value for '{key}'"),
        });
    };
    if !num.is_finite() || num <= 0.0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: gguf.architecture().to_owned(),
            reason: format!("expected finite positive f32 for '{key}', got {num}"),
        });
    }
    Ok(Some(num))
}

fn read_orig_ctx_len_meta(gguf: &GgufFile<'_>, arch: &str) -> Result<Option<usize>, K3Error> {
    for suffix in [
        "rope.scaling.original_context_length",
        "rope.scaling.orig_ctx_len",
        "rope.scaling.original_max_position_embeddings",
    ] {
        let key = format!("{arch}.{suffix}");
        if let Some(val) = gguf.metadata_value(&key) {
            let Some(len) = val.as_usize() else {
                return Err(K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!("expected integer GGUF metadata value for '{key}'"),
                });
            };
            if len == 0 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!("expected non-zero context length for '{key}'"),
                });
            }
            return Ok(Some(len));
        }
    }
    Ok(None)
}

pub(crate) fn read_f32_array_meta(
    gguf: &GgufFile<'_>,
    key: &str,
) -> Result<Option<Vec<f32>>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    let GgufValue::Array(arr) = val else {
        return Err(K3Error::CapabilityMismatch {
            architecture: gguf.architecture().to_owned(),
            reason: format!("expected array for GGUF metadata key '{key}'"),
        });
    };
    let out: Vec<f32> = match arr {
        GgufArray::Float32(v) => v.clone(),
        GgufArray::Float64(v) =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "RoPE scaling factors are small positive constants representable in f32"
            )]
            v.iter().map(|&x| x as f32).collect()
        }
        GgufArray::Int32(v) =>
        {
            #[expect(
                clippy::cast_precision_loss,
                reason = "small integer RoPE factors convert to f32"
            )]
            v.iter().map(|&x| x as f32).collect()
        }
        GgufArray::Uint32(v) =>
        {
            #[expect(
                clippy::cast_precision_loss,
                reason = "small integer RoPE factors convert to f32"
            )]
            v.iter().map(|&x| x as f32).collect()
        }
        _ => {
            return Err(K3Error::CapabilityMismatch {
                architecture: gguf.architecture().to_owned(),
                reason: format!("expected numeric array for GGUF metadata key '{key}'"),
            });
        }
    };
    if out.is_empty() || out.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(K3Error::CapabilityMismatch {
            architecture: gguf.architecture().to_owned(),
            reason: format!("GGUF key '{key}' contains empty or invalid non-positive RoPE factors"),
        });
    }
    Ok(Some(out))
}

fn build_long_rope_from_tables(
    arch: &str,
    short: Option<Vec<f32>>,
    long: Option<Vec<f32>>,
    factors: Option<Vec<f32>>,
    orig_ctx: usize,
) -> Result<RopeScalingConfig, K3Error> {
    match (short, long, factors) {
        (Some(short_factor), Some(long_factor), _) => {
            if short_factor.len() != long_factor.len() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!(
                        "LongRoPE short_factor len {} != long_factor len {}",
                        short_factor.len(),
                        long_factor.len()
                    ),
                });
            }
            Ok(RopeScalingConfig::LongRope {
                short_factor,
                long_factor,
                original_max_position_embeddings: orig_ctx,
            })
        }
        (None, Some(long_factor), _) => Ok(RopeScalingConfig::LongRope {
            short_factor: vec![1.0_f32; long_factor.len()],
            long_factor,
            original_max_position_embeddings: orig_ctx,
        }),
        (Some(short_factor), None, None) => Ok(RopeScalingConfig::LongRope {
            long_factor: short_factor.clone(),
            short_factor,
            original_max_position_embeddings: orig_ctx,
        }),
        (_, _, Some(factors)) => Ok(RopeScalingConfig::LongRope {
            short_factor: factors.clone(),
            long_factor: factors,
            original_max_position_embeddings: orig_ctx,
        }),
        (None, None, None) => Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: "missing LongRoPE scaling factor tables in GGUF metadata".to_owned(),
        }),
    }
}

fn parse_rope_scaling_from_gguf(
    gguf: &GgufFile<'_>,
    arch: &str,
) -> Result<Option<RopeScalingConfig>, K3Error> {
    let type_key = format!("{arch}.rope.scaling.type");
    let scaling_type = match gguf.metadata_value(&type_key) {
        Some(val) => Some(val.as_str().ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("expected string value for GGUF metadata key '{type_key}'"),
        })?),
        None => None,
    };

    let factor = read_positive_f32_meta(gguf, &format!("{arch}.rope.scaling.factor"))?;
    let low_freq = read_positive_f32_meta(gguf, &format!("{arch}.rope.scaling.low_freq_factor"))?;
    let high_freq = read_positive_f32_meta(gguf, &format!("{arch}.rope.scaling.high_freq_factor"))?;
    let orig_ctx_opt = read_orig_ctx_len_meta(gguf, arch)?;
    let short_tbl = read_f32_array_meta(gguf, &format!("{arch}.rope.scaling.short_factor"))?;
    let long_tbl = read_f32_array_meta(gguf, &format!("{arch}.rope.scaling.long_factor"))?;
    let factors_tbl = read_f32_array_meta(gguf, &format!("{arch}.rope.scaling.factors"))?;

    match scaling_type {
        Some("none" | "") => Ok(None),
        Some("linear") => {
            let factor = factor.ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("missing '{arch}.rope.scaling.factor' for linear RoPE scaling"),
            })?;
            Ok(Some(RopeScalingConfig::Linear { factor }))
        }
        Some("llama3") => {
            let factor = factor.ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("missing '{arch}.rope.scaling.factor' for llama3 RoPE scaling"),
            })?;
            let low_freq_factor = low_freq.unwrap_or(1.0);
            let high_freq_factor = high_freq.unwrap_or(4.0);
            if high_freq_factor <= low_freq_factor {
                return Err(K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!(
                        "invalid llama3 RoPE frequency bounds: low={low_freq_factor}, high={high_freq_factor}"
                    ),
                });
            }
            Ok(Some(RopeScalingConfig::Llama3Smooth {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings: orig_ctx_opt.unwrap_or(8192),
            }))
        }
        Some("longrope" | "yarn" | "su") => Ok(Some(build_long_rope_from_tables(
            arch,
            short_tbl,
            long_tbl,
            factors_tbl,
            orig_ctx_opt.unwrap_or(8192),
        )?)),
        Some(other) => Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("unsupported RoPE scaling type '{other}'"),
        }),
        None => {
            if short_tbl.is_some() || long_tbl.is_some() || factors_tbl.is_some() {
                return Ok(Some(build_long_rope_from_tables(
                    arch,
                    short_tbl,
                    long_tbl,
                    factors_tbl,
                    orig_ctx_opt.unwrap_or(8192),
                )?));
            }
            if let Some(factor) = factor {
                if low_freq.is_some() || high_freq.is_some() || orig_ctx_opt.is_some() {
                    let low_freq_factor = low_freq.unwrap_or(1.0);
                    let high_freq_factor = high_freq.unwrap_or(4.0);
                    if high_freq_factor <= low_freq_factor {
                        return Err(K3Error::CapabilityMismatch {
                            architecture: arch.to_owned(),
                            reason: format!(
                                "invalid llama3 RoPE frequency bounds: low={low_freq_factor}, high={high_freq_factor}"
                            ),
                        });
                    }
                    return Ok(Some(RopeScalingConfig::Llama3Smooth {
                        factor,
                        low_freq_factor,
                        high_freq_factor,
                        original_max_position_embeddings: orig_ctx_opt.unwrap_or(8192),
                    }));
                }
                return Ok(Some(RopeScalingConfig::Linear { factor }));
            }
            Ok(None)
        }
    }
}
