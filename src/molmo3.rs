//! `Molmo3` multi-crop Vision Transformer connector and split `NVFP4`/`MXFP8` VLM bridge.
//!
//! Provides:
//! - [`Molmo3CropConfig`], [`Molmo3CropSet`], and [`tile_image_multicrop`] for dynamic multi-crop
//!   tiling (1 resized global overview crop + up to `max_local_crops` high-resolution local grid
//!   crops with bilinear resampling and fail-closed bounds checks).
//! - [`Molmo3VisionRecipe`] (`architecture_id() == "molmo3"`, implementing [`ArchRecipe`]):
//!   multi-layer `ViT` feature extraction and channel-wise concatenation, `2x2` spatial pooling
//!   (average pooling or pixel-shuffle merge), and a 2-layer `SwiGLU` or `GELU` MLP connector
//!   producing finite LLM soft-prompt embeddings ([`VisionTokens`]).
//! - [`Molmo3VlmBridge`]: split or unified checkpoint bridge streaming `QuantType::NVFP4` and
//!   `QuantType::MXFP8` `TensorView`s directly across [`ShardedModelContainer`] and
//!   [`ShardedSafeTensors`] without full-tensor `F32` materialization.

use jero_core::{
    ArchRecipe, EmbeddingPooling, ExecutionContext, GgufArray, GgufFile, GgufValue, K3Error,
    ModelMetadata, ModelWeights, QuantType, SafeTensorsFile, ShardedModelContainer,
    ShardedSafeTensors, TensorView,
};

use crate::kernels::{
    EMBED_POOL_CLS, EMBED_POOL_LAST_TOKEN, EMBED_POOL_MEAN, MatrixSlice, apply_layernorm_seq,
    bounds_err, checked_mul, decode_1d_view, decode_optional_1d, gelu_inplace_f32,
    infer_2d_other_dim, is_supported_vision_quant, linear_forward_seq, lookup_optional_tensor,
    mismatch_err, pixel_shuffle_merge_2x2_f32, pool_and_l2_normalize_f32,
    resize_rgb_bilinear_norm_f32, resolve_nvfp4_global_scale, silu_inplace_f32,
    spatial_avg_pool_2d_f32, validate_2d_linear_shape, validate_finite_slice, validate_view_ready,
};
use crate::vit::{
    VisionTokens, VitActivation, VitEncoderConfig, run_vit_encoder_multilayer,
    validate_encoder_config, validate_vit_layer_weights, validate_vit_stem_and_head,
};

const MOLMO3_ARCH: &str = "molmo3";
const MOLMO3_DEFAULT_MEAN: [f32; 3] = [0.5_f32, 0.5_f32, 0.5_f32];
const MOLMO3_DEFAULT_STD: [f32; 3] = [0.5_f32, 0.5_f32, 0.5_f32];

const PRE_NORM_WEIGHT_ALIASES: &[&str] = &[
    "molmo3.mm.input_norm.weight",
    "mm.input_norm.weight",
    "vision_backbone.image_projector.norm.weight",
    "model.vision_backbone.image_projector.norm.weight",
    "multi_modal_projector.norm.weight",
];
const PRE_NORM_BIAS_ALIASES: &[&str] = &[
    "molmo3.mm.input_norm.bias",
    "mm.input_norm.bias",
    "vision_backbone.image_projector.norm.bias",
    "model.vision_backbone.image_projector.norm.bias",
    "multi_modal_projector.norm.bias",
];

const SWIGLU_GATE_WEIGHT_ALIASES: &[&str] = &[
    "molmo3.mm.w1.weight",
    "molmo3.mm.gate.weight",
    "mm.w1.weight",
    "vision_backbone.image_projector.w1.weight",
    "model.vision_backbone.image_projector.w1.weight",
    "multi_modal_projector.w1.weight",
    "multi_modal_projector.gate_proj.weight",
];
const SWIGLU_GATE_BIAS_ALIASES: &[&str] = &[
    "molmo3.mm.w1.bias",
    "molmo3.mm.gate.bias",
    "mm.w1.bias",
    "vision_backbone.image_projector.w1.bias",
    "model.vision_backbone.image_projector.w1.bias",
    "multi_modal_projector.w1.bias",
    "multi_modal_projector.gate_proj.bias",
];

const SWIGLU_UP_WEIGHT_ALIASES: &[&str] = &[
    "molmo3.mm.w3.weight",
    "molmo3.mm.up.weight",
    "mm.w3.weight",
    "vision_backbone.image_projector.w3.weight",
    "model.vision_backbone.image_projector.w3.weight",
    "multi_modal_projector.w3.weight",
    "multi_modal_projector.up_proj.weight",
];
const SWIGLU_UP_BIAS_ALIASES: &[&str] = &[
    "molmo3.mm.w3.bias",
    "molmo3.mm.up.bias",
    "mm.w3.bias",
    "vision_backbone.image_projector.w3.bias",
    "model.vision_backbone.image_projector.w3.bias",
    "multi_modal_projector.w3.bias",
    "multi_modal_projector.up_proj.bias",
];

const SWIGLU_DOWN_WEIGHT_ALIASES: &[&str] = &[
    "molmo3.mm.w2.weight",
    "molmo3.mm.down.weight",
    "mm.w2.weight",
    "vision_backbone.image_projector.w2.weight",
    "model.vision_backbone.image_projector.w2.weight",
    "multi_modal_projector.w2.weight",
    "multi_modal_projector.down_proj.weight",
];
const SWIGLU_DOWN_BIAS_ALIASES: &[&str] = &[
    "molmo3.mm.w2.bias",
    "molmo3.mm.down.bias",
    "mm.w2.bias",
    "vision_backbone.image_projector.w2.bias",
    "model.vision_backbone.image_projector.w2.bias",
    "multi_modal_projector.w2.bias",
    "multi_modal_projector.down_proj.bias",
];

const GELU_FC1_WEIGHT_ALIASES: &[&str] = &[
    "molmo3.mm.0.weight",
    "molmo3.mm.fc1.weight",
    "mm.0.weight",
    "mmproj.0.weight",
    "mmproj.fc1.weight",
    "multi_modal_projector.linear_1.weight",
];
const GELU_FC1_BIAS_ALIASES: &[&str] = &[
    "molmo3.mm.0.bias",
    "molmo3.mm.fc1.bias",
    "mm.0.bias",
    "mmproj.0.bias",
    "mmproj.fc1.bias",
    "multi_modal_projector.linear_1.bias",
];

const GELU_FC2_WEIGHT_ALIASES: &[&str] = &[
    "molmo3.mm.2.weight",
    "molmo3.mm.fc2.weight",
    "mm.2.weight",
    "mmproj.2.weight",
    "mmproj.fc2.weight",
    "multi_modal_projector.linear_2.weight",
];
const GELU_FC2_BIAS_ALIASES: &[&str] = &[
    "molmo3.mm.2.bias",
    "molmo3.mm.fc2.bias",
    "mm.2.bias",
    "mmproj.2.bias",
    "mmproj.fc2.bias",
    "multi_modal_projector.linear_2.bias",
];

const POST_NORM_WEIGHT_ALIASES: &[&str] = &[
    "molmo3.mm.norm.weight",
    "mm.norm.weight",
    "mm.post_norm.weight",
    "multi_modal_projector.post_norm.weight",
];
const POST_NORM_BIAS_ALIASES: &[&str] = &[
    "molmo3.mm.norm.bias",
    "mm.norm.bias",
    "mm.post_norm.bias",
    "multi_modal_projector.post_norm.bias",
];

/// `2x2` spatial pooling mode applied after multi-layer `ViT` feature concatenation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Molmo3PoolMode {
    /// Non-overlapping `2x2` spatial average pooling (`tokens / 4`, width unchanged).
    #[default]
    SpatialAvg2x2,
    /// `2x2` spatial pixel-shuffle concatenation (`tokens / 4`, width `4x`).
    PixelShuffle2x2,
}

/// 2-layer multimodal connector MLP variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Molmo3ConnectorAct {
    /// Gated `SwiGLU` connector: `down(silu(gate(x)) * up(x))`.
    #[default]
    SwiGlu,
    /// Standard 2-layer `GELU` connector: `fc2(gelu(fc1(x)))`.
    Gelu,
}

/// Configuration for dynamic multi-crop image tiling into 1 global crop plus local grid crops.
#[derive(Debug, Clone, PartialEq)]
pub struct Molmo3CropConfig {
    /// Square crop side length in pixels.
    pub crop_size: usize,
    /// Maximum number of high-resolution local grid crops (excluding the global overview crop).
    pub max_local_crops: usize,
    /// Maximum row or column count permitted for the local crop grid.
    pub max_grid_dim: usize,
    /// Per-channel RGB normalization mean.
    pub image_mean: [f32; 3],
    /// Per-channel RGB normalization standard deviation (must be strictly positive and finite).
    pub image_std: [f32; 3],
}

impl Default for Molmo3CropConfig {
    fn default() -> Self {
        Self {
            crop_size: 336,
            max_local_crops: 12,
            max_grid_dim: 4,
            image_mean: MOLMO3_DEFAULT_MEAN,
            image_std: MOLMO3_DEFAULT_STD,
        }
    }
}

impl Molmo3CropConfig {
    /// Constructs a crop configuration with default `SigLIP`-style normalization statistics.
    #[must_use]
    pub const fn new(crop_size: usize, max_local_crops: usize) -> Self {
        Self {
            crop_size,
            max_local_crops,
            max_grid_dim: 4,
            image_mean: MOLMO3_DEFAULT_MEAN,
            image_std: MOLMO3_DEFAULT_STD,
        }
    }

    /// Sets the maximum local crop grid dimension along either spatial axis.
    #[must_use]
    pub const fn with_max_grid_dim(mut self, max_grid_dim: usize) -> Self {
        self.max_grid_dim = max_grid_dim;
        self
    }

    /// Sets per-channel RGB normalization mean and standard deviation.
    #[must_use]
    pub const fn with_norm(mut self, image_mean: [f32; 3], image_std: [f32; 3]) -> Self {
        self.image_mean = image_mean;
        self.image_std = image_std;
        self
    }

    fn validate(&self) -> Result<(), K3Error> {
        if self.crop_size == 0 {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                "Molmo3CropConfig crop_size must be non-zero",
            ));
        }
        if self.max_grid_dim == 0 {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                "Molmo3CropConfig max_grid_dim must be non-zero",
            ));
        }
        validate_finite_slice("molmo3.image_mean", &self.image_mean)?;
        for &s in &self.image_std {
            if !s.is_finite() || s <= 0.0_f32 {
                return Err(mismatch_err(
                    MOLMO3_ARCH,
                    format!("Molmo3CropConfig image_std ({s}) must be finite and positive"),
                ));
            }
        }
        Ok(())
    }
}

/// Multi-crop normalized `CHW` image batch produced by [`tile_image_multicrop`].
#[derive(Debug, Clone, PartialEq)]
pub struct Molmo3CropSet {
    /// Resized global overview crop in normalized `CHW` `[3, crop_size, crop_size]` layout.
    pub global_crop: Vec<f32>,
    /// Row-major local grid crops, each in normalized `CHW` `[3, crop_size, crop_size]` layout.
    pub local_crops: Vec<Vec<f32>>,
    /// Number of rows in the local crop grid (`0` when `local_crops` is empty).
    pub grid_rows: usize,
    /// Number of columns in the local crop grid (`0` when `local_crops` is empty).
    pub grid_cols: usize,
    /// Square pixel height and width of every crop.
    pub crop_size: usize,
    /// Channel count (`3` for RGB).
    pub channels: usize,
}

impl Molmo3CropSet {
    /// Returns the total crop count (`1` global overview + `local_crops.len()`).
    #[must_use]
    pub fn total_crops(&self) -> usize {
        1 + self.local_crops.len()
    }

    /// Verifies crop counts, buffer dimensions, and finiteness across all crops.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any crop dimension or pixel value is invalid.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.channels != 3 || self.crop_size == 0 {
            return Err(bounds_err(
                "molmo3.crops",
                3,
                self.channels,
                format!(
                    "invalid crop metadata: channels={}, crop_size={}",
                    self.channels, self.crop_size
                ),
            ));
        }
        let expected_grid = checked_mul("molmo3.crop_grid", self.grid_rows, self.grid_cols)?;
        if self.local_crops.len() != expected_grid {
            return Err(bounds_err(
                "molmo3.local_crops",
                expected_grid,
                self.local_crops.len(),
                format!(
                    "local_crops length {} != grid_rows ({}) * grid_cols ({})",
                    self.local_crops.len(),
                    self.grid_rows,
                    self.grid_cols
                ),
            ));
        }
        let crop_hw = checked_mul("molmo3.crop_hw", self.crop_size, self.crop_size)?;
        let expected_len = checked_mul("molmo3.crop_elems", self.channels, crop_hw)?;
        if self.global_crop.len() != expected_len {
            return Err(bounds_err(
                "molmo3.global_crop",
                expected_len,
                self.global_crop.len(),
                format!(
                    "global_crop length {} != expected {expected_len}",
                    self.global_crop.len()
                ),
            ));
        }
        validate_finite_slice("molmo3.global_crop", &self.global_crop)?;
        for (idx, crop) in self.local_crops.iter().enumerate() {
            if crop.len() != expected_len {
                return Err(bounds_err(
                    "molmo3.local_crop",
                    expected_len,
                    crop.len(),
                    format!(
                        "local_crops[{idx}] length {} != expected {expected_len}",
                        crop.len()
                    ),
                ));
            }
            validate_finite_slice("molmo3.local_crop", crop)?;
        }
        Ok(())
    }
}

/// Tiles an interleaved RGB `HWC` image `[src_h, src_w, 3]` into 1 resized global overview crop
/// and up to `config.max_local_crops` high-resolution local grid crops in normalized `CHW` layout.
///
/// # Errors
/// Returns [`K3Error`] if `config` is invalid, source dimensions are zero or overflow `usize`,
/// `src_hwc.len() != src_h * src_w * 3`, or any input pixel is non-finite.
pub fn tile_image_multicrop(
    src_hwc: &[f32],
    src_h: usize,
    src_w: usize,
    config: &Molmo3CropConfig,
) -> Result<Molmo3CropSet, K3Error> {
    config.validate()?;
    if src_h == 0 || src_w == 0 {
        return Err(bounds_err(
            "molmo3.src_hwc",
            3,
            src_hwc.len(),
            format!("source image dimensions ({src_h}x{src_w}) must be non-zero"),
        ));
    }
    let src_pixels = checked_mul("molmo3.src_hwc", src_h, src_w)?;
    let src_elems = checked_mul("molmo3.src_hwc", src_pixels, 3)?;
    if src_hwc.len() != src_elems {
        return Err(bounds_err(
            "molmo3.src_hwc",
            src_elems,
            src_hwc.len(),
            format!(
                "source RGB HWC length {} != expected {src_elems} ({src_h}x{src_w}x3)",
                src_hwc.len()
            ),
        ));
    }
    validate_finite_slice("molmo3.src_hwc", src_hwc)?;

    let crop = config.crop_size;
    let crop_hw = checked_mul("molmo3.crop_hw", crop, crop)?;
    let crop_elems = checked_mul("molmo3.crop_elems", 3, crop_hw)?;
    let mut global_crop = vec![0.0_f32; crop_elems];
    resize_rgb_bilinear_norm_f32(
        &mut global_crop,
        src_hwc,
        src_h,
        src_w,
        crop,
        crop,
        config.image_mean,
        config.image_std,
    )?;

    let (grid_rows, grid_cols) = choose_best_crop_grid(
        src_h,
        src_w,
        crop,
        config.max_local_crops,
        config.max_grid_dim,
    );
    if grid_rows == 0 || grid_cols == 0 {
        return Ok(Molmo3CropSet {
            global_crop,
            local_crops: Vec::new(),
            grid_rows: 0,
            grid_cols: 0,
            crop_size: crop,
            channels: 3,
        });
    }

    let canvas_h = checked_mul("molmo3.canvas_h", grid_rows, crop)?;
    let canvas_w = checked_mul("molmo3.canvas_w", grid_cols, crop)?;
    let canvas_area = checked_mul("molmo3.canvas_area", canvas_h, canvas_w)?;
    let canvas_elems = checked_mul("molmo3.canvas_elems", 3, canvas_area)?;
    let mut canvas_chw = vec![0.0_f32; canvas_elems];
    resize_rgb_bilinear_norm_f32(
        &mut canvas_chw,
        src_hwc,
        src_h,
        src_w,
        canvas_h,
        canvas_w,
        config.image_mean,
        config.image_std,
    )?;

    let mut local_crops = Vec::with_capacity(grid_rows * grid_cols);
    for ry in 0..grid_rows {
        for rx in 0..grid_cols {
            let mut tile = vec![0.0_f32; crop_elems];
            for c in 0..3 {
                let src_plane = c * canvas_area;
                let dst_plane = c * crop_hw;
                for y in 0..crop {
                    let sy = ry * crop + y;
                    let src_off = src_plane + sy * canvas_w + rx * crop;
                    let dst_off = dst_plane + y * crop;
                    tile[dst_off..dst_off + crop]
                        .copy_from_slice(&canvas_chw[src_off..src_off + crop]);
                }
            }
            local_crops.push(tile);
        }
    }

    Ok(Molmo3CropSet {
        global_crop,
        local_crops,
        grid_rows,
        grid_cols,
        crop_size: crop,
        channels: 3,
    })
}

fn choose_best_crop_grid(
    src_h: usize,
    src_w: usize,
    crop_size: usize,
    max_local_crops: usize,
    max_grid_dim: usize,
) -> (usize, usize) {
    if max_local_crops == 0 || max_grid_dim == 0 {
        return (0, 0);
    }
    if src_h <= crop_size && src_w <= crop_size {
        return (0, 0);
    }

    #[expect(clippy::cast_precision_loss, reason = "image dims fit exact f64 range")]
    let orig_rows = src_h as f64;
    #[expect(clippy::cast_precision_loss, reason = "image dims fit exact f64 range")]
    let orig_cols = src_w as f64;

    let mut best = (1_usize, 1_usize);
    let mut best_eff_area = -1.0_f64;
    let mut best_wasted = f64::INFINITY;
    let mut best_count = usize::MAX;

    for rows in 1..=max_grid_dim {
        for cols in 1..=max_grid_dim {
            let Some(count) = rows.checked_mul(cols) else {
                continue;
            };
            if count > max_local_crops {
                continue;
            }
            let Some(target_h) = rows.checked_mul(crop_size) else {
                continue;
            };
            let Some(target_w) = cols.checked_mul(crop_size) else {
                continue;
            };
            #[expect(
                clippy::cast_precision_loss,
                reason = "canvas dims fit exact f64 range"
            )]
            let cand_rows = target_h as f64;
            #[expect(
                clippy::cast_precision_loss,
                reason = "canvas dims fit exact f64 range"
            )]
            let cand_cols = target_w as f64;

            let scale = (cand_cols / orig_cols)
                .min(cand_rows / orig_rows)
                .min(1.0_f64);
            let eff_h = (orig_rows * scale).round().min(cand_rows);
            let eff_w = (orig_cols * scale).round().min(cand_cols);
            let eff_area = eff_h * eff_w;
            let wasted = cand_rows * cand_cols - eff_area;

            let better = eff_area > best_eff_area + 1e-6_f64
                || ((eff_area - best_eff_area).abs() <= 1e-6_f64
                    && (wasted < best_wasted - 1e-6_f64
                        || ((wasted - best_wasted).abs() <= 1e-6_f64 && count < best_count)));
            if better {
                best = (rows, cols);
                best_eff_area = eff_area;
                best_wasted = wasted;
                best_count = count;
            }
        }
    }
    best
}

fn chw_to_hwc(
    chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, K3Error> {
    if channels != 3 || height == 0 || width == 0 {
        return Err(bounds_err(
            "molmo3.vision_input",
            3,
            channels,
            format!("invalid CHW vision dims ({channels}, {height}, {width}); expected channels=3"),
        ));
    }
    let hw = checked_mul("molmo3.vision_input", height, width)?;
    let elems = checked_mul("molmo3.vision_input", channels, hw)?;
    if chw.len() != elems {
        return Err(bounds_err(
            "molmo3.vision_input",
            elems,
            chw.len(),
            format!("CHW input length {} != expected {elems}", chw.len()),
        ));
    }
    validate_finite_slice("molmo3.vision_input", chw)?;
    let mut hwc = vec![0.0_f32; elems];
    for y in 0..height {
        for x in 0..width {
            let hw_idx = y * width + x;
            for c in 0..3 {
                hwc[hw_idx * 3 + c] = chw[c * hw + hw_idx];
            }
        }
    }
    Ok(hwc)
}

/// `Molmo3` multi-crop Vision Transformer + `2x2` spatial pooling + 2-layer `SwiGLU`/`GELU`
/// multimodal connector recipe (`"molmo3"`).
#[derive(Debug, Clone, PartialEq)]
pub struct Molmo3VisionRecipe {
    /// Canonical architecture identifier (`"molmo3"`).
    pub architecture: &'static str,
    /// Square crop input resolution expected by the `ViT` encoder.
    pub image_size: usize,
    /// Square convolution patch stride and kernel size.
    pub patch_size: usize,
    /// Input color channel count (`3` for RGB).
    pub in_channels: usize,
    /// Number of bidirectional `ViT` transformer layers.
    pub num_layers: usize,
    /// Hidden embedding width per `ViT` layer token.
    pub hidden_dim: usize,
    /// `ViT` feed-forward MLP intermediate width.
    pub ffn_dim: usize,
    /// Number of bidirectional self-attention heads in the `ViT` encoder.
    pub n_heads: usize,
    /// Scalar dimension per attention head (`hidden_dim / n_heads`).
    pub head_dim: usize,
    /// `LayerNorm` stability epsilon.
    pub norm_eps: f32,
    /// Prepends a `[CLS]` token when enabled (stripped prior to `2x2` spatial pooling).
    pub use_cls_token: bool,
    /// Uses `QuickGELU` in `ViT` blocks when `true`, or `GELU_tanh` when `false`.
    pub use_quick_gelu: bool,
    /// Zero-indexed `ViT` layer outputs concatenated channel-wise before pooling.
    pub feature_layers: Vec<usize>,
    /// `2x2` spatial pooling mode applied after multi-layer concatenation.
    pub pool_mode: Molmo3PoolMode,
    /// 2-layer connector activation variant (`SwiGlu` or `Gelu`).
    pub connector_act: Molmo3ConnectorAct,
    /// Optional expected LLM soft-prompt embedding dimension.
    pub llm_embed_dim: Option<usize>,
    /// Multi-crop preprocessing configuration.
    pub crop_config: Molmo3CropConfig,
}

impl Default for Molmo3VisionRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Molmo3VisionRecipe {
    /// Creates a default `Molmo3` multi-crop vision recipe (`336x336`, `patch_size = 14`,
    /// 2-layer feature concatenation, `2x2` spatial average pooling, `SwiGLU` connector).
    #[must_use]
    pub fn new() -> Self {
        Self {
            architecture: MOLMO3_ARCH,
            image_size: 336,
            patch_size: 14,
            in_channels: 3,
            num_layers: 12,
            hidden_dim: 768,
            ffn_dim: 3072,
            n_heads: 12,
            head_dim: 64,
            norm_eps: 1e-6,
            use_cls_token: false,
            use_quick_gelu: false,
            feature_layers: vec![10, 11],
            pool_mode: Molmo3PoolMode::SpatialAvg2x2,
            connector_act: Molmo3ConnectorAct::SwiGlu,
            llm_embed_dim: None,
            crop_config: Molmo3CropConfig::default(),
        }
    }

    /// Configures core geometric and transformer dimensions and updates `crop_config.crop_size`
    /// and default `feature_layers` to cover the last layer (or last two when `num_layers >= 2`).
    #[must_use]
    pub fn with_dims(
        mut self,
        image_size: usize,
        patch_size: usize,
        num_layers: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        n_heads: usize,
    ) -> Self {
        self.image_size = image_size;
        self.crop_config.crop_size = image_size;
        self.patch_size = patch_size;
        self.num_layers = num_layers;
        self.hidden_dim = hidden_dim;
        self.ffn_dim = ffn_dim;
        self.n_heads = n_heads;
        self.head_dim = hidden_dim
            .checked_div(n_heads)
            .filter(|&v| v > 0)
            .unwrap_or(1);
        self.feature_layers = default_feature_layers(num_layers);
        self
    }

    /// Overrides the zero-indexed `ViT` layers concatenated before `2x2` pooling.
    #[must_use]
    pub fn with_feature_layers(mut self, feature_layers: Vec<usize>) -> Self {
        self.feature_layers = feature_layers;
        self
    }

    /// Sets the `2x2` spatial pooling mode.
    #[must_use]
    pub const fn with_pool_mode(mut self, pool_mode: Molmo3PoolMode) -> Self {
        self.pool_mode = pool_mode;
        self
    }

    /// Sets the 2-layer connector MLP activation (`SwiGlu` or `Gelu`).
    #[must_use]
    pub const fn with_connector_act(mut self, connector_act: Molmo3ConnectorAct) -> Self {
        self.connector_act = connector_act;
        self
    }

    /// Sets the expected LLM soft-prompt embedding dimension.
    #[must_use]
    pub const fn with_llm_embed_dim(mut self, llm_embed_dim: usize) -> Self {
        self.llm_embed_dim = Some(llm_embed_dim);
        self
    }

    /// Sets the multi-crop preprocessing configuration and synchronizes `image_size`.
    #[must_use]
    pub fn with_crop_config(mut self, crop_config: Molmo3CropConfig) -> Self {
        self.image_size = crop_config.crop_size;
        self.crop_config = crop_config;
        self
    }

    /// Enables or disables `[CLS]` token prepending in the `ViT` encoder.
    #[must_use]
    pub const fn with_cls_token(mut self, enabled: bool) -> Self {
        self.use_cls_token = enabled;
        self
    }

    /// Hydrates a [`Molmo3VisionRecipe`] from a parsed [`GgufFile`] (`molmo3.*` keys with
    /// `clip.vision.*` fallbacks), failing closed on invalid hyperparameters or mismatched
    /// architecture metadata.
    ///
    /// # Errors
    /// Returns [`K3Error`] if metadata declares an incompatible architecture or invalid
    /// dimensions, epsilon, or `feature_layers`.
    pub fn try_from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::new();
        validate_molmo3_arch(gguf.metadata().architecture())?;
        apply_gguf_vision_dims(gguf, &mut recipe)?;
        apply_gguf_molmo3_opts(gguf, &mut recipe)?;
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`Molmo3VisionRecipe`] from a parsed [`SafeTensorsFile`] `__metadata__` map,
    /// failing closed on invalid hyperparameters or mismatched architecture metadata.
    ///
    /// # Errors
    /// Returns [`K3Error`] if metadata declares an incompatible architecture or invalid
    /// dimensions, epsilon, or `feature_layers`.
    pub fn try_from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::new();
        validate_molmo3_arch(st.metadata().architecture())?;
        apply_st_vision_dims(st, &mut recipe)?;
        apply_st_molmo3_opts(st, &mut recipe)?;
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Returns the concatenated per-patch dimension produced by multi-layer extraction before `2x2` pooling.
    #[must_use]
    pub fn concat_feature_dim(&self) -> usize {
        self.feature_layers.len().saturating_mul(self.hidden_dim)
    }

    /// Returns the input dimension expected by the 2-layer MLP connector after `2x2` spatial pooling.
    #[must_use]
    pub fn pooled_feature_dim(&self) -> usize {
        let concat = self.concat_feature_dim();
        match self.pool_mode {
            Molmo3PoolMode::SpatialAvg2x2 => concat,
            Molmo3PoolMode::PixelShuffle2x2 => concat.saturating_mul(4),
        }
    }

    fn as_vit_config(&self) -> VitEncoderConfig<'_> {
        VitEncoderConfig {
            architecture: self.architecture,
            image_size: self.image_size,
            patch_size: self.patch_size,
            in_channels: self.in_channels,
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            projection_dim: None,
            norm_eps: self.norm_eps,
            activation: if self.use_quick_gelu {
                VitActivation::QuickGelu
            } else {
                VitActivation::GeluTanh
            },
            use_cls_token: self.use_cls_token,
            use_map_head: false,
        }
    }

    fn validate_config(&self) -> Result<usize, K3Error> {
        let attn_dim = validate_encoder_config(&self.as_vit_config())?;
        self.crop_config.validate()?;
        if self.in_channels != 3 {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                format!("Molmo3 requires 3 RGB channels, got {}", self.in_channels),
            ));
        }
        if self.crop_config.crop_size != self.image_size {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                format!(
                    "crop_config.crop_size ({}) must match recipe image_size ({})",
                    self.crop_config.crop_size, self.image_size
                ),
            ));
        }
        if self.image_size % self.patch_size != 0 {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                format!(
                    "image_size ({}) must be divisible by patch_size ({})",
                    self.image_size, self.patch_size
                ),
            ));
        }
        let grid = self.image_size / self.patch_size;
        if grid < 2 || grid % 2 != 0 {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                format!(
                    "Molmo3 2x2 spatial pooling requires even patch grid >= 2, got {grid}x{grid}"
                ),
            ));
        }
        if self.feature_layers.is_empty() {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                "Molmo3 feature_layers must be non-empty",
            ));
        }
        for &idx in &self.feature_layers {
            if idx >= self.num_layers {
                return Err(mismatch_err(
                    MOLMO3_ARCH,
                    format!(
                        "Molmo3 feature layer {idx} out of bounds for num_layers={}",
                        self.num_layers
                    ),
                ));
            }
        }
        if self.llm_embed_dim == Some(0) {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                "Molmo3 llm_embed_dim cannot be zero when configured",
            ));
        }
        Ok(attn_dim)
    }

    /// Extracts multi-layer concatenated `ViT` features and applies `2x2` spatial pooling for every
    /// crop in `crops`, returning flattened pooled features `(features, total_tokens, pooled_dim)`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid config/crops, missing/corrupt weights, or non-finite values.
    pub fn encode_multicrop_features(
        &self,
        vision_weights: &dyn ModelWeights,
        crops: &Molmo3CropSet,
    ) -> Result<(Vec<f32>, usize, usize), K3Error> {
        self.validate_config()?;
        crops.validate()?;
        if crops.crop_size != self.image_size {
            return Err(bounds_err(
                "molmo3.crops",
                self.image_size,
                crops.crop_size,
                format!(
                    "crop_size ({}) does not match recipe image_size ({})",
                    crops.crop_size, self.image_size
                ),
            ));
        }
        let vit_cfg = self.as_vit_config();
        let grid_side = self.image_size / self.patch_size;
        let pooled_side = grid_side / 2;
        let pooled_per_crop = checked_mul("molmo3.pooled_grid", pooled_side, pooled_side)?;
        let concat_dim = checked_mul(MOLMO3_ARCH, self.feature_layers.len(), self.hidden_dim)?;
        let pooled_dim = match self.pool_mode {
            Molmo3PoolMode::SpatialAvg2x2 => concat_dim,
            Molmo3PoolMode::PixelShuffle2x2 => checked_mul(MOLMO3_ARCH, concat_dim, 4)?,
        };
        let total_tokens =
            checked_mul("molmo3.total_tokens", crops.total_crops(), pooled_per_crop)?;
        let mut all_pooled =
            Vec::with_capacity(checked_mul("molmo3.all_pooled", total_tokens, pooled_dim)?);
        let mut crop_pooled =
            vec![0.0_f32; checked_mul("molmo3.crop_pooled", pooled_per_crop, pooled_dim)?];

        let iter = core::iter::once(&crops.global_crop).chain(crops.local_crops.iter());
        for crop_chw in iter {
            let concat = run_vit_encoder_multilayer(
                &vit_cfg,
                vision_weights,
                crop_chw,
                crops.channels,
                crops.crop_size,
                crops.crop_size,
                &self.feature_layers,
            )?;
            let normed_opt = apply_optional_connector_norm(
                vision_weights,
                PRE_NORM_WEIGHT_ALIASES,
                PRE_NORM_BIAS_ALIASES,
                &concat.tokens,
                concat.seq_len,
                concat.hidden_dim,
                self.norm_eps,
            )?;
            let pre_pool = normed_opt.as_deref().unwrap_or(&concat.tokens);
            match self.pool_mode {
                Molmo3PoolMode::SpatialAvg2x2 => {
                    spatial_avg_pool_2d_f32(
                        &mut crop_pooled,
                        pre_pool,
                        concat.grid_h,
                        concat.grid_w,
                        concat.hidden_dim,
                        2,
                    )?;
                }
                Molmo3PoolMode::PixelShuffle2x2 => {
                    pixel_shuffle_merge_2x2_f32(
                        &mut crop_pooled,
                        pre_pool,
                        concat.grid_h,
                        concat.grid_w,
                        concat.hidden_dim,
                    )?;
                }
            }
            all_pooled.extend_from_slice(&crop_pooled);
        }

        validate_finite_slice("molmo3.pooled_features", &all_pooled)?;
        Ok((all_pooled, total_tokens, pooled_dim))
    }

    /// Runs the 2-layer `SwiGLU` or `GELU` MLP connector over pooled features, streaming
    /// `QuantType::NVFP4` and `QuantType::MXFP8` weights directly with optional `weight_scale_2`.
    ///
    /// # Errors
    /// Returns [`K3Error`] if connector weights are missing/incomplete/mismatched or produce
    /// non-finite outputs.
    pub fn project_pooled_features(
        &self,
        connector_weights: &dyn ModelWeights,
        pooled_features: &[f32],
        num_tokens: usize,
        in_dim: usize,
    ) -> Result<VisionTokens, K3Error> {
        self.validate_config()?;
        let expected_in_dim = self.pooled_feature_dim();
        if num_tokens == 0 || in_dim != expected_in_dim {
            return Err(bounds_err(
                "molmo3.connector_in",
                expected_in_dim,
                in_dim,
                format!(
                    "expected {expected_in_dim} pooled features per token and num_tokens > 0, got num_tokens={num_tokens}, in_dim={in_dim}"
                ),
            ));
        }
        let expected_elems = checked_mul("molmo3.connector_in", num_tokens, in_dim)?;
        if pooled_features.len() != expected_elems {
            return Err(bounds_err(
                "molmo3.connector_in",
                expected_elems,
                pooled_features.len(),
                format!(
                    "pooled_features length {} != expected {expected_elems}",
                    pooled_features.len()
                ),
            ));
        }
        validate_finite_slice("molmo3.connector_in", pooled_features)?;

        let (mut projected, out_dim) = match self.connector_act {
            Molmo3ConnectorAct::SwiGlu => run_swiglu_connector(
                connector_weights,
                pooled_features,
                num_tokens,
                in_dim,
                self.llm_embed_dim,
            )?,
            Molmo3ConnectorAct::Gelu => run_gelu_connector(
                connector_weights,
                pooled_features,
                num_tokens,
                in_dim,
                self.llm_embed_dim,
            )?,
        };

        if let Some(expected_dim) = self.llm_embed_dim {
            if out_dim != expected_dim {
                return Err(mismatch_err(
                    MOLMO3_ARCH,
                    format!(
                        "connector output dim {out_dim} != expected llm_embed_dim {expected_dim}"
                    ),
                ));
            }
        }

        if let Some(post_normed) = apply_optional_connector_norm(
            connector_weights,
            POST_NORM_WEIGHT_ALIASES,
            POST_NORM_BIAS_ALIASES,
            &projected,
            num_tokens,
            out_dim,
            self.norm_eps,
        )? {
            projected = post_normed;
        }
        validate_finite_slice("molmo3.soft_prompt", &projected)?;

        let pooled_side = (self.image_size / self.patch_size) / 2;
        let (grid_h, grid_w) = if num_tokens % pooled_side == 0 {
            (num_tokens / pooled_side, pooled_side)
        } else {
            (num_tokens, 1)
        };

        Ok(VisionTokens {
            tokens: projected,
            seq_len: num_tokens,
            grid_h,
            grid_w,
            hidden_dim: out_dim,
            has_cls_token: false,
        })
    }

    /// Runs the full multi-crop `ViT` extraction + `2x2` spatial pooling + connector MLP pipeline
    /// using separate `vision_weights` and `connector_weights`, returning LLM soft-prompt
    /// [`VisionTokens`].
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid config/crops, weight validation errors, or non-finite output.
    pub fn encode_crops_to_vision_tokens_split(
        &self,
        vision_weights: &dyn ModelWeights,
        connector_weights: &dyn ModelWeights,
        crops: &Molmo3CropSet,
    ) -> Result<VisionTokens, K3Error> {
        let (pooled, total_tokens, pooled_dim) =
            self.encode_multicrop_features(vision_weights, crops)?;
        self.project_pooled_features(connector_weights, &pooled, total_tokens, pooled_dim)
    }

    fn validate_connector_weights(
        &self,
        connector_weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let in_dim = self.pooled_feature_dim();
        match self.connector_act {
            Molmo3ConnectorAct::SwiGlu => {
                let gate_w = require_tensor(
                    connector_weights,
                    SWIGLU_GATE_WEIGHT_ALIASES,
                    "molmo3.mm.w1.weight",
                )?;
                let up_w = require_tensor(
                    connector_weights,
                    SWIGLU_UP_WEIGHT_ALIASES,
                    "molmo3.mm.w3.weight",
                )?;
                let down_w = require_tensor(
                    connector_weights,
                    SWIGLU_DOWN_WEIGHT_ALIASES,
                    "molmo3.mm.w2.weight",
                )?;
                let mlp_hidden = infer_2d_other_dim(&gate_w, in_dim, "molmo3.mm.w1")?;
                validate_2d_linear_shape(&up_w, mlp_hidden, in_dim)?;
                let out_dim = match self.llm_embed_dim {
                    Some(expected) => {
                        validate_2d_linear_shape(&down_w, expected, mlp_hidden)?;
                        expected
                    }
                    None => infer_2d_other_dim(&down_w, mlp_hidden, "molmo3.mm.w2")?,
                };
                for view in [&gate_w, &up_w, &down_w] {
                    validate_view_ready(view, MOLMO3_ARCH)?;
                    if view.quant() == QuantType::NVFP4 {
                        let _ = resolve_nvfp4_global_scale(
                            connector_weights,
                            view.name(),
                            MOLMO3_ARCH,
                        )?;
                    }
                }
                if let Some(gb) =
                    lookup_optional_tensor(connector_weights, SWIGLU_GATE_BIAS_ALIASES)?
                {
                    let _ = decode_1d_view(&gb, mlp_hidden, MOLMO3_ARCH)?;
                }
                if let Some(ub) = lookup_optional_tensor(connector_weights, SWIGLU_UP_BIAS_ALIASES)?
                {
                    let _ = decode_1d_view(&ub, mlp_hidden, MOLMO3_ARCH)?;
                }
                if let Some(db) =
                    lookup_optional_tensor(connector_weights, SWIGLU_DOWN_BIAS_ALIASES)?
                {
                    let _ = decode_1d_view(&db, out_dim, MOLMO3_ARCH)?;
                }
            }
            Molmo3ConnectorAct::Gelu => {
                let fc1_w = require_tensor(
                    connector_weights,
                    GELU_FC1_WEIGHT_ALIASES,
                    "molmo3.mm.0.weight",
                )?;
                let fc2_w = require_tensor(
                    connector_weights,
                    GELU_FC2_WEIGHT_ALIASES,
                    "molmo3.mm.2.weight",
                )?;
                let mlp_hidden = infer_2d_other_dim(&fc1_w, in_dim, "molmo3.mm.0")?;
                let out_dim = match self.llm_embed_dim {
                    Some(expected) => {
                        validate_2d_linear_shape(&fc2_w, expected, mlp_hidden)?;
                        expected
                    }
                    None => infer_2d_other_dim(&fc2_w, mlp_hidden, "molmo3.mm.2")?,
                };
                for view in [&fc1_w, &fc2_w] {
                    validate_view_ready(view, MOLMO3_ARCH)?;
                    if view.quant() == QuantType::NVFP4 {
                        let _ = resolve_nvfp4_global_scale(
                            connector_weights,
                            view.name(),
                            MOLMO3_ARCH,
                        )?;
                    }
                }
                if let Some(b1) = lookup_optional_tensor(connector_weights, GELU_FC1_BIAS_ALIASES)?
                {
                    let _ = decode_1d_view(&b1, mlp_hidden, MOLMO3_ARCH)?;
                }
                if let Some(b2) = lookup_optional_tensor(connector_weights, GELU_FC2_BIAS_ALIASES)?
                {
                    let _ = decode_1d_view(&b2, out_dim, MOLMO3_ARCH)?;
                }
            }
        }
        Ok(())
    }

    fn has_any_connector_tensor(&self, weights: &dyn ModelWeights) -> bool {
        let slices: &[&[&str]] = match self.connector_act {
            Molmo3ConnectorAct::SwiGlu => &[
                SWIGLU_GATE_WEIGHT_ALIASES,
                SWIGLU_UP_WEIGHT_ALIASES,
                SWIGLU_DOWN_WEIGHT_ALIASES,
            ],
            Molmo3ConnectorAct::Gelu => &[GELU_FC1_WEIGHT_ALIASES, GELU_FC2_WEIGHT_ALIASES],
        };
        slices
            .iter()
            .any(|aliases| aliases.iter().any(|name| weights.contains_tensor(name)))
    }

    fn run_standalone_forward(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let vision_pixels = ctx.vision_input().ok_or_else(|| {
            bounds_err(
                "vision_input",
                size_of::<f32>(),
                0,
                "'molmo3' requires vision_input attached on ExecutionContext",
            )
        })?;
        let (channels, height, width) = ctx.vision_dims().ok_or_else(|| {
            bounds_err(
                "vision_dims",
                size_of::<usize>() * 3,
                0,
                "'molmo3' requires vision_dims attached on ExecutionContext",
            )
        })?;
        let has_emb = ctx.embedding_output().is_some();
        let logits_len = ctx.logits().len();
        if !has_emb && logits_len == 0 {
            return Err(bounds_err(
                "embedding_output",
                self.hidden_dim.saturating_mul(size_of::<f32>()),
                0,
                "'molmo3' requires either embedding_output or non-empty logits buffer",
            ));
        }

        // ExecutionContext supplies pre-normalized CHW pixels; tile without re-normalizing.
        let hwc = chw_to_hwc(vision_pixels, channels, height, width)?;
        let identity_cfg = Molmo3CropConfig {
            crop_size: self.crop_config.crop_size,
            max_local_crops: self.crop_config.max_local_crops,
            max_grid_dim: self.crop_config.max_grid_dim,
            image_mean: [0.0_f32; 3],
            image_std: [1.0_f32; 3],
        };
        let crops = tile_image_multicrop(&hwc, height, width, &identity_cfg)?;
        let tokens = self.encode_crops_to_vision_tokens_split(weights, weights, &crops)?;

        let mode_code = match ctx.embedding_pooling() {
            EmbeddingPooling::None | EmbeddingPooling::Mean => EMBED_POOL_MEAN,
            EmbeddingPooling::Cls => EMBED_POOL_CLS,
            EmbeddingPooling::LastToken => EMBED_POOL_LAST_TOKEN,
        };
        let eff_dim = match ctx.matryoshka_dim() {
            None => tokens.hidden_dim,
            Some(d) if d == 0 || d > tokens.hidden_dim => {
                return Err(bounds_err(
                    "matryoshka_dim",
                    tokens.hidden_dim,
                    d,
                    format!(
                        "matryoshka_dim ({d}) must lie within 1..={}",
                        tokens.hidden_dim
                    ),
                ));
            }
            Some(d) => d,
        };
        let mut pooled_embed = vec![0.0_f32; eff_dim];
        pool_and_l2_normalize_f32(
            &mut pooled_embed,
            &tokens.tokens,
            tokens.seq_len,
            tokens.hidden_dim,
            mode_code,
            ctx.matryoshka_dim(),
        )?;

        if let Some(emb_out) = ctx.embedding_output_mut() {
            if emb_out.len() < pooled_embed.len() {
                return Err(bounds_err(
                    "embedding_output",
                    pooled_embed.len().saturating_mul(size_of::<f32>()),
                    size_of_val(emb_out),
                    format!(
                        "embedding_output length {} < required {}",
                        emb_out.len(),
                        pooled_embed.len()
                    ),
                ));
            }
            emb_out[..pooled_embed.len()].copy_from_slice(&pooled_embed);
            emb_out[pooled_embed.len()..].fill(0.0_f32);
        }
        if logits_len > 0 {
            let logits = ctx.logits_mut();
            logits.fill(0.0_f32);
            let copy_len = logits_len.min(pooled_embed.len());
            logits[..copy_len].copy_from_slice(&pooled_embed[..copy_len]);
        }
        Ok(())
    }
}

impl ArchRecipe for Molmo3VisionRecipe {
    fn architecture_id(&self) -> &'static str {
        self.architecture
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_vision_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let attn_dim = self.validate_config()?;
        validate_molmo3_arch(metadata.architecture())?;
        for desc in metadata.tensors() {
            if !is_supported_vision_quant(desc.quant()) {
                return Err(K3Error::unsupported_tensor_quant(
                    metadata.architecture(),
                    desc.name(),
                    desc.quant(),
                ));
            }
            if weights.tensor_count() > 0 {
                if let Ok(view) = weights.tensor(desc.name()) {
                    if !is_supported_vision_quant(view.quant()) {
                        return Err(K3Error::unsupported_tensor_quant(
                            metadata.architecture(),
                            view.name(),
                            view.quant(),
                        ));
                    }
                }
            }
        }
        if weights.tensor_count() == 0 {
            return Ok(());
        }
        let vit_cfg = self.as_vit_config();
        validate_vit_stem_and_head(&vit_cfg, weights)?;
        for layer in 0..self.num_layers {
            validate_vit_layer_weights(&vit_cfg, weights, layer, attn_dim)?;
        }
        if self.has_any_connector_tensor(weights) {
            self.validate_connector_weights(weights)?;
        }
        Ok(())
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.run_standalone_forward(ctx, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.run_standalone_forward(ctx, weights)
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture,
            "vision encoder 'molmo3' is single-pass and does not support autoregressive decode_step",
        ))
    }
}

/// Split or unified `Molmo3` VLM bridge streaming `QuantType::NVFP4` and `QuantType::MXFP8`
/// `TensorView`s directly across multi-shard checkpoints without full-tensor `F32` materialization.
#[derive(Debug, Clone, PartialEq)]
pub struct Molmo3VlmBridge {
    /// Underlying multi-crop vision encoder and connector recipe.
    pub recipe: Molmo3VisionRecipe,
}

impl Molmo3VlmBridge {
    /// Constructs a bridge wrapping a [`Molmo3VisionRecipe`].
    #[must_use]
    pub const fn new(recipe: Molmo3VisionRecipe) -> Self {
        Self { recipe }
    }

    /// Hydrates a [`Molmo3VlmBridge`] from a parsed [`GgufFile`] with fail-closed validation.
    ///
    /// # Errors
    /// Returns [`K3Error`] if GGUF metadata is invalid or incompatible with `molmo3`.
    pub fn try_from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        Ok(Self::new(Molmo3VisionRecipe::try_from_gguf(gguf)?))
    }

    /// Hydrates a [`Molmo3VlmBridge`] from a parsed [`SafeTensorsFile`] with fail-closed validation.
    ///
    /// # Errors
    /// Returns [`K3Error`] if `SafeTensors` metadata is invalid or incompatible with `molmo3`.
    pub fn try_from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        Ok(Self::new(Molmo3VisionRecipe::try_from_safetensors(st)?))
    }

    /// Strictly validates both vision backbone weights and full multimodal connector weights,
    /// including any `NVFP4` `<tensor>.weight_scale_2` global scales.
    ///
    /// # Errors
    /// Returns [`K3Error`] if any required tensor is missing, malformed, truncated, or uses an
    /// unsupported quantization format or non-finite global scale.
    pub fn validate_bridge(
        &self,
        vision_weights: &dyn ModelWeights,
        connector_weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let attn_dim = self.recipe.validate_config()?;
        let vit_cfg = self.recipe.as_vit_config();
        validate_vit_stem_and_head(&vit_cfg, vision_weights)?;
        for layer in 0..self.recipe.num_layers {
            validate_vit_layer_weights(&vit_cfg, vision_weights, layer, attn_dim)?;
        }
        self.recipe.validate_connector_weights(connector_weights)
    }

    /// Encodes a pre-tiled [`Molmo3CropSet`] using unified weights into LLM soft-prompt [`VisionTokens`].
    ///
    /// # Errors
    /// Returns [`K3Error`] on validation, streaming, or numerical failures.
    pub fn encode_crops_to_vision_tokens(
        &self,
        weights: &dyn ModelWeights,
        crops: &Molmo3CropSet,
    ) -> Result<VisionTokens, K3Error> {
        self.recipe
            .encode_crops_to_vision_tokens_split(weights, weights, crops)
    }

    /// Encodes a pre-tiled [`Molmo3CropSet`] using separate vision and connector weight stores.
    ///
    /// # Errors
    /// Returns [`K3Error`] on validation, streaming, or numerical failures.
    pub fn encode_crops_to_vision_tokens_split(
        &self,
        vision_weights: &dyn ModelWeights,
        connector_weights: &dyn ModelWeights,
        crops: &Molmo3CropSet,
    ) -> Result<VisionTokens, K3Error> {
        self.recipe
            .encode_crops_to_vision_tokens_split(vision_weights, connector_weights, crops)
    }

    /// Tiles an interleaved RGB `HWC` image using `self.recipe.crop_config` and encodes it into
    /// LLM soft-prompt [`VisionTokens`] using a unified weight store.
    ///
    /// # Errors
    /// Returns [`K3Error`] on tiling, validation, streaming, or numerical failures.
    pub fn encode_rgb_hwc_to_vision_tokens(
        &self,
        weights: &dyn ModelWeights,
        src_hwc: &[f32],
        src_h: usize,
        src_w: usize,
    ) -> Result<VisionTokens, K3Error> {
        self.encode_rgb_hwc_to_vision_tokens_split(weights, weights, src_hwc, src_h, src_w)
    }

    /// Tiles an interleaved RGB `HWC` image and encodes it using separate `vision_weights` and
    /// `connector_weights`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on tiling, validation, streaming, or numerical failures.
    pub fn encode_rgb_hwc_to_vision_tokens_split(
        &self,
        vision_weights: &dyn ModelWeights,
        connector_weights: &dyn ModelWeights,
        src_hwc: &[f32],
        src_h: usize,
        src_w: usize,
    ) -> Result<VisionTokens, K3Error> {
        let crops = tile_image_multicrop(src_hwc, src_h, src_w, &self.recipe.crop_config)?;
        self.recipe
            .encode_crops_to_vision_tokens_split(vision_weights, connector_weights, &crops)
    }

    /// Streams multi-crop encoding and `NVFP4`/`MXFP8` connector projection directly from a
    /// [`ShardedModelContainer`].
    ///
    /// # Errors
    /// Returns [`K3Error`] on tiling, shard lookup, shape mismatch, or non-finite values.
    pub fn encode_sharded_rgb_hwc(
        &self,
        container: &ShardedModelContainer<'_>,
        src_hwc: &[f32],
        src_h: usize,
        src_w: usize,
    ) -> Result<VisionTokens, K3Error> {
        self.encode_rgb_hwc_to_vision_tokens(container, src_hwc, src_h, src_w)
    }

    /// Streams multi-crop encoding and `NVFP4`/`MXFP8` connector projection directly from a
    /// [`ShardedSafeTensors`] checkpoint.
    ///
    /// # Errors
    /// Returns [`K3Error`] on tiling, shard lookup, shape mismatch, or non-finite values.
    pub fn encode_sharded_safetensors_rgb_hwc(
        &self,
        shards: &ShardedSafeTensors<'_>,
        src_hwc: &[f32],
        src_h: usize,
        src_w: usize,
    ) -> Result<VisionTokens, K3Error> {
        self.encode_rgb_hwc_to_vision_tokens(shards, src_hwc, src_h, src_w)
    }

    /// Projects pre-pooled multi-layer features directly through the streaming connector MLP.
    ///
    /// # Errors
    /// Returns [`K3Error`] on shape mismatch, missing weights, non-finite scales, or invalid input.
    pub fn project_pooled_features(
        &self,
        connector_weights: &dyn ModelWeights,
        pooled_features: &[f32],
        num_tokens: usize,
        in_dim: usize,
    ) -> Result<VisionTokens, K3Error> {
        self.recipe
            .project_pooled_features(connector_weights, pooled_features, num_tokens, in_dim)
    }
}

fn run_swiglu_connector(
    weights: &dyn ModelWeights,
    input: &[f32],
    num_tokens: usize,
    in_dim: usize,
    expected_out_dim: Option<usize>,
) -> Result<(Vec<f32>, usize), K3Error> {
    let gate_w = require_tensor(weights, SWIGLU_GATE_WEIGHT_ALIASES, "molmo3.mm.w1.weight")?;
    let up_w = require_tensor(weights, SWIGLU_UP_WEIGHT_ALIASES, "molmo3.mm.w3.weight")?;
    let down_w = require_tensor(weights, SWIGLU_DOWN_WEIGHT_ALIASES, "molmo3.mm.w2.weight")?;

    let mlp_hidden = infer_2d_other_dim(&gate_w, in_dim, "molmo3.mm.w1")?;
    let out_dim = match expected_out_dim {
        Some(expected) => {
            validate_2d_linear_shape(&down_w, expected, mlp_hidden)?;
            expected
        }
        None => infer_2d_other_dim(&down_w, mlp_hidden, "molmo3.mm.w2")?,
    };

    let gate_mat =
        MatrixSlice::from_view_with_weights(&gate_w, weights, mlp_hidden, in_dim, MOLMO3_ARCH)?;
    let up_mat =
        MatrixSlice::from_view_with_weights(&up_w, weights, mlp_hidden, in_dim, MOLMO3_ARCH)?;
    let down_mat =
        MatrixSlice::from_view_with_weights(&down_w, weights, out_dim, mlp_hidden, MOLMO3_ARCH)?;

    let gate_b = decode_optional_1d(weights, SWIGLU_GATE_BIAS_ALIASES, mlp_hidden, MOLMO3_ARCH)?;
    let up_b = decode_optional_1d(weights, SWIGLU_UP_BIAS_ALIASES, mlp_hidden, MOLMO3_ARCH)?;
    let down_b = decode_optional_1d(weights, SWIGLU_DOWN_BIAS_ALIASES, out_dim, MOLMO3_ARCH)?;

    let hidden_elems = checked_mul("molmo3.swiglu_hidden", num_tokens, mlp_hidden)?;
    let mut gate_out = vec![0.0_f32; hidden_elems];
    let mut up_out = vec![0.0_f32; hidden_elems];
    linear_forward_seq(
        &mut gate_out,
        &gate_mat,
        gate_b.as_deref(),
        input,
        num_tokens,
        in_dim,
        mlp_hidden,
        MOLMO3_ARCH,
    )?;
    linear_forward_seq(
        &mut up_out,
        &up_mat,
        up_b.as_deref(),
        input,
        num_tokens,
        in_dim,
        mlp_hidden,
        MOLMO3_ARCH,
    )?;
    silu_inplace_f32(&mut gate_out)?;
    for (g, &u) in gate_out.iter_mut().zip(up_out.iter()) {
        *g *= u;
    }

    let mut out = vec![0.0_f32; checked_mul("molmo3.swiglu_out", num_tokens, out_dim)?];
    linear_forward_seq(
        &mut out,
        &down_mat,
        down_b.as_deref(),
        &gate_out,
        num_tokens,
        mlp_hidden,
        out_dim,
        MOLMO3_ARCH,
    )?;
    Ok((out, out_dim))
}

fn run_gelu_connector(
    weights: &dyn ModelWeights,
    input: &[f32],
    num_tokens: usize,
    in_dim: usize,
    expected_out_dim: Option<usize>,
) -> Result<(Vec<f32>, usize), K3Error> {
    let fc1_w = require_tensor(weights, GELU_FC1_WEIGHT_ALIASES, "molmo3.mm.0.weight")?;
    let fc2_w = require_tensor(weights, GELU_FC2_WEIGHT_ALIASES, "molmo3.mm.2.weight")?;

    let mlp_hidden = infer_2d_other_dim(&fc1_w, in_dim, "molmo3.mm.0")?;
    let out_dim = match expected_out_dim {
        Some(expected) => {
            validate_2d_linear_shape(&fc2_w, expected, mlp_hidden)?;
            expected
        }
        None => infer_2d_other_dim(&fc2_w, mlp_hidden, "molmo3.mm.2")?,
    };

    let fc1_mat =
        MatrixSlice::from_view_with_weights(&fc1_w, weights, mlp_hidden, in_dim, MOLMO3_ARCH)?;
    let fc2_mat =
        MatrixSlice::from_view_with_weights(&fc2_w, weights, out_dim, mlp_hidden, MOLMO3_ARCH)?;
    let fc1_b = decode_optional_1d(weights, GELU_FC1_BIAS_ALIASES, mlp_hidden, MOLMO3_ARCH)?;
    let fc2_b = decode_optional_1d(weights, GELU_FC2_BIAS_ALIASES, out_dim, MOLMO3_ARCH)?;

    let mut hidden = vec![0.0_f32; checked_mul("molmo3.gelu_hidden", num_tokens, mlp_hidden)?];
    linear_forward_seq(
        &mut hidden,
        &fc1_mat,
        fc1_b.as_deref(),
        input,
        num_tokens,
        in_dim,
        mlp_hidden,
        MOLMO3_ARCH,
    )?;
    gelu_inplace_f32(&mut hidden)?;

    let mut out = vec![0.0_f32; checked_mul("molmo3.gelu_out", num_tokens, out_dim)?];
    linear_forward_seq(
        &mut out,
        &fc2_mat,
        fc2_b.as_deref(),
        &hidden,
        num_tokens,
        mlp_hidden,
        out_dim,
        MOLMO3_ARCH,
    )?;
    Ok((out, out_dim))
}

fn require_tensor<'w>(
    weights: &'w dyn ModelWeights,
    aliases: &[&str],
    logical_name: &str,
) -> Result<TensorView<'w>, K3Error> {
    lookup_optional_tensor(weights, aliases)?.ok_or_else(|| {
        bounds_err(
            logical_name,
            1,
            0,
            format!("missing required tensor '{logical_name}' (tried {aliases:?})"),
        )
    })
}

fn apply_optional_connector_norm(
    weights: &dyn ModelWeights,
    weight_aliases: &[&str],
    bias_aliases: &[&str],
    input: &[f32],
    token_count: usize,
    hidden_dim: usize,
    norm_eps: f32,
) -> Result<Option<Vec<f32>>, K3Error> {
    let Some(norm_w_view) = lookup_optional_tensor(weights, weight_aliases)? else {
        return Ok(None);
    };
    let norm_w = decode_1d_view(&norm_w_view, hidden_dim, MOLMO3_ARCH)?;
    let norm_b = decode_optional_1d(weights, bias_aliases, hidden_dim, MOLMO3_ARCH)?;
    let mut out = vec![0.0_f32; input.len()];
    apply_layernorm_seq(
        &mut out,
        input,
        token_count,
        hidden_dim,
        &norm_w,
        norm_b.as_deref(),
        norm_eps,
    )?;
    Ok(Some(out))
}

fn apply_gguf_vision_dims(
    gguf: &GgufFile<'_>,
    recipe: &mut Molmo3VisionRecipe,
) -> Result<(), K3Error> {
    if let Some(v) = gguf_usize_checked(
        gguf,
        &["molmo3.vision.image_size", "clip.vision.image_size"],
    )? {
        recipe.image_size = v;
        recipe.crop_config.crop_size = v;
    }
    if let Some(v) = gguf_usize_checked(
        gguf,
        &["molmo3.vision.patch_size", "clip.vision.patch_size"],
    )? {
        recipe.patch_size = v;
    }
    if let Some(v) = gguf_usize_checked(
        gguf,
        &[
            "molmo3.vision.embedding_length",
            "clip.vision.embedding_length",
        ],
    )? {
        recipe.hidden_dim = v;
    }
    if let Some(v) = gguf_usize_checked(
        gguf,
        &[
            "molmo3.vision.feed_forward_length",
            "clip.vision.feed_forward_length",
        ],
    )? {
        recipe.ffn_dim = v;
    }
    if let Some(v) = gguf_usize_checked(
        gguf,
        &["molmo3.vision.block_count", "clip.vision.block_count"],
    )? {
        recipe.num_layers = v;
        recipe.feature_layers = default_feature_layers(v);
    }
    if let Some(v) = gguf_usize_checked(
        gguf,
        &[
            "molmo3.vision.attention.head_count",
            "clip.vision.attention.head_count",
        ],
    )? {
        recipe.n_heads = v;
    }
    update_head_dim(recipe)?;
    Ok(())
}

fn apply_gguf_molmo3_opts(
    gguf: &GgufFile<'_>,
    recipe: &mut Molmo3VisionRecipe,
) -> Result<(), K3Error> {
    if let Some(eps) = gguf_positive_f32_checked(
        gguf,
        &[
            "molmo3.vision.attention.layer_norm_epsilon",
            "clip.vision.attention.layer_norm_epsilon",
        ],
    )? {
        recipe.norm_eps = eps;
    }
    if let Some(v) = gguf_usize_checked(
        gguf,
        &[
            "molmo3.vision.projection_dim",
            "molmo3.embedding_length",
            "clip.vision.projection_dim",
            "clip.projection_dim",
        ],
    )? {
        recipe.llm_embed_dim = Some(v);
    }
    if let Some(v) =
        gguf_usize_checked_allow_zero(gguf, &["molmo3.vision.max_crops", "molmo3.max_local_crops"])?
    {
        recipe.crop_config.max_local_crops = v;
    }
    if let Some(v) = gguf_usize_checked(gguf, &["molmo3.vision.max_grid_dim"])? {
        recipe.crop_config.max_grid_dim = v;
    }
    if let Some(layers) = gguf_feature_layers_checked(gguf, "molmo3.vision.feature_layers")? {
        recipe.feature_layers = layers;
    } else if let Some(count) = gguf_usize_checked(gguf, &["molmo3.vision.feature_layer_count"])? {
        if count > recipe.num_layers {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                format!(
                    "molmo3.vision.feature_layer_count ({count}) exceeds num_layers ({})",
                    recipe.num_layers
                ),
            ));
        }
        recipe.feature_layers = ((recipe.num_layers - count)..recipe.num_layers).collect();
    }
    if let Some(mode) = gguf_str(gguf, &["molmo3.vision.pool_mode"]) {
        recipe.pool_mode = parse_pool_mode(mode)?;
    }
    if let Some(act) = gguf_str(gguf, &["molmo3.projector.activation"]) {
        recipe.connector_act = parse_connector_act(act)?;
    }
    if let Some(use_cls) = gguf
        .metadata_value("molmo3.vision.use_cls_token")
        .and_then(GgufValue::as_bool)
    {
        recipe.use_cls_token = use_cls;
    }
    if let Some(use_gelu) = gguf
        .metadata_value("molmo3.vision.use_gelu")
        .or_else(|| gguf.metadata_value("clip.vision.use_gelu"))
        .and_then(GgufValue::as_bool)
    {
        recipe.use_quick_gelu = !use_gelu;
    }
    if let Some(mean) = gguf_f32_triplet_checked(gguf, "molmo3.vision.image_mean", false)? {
        recipe.crop_config.image_mean = mean;
    }
    if let Some(std) = gguf_f32_triplet_checked(gguf, "molmo3.vision.image_std", true)? {
        recipe.crop_config.image_std = std;
    }
    Ok(())
}

fn apply_st_vision_dims(
    st: &SafeTensorsFile<'_>,
    recipe: &mut Molmo3VisionRecipe,
) -> Result<(), K3Error> {
    if let Some(v) = st_usize_checked(
        st,
        &[
            "molmo3.vision.image_size",
            "vision_config.image_size",
            "image_size",
        ],
    )? {
        recipe.image_size = v;
        recipe.crop_config.crop_size = v;
    }
    if let Some(v) = st_usize_checked(
        st,
        &[
            "molmo3.vision.patch_size",
            "vision_config.patch_size",
            "patch_size",
        ],
    )? {
        recipe.patch_size = v;
    }
    if let Some(v) = st_usize_checked(
        st,
        &[
            "molmo3.vision.embedding_length",
            "vision_config.hidden_size",
            "hidden_size",
        ],
    )? {
        recipe.hidden_dim = v;
    }
    if let Some(v) = st_usize_checked(
        st,
        &[
            "molmo3.vision.feed_forward_length",
            "vision_config.intermediate_size",
            "intermediate_size",
        ],
    )? {
        recipe.ffn_dim = v;
    }
    if let Some(v) = st_usize_checked(
        st,
        &[
            "molmo3.vision.block_count",
            "vision_config.num_hidden_layers",
            "num_hidden_layers",
        ],
    )? {
        recipe.num_layers = v;
        recipe.feature_layers = default_feature_layers(v);
    }
    if let Some(v) = st_usize_checked(
        st,
        &[
            "molmo3.vision.attention.head_count",
            "vision_config.num_attention_heads",
            "num_attention_heads",
        ],
    )? {
        recipe.n_heads = v;
    }
    update_head_dim(recipe)?;
    Ok(())
}

fn apply_st_molmo3_opts(
    st: &SafeTensorsFile<'_>,
    recipe: &mut Molmo3VisionRecipe,
) -> Result<(), K3Error> {
    if let Some(eps) = st_positive_f32_checked(
        st,
        &[
            "molmo3.vision.attention.layer_norm_epsilon",
            "vision_config.layer_norm_eps",
            "layer_norm_eps",
        ],
    )? {
        recipe.norm_eps = eps;
    }
    if let Some(v) = st_usize_checked(
        st,
        &[
            "molmo3.vision.projection_dim",
            "text_config.hidden_size",
            "llm.embedding_length",
            "projection_dim",
        ],
    )? {
        recipe.llm_embed_dim = Some(v);
    }
    if let Some(v) = st_usize_checked_allow_zero(
        st,
        &["molmo3.vision.max_crops", "max_local_crops", "max_crops"],
    )? {
        recipe.crop_config.max_local_crops = v;
    }
    if let Some(v) = st_usize_checked(st, &["molmo3.vision.max_grid_dim", "max_grid_dim"])? {
        recipe.crop_config.max_grid_dim = v;
    }
    if let Some(raw_layers) = st_str(st, &["molmo3.vision.feature_layers", "feature_layers"]) {
        recipe.feature_layers = parse_feature_layers_csv(raw_layers)?;
    }
    if let Some(mode) = st_str(st, &["molmo3.vision.pool_mode", "pool_mode"]) {
        recipe.pool_mode = parse_pool_mode(mode)?;
    }
    if let Some(act) = st_str(st, &["molmo3.projector.activation", "connector_act"]) {
        recipe.connector_act = parse_connector_act(act)?;
    }
    Ok(())
}

fn update_head_dim(recipe: &mut Molmo3VisionRecipe) -> Result<(), K3Error> {
    if recipe.n_heads == 0 || recipe.hidden_dim % recipe.n_heads != 0 {
        return Err(mismatch_err(
            MOLMO3_ARCH,
            format!(
                "hidden_dim ({}) must be evenly divisible by n_heads ({})",
                recipe.hidden_dim, recipe.n_heads
            ),
        ));
    }
    recipe.head_dim = recipe.hidden_dim / recipe.n_heads;
    Ok(())
}

fn default_feature_layers(num_layers: usize) -> Vec<usize> {
    if num_layers >= 2 {
        vec![num_layers - 2, num_layers - 1]
    } else if num_layers == 1 {
        vec![0]
    } else {
        Vec::new()
    }
}

fn validate_molmo3_arch(raw_meta_arch: &str) -> Result<(), K3Error> {
    let meta = raw_meta_arch.trim().to_ascii_lowercase();
    if meta.is_empty() || meta == "unknown" {
        return Ok(());
    }
    let compatible = matches!(
        meta.as_str(),
        "molmo3" | "molmo2" | "molmo" | "clip" | "clip_vision_model" | "siglip" | "vision"
    );
    if !compatible {
        return Err(mismatch_err(
            MOLMO3_ARCH,
            format!("incompatible architecture metadata '{raw_meta_arch}' for 'molmo3' recipe"),
        ));
    }
    Ok(())
}

fn parse_pool_mode(raw: &str) -> Result<Molmo3PoolMode, K3Error> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "avg_2x2" | "spatial_avg_2x2" | "avg" => Ok(Molmo3PoolMode::SpatialAvg2x2),
        "pixel_shuffle_2x2" | "pixel_shuffle" | "merge_2x2" => Ok(Molmo3PoolMode::PixelShuffle2x2),
        other => Err(mismatch_err(
            MOLMO3_ARCH,
            format!("unsupported molmo3 pool_mode '{other}'"),
        )),
    }
}

fn parse_connector_act(raw: &str) -> Result<Molmo3ConnectorAct, K3Error> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "swiglu" | "silu" => Ok(Molmo3ConnectorAct::SwiGlu),
        "gelu" | "gelu_pytorch_tanh" => Ok(Molmo3ConnectorAct::Gelu),
        other => Err(mismatch_err(
            MOLMO3_ARCH,
            format!("unsupported molmo3 connector activation '{other}'"),
        )),
    }
}

fn parse_feature_layers_csv(raw: &str) -> Result<Vec<usize>, K3Error> {
    let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
    if trimmed.is_empty() {
        return Err(mismatch_err(
            MOLMO3_ARCH,
            "feature_layers metadata cannot be empty",
        ));
    }
    let mut layers = Vec::new();
    for part in trimmed.split(',') {
        let idx = part.trim().parse::<usize>().map_err(|err| {
            mismatch_err(
                MOLMO3_ARCH,
                format!("invalid feature_layers entry '{part}': {err}"),
            )
        })?;
        layers.push(idx);
    }
    Ok(layers)
}

fn gguf_str<'a>(gguf: &'a GgufFile<'a>, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| gguf.metadata_value(k).and_then(GgufValue::as_str))
}

fn gguf_usize_checked(gguf: &GgufFile<'_>, keys: &[&str]) -> Result<Option<usize>, K3Error> {
    for &key in keys {
        if let Some(val) = gguf.metadata_value(key) {
            let parsed = val.as_usize().ok_or_else(|| {
                mismatch_err(
                    MOLMO3_ARCH,
                    format!("GGUF key '{key}' is not a valid integer"),
                )
            })?;
            if parsed == 0 {
                return Err(mismatch_err(
                    MOLMO3_ARCH,
                    format!("GGUF key '{key}' must be > 0"),
                ));
            }
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

fn gguf_usize_checked_allow_zero(
    gguf: &GgufFile<'_>,
    keys: &[&str],
) -> Result<Option<usize>, K3Error> {
    for &key in keys {
        if let Some(val) = gguf.metadata_value(key) {
            let parsed = val.as_usize().ok_or_else(|| {
                mismatch_err(
                    MOLMO3_ARCH,
                    format!("GGUF key '{key}' is not a valid integer"),
                )
            })?;
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

fn gguf_positive_f32_checked(gguf: &GgufFile<'_>, keys: &[&str]) -> Result<Option<f32>, K3Error> {
    for &key in keys {
        if let Some(val) = gguf.metadata_value(key) {
            let eps = val.as_f32().ok_or_else(|| {
                mismatch_err(
                    MOLMO3_ARCH,
                    format!("GGUF key '{key}' is not a valid float"),
                )
            })?;
            if !eps.is_finite() || eps <= 0.0_f32 {
                return Err(mismatch_err(
                    MOLMO3_ARCH,
                    format!("GGUF key '{key}' ({eps}) must be finite and positive"),
                ));
            }
            return Ok(Some(eps));
        }
    }
    Ok(None)
}

fn gguf_feature_layers_checked(
    gguf: &GgufFile<'_>,
    key: &str,
) -> Result<Option<Vec<usize>>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    let arr = val.as_array().ok_or_else(|| {
        mismatch_err(
            MOLMO3_ARCH,
            format!("GGUF key '{key}' must be an integer array"),
        )
    })?;
    let layers = match arr {
        GgufArray::Uint32(vals) => vals
            .iter()
            .map(|&v| {
                usize::try_from(v).map_err(|_| {
                    mismatch_err(
                        MOLMO3_ARCH,
                        format!("GGUF key '{key}' value overflows usize"),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?,
        GgufArray::Int32(vals) => vals
            .iter()
            .map(|&v| {
                usize::try_from(v).map_err(|_| {
                    mismatch_err(
                        MOLMO3_ARCH,
                        format!("GGUF key '{key}' contains negative index {v}"),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?,
        GgufArray::Uint64(vals) => vals
            .iter()
            .map(|&v| {
                usize::try_from(v).map_err(|_| {
                    mismatch_err(
                        MOLMO3_ARCH,
                        format!("GGUF key '{key}' value overflows usize"),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                format!("GGUF key '{key}' must contain unsigned/signed integers"),
            ));
        }
    };
    if layers.is_empty() {
        return Err(mismatch_err(
            MOLMO3_ARCH,
            format!("GGUF key '{key}' cannot be empty"),
        ));
    }
    Ok(Some(layers))
}

fn gguf_f32_triplet_checked(
    gguf: &GgufFile<'_>,
    key: &str,
    require_positive: bool,
) -> Result<Option<[f32; 3]>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    let arr = val.as_array().ok_or_else(|| {
        mismatch_err(
            MOLMO3_ARCH,
            format!("GGUF key '{key}' must be a 3-element float array"),
        )
    })?;
    let out = match arr {
        GgufArray::Float32(vals) if vals.len() == 3 => [vals[0], vals[1], vals[2]],
        GgufArray::Float64(vals) if vals.len() == 3 =>
        {
            #[expect(clippy::cast_possible_truncation, reason = "image norm stats fit f32")]
            [vals[0] as f32, vals[1] as f32, vals[2] as f32]
        }
        _ => {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                format!("GGUF key '{key}' must be a 3-element float array"),
            ));
        }
    };
    for &v in &out {
        if !v.is_finite() || (require_positive && v <= 0.0_f32) {
            return Err(mismatch_err(
                MOLMO3_ARCH,
                format!("GGUF key '{key}' contains invalid value {v}"),
            ));
        }
    }
    Ok(Some(out))
}

fn st_str<'a>(st: &'a SafeTensorsFile<'a>, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| st.metadata_value(k))
}

fn st_usize_checked(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Result<Option<usize>, K3Error> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            let parsed = raw.trim().parse::<usize>().map_err(|err| {
                mismatch_err(
                    MOLMO3_ARCH,
                    format!("SafeTensors metadata '{key}' is not a valid usize: {err}"),
                )
            })?;
            if parsed == 0 {
                return Err(mismatch_err(
                    MOLMO3_ARCH,
                    format!("SafeTensors metadata '{key}' must be > 0"),
                ));
            }
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

fn st_usize_checked_allow_zero(
    st: &SafeTensorsFile<'_>,
    keys: &[&str],
) -> Result<Option<usize>, K3Error> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            let parsed = raw.trim().parse::<usize>().map_err(|err| {
                mismatch_err(
                    MOLMO3_ARCH,
                    format!("SafeTensors metadata '{key}' is not a valid usize: {err}"),
                )
            })?;
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

fn st_positive_f32_checked(
    st: &SafeTensorsFile<'_>,
    keys: &[&str],
) -> Result<Option<f32>, K3Error> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            let eps = raw.trim().parse::<f32>().map_err(|err| {
                mismatch_err(
                    MOLMO3_ARCH,
                    format!("SafeTensors metadata '{key}' is not a valid f32: {err}"),
                )
            })?;
            if !eps.is_finite() || eps <= 0.0_f32 {
                return Err(mismatch_err(
                    MOLMO3_ARCH,
                    format!("SafeTensors metadata '{key}' ({eps}) must be finite and positive"),
                ));
            }
            return Ok(Some(eps));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;
    use jero_core::{
        ArchRecipe, EmbeddingPooling, ExecutionContext, GgufArray, GgufFile, GgufValue, K3Error,
        ModelWeights, QuantType, SafeTensorsFile, ShardedModelContainer, ShardedSafeTensors,
        TensorView, decode_mxfp8_block, decode_nvfp4_block,
    };

    use super::{
        Molmo3ConnectorAct, Molmo3CropConfig, Molmo3PoolMode, Molmo3VisionRecipe, Molmo3VlmBridge,
        tile_image_multicrop,
    };
    use crate::mmproj::VlmMmprojBridge;
    use crate::vit::SiglipVisionRecipe;

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(size_of_val(vals));
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn pattern_f32(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|idx| {
                let rem = i16::try_from((idx * 17 + seed * 31) % 23).expect("rem fits i16");
                (f32::from(rem) - 11.0) * 0.03_f32
            })
            .collect()
    }

    fn push_f32(
        owned: &mut Vec<(String, QuantType, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        vals: &[f32],
    ) {
        owned.push((
            name.to_owned(),
            QuantType::F32,
            shape,
            f32_to_le_bytes(vals),
        ));
    }

    fn build_nvfp4_matrix(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
        assert_eq!(cols % 16, 0);
        let blocks_per_row = cols / 16;
        let mut raw = Vec::with_capacity(rows * blocks_per_row * 9);
        let mut f32_ref = Vec::with_capacity(rows * cols);
        for b in 0..(rows * blocks_per_row) {
            // Finite positive E4M3FN scales: 0x38 = 1.0, 0x34 = 0.75, 0x30 = 0.5, 0x3C = 1.5
            let scale_byte = match (b + seed) % 4 {
                0 => 0x38_u8,
                1 => 0x34_u8,
                2 => 0x30_u8,
                _ => 0x3C_u8,
            };
            let mut block = [0_u8; 9];
            block[0] = scale_byte;
            for i in 0..8 {
                let lo = u8::try_from((b * 5 + i * 3 + seed) % 16).expect("nibble");
                let hi = u8::try_from((b * 7 + i * 11 + seed + 1) % 16).expect("nibble");
                block[1 + i] = lo | (hi << 4);
            }
            let decoded = decode_nvfp4_block(&block, 1.0_f32);
            raw.extend_from_slice(&block);
            f32_ref.extend_from_slice(&decoded);
        }
        (raw, f32_ref)
    }

    fn build_mxfp8_matrix(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
        // Valid finite E4M3FN bytes avoiding 0x7F/0xFF (NaN) and extreme magnitudes.
        const FP8_SAMPLES: [u8; 8] = [0x38, 0xB8, 0x30, 0xB0, 0x40, 0xC0, 0x28, 0x00];
        assert_eq!(cols % 32, 0);
        let blocks_per_row = cols / 32;
        let mut raw = Vec::with_capacity(rows * blocks_per_row * 33);
        let mut f32_ref = Vec::with_capacity(rows * cols);
        for b in 0..(rows * blocks_per_row) {
            let exp_byte = u8::try_from(125 + ((b + seed) % 4)).expect("e8m0");
            let mut block = [0_u8; 33];
            block[0] = exp_byte;
            for i in 0..32 {
                block[1 + i] = FP8_SAMPLES[(b * 3 + i * 5 + seed) % FP8_SAMPLES.len()];
            }
            let decoded = decode_mxfp8_block(&block);
            raw.extend_from_slice(&block);
            f32_ref.extend_from_slice(&decoded);
        }
        (raw, f32_ref)
    }

    fn push_vit_layer(
        owned: &mut Vec<(String, QuantType, Vec<usize>, Vec<u8>)>,
        layer: usize,
        hidden: usize,
        ffn: usize,
        ones: &[f32],
        zeros: &[f32],
    ) {
        let s = 10 + layer * 10;
        let prefix = format!("vision_model.encoder.layers.{layer}");
        push_f32(
            owned,
            &format!("{prefix}.self_attn.qkv.weight"),
            vec![3 * hidden, hidden],
            &pattern_f32(3 * hidden * hidden, s),
        );
        push_f32(
            owned,
            &format!("{prefix}.self_attn.qkv.bias"),
            vec![3 * hidden],
            &pattern_f32(3 * hidden, s + 1),
        );
        push_f32(
            owned,
            &format!("{prefix}.self_attn.out_proj.weight"),
            vec![hidden, hidden],
            &pattern_f32(hidden * hidden, s + 2),
        );
        push_f32(
            owned,
            &format!("{prefix}.self_attn.out_proj.bias"),
            vec![hidden],
            &pattern_f32(hidden, s + 3),
        );
        push_f32(
            owned,
            &format!("{prefix}.layer_norm1.weight"),
            vec![hidden],
            ones,
        );
        push_f32(
            owned,
            &format!("{prefix}.layer_norm1.bias"),
            vec![hidden],
            zeros,
        );
        push_f32(
            owned,
            &format!("{prefix}.mlp.fc1.weight"),
            vec![ffn, hidden],
            &pattern_f32(ffn * hidden, s + 4),
        );
        push_f32(
            owned,
            &format!("{prefix}.mlp.fc1.bias"),
            vec![ffn],
            &pattern_f32(ffn, s + 5),
        );
        push_f32(
            owned,
            &format!("{prefix}.mlp.fc2.weight"),
            vec![hidden, ffn],
            &pattern_f32(hidden * ffn, s + 6),
        );
        push_f32(
            owned,
            &format!("{prefix}.mlp.fc2.bias"),
            vec![hidden],
            &pattern_f32(hidden, s + 7),
        );
        push_f32(
            owned,
            &format!("{prefix}.layer_norm2.weight"),
            vec![hidden],
            ones,
        );
        push_f32(
            owned,
            &format!("{prefix}.layer_norm2.bias"),
            vec![hidden],
            zeros,
        );
    }

    fn push_vit_backbone(
        owned: &mut Vec<(String, QuantType, Vec<usize>, Vec<u8>)>,
        hidden: usize,
        ffn: usize,
        patch: usize,
        image_size: usize,
        num_layers: usize,
    ) {
        let grid = image_size / patch;
        let num_pos = grid * grid;
        let ones = vec![1.0_f32; hidden];
        let zeros = vec![0.0_f32; hidden];
        push_f32(
            owned,
            "vision_model.embeddings.patch_embedding.weight",
            vec![hidden, 3, patch, patch],
            &pattern_f32(hidden * 3 * patch * patch, 1),
        );
        push_f32(
            owned,
            "vision_model.embeddings.patch_embedding.bias",
            vec![hidden],
            &pattern_f32(hidden, 2),
        );
        push_f32(
            owned,
            "vision_model.embeddings.position_embedding.weight",
            vec![num_pos, hidden],
            &pattern_f32(num_pos * hidden, 3),
        );
        for layer in 0..num_layers {
            push_vit_layer(owned, layer, hidden, ffn, &ones, &zeros);
        }
        push_f32(
            owned,
            "vision_model.post_layernorm.weight",
            vec![hidden],
            &ones,
        );
        push_f32(
            owned,
            "vision_model.post_layernorm.bias",
            vec![hidden],
            &zeros,
        );
    }

    fn build_st(
        meta: &[(&str, &str)],
        owned: &[(String, QuantType, Vec<usize>, Vec<u8>)],
    ) -> Vec<u8> {
        let refs: Vec<(&str, QuantType, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, q, s, b)| (n.as_str(), *q, s.as_slice(), b.as_slice()))
            .collect();
        create_synthetic_safetensors(meta, &refs)
    }

    struct FilteredWeights<'a>(&'a dyn ModelWeights, &'static str);
    impl ModelWeights for FilteredWeights<'_> {
        fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
            if name == self.1 {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: 0,
                    reason: format!("injected missing tensor '{name}'"),
                });
            }
            self.0.tensor(name)
        }

        fn contains_tensor(&self, name: &str) -> bool {
            name != self.1 && self.0.contains_tensor(name)
        }

        fn tensor_count(&self) -> usize {
            self.0.tensor_count()
        }

        fn total_weight_bytes(&self) -> usize {
            self.0.total_weight_bytes()
        }
    }

    #[test]
    fn tile_image_multicrop_handles_global_local_and_bounds_errors() {
        let cfg = Molmo3CropConfig::new(8, 4).with_max_grid_dim(4);

        // 16x16 -> 1 global + 2x2=4 local crops = 5 total
        let img16 = pattern_f32(16 * 16 * 3, 1);
        let set16 = tile_image_multicrop(&img16, 16, 16, &cfg).expect("16x16 multicrop");
        assert_eq!(set16.grid_rows, 2);
        assert_eq!(set16.grid_cols, 2);
        assert_eq!(set16.local_crops.len(), 4);
        assert_eq!(set16.total_crops(), 5);
        set16.validate().expect("valid 16x16 crops");

        // 16x8 -> 1 global + 2x1=2 local crops
        let img16x8 = pattern_f32(16 * 8 * 3, 2);
        let set16x8 = tile_image_multicrop(&img16x8, 16, 8, &cfg).expect("16x8 multicrop");
        assert_eq!((set16x8.grid_rows, set16x8.grid_cols), (2, 1));
        assert_eq!(set16x8.total_crops(), 3);

        // 24x16 with max_local=4 -> (2,2) covers more effective pixels than (3,1)
        let img24x16 = pattern_f32(24 * 16 * 3, 3);
        let set24x16 = tile_image_multicrop(&img24x16, 24, 16, &cfg).expect("24x16 multicrop");
        assert_eq!((set24x16.grid_rows, set24x16.grid_cols), (2, 2));

        // 8x8 fits within single crop -> global only
        let img8 = pattern_f32(8 * 8 * 3, 4);
        let set8 = tile_image_multicrop(&img8, 8, 8, &cfg).expect("8x8 global only");
        assert_eq!(set8.local_crops.len(), 0);
        assert_eq!(set8.total_crops(), 1);

        // max_local_crops = 0 -> global only even for 16x16
        let global_only_cfg = Molmo3CropConfig::new(8, 0);
        let set_g = tile_image_multicrop(&img16, 16, 16, &global_only_cfg).expect("global only");
        assert_eq!(set_g.total_crops(), 1);

        // Negative bounds and non-finite checks
        assert!(matches!(
            tile_image_multicrop(&img8[..10], 8, 8, &cfg),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            tile_image_multicrop(&[], 0, 8, &cfg),
            Err(K3Error::TensorBoundsError { .. })
        ));
        let mut nan_img = img8;
        nan_img[5] = f32::NAN;
        assert!(matches!(
            tile_image_multicrop(&nan_img, 8, 8, &cfg),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            tile_image_multicrop(&img16, 16, 16, &Molmo3CropConfig::new(0, 2)),
            Err(K3Error::CapabilityMismatch { .. })
        ));
        assert!(matches!(
            tile_image_multicrop(
                &img16,
                16,
                16,
                &Molmo3CropConfig::new(8, 2).with_norm([0.5; 3], [0.0; 3])
            ),
            Err(K3Error::CapabilityMismatch { .. })
        ));
    }

    #[test]
    fn molmo3_multilayer_avg_and_pixel_shuffle_connectors_succeed() {
        let hidden = 8;
        let ffn = 16;
        let patch = 2;
        let img = 8;
        let llm_dim = 12;

        // 1. SwiGLU connector with 2-layer concatenation [0, 1] + 2x2 SpatialAvg2x2 pooling
        let mut owned = Vec::new();
        push_vit_backbone(&mut owned, hidden, ffn, patch, img, 2);
        let concat_dim = hidden * 2;
        let mlp_hidden = 16;
        push_f32(
            &mut owned,
            "molmo3.mm.w1.weight",
            vec![mlp_hidden, concat_dim],
            &pattern_f32(mlp_hidden * concat_dim, 61),
        );
        push_f32(
            &mut owned,
            "molmo3.mm.w3.weight",
            vec![mlp_hidden, concat_dim],
            &pattern_f32(mlp_hidden * concat_dim, 62),
        );
        push_f32(
            &mut owned,
            "molmo3.mm.w2.weight",
            vec![llm_dim, mlp_hidden],
            &pattern_f32(llm_dim * mlp_hidden, 63),
        );
        let bytes = build_st(&[("general.architecture", "molmo3")], &owned);
        let st = SafeTensorsFile::from_bytes(&bytes).expect("parse molmo3 st");

        let recipe = Molmo3VisionRecipe::new()
            .with_dims(img, patch, 2, hidden, ffn, 2)
            .with_feature_layers(vec![0, 1])
            .with_pool_mode(Molmo3PoolMode::SpatialAvg2x2)
            .with_connector_act(Molmo3ConnectorAct::SwiGlu)
            .with_llm_embed_dim(llm_dim)
            .with_crop_config(Molmo3CropConfig::new(img, 4).with_max_grid_dim(2));

        assert_eq!(recipe.architecture_id(), "molmo3");
        assert!(!recipe.requires_kv_cache());
        assert!(recipe.supports_quant(QuantType::NVFP4));
        assert!(recipe.supports_quant(QuantType::MXFP8));
        recipe
            .validate_model(st.metadata(), &st)
            .expect("validate molmo3");

        // 16x16 image -> 1 global + 4 local = 5 crops; each 8x8 -> 4x4 patches -> 2x2 pooled = 4 tokens -> 20 total
        let src_hwc = pattern_f32(16 * 16 * 3, 77);
        let bridge = Molmo3VlmBridge::new(recipe.clone());
        let tokens = bridge
            .encode_rgb_hwc_to_vision_tokens(&st, &src_hwc, 16, 16)
            .expect("molmo3 swiglu soft prompt");
        assert_eq!(tokens.seq_len, 20);
        assert_eq!(tokens.hidden_dim, llm_dim);
        assert!(!tokens.has_cls_token);
        assert_eq!(tokens.tokens.len(), 20 * llm_dim);
        assert!(tokens.tokens.iter().all(|v| v.is_finite()));

        // Verify ArchRecipe forward_classify, prefill_step, and decode_step rejection
        let chw = pattern_f32(3 * 8 * 8, 88);
        let mut logits = [0.0_f32; 12];
        let mut kv = [];
        let mut emb = [0.0_f32; 12];
        let mut ctx = ExecutionContext::new(&[], 64, &mut logits, &mut kv)
            .expect("ctx")
            .with_embedding_output(&mut emb, EmbeddingPooling::Mean, None)
            .expect("emb")
            .with_vision_input(&chw, 3, 8, 8)
            .expect("vis");
        recipe
            .forward_classify(&mut ctx, &st)
            .expect("molmo3 forward_classify");
        assert_eq!(ctx.position(), 0);
        assert!(matches!(
            recipe.decode_step(&mut ctx, &st),
            Err(K3Error::CapabilityMismatch { .. })
        ));
        drop(ctx);
        let norm_sq: f32 = emb.iter().map(|v| v * v).sum();
        assert!((norm_sq - 1.0_f32).abs() < 1e-4);

        // Incomplete SwiGLU connector (missing w2) must fail closed
        assert!(matches!(
            recipe.validate_model(st.metadata(), &FilteredWeights(&st, "molmo3.mm.w2.weight")),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    #[test]
    fn molmo3_multilayer_pixel_shuffle_gelu_connector_succeeds() {
        let hidden = 8;
        let ffn = 16;
        let patch = 2;
        let img = 8;
        let concat_dim = hidden * 2;
        let mlp_hidden = 16;
        let llm_dim = 12;
        let src_hwc = pattern_f32(16 * 16 * 3, 77);
        let mut owned_g = Vec::new();
        push_vit_backbone(&mut owned_g, hidden, ffn, patch, img, 2);
        let ps_in = concat_dim * 4;
        push_f32(
            &mut owned_g,
            "molmo3.mm.0.weight",
            vec![mlp_hidden, ps_in],
            &pattern_f32(mlp_hidden * ps_in, 71),
        );
        push_f32(
            &mut owned_g,
            "molmo3.mm.2.weight",
            vec![llm_dim, mlp_hidden],
            &pattern_f32(llm_dim * mlp_hidden, 72),
        );
        let bytes_g = build_st(&[("general.architecture", "molmo3")], &owned_g);
        let st_g = SafeTensorsFile::from_bytes(&bytes_g).expect("parse gelu st");
        let recipe_g = Molmo3VisionRecipe::new()
            .with_dims(img, patch, 2, hidden, ffn, 2)
            .with_feature_layers(vec![0, 1])
            .with_pool_mode(Molmo3PoolMode::PixelShuffle2x2)
            .with_connector_act(Molmo3ConnectorAct::Gelu)
            .with_llm_embed_dim(llm_dim)
            .with_crop_config(Molmo3CropConfig::new(img, 4).with_max_grid_dim(2));
        let tokens_g = Molmo3VlmBridge::new(recipe_g)
            .encode_rgb_hwc_to_vision_tokens(&st_g, &src_hwc, 16, 16)
            .expect("molmo3 pixel-shuffle gelu");
        assert_eq!(tokens_g.seq_len, 20);
        assert_eq!(tokens_g.hidden_dim, llm_dim);
        assert!(tokens_g.tokens.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn molmo3_gguf_and_safetensors_hydration_fail_closed() {
        let kvs = [
            ("molmo3.vision.image_size", GgufValue::Uint32(8)),
            ("molmo3.vision.patch_size", GgufValue::Uint32(2)),
            ("molmo3.vision.embedding_length", GgufValue::Uint32(16)),
            ("molmo3.vision.feed_forward_length", GgufValue::Uint32(32)),
            ("molmo3.vision.block_count", GgufValue::Uint32(2)),
            ("molmo3.vision.attention.head_count", GgufValue::Uint32(4)),
            ("molmo3.vision.projection_dim", GgufValue::Uint32(24)),
            ("molmo3.vision.max_crops", GgufValue::Uint32(6)),
            ("molmo3.vision.max_grid_dim", GgufValue::Uint32(3)),
            (
                "molmo3.vision.feature_layers",
                GgufValue::Array(GgufArray::Uint32(vec![0, 1])),
            ),
            (
                "molmo3.vision.pool_mode",
                GgufValue::String("pixel_shuffle_2x2"),
            ),
            ("molmo3.projector.activation", GgufValue::String("swiglu")),
            (
                "molmo3.vision.attention.layer_norm_epsilon",
                GgufValue::Float32(1e-5),
            ),
        ];
        let gguf_bytes = create_synthetic_gguf_v3_with_kvs("molmo3", 2, &kvs, &[]);
        let gguf = GgufFile::parse(&gguf_bytes).expect("parse molmo3 gguf");
        let hydrated = Molmo3VisionRecipe::try_from_gguf(&gguf).expect("hydrate molmo3 gguf");
        assert_eq!(hydrated.image_size, 8);
        assert_eq!(hydrated.patch_size, 2);
        assert_eq!(hydrated.hidden_dim, 16);
        assert_eq!(hydrated.feature_layers, vec![0, 1]);
        assert_eq!(hydrated.pool_mode, Molmo3PoolMode::PixelShuffle2x2);
        assert_eq!(hydrated.connector_act, Molmo3ConnectorAct::SwiGlu);
        assert_eq!(hydrated.crop_config.max_local_crops, 6);
        assert_eq!(hydrated.crop_config.max_grid_dim, 3);
        assert_eq!(hydrated.llm_embed_dim, Some(24));

        // Negative GGUF hydration: out-of-range feature_layers
        let bad_layer_bytes = create_synthetic_gguf_v3_with_kvs(
            "molmo3",
            2,
            &[
                ("molmo3.vision.image_size", GgufValue::Uint32(8)),
                ("molmo3.vision.patch_size", GgufValue::Uint32(2)),
                ("molmo3.vision.block_count", GgufValue::Uint32(2)),
                (
                    "molmo3.vision.feature_layers",
                    GgufValue::Array(GgufArray::Uint32(vec![0, 5])),
                ),
            ],
            &[],
        );
        let bad_layer_gguf = GgufFile::parse(&bad_layer_bytes).expect("parse bad layer");
        assert!(matches!(
            Molmo3VisionRecipe::try_from_gguf(&bad_layer_gguf),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        // Negative GGUF hydration: mismatched architecture
        let llama_bytes = create_synthetic_gguf_v3_with_kvs("llama", 2, &[], &[]);
        let llama_gguf = GgufFile::parse(&llama_bytes).expect("parse llama");
        assert!(matches!(
            Molmo3VlmBridge::try_from_gguf(&llama_gguf),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        // Valid SafeTensors hydration
        let st_bytes = create_synthetic_safetensors(
            &[
                ("general.architecture", "molmo3"),
                ("image_size", "8"),
                ("patch_size", "2"),
                ("hidden_size", "16"),
                ("intermediate_size", "32"),
                ("num_hidden_layers", "2"),
                ("num_attention_heads", "4"),
                ("feature_layers", "[0, 1]"),
                ("pool_mode", "avg_2x2"),
                ("connector_act", "gelu"),
                ("text_config.hidden_size", "20"),
            ],
            &[],
        );
        let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse st");
        let st_bridge = Molmo3VlmBridge::try_from_safetensors(&st).expect("hydrate st");
        assert_eq!(st_bridge.recipe.feature_layers, vec![0, 1]);
        assert_eq!(st_bridge.recipe.connector_act, Molmo3ConnectorAct::Gelu);
        assert_eq!(st_bridge.recipe.llm_embed_dim, Some(20));

        // Negative SafeTensors hydration: invalid patch_size = 0 and negative eps
        let bad_st_bytes = create_synthetic_safetensors(
            &[("general.architecture", "molmo3"), ("patch_size", "0")],
            &[],
        );
        let bad_st = SafeTensorsFile::from_bytes(&bad_st_bytes).expect("parse bad st");
        assert!(matches!(
            Molmo3VisionRecipe::try_from_safetensors(&bad_st),
            Err(K3Error::CapabilityMismatch { .. })
        ));
    }

    type TensorSpec = (String, QuantType, Vec<usize>, Vec<u8>);

    fn build_three_shard_index(s0: &[u8], s1: &[u8], s2: &[u8]) -> String {
        let s0_parsed = SafeTensorsFile::from_bytes(s0).expect("s0");
        let s1_parsed = SafeTensorsFile::from_bytes(s1).expect("s1");
        let s2_parsed = SafeTensorsFile::from_bytes(s2).expect("s2");
        let mut entries: Vec<String> = s0_parsed
            .tensors()
            .iter()
            .map(|d| format!("\"{}\":\"model-00001-of-00003.safetensors\"", d.name()))
            .collect();
        entries.push("\"molmo3.mm.w1.weight\":\"model-00002-of-00003.safetensors\"".to_owned());
        entries.push(
            "\"molmo3.mm.w1.weight_scale_2\":\"model-00002-of-00003.safetensors\"".to_owned(),
        );
        entries.push("\"molmo3.mm.w3.weight\":\"model-00002-of-00003.safetensors\"".to_owned());
        entries.push("\"molmo3.mm.w2.weight\":\"model-00003-of-00003.safetensors\"".to_owned());
        entries.push(
            "\"molmo3.mm.w2.weight_scale_2\":\"model-00003-of-00003.safetensors\"".to_owned(),
        );
        let total_size = s0_parsed.total_weight_bytes()
            + s1_parsed.total_weight_bytes()
            + s2_parsed.total_weight_bytes();
        format!(
            "{{\"metadata\":{{\"total_size\":{total_size}}},\"weight_map\":{{{}}}}}",
            entries.join(",")
        )
    }

    fn tensor_entry(name: &str, quant: QuantType, shape: Vec<usize>, data: Vec<u8>) -> TensorSpec {
        (name.to_owned(), quant, shape, data)
    }

    #[test]
    fn molmo3_streams_sharded_nvfp4_and_mxfp8_with_f32_parity() {
        let (hidden, ffn, patch, img) = (16, 32, 2, 4);
        let (concat_dim, mlp_hidden, llm_dim) = (32, 32, 16);
        let (w1_scale, w2_scale) = (0.25_f32, 0.5_f32);
        let (w1_nv, w1_raw) = build_nvfp4_matrix(mlp_hidden, concat_dim, 1);
        let w1_ref: Vec<f32> = w1_raw.iter().map(|v| v * w1_scale).collect();
        let (w3_mx, w3_ref) = build_mxfp8_matrix(mlp_hidden, concat_dim, 2);
        let (w2_nv, w2_raw) = build_nvfp4_matrix(llm_dim, mlp_hidden, 3);
        let w2_ref: Vec<f32> = w2_raw.iter().map(|v| v * w2_scale).collect();

        let mut s0_owned = Vec::new();
        push_vit_backbone(&mut s0_owned, hidden, ffn, patch, img, 2);
        let s0 = build_st(&[("general.architecture", "molmo3")], &s0_owned);
        let s1 = build_st(
            &[("general.architecture", "molmo3")],
            &[
                tensor_entry(
                    "molmo3.mm.w1.weight",
                    QuantType::NVFP4,
                    vec![mlp_hidden, concat_dim],
                    w1_nv,
                ),
                tensor_entry(
                    "molmo3.mm.w1.weight_scale_2",
                    QuantType::F32,
                    vec![1],
                    f32_to_le_bytes(&[w1_scale]),
                ),
                tensor_entry(
                    "molmo3.mm.w3.weight",
                    QuantType::MXFP8,
                    vec![mlp_hidden, concat_dim],
                    w3_mx,
                ),
            ],
        );
        let s2 = build_st(
            &[("general.architecture", "molmo3")],
            &[
                tensor_entry(
                    "molmo3.mm.w2.weight",
                    QuantType::NVFP4,
                    vec![llm_dim, mlp_hidden],
                    w2_nv,
                ),
                tensor_entry(
                    "molmo3.mm.w2.weight_scale_2",
                    QuantType::F32,
                    vec![1],
                    f32_to_le_bytes(&[w2_scale]),
                ),
            ],
        );
        let index_json = build_three_shard_index(&s0, &s1, &s2);
        let sharded = ShardedSafeTensors::from_bytes_by_name(
            index_json.as_bytes(),
            &[
                ("model-00001-of-00003.safetensors", &s0),
                ("model-00002-of-00003.safetensors", &s1),
                ("model-00003-of-00003.safetensors", &s2),
            ],
        )
        .expect("parse sharded safetensors");
        let container = ShardedModelContainer::SafeTensors(sharded);
        let bridge = Molmo3VlmBridge::new(
            Molmo3VisionRecipe::new()
                .with_dims(img, patch, 2, hidden, ffn, 2)
                .with_feature_layers(vec![0, 1])
                .with_llm_embed_dim(llm_dim)
                .with_crop_config(Molmo3CropConfig::new(img, 0)),
        );
        bridge
            .validate_bridge(&container, &container)
            .expect("validate split NVFP4/MXFP8 bridge");

        let src_hwc = pattern_f32(4 * 4 * 3, 91);
        let q_tokens = bridge
            .encode_sharded_rgb_hwc(&container, &src_hwc, 4, 4)
            .expect("sharded NVFP4/MXFP8 forward");

        let mut ref_owned = s0_owned;
        for (name, shape, vals) in [
            ("molmo3.mm.w1.weight", vec![mlp_hidden, concat_dim], w1_ref),
            ("molmo3.mm.w3.weight", vec![mlp_hidden, concat_dim], w3_ref),
            ("molmo3.mm.w2.weight", vec![llm_dim, mlp_hidden], w2_ref),
        ] {
            push_f32(&mut ref_owned, name, shape, &vals);
        }
        let ref_bytes = build_st(&[("general.architecture", "molmo3")], &ref_owned);
        let ref_st = SafeTensorsFile::from_bytes(&ref_bytes).expect("parse ref st");
        let ref_tokens = bridge
            .encode_rgb_hwc_to_vision_tokens(&ref_st, &src_hwc, 4, 4)
            .expect("f32 ref forward");

        assert_eq!(q_tokens.seq_len, ref_tokens.seq_len);
        assert_eq!(q_tokens.hidden_dim, ref_tokens.hidden_dim);
        for (a, b) in q_tokens.tokens.iter().zip(ref_tokens.tokens.iter()) {
            let tol = 1e-5_f32.max(b.abs() * 1e-5_f32);
            assert!(
                (a - b).abs() <= tol,
                "NVFP4/MXFP8 streaming diverged: {a} vs {b} (tol={tol})"
            );
        }
    }

    #[test]
    fn mmproj_streams_nvfp4_and_mxfp8_split_projector() {
        let (hidden, ffn, patch, img, mlp_hidden, llm_dim) = (16, 32, 2, 4, 32, 16);
        let mut vis_owned = Vec::new();
        push_vit_backbone(&mut vis_owned, hidden, ffn, patch, img, 2);
        let vis_bytes = build_st(&[("general.architecture", "siglip")], &vis_owned);
        let vis_st = SafeTensorsFile::from_bytes(&vis_bytes).expect("parse vis st");
        let mm_bytes = build_st(
            &[("general.architecture", "siglip")],
            &[
                tensor_entry(
                    "mm.0.weight",
                    QuantType::NVFP4,
                    vec![mlp_hidden, hidden],
                    build_nvfp4_matrix(mlp_hidden, hidden, 5).0,
                ),
                tensor_entry(
                    "mm.0.weight_scale_2",
                    QuantType::F32,
                    vec![1],
                    f32_to_le_bytes(&[0.5_f32]),
                ),
                tensor_entry(
                    "mm.2.weight",
                    QuantType::MXFP8,
                    vec![llm_dim, mlp_hidden],
                    build_mxfp8_matrix(llm_dim, mlp_hidden, 6).0,
                ),
            ],
        );
        let mm_st = SafeTensorsFile::from_bytes(&mm_bytes).expect("parse mmproj st");
        let mm_bridge = VlmMmprojBridge::new_siglip(
            SiglipVisionRecipe::new().with_dims(img, patch, 2, hidden, ffn, 2),
        )
        .with_llm_embed_dim(llm_dim);
        let pixels = pattern_f32(3 * img * img, 12);
        let (mm_soft, mm_tok, mm_dim) = mm_bridge
            .encode_image_to_soft_prompt_split(&vis_st, &mm_st, &pixels, 3, img, img)
            .expect("mmproj NVFP4/MXFP8 split forward");
        assert_eq!(mm_tok, 4);
        assert_eq!(mm_dim, llm_dim);
        assert!(mm_soft.iter().all(|v| v.is_finite()));
    }

    fn assert_connector_rejected(
        bridge: &Molmo3VlmBridge,
        pooled_in: &[f32],
        tensors: &[TensorSpec],
    ) {
        let bytes = build_st(&[("general.architecture", "molmo3")], tensors);
        let st = SafeTensorsFile::from_bytes(&bytes).expect("parse negative test st");
        assert!(matches!(
            bridge.project_pooled_features(&st, pooled_in, 1, pooled_in.len()),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    fn default_neg_bridge() -> Molmo3VlmBridge {
        Molmo3VlmBridge::new(
            Molmo3VisionRecipe::new()
                .with_dims(4, 2, 2, 16, 32, 2)
                .with_feature_layers(vec![0, 1])
                .with_llm_embed_dim(16)
                .with_crop_config(Molmo3CropConfig::new(4, 0)),
        )
    }

    #[test]
    fn molmo3_nvfp4_rejects_non_finite_and_non_scalar_global_scales() {
        let (mlp_hidden, concat_dim, llm_dim) = (32, 32, 16);
        let w1_nv = w1_nv_valid(mlp_hidden, concat_dim);
        let w3_mx = w3_mx_valid(mlp_hidden, concat_dim);
        let (w2_nv, _) = build_nvfp4_matrix(llm_dim, mlp_hidden, 3);
        let bridge = default_neg_bridge();
        let pooled_in = pattern_f32(concat_dim, 13);

        for (shape, vals) in [
            (vec![1], vec![f32::NAN]),
            (vec![1], vec![f32::INFINITY]),
            (vec![2], vec![1.0_f32, 1.0_f32]),
        ] {
            assert_connector_rejected(
                &bridge,
                &pooled_in,
                &[
                    tensor_entry(
                        "molmo3.mm.w1.weight",
                        QuantType::NVFP4,
                        vec![mlp_hidden, concat_dim],
                        w1_nv.clone(),
                    ),
                    tensor_entry(
                        "molmo3.mm.w1.weight_scale_2",
                        QuantType::F32,
                        shape,
                        f32_to_le_bytes(&vals),
                    ),
                    tensor_entry(
                        "molmo3.mm.w3.weight",
                        QuantType::MXFP8,
                        vec![mlp_hidden, concat_dim],
                        w3_mx.clone(),
                    ),
                    tensor_entry(
                        "molmo3.mm.w2.weight",
                        QuantType::NVFP4,
                        vec![llm_dim, mlp_hidden],
                        w2_nv.clone(),
                    ),
                ],
            );
        }
    }

    #[test]
    fn molmo3_nvfp4_and_mxfp8_reject_corrupt_blocks() {
        let (mlp_hidden, concat_dim, llm_dim) = (32, 32, 16);
        let w1_nv = w1_nv_valid(mlp_hidden, concat_dim);
        let w3_mx = w3_mx_valid(mlp_hidden, concat_dim);
        let (w2_nv, _) = build_nvfp4_matrix(llm_dim, mlp_hidden, 3);
        let bridge = default_neg_bridge();
        let pooled_in = pattern_f32(concat_dim, 13);

        let mut bad_mx = w3_mx.clone();
        bad_mx[0] = 0xFF;
        assert_connector_rejected(
            &bridge,
            &pooled_in,
            &[
                tensor_entry(
                    "molmo3.mm.w1.weight",
                    QuantType::NVFP4,
                    vec![mlp_hidden, concat_dim],
                    w1_nv.clone(),
                ),
                tensor_entry(
                    "molmo3.mm.w3.weight",
                    QuantType::MXFP8,
                    vec![mlp_hidden, concat_dim],
                    bad_mx,
                ),
                tensor_entry(
                    "molmo3.mm.w2.weight",
                    QuantType::NVFP4,
                    vec![llm_dim, mlp_hidden],
                    w2_nv.clone(),
                ),
            ],
        );

        let mut bad_nv = w1_nv;
        bad_nv[0] = 0x7F;
        assert_connector_rejected(
            &bridge,
            &pooled_in,
            &[
                tensor_entry(
                    "molmo3.mm.w1.weight",
                    QuantType::NVFP4,
                    vec![mlp_hidden, concat_dim],
                    bad_nv,
                ),
                tensor_entry(
                    "molmo3.mm.w3.weight",
                    QuantType::MXFP8,
                    vec![mlp_hidden, concat_dim],
                    w3_mx,
                ),
                tensor_entry(
                    "molmo3.mm.w2.weight",
                    QuantType::NVFP4,
                    vec![llm_dim, mlp_hidden],
                    w2_nv,
                ),
            ],
        );
    }

    #[test]
    fn molmo3_nvfp4_and_mxfp8_reject_mismatched_and_unaligned_shapes() {
        let (hidden, mlp_hidden, concat_dim, llm_dim) = (16, 32, 32, 16);
        let (w2_nv, _) = build_nvfp4_matrix(llm_dim, mlp_hidden, 3);
        let bridge = default_neg_bridge();
        assert_connector_rejected(
            &bridge,
            &pattern_f32(concat_dim, 13),
            &[
                tensor_entry(
                    "molmo3.mm.w1.weight",
                    QuantType::NVFP4,
                    vec![mlp_hidden, concat_dim],
                    w1_nv_valid(mlp_hidden, concat_dim),
                ),
                tensor_entry(
                    "molmo3.mm.w3.weight",
                    QuantType::MXFP8,
                    vec![mlp_hidden, concat_dim],
                    w3_mx_valid(mlp_hidden, concat_dim),
                ),
                tensor_entry(
                    "molmo3.mm.w2.weight",
                    QuantType::NVFP4,
                    vec![8, mlp_hidden],
                    build_nvfp4_matrix(8, mlp_hidden, 9).0,
                ),
            ],
        );
        let bad_bridge = Molmo3VlmBridge::new(
            Molmo3VisionRecipe::new()
                .with_dims(4, 2, 1, hidden, 32, 2)
                .with_feature_layers(vec![0])
                .with_llm_embed_dim(llm_dim)
                .with_crop_config(Molmo3CropConfig::new(4, 0)),
        );
        assert_connector_rejected(
            &bad_bridge,
            &pattern_f32(hidden, 19),
            &[
                tensor_entry(
                    "molmo3.mm.w1.weight",
                    QuantType::NVFP4,
                    vec![mlp_hidden, hidden],
                    w1_nv_valid(mlp_hidden, hidden),
                ),
                tensor_entry(
                    "molmo3.mm.w3.weight",
                    QuantType::MXFP8,
                    vec![mlp_hidden, hidden],
                    vec![127_u8; (mlp_hidden * hidden / 32) * 33],
                ),
                tensor_entry(
                    "molmo3.mm.w2.weight",
                    QuantType::NVFP4,
                    vec![llm_dim, mlp_hidden],
                    w2_nv,
                ),
            ],
        );
    }

    fn w1_nv_valid(rows: usize, cols: usize) -> Vec<u8> {
        build_nvfp4_matrix(rows, cols, 1).0
    }

    fn w3_mx_valid(rows: usize, cols: usize) -> Vec<u8> {
        build_mxfp8_matrix(rows, cols, 2).0
    }
}
