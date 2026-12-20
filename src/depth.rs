//! Monocular relative and metric depth estimation recipe (`Depth Anything V2`: `ViT` + `DPT` head).

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType};

use crate::kernels::{
    bounds_err, decode_all_finite, is_supported_vision_quant, lookup_first_tensor, mismatch_err,
};
use crate::spatial_kernels::{Conv2dParams, conv2d_f32, silu_f32, validate_chw_image};

/// Output mode for [`DepthAnythingV2Recipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DepthScaleMode {
    /// Normalized relative disparity/depth in `[0.0, 1.0]`.
    #[default]
    RelativeNormalized,
    /// Metric depth scaled to `[min_depth_m, max_depth_m]` meters.
    Metric,
}

/// Owned dense depth map matching [`jero_core::DepthMapBuffer`] semantics.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthPrediction {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Minimum finite depth value.
    pub min_depth: f32,
    /// Maximum finite depth value.
    pub max_depth: f32,
    /// Row-major depth values `[height * width]`.
    pub values: Vec<f32>,
}

/// `Depth Anything V2` (`ViT` + `DPT` fusion head) recipe (`"depth_anything_v2"`).
#[derive(Debug, Clone, PartialEq)]
pub struct DepthAnythingV2Recipe {
    /// Canonical architecture identifier (`"depth_anything_v2"`).
    pub architecture: &'static str,
    /// Input color channel count (typically `3`).
    pub in_channels: usize,
    /// Intermediate DPT feature channel width.
    pub dpt_channels: usize,
    /// Relative vs metric depth scaling mode.
    pub mode: DepthScaleMode,
    /// Metric range minimum in meters (used when `mode == Metric`).
    pub min_depth_m: f32,
    /// Metric range maximum in meters (used when `mode == Metric`).
    pub max_depth_m: f32,
}

impl Default for DepthAnythingV2Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl DepthAnythingV2Recipe {
    /// Creates a default relative-depth `Depth Anything V2` recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "depth_anything_v2",
            in_channels: 3,
            dpt_channels: 64,
            mode: DepthScaleMode::RelativeNormalized,
            min_depth_m: 0.1,
            max_depth_m: 80.0,
        }
    }

    /// Configures channels, DPT width, and metric/relative depth mode.
    #[must_use]
    pub const fn with_config(
        mut self,
        in_channels: usize,
        dpt_channels: usize,
        mode: DepthScaleMode,
        min_depth_m: f32,
        max_depth_m: f32,
    ) -> Self {
        self.in_channels = in_channels;
        self.dpt_channels = dpt_channels;
        self.mode = mode;
        self.min_depth_m = min_depth_m;
        self.max_depth_m = max_depth_m;
        self
    }

    /// Estimates a dense finite depth map matching input image resolution and aspect ratio.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid image dimensions, non-finite inputs, or missing/malformed weights.
    #[expect(
        clippy::too_many_lines,
        reason = "runs DPT reassemble conv, output conv, aspect-preserving resize, and range normalization"
    )]
    pub fn estimate_depth(
        &self,
        weights: &dyn ModelWeights,
        image_chw: &[f32],
        channels: usize,
        height: usize,
        width: usize,
    ) -> Result<DepthPrediction, K3Error> {
        self.validate_config()?;
        if channels != self.in_channels {
            return Err(bounds_err(
                "depth_v2.input",
                self.in_channels,
                channels,
                "channel count mismatch",
            ));
        }
        validate_chw_image("depth_v2.input", image_chw, channels, height, width)?;

        let proj_view = lookup_first_tensor(
            weights,
            &["dpt.reassemble.weight", "depth_head.projects.0.weight"],
            "depth_v2.reassemble",
        )?;
        let head_view = lookup_first_tensor(
            weights,
            &[
                "dpt.output_conv.weight",
                "depth_head.scratch.output_conv2.weight",
            ],
            "depth_v2.output_conv",
        )?;
        let proj_w = decode_all_finite(&proj_view, self.architecture)?;
        let head_w = decode_all_finite(&head_view, self.architecture)?;

        if proj_view.shape().len() != 4
            || proj_view.shape()[0] != self.dpt_channels
            || proj_view.shape()[1] != self.in_channels
        {
            return Err(bounds_err(
                proj_view.name(),
                self.dpt_channels,
                proj_view.shape().first().copied().unwrap_or(0),
                "malformed DPT reassemble weight shape",
            ));
        }
        if head_view.shape().len() != 4
            || head_view.shape()[0] != 1
            || head_view.shape()[1] != self.dpt_channels
        {
            return Err(bounds_err(
                head_view.name(),
                1,
                head_view.shape().first().copied().unwrap_or(0),
                "malformed DPT output conv weight shape",
            ));
        }

        let (pkh, pkw) = (proj_view.shape()[2], proj_view.shape()[3]);
        let p_params = Conv2dParams {
            in_ch: self.in_channels,
            out_ch: self.dpt_channels,
            in_h: height,
            in_w: width,
            kh: pkh,
            kw: pkw,
            stride_h: 1,
            stride_w: 1,
            pad_h: pkh / 2,
            pad_w: pkw / 2,
            dil_h: 1,
            dil_w: 1,
            groups: 1,
        };
        let (ph, pw) = p_params.conv_out_hw()?;
        let mut feat = vec![0.0_f32; self.dpt_channels * ph * pw];
        conv2d_f32(&mut feat, image_chw, &proj_w, None, &p_params)?;
        for v in &mut feat {
            *v = silu_f32(*v);
        }

        let (hkh, hkw) = (head_view.shape()[2], head_view.shape()[3]);
        let h_params = Conv2dParams {
            in_ch: self.dpt_channels,
            out_ch: 1,
            in_h: ph,
            in_w: pw,
            kh: hkh,
            kw: hkw,
            stride_h: 1,
            stride_w: 1,
            pad_h: hkh / 2,
            pad_w: hkw / 2,
            dil_h: 1,
            dil_w: 1,
            groups: 1,
        };
        let (dh, dw) = h_params.conv_out_hw()?;
        let mut raw_depth = vec![0.0_f32; dh * dw];
        conv2d_f32(&mut raw_depth, &feat, &head_w, None, &h_params)?;

        // Match exact input aspect ratio / dimensions if odd kernel changed size by 1px.
        let mut out_vals = vec![0.0_f32; height * width];
        for y in 0..height {
            let sy = (y * dh) / height;
            for x in 0..width {
                let sx = (x * dw) / width;
                out_vals[y * width + x] = raw_depth[sy * dw + sx];
            }
        }

        let (raw_min, raw_max) = out_vals
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let span = (raw_max - raw_min).max(1e-6);
        let (target_min, target_max) = match self.mode {
            DepthScaleMode::RelativeNormalized => (0.0_f32, 1.0_f32),
            DepthScaleMode::Metric => (self.min_depth_m, self.max_depth_m),
        };
        for v in &mut out_vals {
            let norm = ((*v - raw_min) / span).clamp(0.0, 1.0);
            *v = target_min + norm * (target_max - target_min);
        }

        let img_w = u32::try_from(width)
            .map_err(|_| bounds_err("depth_v2.out", u32::MAX as usize, width, "w overflow"))?;
        let img_h = u32::try_from(height)
            .map_err(|_| bounds_err("depth_v2.out", u32::MAX as usize, height, "h overflow"))?;
        Ok(DepthPrediction {
            width: img_w,
            height: img_h,
            min_depth: target_min,
            max_depth: target_max,
            values: out_vals,
        })
    }

    fn validate_config(&self) -> Result<(), K3Error> {
        if self.in_channels == 0 || self.dpt_channels == 0 {
            return Err(mismatch_err(
                self.architecture,
                "in_channels and dpt_channels must be non-zero",
            ));
        }
        if !self.min_depth_m.is_finite()
            || !self.max_depth_m.is_finite()
            || self.min_depth_m < 0.0
            || self.min_depth_m >= self.max_depth_m
        {
            return Err(mismatch_err(
                self.architecture,
                "invalid metric depth bounds",
            ));
        }
        Ok(())
    }
}

impl ArchRecipe for DepthAnythingV2Recipe {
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
        _metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let _ = lookup_first_tensor(
            weights,
            &["dpt.reassemble.weight", "depth_head.projects.0.weight"],
            "depth_v2.reassemble",
        )?;
        let _ = lookup_first_tensor(
            weights,
            &[
                "dpt.output_conv.weight",
                "depth_head.scratch.output_conv2.weight",
            ],
            "depth_v2.output_conv",
        )?;
        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.forward_classify(ctx, weights)
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "depth_v2.input")?;
        let pred = self.estimate_depth(weights, pixels, c, h, w)?;
        let logits = ctx.logits_mut();
        logits.fill(0.0);
        let n = logits.len().min(pred.values.len());
        logits[..n].copy_from_slice(&pred.values[..n]);
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture,
            "depth_anything_v2 is single-pass and does not support autoregressive decode_step",
        ))
    }
}

#[cfg(test)]
mod tests {
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::{ArchRecipe, DepthMapBuffer, QuantType, SafeTensorsFile};

    use super::{DepthAnythingV2Recipe, DepthScaleMode};

    fn to_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn depth_anything_v2_relative_and_metric_outputs_validate() {
        let proj_w = to_bytes(&[0.5; 4 * 3]);
        let head_w = to_bytes(&[0.25; 4]);
        let st_bytes = create_synthetic_safetensors(
            &[("general.architecture", "depth_anything_v2")],
            &[
                (
                    "dpt.reassemble.weight",
                    QuantType::F32,
                    &[4, 3, 1, 1],
                    &proj_w,
                ),
                (
                    "dpt.output_conv.weight",
                    QuantType::F32,
                    &[1, 4, 1, 1],
                    &head_w,
                ),
            ],
        );
        let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse depth st");
        let recipe =
            DepthAnythingV2Recipe::new().with_config(3, 4, DepthScaleMode::Metric, 0.5, 10.0);
        assert!(!recipe.requires_kv_cache());

        let mut img = vec![0.1_f32; 3 * 4 * 8];
        img[0] = 2.0;
        let pred = recipe.estimate_depth(&st, &img, 3, 4, 8).expect("depth");
        assert_eq!((pred.width, pred.height), (8, 4));
        assert!(pred.values.iter().all(|v| v.is_finite()));
        let buf = DepthMapBuffer::new(
            pred.width,
            pred.height,
            pred.min_depth,
            pred.max_depth,
            &pred.values,
        )
        .expect("valid DepthMapBuffer");
        assert_eq!(buf.dims(), (8, 4));
    }
}
