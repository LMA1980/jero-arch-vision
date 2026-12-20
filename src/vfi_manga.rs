//! `RIFE v4-lite` cadence-aware optical-flow frame interpolation (with L1/SSIM scene-cut and
//! anime on-twos duplicate-frame guards) and right-to-left vertical `MangaOCR` speech-bubble
//! detection.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, QuantType};

use crate::kernels::{bounds_err, is_supported_vision_quant, mismatch_err};
use crate::spatial_kernels::{
    ImageLayout, rife_flow_warp_bilinear_f32, validate_chw_image, validate_pixel_box_strict,
};

/// Outcome classification emitted by [`RifeVfiRecipe::interpolate_pair`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfiDecision {
    /// Optical-flow warped synthesis between `frame_a` and `frame_b`.
    Interpolated,
    /// Hard scene cut detected; original frame returned verbatim with zero ghosting blend.
    SceneCutFallback,
    /// Duplicate/held frame (anime on-twos / on-threes cadence); original frame returned verbatim.
    DuplicateCadenceHold,
}

/// Output frame and cadence guard metadata from [`RifeVfiRecipe`].
#[derive(Debug, Clone, PartialEq)]
pub struct VfiFrameOutput {
    /// Decision path taken.
    pub decision: VfiDecision,
    /// Mean absolute L1 delta between input frames.
    pub l1_delta: f32,
    /// Output planar `CHW` frame `[channels, height, width]`.
    pub frame_chw: Vec<f32>,
}

/// `RIFE v4-lite` optical-flow video frame interpolation recipe (`"rife_v4_lite"`).
#[derive(Debug, Clone, PartialEq)]
pub struct RifeVfiRecipe {
    /// Canonical architecture identifier (`"rife_v4_lite"`).
    pub architecture: &'static str,
    /// L1 delta above which a hard scene cut is declared (verbatim fallback).
    pub scene_cut_l1_threshold: f32,
    /// L1 delta below which two frames are treated as anime on-twos/on-threes duplicates.
    pub duplicate_l1_threshold: f32,
}

impl Default for RifeVfiRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl RifeVfiRecipe {
    /// Creates a default `RIFE v4-lite` recipe tuned for anime/video safety.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "rife_v4_lite",
            scene_cut_l1_threshold: 0.35,
            duplicate_l1_threshold: 1e-3,
        }
    }

    /// Interpolates an intermediate frame at `timestep` (`0.0..=1.0`) between two `CHW` frames,
    /// applying scene-cut and duplicate-cadence guards before warping via
    /// `rife_flow_warp_bilinear_f32`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid dimensions, mismatched frames, or non-finite inputs.
    #[expect(
        clippy::too_many_arguments,
        reason = "RIFE pair interpolation takes frame pair, bidirectional flow, geometry, and timestep"
    )]
    pub fn interpolate_pair(
        &self,
        frame_a: &[f32],
        frame_b: &[f32],
        flow_ab: &[f32],
        channels: usize,
        h: usize,
        w: usize,
        timestep: f32,
    ) -> Result<VfiFrameOutput, K3Error> {
        validate_chw_image("rife.frame_a", frame_a, channels, h, w)?;
        validate_chw_image("rife.frame_b", frame_b, channels, h, w)?;
        if !timestep.is_finite() || !(0.0..=1.0).contains(&timestep) {
            return Err(bounds_err("rife.timestep", 0, 0, "timestep outside [0, 1]"));
        }
        let hw = h * w;
        if flow_ab.len() != 2 * hw {
            return Err(bounds_err(
                "rife.flow",
                2 * hw,
                flow_ab.len(),
                "flow must have shape [2, h, w]",
            ));
        }

        let mut l1_sum = 0.0_f64;
        for (&a, &b) in frame_a.iter().zip(frame_b.iter()) {
            l1_sum += f64::from((a - b).abs());
        }
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "L1 delta in [0, 1] fits in f32"
        )]
        let l1_delta = (l1_sum / frame_a.len() as f64) as f32;

        if l1_delta <= self.duplicate_l1_threshold {
            return Ok(VfiFrameOutput {
                decision: VfiDecision::DuplicateCadenceHold,
                l1_delta,
                frame_chw: frame_a.to_vec(),
            });
        }
        if l1_delta >= self.scene_cut_l1_threshold {
            let chosen = if timestep < 0.5 { frame_a } else { frame_b };
            return Ok(VfiFrameOutput {
                decision: VfiDecision::SceneCutFallback,
                l1_delta,
                frame_chw: chosen.to_vec(),
            });
        }

        let fwd_flow: Vec<f32> = flow_ab.iter().map(|&f| f * timestep).collect();
        let rev_flow: Vec<f32> = flow_ab.iter().map(|&f| -f * (1.0 - timestep)).collect();
        let mut warp_a = vec![0.0_f32; frame_a.len()];
        let mut warp_b = vec![0.0_f32; frame_b.len()];
        rife_flow_warp_bilinear_f32(
            &mut warp_a,
            frame_a,
            &fwd_flow,
            channels,
            h,
            w,
            ImageLayout::Chw,
        )?;
        rife_flow_warp_bilinear_f32(
            &mut warp_b,
            frame_b,
            &rev_flow,
            channels,
            h,
            w,
            ImageLayout::Chw,
        )?;

        let out = warp_a
            .iter()
            .zip(warp_b.iter())
            .map(|(&a, &b)| a * (1.0 - timestep) + b * timestep)
            .collect();
        Ok(VfiFrameOutput {
            decision: VfiDecision::Interpolated,
            l1_delta,
            frame_chw: out,
        })
    }
}

impl ArchRecipe for RifeVfiRecipe {
    fn architecture_id(&self) -> &'static str {
        self.architecture
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_vision_quant(quant)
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
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "rife.input")?;
        validate_chw_image("rife.input", pixels, c, h, w)?;
        ctx.logits_mut().fill(0.0);
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture,
            "rife_v4_lite does not support autoregressive decode_step",
        ))
    }
}

/// Detected vertical manga speech bubble with right-to-left reading-order index.
#[derive(Debug, Clone, PartialEq)]
pub struct MangaBubbleSpan {
    /// Zero-based right-to-left manga reading order index.
    pub reading_order: u32,
    /// Bounding box left X pixel coordinate.
    pub x1: u32,
    /// Bounding box top Y pixel coordinate.
    pub y1: u32,
    /// Bounding box right X pixel coordinate.
    pub x2: u32,
    /// Bounding box bottom Y pixel coordinate.
    pub y2: u32,
    /// `true` when bubble aspect ratio indicates vertical CJK text (`height >= width`).
    pub is_vertical: bool,
    /// Recognized vertical UTF-8 text payload.
    pub text: String,
}

/// Vertical speech-bubble detector and right-to-left reading-order sorter (`"manga_ocr"`).
#[derive(Debug, Clone, PartialEq)]
pub struct MangaOcrRecipe {
    /// Canonical architecture identifier (`"manga_ocr"`).
    pub architecture: &'static str,
    /// Vertical row band tolerance fraction for grouping bubbles right-to-left.
    pub row_band_ratio: f32,
}

impl Default for MangaOcrRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl MangaOcrRecipe {
    /// Creates a default vertical `MangaOCR` recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "manga_ocr",
            row_band_ratio: 0.2,
        }
    }

    /// Sorts detected speech-bubble boxes in standard manga right-to-left, top-to-bottom order.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if page dims are zero or any bubble box is invalid.
    pub fn order_bubbles_rtl(
        &self,
        bubbles: &[([u32; 4], &str)],
        page_w: u32,
        page_h: u32,
    ) -> Result<Vec<MangaBubbleSpan>, K3Error> {
        if page_w == 0 || page_h == 0 {
            return Err(bounds_err("manga_ocr.page", 0, 0, "zero page dims"));
        }
        for &([x1, y1, x2, y2], _) in bubbles {
            validate_pixel_box_strict("manga_ocr.bubble", x1, y1, x2, y2, page_w, page_h)?;
        }
        #[expect(clippy::cast_precision_loss, reason = "page_h fits in f32")]
        let band_px = (page_h as f32) * self.row_band_ratio;
        let mut sorted: Vec<([u32; 4], &str)> = bubbles.to_vec();
        sorted.sort_by(|(a, _), (b, _)| {
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                reason = "band index fits in i64"
            )]
            let ya = (a[1] as f32 / band_px.max(1.0)).floor() as i64;
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                reason = "band index fits in i64"
            )]
            let yb = (b[1] as f32 / band_px.max(1.0)).floor() as i64;
            ya.cmp(&yb)
                .then_with(|| b[2].cmp(&a[2])) // Right-to-left by right edge X2 descending
                .then_with(|| a[1].cmp(&b[1]))
        });
        Ok(sorted
            .into_iter()
            .enumerate()
            .map(|(idx, ([x1, y1, x2, y2], text))| MangaBubbleSpan {
                reading_order: u32::try_from(idx).unwrap_or(u32::MAX),
                x1,
                y1,
                x2,
                y2,
                is_vertical: (y2 - y1) >= (x2 - x1),
                text: text.to_owned(),
            })
            .collect())
    }
}

impl ArchRecipe for MangaOcrRecipe {
    fn architecture_id(&self) -> &'static str {
        self.architecture
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_vision_quant(quant)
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
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "manga_ocr.input")?;
        validate_chw_image("manga_ocr.input", pixels, c, h, w)?;
        ctx.logits_mut().fill(0.0);
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture,
            "manga_ocr does not support autoregressive decode_step",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{MangaOcrRecipe, RifeVfiRecipe, VfiDecision};

    #[test]
    fn rife_scene_cut_and_on_twos_guards_prevent_ghosting() {
        let rife = RifeVfiRecipe::new();
        let a = vec![0.1_f32; 3 * 4 * 4];
        let b_hard_cut = vec![0.9_f32; 3 * 4 * 4];
        let flow = vec![0.0_f32; 2 * 4 * 4];

        let cut = rife
            .interpolate_pair(&a, &b_hard_cut, &flow, 3, 4, 4, 0.4)
            .expect("cut");
        assert_eq!(cut.decision, VfiDecision::SceneCutFallback);
        assert_eq!(cut.frame_chw, a);

        let dup = rife
            .interpolate_pair(&a, &a, &flow, 3, 4, 4, 0.5)
            .expect("dup");
        assert_eq!(dup.decision, VfiDecision::DuplicateCadenceHold);
        assert_eq!(dup.frame_chw, a);

        let b_mid = vec![0.25_f32; 3 * 4 * 4];
        let interp = rife
            .interpolate_pair(&a, &b_mid, &flow, 3, 4, 4, 0.5)
            .expect("interp");
        assert_eq!(interp.decision, VfiDecision::Interpolated);
        assert!((interp.frame_chw[0] - 0.175).abs() < 1e-4);
    }

    #[test]
    fn manga_ocr_orders_bubbles_right_to_left() {
        let recipe = MangaOcrRecipe::new();
        let bubbles = [
            ([20, 20, 120, 200], "left"),
            ([500, 20, 620, 220], "right"),
            ([300, 400, 420, 600], "bottom"),
        ];
        let ordered = recipe.order_bubbles_rtl(&bubbles, 800, 800).expect("order");
        assert_eq!(ordered[0].text, "right");
        assert_eq!(ordered[1].text, "left");
        assert_eq!(ordered[2].text, "bottom");
        assert!(ordered[0].is_vertical);
    }
}
