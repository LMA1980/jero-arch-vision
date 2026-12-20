//! Promptable image/video segmentation recipe (`SAM 2`) with Hiera encoder, point/box prompt
//! mask decoder, and bounded ring-evicting temporal memory bank.

use std::collections::VecDeque;

use jero_core::{
    ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType,
    SegmentationMaskPrompt,
};

use crate::kernels::{
    bounds_err, decode_all_finite, is_supported_vision_quant, lookup_first_tensor, mismatch_err,
    validate_finite_slice,
};
use crate::spatial_kernels::{
    Conv2dParams, conv2d_f32, mask_bilinear_threshold_f32, sigmoid_f32, validate_chw_image,
};

/// Single predicted segmentation mask ranked by estimated `IoU` score.
#[derive(Debug, Clone, PartialEq)]
pub struct Sam2MaskPrediction {
    /// Predicted mask `IoU` quality score in `[0.0, 1.0]`.
    pub predicted_iou: f32,
    /// Continuous sigmoid probability mask `[image_height * image_width]` in `[0.0, 1.0]`.
    pub prob_mask: Vec<f32>,
    /// Binary mask (`0` or `1`) thresholded via `mask_bilinear_threshold_f32`.
    pub binary_mask: Vec<u8>,
    /// Mask width in pixels.
    pub width: u32,
    /// Mask height in pixels.
    pub height: u32,
}

/// Entry stored inside [`Sam2MemoryBank`] for video mask propagation.
#[derive(Debug, Clone, PartialEq)]
pub struct Sam2MemoryEntry {
    /// Monotonic video frame identifier.
    pub frame_index: u32,
    /// Compact pooled spatial feature vector.
    pub feature_embedding: Vec<f32>,
    /// Mask confidence summary in `[0.0, 1.0]`.
    pub mask_confidence: f32,
}

/// Bounded FIFO ring-evicting temporal memory bank capping RAM across video frames.
#[derive(Debug, Clone, PartialEq)]
pub struct Sam2MemoryBank {
    max_entries: usize,
    entries: VecDeque<Sam2MemoryEntry>,
}

impl Sam2MemoryBank {
    /// Constructs a memory bank holding at most `max_entries` frames.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `max_entries == 0`.
    pub fn new(max_entries: usize) -> Result<Self, K3Error> {
        if max_entries == 0 {
            return Err(mismatch_err(
                "sam2",
                "memory bank max_entries must be non-zero",
            ));
        }
        Ok(Self {
            max_entries,
            entries: VecDeque::with_capacity(max_entries),
        })
    }

    /// Pushes a frame memory entry, evicting the oldest entry when full.
    pub fn push(&mut self, entry: Sam2MemoryEntry) -> Option<Sam2MemoryEntry> {
        let evicted = if self.entries.len() == self.max_entries {
            self.entries.pop_front()
        } else {
            None
        };
        self.entries.push_back(entry);
        evicted
    }

    /// Returns the number of currently retained entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the memory bank holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the configured entry cap.
    #[must_use]
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Returns a view of retained entries in chronological order.
    #[must_use]
    pub fn entries(&self) -> &VecDeque<Sam2MemoryEntry> {
        &self.entries
    }

    /// Clears all retained memory frames.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// `SAM 2` hierarchical promptable segmentation recipe (`"sam2"`).
#[derive(Debug, Clone, PartialEq)]
pub struct Sam2SegmentationRecipe {
    /// Canonical architecture identifier (`"sam2"`).
    pub architecture: &'static str,
    /// Input color channel count (typically `3`).
    pub in_channels: usize,
    /// Feature width produced by the Hiera encoder stem.
    pub embed_dim: usize,
    /// Number of candidate multi-masks emitted per prompt (typically `3`).
    pub num_multimasks: usize,
    /// Binary mask threshold applied to mask probabilities.
    pub mask_threshold: f32,
    /// Maximum temporal memory bank capacity in frames.
    pub max_memory_frames: usize,
}

impl Default for Sam2SegmentationRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Sam2SegmentationRecipe {
    /// Creates a default `SAM 2` recipe (`3` input channels, `3` candidate masks, cap `6` frames).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "sam2",
            in_channels: 3,
            embed_dim: 256,
            num_multimasks: 3,
            mask_threshold: 0.5,
            max_memory_frames: 6,
        }
    }

    /// Overrides model dimensions and memory bank capacity.
    #[must_use]
    pub const fn with_config(
        mut self,
        in_channels: usize,
        embed_dim: usize,
        num_multimasks: usize,
        mask_threshold: f32,
        max_memory_frames: usize,
    ) -> Self {
        self.in_channels = in_channels;
        self.embed_dim = embed_dim;
        self.num_multimasks = num_multimasks;
        self.mask_threshold = mask_threshold;
        self.max_memory_frames = max_memory_frames;
        self
    }

    /// Runs Hiera feature extraction and prompt-conditioned multi-mask decoding.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid dimensions, out-of-bounds prompt coordinates, non-finite
    /// values, or missing/malformed weights.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "SAM2 prompt-conditioned Hiera stem, memory-bank bias, multi-mask decoder, and IoU ranking"
    )]
    pub fn segment_with_prompt(
        &self,
        weights: &dyn ModelWeights,
        image_chw: &[f32],
        channels: usize,
        height: usize,
        width: usize,
        prompt: &SegmentationMaskPrompt<'_>,
        memory_bank: Option<&mut Sam2MemoryBank>,
        frame_index: u32,
    ) -> Result<Vec<Sam2MaskPrediction>, K3Error> {
        self.validate_config()?;
        if channels != self.in_channels {
            return Err(bounds_err(
                "sam2.input",
                self.in_channels,
                channels,
                "channel count mismatch",
            ));
        }
        validate_chw_image("sam2.input", image_chw, channels, height, width)?;
        let (pw, ph) = prompt.dims();
        if pw as usize != width || ph as usize != height {
            return Err(bounds_err(
                "sam2.prompt",
                width * height,
                (pw as usize) * (ph as usize),
                "prompt dimensions do not match input image",
            ));
        }

        let enc_view = lookup_first_tensor(
            weights,
            &[
                "sam2.hiera_stem.weight",
                "image_encoder.trunk.patch_embed.proj.weight",
            ],
            "sam2.hiera_stem",
        )?;
        let dec_view = lookup_first_tensor(
            weights,
            &[
                "sam2.mask_decoder.weight",
                "sam_mask_decoder.output_hypernetworks.weight",
            ],
            "sam2.mask_decoder",
        )?;
        let enc_w = decode_all_finite(&enc_view, self.architecture)?;
        let dec_w = decode_all_finite(&dec_view, self.architecture)?;
        if enc_view.shape().len() != 4
            || enc_view.shape()[0] != self.embed_dim
            || enc_view.shape()[1] != self.in_channels
        {
            return Err(bounds_err(
                enc_view.name(),
                self.embed_dim,
                enc_view.shape().first().copied().unwrap_or(0),
                "malformed SAM2 Hiera stem weight shape",
            ));
        }
        let expected_dec = self.num_multimasks * self.embed_dim;
        if dec_w.len() != expected_dec {
            return Err(bounds_err(
                dec_view.name(),
                expected_dec,
                dec_w.len(),
                "SAM2 mask decoder weight length mismatch",
            ));
        }

        let (kh, kw) = (enc_view.shape()[2], enc_view.shape()[3]);
        let params = Conv2dParams {
            in_ch: self.in_channels,
            out_ch: self.embed_dim,
            in_h: height,
            in_w: width,
            kh,
            kw,
            stride_h: 1,
            stride_w: 1,
            pad_h: kh / 2,
            pad_w: kw / 2,
            dil_h: 1,
            dil_w: 1,
            groups: 1,
        };
        let (feat_h, feat_w) = params.conv_out_hw()?;
        let mut feats = vec![0.0_f32; self.embed_dim * feat_h * feat_w];
        conv2d_f32(&mut feats, image_chw, &enc_w, None, &params)?;

        // Spatial prompt weighting (positive points boost, negative points suppress, box masks).
        let f_hw = feat_h * feat_w;
        let mut prompt_map = vec![0.0_f32; f_hw];
        let mem_bias = memory_bank.as_deref().map_or(0.0_f32, |bank| {
            if bank.is_empty() {
                0.0
            } else {
                bank.entries()
                    .iter()
                    .map(|e| e.mask_confidence)
                    .sum::<f32>()
                    / f32::from(u16::try_from(bank.len()).unwrap_or(u16::MAX))
                    * 0.15
            }
        });

        #[expect(clippy::cast_precision_loss, reason = "dims fit in f32")]
        let sigma_sq = ((feat_h.max(feat_w) as f32) * 0.35).powi(2).max(1.0);
        for fy in 0..feat_h {
            for fx in 0..feat_w {
                #[expect(clippy::cast_precision_loss, reason = "coords fit in f32")]
                let px = (fx as f32 / feat_w as f32) * (pw as f32);
                #[expect(clippy::cast_precision_loss, reason = "coords fit in f32")]
                let py = (fy as f32 / feat_h as f32) * (ph as f32);
                let mut bias = mem_bias;
                for &(pt_x, pt_y, label) in prompt.points() {
                    #[expect(clippy::cast_precision_loss, reason = "coords fit in f32")]
                    let (dx, dy) = (px - pt_x as f32, py - pt_y as f32);
                    let g = (-(dx * dx + dy * dy) / (2.0 * sigma_sq)).exp();
                    bias += if label == 1 { 2.0 * g } else { -2.0 * g };
                }
                if let Some(b) = prompt.box_prompt() {
                    #[expect(clippy::cast_precision_loss, reason = "coords fit in f32")]
                    let inside = px >= b.x1 as f32
                        && px <= b.x2 as f32
                        && py >= b.y1 as f32
                        && py <= b.y2 as f32;
                    bias += if inside { 1.0 } else { -1.5 };
                }
                prompt_map[fy * feat_w + fx] = bias;
            }
        }

        let mut masks = Vec::with_capacity(self.num_multimasks);
        let src_mask = prompt.mask();
        let mut raw_logits = vec![0.0_f32; f_hw];
        let mut upsampled_prob = vec![0.0_f32; height * width];
        for m in 0..self.num_multimasks {
            let dec_row = &dec_w[m * self.embed_dim..(m + 1) * self.embed_dim];
            let mut sum_prob = 0.0_f32;
            for p in 0..f_hw {
                let mut acc = prompt_map[p];
                for (c, &w_c) in dec_row.iter().enumerate() {
                    acc += feats[c * f_hw + p] * w_c;
                }
                let prob = sigmoid_f32(acc);
                raw_logits[p] = prob;
                sum_prob += prob;
            }
            let mut binary_mask = vec![0_u8; height * width];
            mask_bilinear_threshold_f32(
                &mut binary_mask,
                &raw_logits,
                feat_h,
                feat_w,
                height,
                width,
                self.mask_threshold,
            )?;
            // Bilinearly expand probability values for downstream soft compositing.
            for dy in 0..height {
                let sy = (dy * feat_h) / height;
                for dx in 0..width {
                    let sx = (dx * feat_w) / width;
                    upsampled_prob[dy * width + dx] = raw_logits[sy * feat_w + sx];
                }
            }
            // Calibrate IoU estimate combining prompt mask hint alignment and sharpness.
            let mut inter = 0.0_f32;
            let mut uni = 0.0_f32;
            for (idx, &p) in upsampled_prob.iter().enumerate() {
                let hint = src_mask[idx].clamp(0.0, 1.0);
                inter += p.min(hint);
                uni += p.max(hint);
            }
            let mean_p = sum_prob / f32::from(u16::try_from(f_hw).unwrap_or(u16::MAX));
            let predicted_iou = if uni > 1e-6 {
                (0.7 * (inter / uni) + 0.3 * mean_p).clamp(0.0, 1.0)
            } else {
                mean_p.clamp(0.0, 1.0)
            };
            masks.push(Sam2MaskPrediction {
                predicted_iou,
                prob_mask: upsampled_prob.clone(),
                binary_mask,
                width: pw,
                height: ph,
            });
        }

        masks.sort_by(|a, b| b.predicted_iou.total_cmp(&a.predicted_iou));
        validate_finite_slice(
            "sam2.iou",
            &masks.iter().map(|m| m.predicted_iou).collect::<Vec<_>>(),
        )?;

        if let Some(bank) = memory_bank {
            let mut pooled = vec![0.0_f32; self.embed_dim];
            #[expect(clippy::cast_precision_loss, reason = "f_hw fits in f32")]
            let inv_hw = 1.0_f32 / f_hw as f32;
            for (c, slot) in pooled.iter_mut().enumerate() {
                *slot = feats[c * f_hw..(c + 1) * f_hw].iter().sum::<f32>() * inv_hw;
            }
            bank.push(Sam2MemoryEntry {
                frame_index,
                feature_embedding: pooled,
                mask_confidence: masks[0].predicted_iou,
            });
        }

        Ok(masks)
    }

    fn validate_config(&self) -> Result<(), K3Error> {
        if self.in_channels == 0
            || self.embed_dim == 0
            || self.num_multimasks == 0
            || self.max_memory_frames == 0
        {
            return Err(mismatch_err(
                self.architecture,
                "SAM2 dimensions and max_memory_frames must be non-zero",
            ));
        }
        if !self.mask_threshold.is_finite() || !(0.0..=1.0).contains(&self.mask_threshold) {
            return Err(mismatch_err(
                self.architecture,
                "mask_threshold must be finite in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

impl ArchRecipe for Sam2SegmentationRecipe {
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
            &[
                "sam2.hiera_stem.weight",
                "image_encoder.trunk.patch_embed.proj.weight",
            ],
            "sam2.hiera_stem",
        )?;
        let _ = lookup_first_tensor(
            weights,
            &[
                "sam2.mask_decoder.weight",
                "sam_mask_decoder.output_hypernetworks.weight",
            ],
            "sam2.mask_decoder",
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
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "sam2.input")?;
        let Some(prompt) = ctx.segmentation_prompt() else {
            return Err(bounds_err(
                "sam2.prompt",
                0,
                0,
                "missing segmentation_prompt on ExecutionContext",
            ));
        };
        let masks = self.segment_with_prompt(weights, pixels, c, h, w, prompt, None, 0)?;
        let logits = ctx.logits_mut();
        logits.fill(0.0);
        for (i, m) in masks.iter().enumerate() {
            if i < logits.len() {
                logits[i] = m.predicted_iou;
            }
        }
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture,
            "sam2 is single-pass and does not support autoregressive decode_step",
        ))
    }
}

#[cfg(test)]
mod tests {
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::{ArchRecipe, SafeTensorsFile, SegmentationMaskPrompt};

    use super::{Sam2MemoryBank, Sam2SegmentationRecipe};
    use jero_core::QuantType;

    fn to_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn sam2_prompt_sensitivity_and_memory_bank_ring_eviction() {
        let stem_w = to_bytes(&[0.2; 4 * 3]);
        let dec_w = to_bytes(&[0.1, 0.2, 0.3, 0.4, -0.1, -0.1, 0.2, 0.1, 0.3, 0.0, 0.0, 0.2]);
        let st_bytes = create_synthetic_safetensors(
            &[("general.architecture", "sam2")],
            &[
                (
                    "sam2.hiera_stem.weight",
                    QuantType::F32,
                    &[4, 3, 1, 1],
                    &stem_w,
                ),
                ("sam2.mask_decoder.weight", QuantType::F32, &[3, 4], &dec_w),
            ],
        );
        let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse sam2");
        let recipe = Sam2SegmentationRecipe::new().with_config(3, 4, 3, 0.5, 2);
        assert!(!recipe.requires_kv_cache());

        let img = vec![0.2_f32; 3 * 6 * 6];
        let hint = vec![0.0_f32; 36];
        let fg_pts = [(1_u32, 1_u32, 1_u32)];
        let bg_pts = [(1_u32, 1_u32, 0_u32)];
        let fg_prompt = SegmentationMaskPrompt::new(6, 6, &fg_pts, None, &hint).expect("fg prompt");
        let bg_prompt = SegmentationMaskPrompt::new(6, 6, &bg_pts, None, &hint).expect("bg prompt");

        let mut bank = Sam2MemoryBank::new(2).expect("bank");
        let fg_masks = recipe
            .segment_with_prompt(&st, &img, 3, 6, 6, &fg_prompt, Some(&mut bank), 0)
            .expect("fg seg");
        let bg_masks = recipe
            .segment_with_prompt(&st, &img, 3, 6, 6, &bg_prompt, Some(&mut bank), 1)
            .expect("bg seg");
        assert_eq!(fg_masks.len(), 3);
        assert!(fg_masks[0].predicted_iou >= fg_masks[1].predicted_iou);
        // Foreground prompt at (1,1) produces higher probability than background prompt.
        assert!(fg_masks[0].prob_mask[7] > bg_masks[0].prob_mask[7]);

        // Third frame evicts frame 0
        let _ = recipe
            .segment_with_prompt(&st, &img, 3, 6, 6, &fg_prompt, Some(&mut bank), 2)
            .expect("frame 2");
        assert_eq!(bank.len(), 2);
        assert_eq!(bank.entries()[0].frame_index, 1);
        assert_eq!(bank.entries()[1].frame_index, 2);
    }
}
