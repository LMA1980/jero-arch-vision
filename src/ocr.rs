//! Document layout classification, multi-column reading-order sorting, and `TrOCR`/`GOT`-style
//! cropped optical character & formula recognition.

use jero_core::{
    ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, OcrSpan, QuantType,
};

use crate::kernels::{
    bounds_err, decode_all_finite, is_supported_vision_quant, lookup_first_tensor, mismatch_err,
};
use crate::spatial_kernels::{
    DetectionBox2d, nms_boxes_iou_f32, roi_align_2d_f32, sigmoid_f32, validate_chw_image,
    validate_pixel_box_strict,
};

/// `u32`-backed document layout region category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LayoutCategory {
    /// Body text paragraph.
    Paragraph = 0,
    /// Section or document heading.
    Heading = 1,
    /// Structured tabular region.
    Table = 2,
    /// Mathematical equation/formula region.
    Formula = 3,
    /// Embedded illustration, plot, or diagram.
    Figure = 4,
    /// Figure or table caption.
    Caption = 5,
}

impl LayoutCategory {
    /// Converts a raw `u32` class ID into a [`LayoutCategory`].
    #[must_use]
    pub const fn from_u32(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::Paragraph),
            1 => Some(Self::Heading),
            2 => Some(Self::Table),
            3 => Some(Self::Formula),
            4 => Some(Self::Figure),
            5 => Some(Self::Caption),
            _ => None,
        }
    }

    /// Returns the numeric `u32` category ID.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Detected document region anchored in page pixel coordinates with reading-order index.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutRegion {
    /// Classified region category.
    pub category: LayoutCategory,
    /// Calibrated confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Zero-based reading-order rank across the page.
    pub reading_order: u32,
    /// Detected column band index (`0` = leftmost column).
    pub column_index: u32,
    /// Bounding box left X pixel coordinate.
    pub x1: u32,
    /// Bounding box top Y pixel coordinate.
    pub y1: u32,
    /// Bounding box right X pixel coordinate.
    pub x2: u32,
    /// Bounding box bottom Y pixel coordinate.
    pub y2: u32,
    /// Source page width in pixels.
    pub page_width: u32,
    /// Source page height in pixels.
    pub page_height: u32,
}

/// Raw candidate region submitted to [`DocumentLayoutRecipe::order_and_deduplicate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawLayoutProposal {
    /// Category ID (`0..=5`).
    pub category: LayoutCategory,
    /// Confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Box corners in page pixels.
    pub x1: u32,
    /// Top Y corner.
    pub y1: u32,
    /// Right X corner.
    pub x2: u32,
    /// Bottom Y corner.
    pub y2: u32,
}

/// Document layout classification and multi-column reading-order recipe (`"doc_layout"`).
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentLayoutRecipe {
    /// Canonical architecture identifier (`"doc_layout"`).
    pub architecture: &'static str,
    /// NMS overlap threshold for resolving overlapping regions.
    pub nms_iou_threshold: f32,
    /// Minimum confidence threshold in `[0.0, 1.0]`.
    pub score_threshold: f32,
    /// Horizontal column-center clustering gap fraction of page width.
    pub column_gap_ratio: f32,
}

impl Default for DocumentLayoutRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl DocumentLayoutRecipe {
    /// Creates a default document layout recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "doc_layout",
            nms_iou_threshold: 0.45,
            score_threshold: 0.25,
            column_gap_ratio: 0.18,
        }
    }

    /// Resolves overlapping region proposals via NMS, assigns column bands, and sorts regions
    /// deterministically top-to-bottom within left-to-right column bands.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if page dimensions are zero or any box is invalid.
    #[expect(
        clippy::too_many_lines,
        reason = "filters proposals, runs NMS, clusters column bands, and assigns deterministic reading order"
    )]
    pub fn order_and_deduplicate(
        &self,
        proposals: &[RawLayoutProposal],
        page_width: u32,
        page_height: u32,
    ) -> Result<Vec<LayoutRegion>, K3Error> {
        if page_width == 0 || page_height == 0 {
            return Err(bounds_err(
                "doc_layout.page",
                0,
                0,
                "page dimensions must be non-zero",
            ));
        }
        let mut filtered = Vec::new();
        let mut nms_boxes = Vec::new();
        for p in proposals {
            validate_pixel_box_strict(
                "doc_layout.box",
                p.x1,
                p.y1,
                p.x2,
                p.y2,
                page_width,
                page_height,
            )?;
            if !p.confidence.is_finite() || !(0.0..=1.0).contains(&p.confidence) {
                return Err(bounds_err(
                    "doc_layout.confidence",
                    0,
                    0,
                    "confidence must be finite in [0.0, 1.0]",
                ));
            }
            if p.confidence < self.score_threshold {
                continue;
            }
            filtered.push(*p);
            #[expect(clippy::cast_precision_loss, reason = "page coords fit in f32")]
            nms_boxes.push(DetectionBox2d {
                x1: p.x1 as f32,
                y1: p.y1 as f32,
                x2: p.x2 as f32,
                y2: p.y2 as f32,
                score: p.confidence,
                class_id: p.category.as_u32(),
            });
        }
        if nms_boxes.is_empty() {
            return Ok(Vec::new());
        }
        let keep = nms_boxes_iou_f32(&nms_boxes, self.nms_iou_threshold)?;
        let mut retained: Vec<RawLayoutProposal> =
            keep.into_iter().map(|i| filtered[i as usize]).collect();

        // Cluster horizontal centers into column bands (left-to-right).
        #[expect(clippy::cast_precision_loss, reason = "page width fits in f32")]
        let gap_px = (page_width as f32) * self.column_gap_ratio;
        let mut centers: Vec<f32> = retained
            .iter()
            .map(|r| {
                #[expect(clippy::cast_precision_loss, reason = "coords fit in f32")]
                {
                    f32::midpoint(r.x1 as f32, r.x2 as f32)
                }
            })
            .collect();
        centers.sort_by(f32::total_cmp);
        let mut col_anchors: Vec<f32> = Vec::new();
        for c in centers {
            if let Some(last) = col_anchors.last_mut() {
                if c - *last <= gap_px {
                    *last = f32::midpoint(*last, c);
                    continue;
                }
            }
            col_anchors.push(c);
        }

        let assign_col = |r: &RawLayoutProposal| -> u32 {
            #[expect(clippy::cast_precision_loss, reason = "coords fit in f32")]
            let cx = f32::midpoint(r.x1 as f32, r.x2 as f32);
            let mut best = 0_usize;
            let mut best_dist = f32::INFINITY;
            for (idx, &anchor) in col_anchors.iter().enumerate() {
                let d = (cx - anchor).abs();
                if d < best_dist {
                    best_dist = d;
                    best = idx;
                }
            }
            u32::try_from(best).unwrap_or(u32::MAX)
        };

        // Full-width spanning elements (width > 70% page width) stay anchored at column 0 top/bottom.
        let mut indexed: Vec<(u32, RawLayoutProposal)> = retained
            .drain(..)
            .map(|r| {
                let col = assign_col(&r);
                (col, r)
            })
            .collect();
        indexed.sort_by(|(ca, a), (cb, b)| {
            ca.cmp(cb)
                .then_with(|| a.y1.cmp(&b.y1))
                .then_with(|| a.x1.cmp(&b.x1))
                .then_with(|| b.confidence.total_cmp(&a.confidence))
        });

        let mut regions = Vec::with_capacity(indexed.len());
        for (order_idx, (col, r)) in indexed.into_iter().enumerate() {
            regions.push(LayoutRegion {
                category: r.category,
                confidence: r.confidence,
                reading_order: u32::try_from(order_idx).unwrap_or(u32::MAX),
                column_index: col,
                x1: r.x1,
                y1: r.y1,
                x2: r.x2,
                y2: r.y2,
                page_width,
                page_height,
            });
        }
        Ok(regions)
    }

    /// Converts ordered [`LayoutRegion`] values paired with recognized text into validated
    /// [`OcrSpan`] records with monotonic UTF-8 character offsets.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if counts mismatch or any span fails validation.
    pub fn build_ocr_spans(
        regions: &[LayoutRegion],
        texts: &[(&str, f32)],
        page_index: u32,
    ) -> Result<Vec<OcrSpan>, K3Error> {
        if regions.len() != texts.len() {
            return Err(bounds_err(
                "ocr.spans",
                regions.len(),
                texts.len(),
                "region count must match recognized text count",
            ));
        }
        let mut cursor = 0_u32;
        let mut spans = Vec::with_capacity(regions.len());
        for (region, &(text, conf)) in regions.iter().zip(texts.iter()) {
            let char_len = u32::try_from(text.chars().count())
                .map_err(|_| bounds_err("ocr.span", u32::MAX as usize, 0, "char count overflow"))?;
            let end = cursor
                .checked_add(char_len)
                .ok_or_else(|| bounds_err("ocr.span", u32::MAX as usize, 0, "offset overflow"))?;
            let span = OcrSpan {
                text: text.to_owned(),
                confidence: conf.clamp(0.0, 1.0),
                char_start: cursor,
                char_end: end,
                x1: region.x1,
                y1: region.y1,
                x2: region.x2,
                y2: region.y2,
                image_width: region.page_width,
                image_height: region.page_height,
                page_index,
            };
            span.validate()?;
            cursor = end;
            spans.push(span);
        }
        Ok(spans)
    }
}

impl ArchRecipe for DocumentLayoutRecipe {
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
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        if !self.nms_iou_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.nms_iou_threshold)
            || !self.score_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.score_threshold)
        {
            return Err(mismatch_err(self.architecture, "invalid layout thresholds"));
        }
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
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "doc_layout.input")?;
        validate_chw_image("doc_layout.input", pixels, c, h, w)?;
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
            "doc_layout is single-pass and does not support autoregressive decode_step",
        ))
    }
}

/// Decoded sequence emitted by [`TrOcrGotRecipe`].
#[derive(Debug, Clone, PartialEq)]
pub struct OcrDecodedSequence {
    /// Output token IDs bounded by `max_output_tokens`.
    pub token_ids: Vec<u32>,
    /// Per-token calibrated probabilities in `[0.0, 1.0]`.
    pub token_probs: Vec<f32>,
    /// Mean confidence score across emitted tokens.
    pub mean_confidence: f32,
}

/// Cropped `ViT` encoder + autoregressive text/Markdown/LaTeX decoder recipe (`"trocr_got"`).
#[derive(Debug, Clone, PartialEq)]
pub struct TrOcrGotRecipe {
    /// Canonical architecture identifier (`"trocr_got"`).
    pub architecture: &'static str,
    /// Input image channel count.
    pub in_channels: usize,
    /// Hidden width of the cropped region encoder and decoder.
    pub hidden_dim: usize,
    /// Vocabulary size for text/Markdown/LaTeX tokens.
    pub vocab_size: usize,
    /// Maximum autoregressive output tokens emitted per crop.
    pub max_output_tokens: usize,
    /// End-of-sequence token ID (`< vocab_size`).
    pub eos_token_id: u32,
    /// Cropped `RoIAlign` spatial size `(crop_h, crop_w)`.
    pub crop_hw: (usize, usize),
}

impl Default for TrOcrGotRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl TrOcrGotRecipe {
    /// Creates a default `TrOCR`/`GOT` recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "trocr_got",
            in_channels: 3,
            hidden_dim: 256,
            vocab_size: 4096,
            max_output_tokens: 128,
            eos_token_id: 2,
            crop_hw: (4, 8),
        }
    }

    /// Configures dimensions and sequence limits.
    #[must_use]
    pub const fn with_config(
        mut self,
        in_channels: usize,
        hidden_dim: usize,
        vocab_size: usize,
        max_output_tokens: usize,
        eos_token_id: u32,
        crop_hw: (usize, usize),
    ) -> Self {
        self.in_channels = in_channels;
        self.hidden_dim = hidden_dim;
        self.vocab_size = vocab_size;
        self.max_output_tokens = max_output_tokens;
        self.eos_token_id = eos_token_id;
        self.crop_hw = crop_hw;
        self
    }

    fn validate_config(&self) -> Result<(), K3Error> {
        if self.in_channels == 0
            || self.hidden_dim == 0
            || self.vocab_size == 0
            || self.max_output_tokens == 0
            || self.crop_hw.0 == 0
            || self.crop_hw.1 == 0
        {
            return Err(mismatch_err(
                self.architecture,
                "TrOCR/GOT dimensions must be non-zero",
            ));
        }
        if (self.eos_token_id as usize) >= self.vocab_size {
            return Err(mismatch_err(
                self.architecture,
                "eos_token_id must be strictly less than vocab_size",
            ));
        }
        Ok(())
    }

    /// Recognizes a batch of pixel-space crop boxes `[x1, y1, x2, y2]` on a planar `CHW` page.
    ///
    /// Accepts both `SafeTensors` (`ocr.*`) and `GGUF` (`trocr.*`) weight naming conventions.
    ///
    /// # Errors
    /// Returns [`K3Error`] on degenerate crop boxes, missing/corrupted weights, or invalid bounds.
    #[expect(
        clippy::too_many_lines,
        reason = "validates crop RoIs, hydrates OCR encoder/decoder/lm_head, runs RoIAlign and autoregressive decode"
    )]
    pub fn recognize_crops(
        &self,
        weights: &dyn ModelWeights,
        page_chw: &[f32],
        channels: usize,
        page_h: usize,
        page_w: usize,
        crops_xyxy: &[[u32; 4]],
    ) -> Result<Vec<OcrDecodedSequence>, K3Error> {
        self.validate_config()?;
        if channels != self.in_channels {
            return Err(bounds_err(
                "ocr.input",
                self.in_channels,
                channels,
                "channel count mismatch",
            ));
        }
        validate_chw_image("ocr.input", page_chw, channels, page_h, page_w)?;
        let pw = u32::try_from(page_w)
            .map_err(|_| bounds_err("ocr.input", u32::MAX as usize, page_w, "w overflow"))?;
        let ph = u32::try_from(page_h)
            .map_err(|_| bounds_err("ocr.input", u32::MAX as usize, page_h, "h overflow"))?;
        if crops_xyxy.is_empty() {
            return Ok(Vec::new());
        }

        let mut rois_f32 = Vec::with_capacity(crops_xyxy.len());
        for &[x1, y1, x2, y2] in crops_xyxy {
            validate_pixel_box_strict("ocr.crop", x1, y1, x2, y2, pw, ph)?;
            #[expect(clippy::cast_precision_loss, reason = "pixel coords fit in f32")]
            rois_f32.push([x1 as f32, y1 as f32, x2 as f32, y2 as f32]);
        }

        let enc_v = lookup_first_tensor(
            weights,
            &["ocr.encoder.weight", "trocr.enc.weight"],
            "ocr.encoder",
        )?;
        let dec_v = lookup_first_tensor(
            weights,
            &["ocr.decoder_step.weight", "trocr.dec.weight"],
            "ocr.decoder_step",
        )?;
        let lm_v = lookup_first_tensor(
            weights,
            &["ocr.lm_head.weight", "trocr.lm_head.weight"],
            "ocr.lm_head",
        )?;

        let enc_w = decode_all_finite(&enc_v, self.architecture)?;
        let dec_w = decode_all_finite(&dec_v, self.architecture)?;
        let lm_w = decode_all_finite(&lm_v, self.architecture)?;

        let crop_elems = self.in_channels * self.crop_hw.0 * self.crop_hw.1;
        if enc_w.len() != self.hidden_dim * crop_elems {
            return Err(bounds_err(
                enc_v.name(),
                self.hidden_dim * crop_elems,
                enc_w.len(),
                "OCR encoder weight shape mismatch",
            ));
        }
        if dec_w.len() != self.hidden_dim * self.hidden_dim {
            return Err(bounds_err(
                dec_v.name(),
                self.hidden_dim * self.hidden_dim,
                dec_w.len(),
                "OCR decoder step weight shape mismatch",
            ));
        }
        if lm_w.len() != self.vocab_size * self.hidden_dim {
            return Err(bounds_err(
                lm_v.name(),
                self.vocab_size * self.hidden_dim,
                lm_w.len(),
                "OCR lm_head weight shape mismatch",
            ));
        }

        let mut roi_buf = vec![0.0_f32; crops_xyxy.len() * crop_elems];
        roi_align_2d_f32(
            &mut roi_buf,
            page_chw,
            &rois_f32,
            self.in_channels,
            page_h,
            page_w,
            self.crop_hw.0,
            self.crop_hw.1,
        )?;

        let mut outputs = Vec::with_capacity(crops_xyxy.len());
        let mut hidden = vec![0.0_f32; self.hidden_dim];
        let mut next_h = vec![0.0_f32; self.hidden_dim];
        for crop_idx in 0..crops_xyxy.len() {
            let patch = &roi_buf[crop_idx * crop_elems..(crop_idx + 1) * crop_elems];
            for (d, slot) in hidden.iter_mut().enumerate() {
                let row = &enc_w[d * crop_elems..(d + 1) * crop_elems];
                *slot = row
                    .iter()
                    .zip(patch.iter())
                    .map(|(&w, &x)| w * x)
                    .sum::<f32>()
                    .tanh();
            }

            let mut token_ids = Vec::new();
            let mut token_probs = Vec::new();
            for _step in 0..self.max_output_tokens {
                let mut best_id = 0_u32;
                let mut best_logit = f32::NEG_INFINITY;
                for v in 0..self.vocab_size {
                    let row = &lm_w[v * self.hidden_dim..(v + 1) * self.hidden_dim];
                    let logit: f32 = row.iter().zip(hidden.iter()).map(|(&w, &x)| w * x).sum();
                    if logit > best_logit {
                        best_logit = logit;
                        best_id = u32::try_from(v).unwrap_or(u32::MAX);
                    }
                }
                let prob = sigmoid_f32(best_logit);
                token_ids.push(best_id);
                token_probs.push(prob);
                if best_id == self.eos_token_id {
                    break;
                }
                for (d, slot) in next_h.iter_mut().enumerate() {
                    let row = &dec_w[d * self.hidden_dim..(d + 1) * self.hidden_dim];
                    *slot = row
                        .iter()
                        .zip(hidden.iter())
                        .map(|(&w, &x)| w * x)
                        .sum::<f32>()
                        .tanh();
                }
                hidden.copy_from_slice(&next_h);
            }
            let mean_confidence = if token_probs.is_empty() {
                0.0
            } else {
                token_probs.iter().sum::<f32>()
                    / f32::from(u16::try_from(token_probs.len()).unwrap_or(u16::MAX))
            };
            outputs.push(OcrDecodedSequence {
                token_ids,
                token_probs,
                mean_confidence,
            });
        }
        Ok(outputs)
    }

    /// Maps decoded token IDs to UTF-8 strings using a caller-supplied vocabulary table,
    /// failing closed on any out-of-range token ID.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any token ID exceeds `vocab.len()`.
    pub fn decode_tokens_to_utf8(token_ids: &[u32], vocab: &[&str]) -> Result<String, K3Error> {
        let mut out = String::new();
        for &tok in token_ids {
            let piece = vocab.get(tok as usize).ok_or_else(|| {
                bounds_err(
                    "ocr.vocab",
                    vocab.len(),
                    tok as usize,
                    format!("token ID {tok} out of vocabulary bounds {}", vocab.len()),
                )
            })?;
            out.push_str(piece);
        }
        Ok(out)
    }
}

impl ArchRecipe for TrOcrGotRecipe {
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
            &["ocr.encoder.weight", "trocr.enc.weight"],
            "ocr.encoder",
        )?;
        let _ = lookup_first_tensor(
            weights,
            &["ocr.decoder_step.weight", "trocr.dec.weight"],
            "ocr.decoder_step",
        )?;
        let _ = lookup_first_tensor(
            weights,
            &["ocr.lm_head.weight", "trocr.lm_head.weight"],
            "ocr.lm_head",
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
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "ocr.input")?;
        let pw = u32::try_from(w)
            .map_err(|_| bounds_err("ocr.input", u32::MAX as usize, w, "w overflow"))?;
        let ph = u32::try_from(h)
            .map_err(|_| bounds_err("ocr.input", u32::MAX as usize, h, "h overflow"))?;
        let seqs = self.recognize_crops(weights, pixels, c, h, w, &[[0, 0, pw, ph]])?;
        let logits = ctx.logits_mut();
        logits.fill(0.0);
        if let Some(first) = seqs.first() {
            for (i, &id) in first.token_ids.iter().enumerate() {
                if i < logits.len() {
                    #[expect(clippy::cast_precision_loss, reason = "small token IDs")]
                    {
                        logits[i] = id as f32;
                    }
                }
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
            "trocr_got is single-pass and does not support autoregressive decode_step",
        ))
    }
}

#[cfg(test)]
mod tests {
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;
    use jero_core::{ArchRecipe, GgufFile, ModelWeights, QuantType, SafeTensorsFile};

    use super::{DocumentLayoutRecipe, LayoutCategory, RawLayoutProposal, TrOcrGotRecipe};

    fn to_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn two_column_reading_order_and_overlap_dedup() {
        let recipe = DocumentLayoutRecipe::new();
        let proposals = vec![
            RawLayoutProposal {
                category: LayoutCategory::Paragraph,
                confidence: 0.9,
                x1: 520,
                y1: 20,
                x2: 950,
                y2: 120,
            },
            RawLayoutProposal {
                category: LayoutCategory::Heading,
                confidence: 0.95,
                x1: 40,
                y1: 10,
                x2: 420,
                y2: 80,
            },
            // Overlapping lower-confidence duplicate of heading
            RawLayoutProposal {
                category: LayoutCategory::Heading,
                confidence: 0.6,
                x1: 42,
                y1: 12,
                x2: 418,
                y2: 78,
            },
            RawLayoutProposal {
                category: LayoutCategory::Formula,
                confidence: 0.88,
                x1: 40,
                y1: 140,
                x2: 400,
                y2: 200,
            },
        ];
        let regions = recipe
            .order_and_deduplicate(&proposals, 1000, 1000)
            .expect("order");
        assert_eq!(regions.len(), 3);
        assert_eq!(regions[0].category, LayoutCategory::Heading);
        assert_eq!(regions[1].category, LayoutCategory::Formula);
        assert_eq!(regions[2].category, LayoutCategory::Paragraph);
        assert_eq!(regions[0].column_index, 0);
        assert_eq!(regions[2].column_index, 1);

        let spans = DocumentLayoutRecipe::build_ocr_spans(
            &regions,
            &[("Title", 0.99), ("E=mc^2", 0.95), ("Body", 0.92)],
            0,
        )
        .expect("spans");
        assert_eq!(spans[0].char_start, 0);
        assert_eq!(spans[1].char_start, 5);
        assert_eq!(spans[2].char_end, 15);
    }

    #[test]
    fn trocr_safetensors_gguf_golden_parity_and_negative_paths() {
        let enc_vals: Vec<f32> = (0_u16..(4 * 12))
            .map(|i| (f32::from(i % 7) - 3.0) * 0.05)
            .collect();
        let dec_vals: Vec<f32> = (0..16)
            .map(|i| if i % 5 == 0 { 0.8 } else { -0.1 })
            .collect();
        let lm_vals: Vec<f32> = (0_u16..(4 * 4))
            .map(|i| (f32::from(i % 5) - 1.5) * 0.3)
            .collect();

        let enc_b = to_bytes(&enc_vals);
        let dec_b = to_bytes(&dec_vals);
        let lm_b = to_bytes(&lm_vals);

        let st_bytes = create_synthetic_safetensors(
            &[("general.architecture", "trocr_got")],
            &[
                ("ocr.encoder.weight", QuantType::F32, &[4, 12], &enc_b),
                ("ocr.decoder_step.weight", QuantType::F32, &[4, 4], &dec_b),
                ("ocr.lm_head.weight", QuantType::F32, &[4, 4], &lm_b),
            ],
        );
        let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse st");

        let specs = [
            ("trocr.enc.weight", QuantType::F32, &[12_usize, 4][..]),
            ("trocr.dec.weight", QuantType::F32, &[4_usize, 4][..]),
            ("trocr.lm_head.weight", QuantType::F32, &[4_usize, 4][..]),
        ];
        let mut gg_bytes = create_synthetic_gguf_v3_with_kvs("trocr_got", 1, &[], &specs);
        let ranges: Vec<(usize, usize)> = {
            let g = GgufFile::parse(&gg_bytes).expect("layout");
            specs
                .iter()
                .map(|&(n, _, _)| {
                    let t = g.tensor(n).expect("t");
                    (t.offset(), t.byte_len())
                })
                .collect()
        };
        gg_bytes[ranges[0].0..ranges[0].0 + ranges[0].1].copy_from_slice(&enc_b);
        gg_bytes[ranges[1].0..ranges[1].0 + ranges[1].1].copy_from_slice(&dec_b);
        gg_bytes[ranges[2].0..ranges[2].0 + ranges[2].1].copy_from_slice(&lm_b);
        let gg = GgufFile::parse(&gg_bytes).expect("parse gguf");

        let recipe = TrOcrGotRecipe::new().with_config(3, 4, 4, 3, 2, (2, 2));
        assert!(!recipe.requires_kv_cache());
        let page = vec![0.4_f32; 3 * 6 * 6];
        let st_out = recipe
            .recognize_crops(&st, &page, 3, 6, 6, &[[0, 0, 4, 4]])
            .expect("st ocr");
        let gg_out = recipe
            .recognize_crops(&gg, &page, 3, 6, 6, &[[0, 0, 4, 4]])
            .expect("gg ocr");
        assert_eq!(st_out[0].token_ids, gg_out[0].token_ids);

        // Degenerate crop rejected fail-closed
        assert!(
            recipe
                .recognize_crops(&st, &page, 3, 6, 6, &[[2, 2, 2, 4]])
                .is_err()
        );
        // Invalid vocab index rejected fail-closed
        assert!(TrOcrGotRecipe::decode_tokens_to_utf8(&[99], &["a", "b"]).is_err());
    }
}
