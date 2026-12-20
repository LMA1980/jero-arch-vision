//! Object detection recipes for anchor-free `YOLO` (CSP/PANet multi-scale heads) and
//! query-based `RT-DETR` (hybrid encoder-decoder bipartite query heads).
//!
//! Both recipes implement [`ArchRecipe`] with `requires_kv_cache() == false`, fail closed on
//! missing FPN scales, malformed head shapes, or non-finite inputs, and delegate suppression to
//! `jero-kernels-rvv::nms_boxes_iou_f32`.

use jero_core::{
    ArchRecipe, DetectionBox, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType,
};

use crate::kernels::{
    bounds_err, decode_all_finite, decode_optional_1d, is_supported_vision_quant,
    lookup_first_tensor, mismatch_err, validate_finite_slice,
};
use crate::spatial_kernels::{
    Conv2dParams, DetectionBox2d, clamp_box_to_u32, conv2d_f32, nms_boxes_iou_f32, sigmoid_f32,
    silu_f32, validate_chw_image,
};

/// Detection output combining validated pixel-space [`DetectionBox`] with normalized `0.0..=1.0`
/// coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizedDetection {
    /// Pixel-space validated bounding box with `u32` `class_id` and calibrated score.
    pub bbox: DetectionBox,
    /// Normalized box `[x1, y1, x2, y2]` in `0.0..=1.0`.
    pub norm_xyxy: [f32; 4],
}

fn to_normalized_detection(bbox: DetectionBox) -> Result<NormalizedDetection, K3Error> {
    bbox.validate()?;
    #[expect(clippy::cast_precision_loss, reason = "image dims fit in f32")]
    let wf = bbox.image_width as f32;
    #[expect(clippy::cast_precision_loss, reason = "image dims fit in f32")]
    let hf = bbox.image_height as f32;
    #[expect(clippy::cast_precision_loss, reason = "pixel coords fit in f32")]
    let norm_xyxy = [
        (bbox.x1 as f32 / wf).clamp(0.0, 1.0),
        (bbox.y1 as f32 / hf).clamp(0.0, 1.0),
        (bbox.x2 as f32 / wf).clamp(0.0, 1.0),
        (bbox.y2 as f32 / hf).clamp(0.0, 1.0),
    ];
    Ok(NormalizedDetection { bbox, norm_xyxy })
}

fn deterministic_sort(dets: &mut [NormalizedDetection]) {
    dets.sort_by(|a, b| {
        b.bbox
            .score
            .total_cmp(&a.bbox.score)
            .then_with(|| a.bbox.class_id.cmp(&b.bbox.class_id))
            .then_with(|| a.bbox.x1.cmp(&b.bbox.x1))
            .then_with(|| a.bbox.y1.cmp(&b.bbox.y1))
            .then_with(|| a.bbox.x2.cmp(&b.bbox.x2))
            .then_with(|| a.bbox.y2.cmp(&b.bbox.y2))
    });
}

fn write_detections_to_ctx(ctx: &mut ExecutionContext<'_>, dets: &[NormalizedDetection]) {
    let logits = ctx.logits_mut();
    logits.fill(0.0);
    for (idx, det) in dets.iter().enumerate() {
        let base = idx * 6;
        if base + 6 > logits.len() {
            break;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "small class IDs encoded in flat logits preview"
        )]
        {
            logits[base] = det.bbox.class_id as f32;
        }
        logits[base + 1] = det.bbox.score;
        logits[base + 2..base + 6].copy_from_slice(&det.norm_xyxy);
    }
}

/// Anchor-free multi-scale `YOLO` object detector recipe (`"yolo"`).
#[derive(Debug, Clone, PartialEq)]
pub struct YoloDetectorRecipe {
    /// Canonical architecture identifier (`"yolo"`).
    pub architecture: &'static str,
    /// Input color channel count (typically `3`).
    pub in_channels: usize,
    /// Number of object classes.
    pub num_classes: u32,
    /// Spatial stride for each FPN detection scale (e.g. `[8, 16, 32]`).
    pub fpn_strides: Vec<usize>,
    /// Confidence score threshold in `[0.0, 1.0]`.
    pub score_threshold: f32,
    /// Class-aware NMS `IoU` suppression threshold in `[0.0, 1.0]`.
    pub iou_threshold: f32,
    /// Maximum number of retained detections.
    pub max_detections: usize,
}

impl Default for YoloDetectorRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl YoloDetectorRecipe {
    /// Creates a default 3-scale `YOLO` detector (`P3/P4/P5`, 80 classes).
    #[must_use]
    pub fn new() -> Self {
        Self {
            architecture: "yolo",
            in_channels: 3,
            num_classes: 80,
            fpn_strides: vec![8, 16, 32],
            score_threshold: 0.25,
            iou_threshold: 0.45,
            max_detections: 300,
        }
    }

    /// Configures core dimensions and thresholds.
    #[must_use]
    pub fn with_config(
        mut self,
        in_channels: usize,
        num_classes: u32,
        fpn_strides: Vec<usize>,
        score_threshold: f32,
        iou_threshold: f32,
    ) -> Self {
        self.in_channels = in_channels;
        self.num_classes = num_classes;
        self.fpn_strides = fpn_strides;
        self.score_threshold = score_threshold;
        self.iou_threshold = iou_threshold;
        self
    }

    fn validate_config(&self) -> Result<(), K3Error> {
        if self.in_channels == 0 || self.num_classes == 0 || self.fpn_strides.is_empty() {
            return Err(mismatch_err(
                self.architecture,
                "in_channels, num_classes, and fpn_strides must be non-zero/non-empty",
            ));
        }
        if self.fpn_strides.contains(&0) {
            return Err(mismatch_err(
                self.architecture,
                "fpn_strides entries must be > 0",
            ));
        }
        if !self.score_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.score_threshold)
            || !self.iou_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.iou_threshold)
        {
            return Err(mismatch_err(
                self.architecture,
                "score_threshold and iou_threshold must be finite in [0.0, 1.0]",
            ));
        }
        Ok(())
    }

    /// Runs multi-scale anchor-free `YOLO` detection on a planar `CHW` image, failing closed if any
    /// declared FPN scale head weight is missing or malformed.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid image dimensions, non-finite inputs, missing FPN scales, or
    /// malformed head tensor shapes.
    #[expect(
        clippy::too_many_lines,
        reason = "validates FPN scales, decodes multi-scale YOLO heads, runs NMS, and normalizes detections"
    )]
    pub fn detect(
        &self,
        weights: &dyn ModelWeights,
        image_chw: &[f32],
        channels: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<NormalizedDetection>, K3Error> {
        self.validate_config()?;
        if channels != self.in_channels {
            return Err(bounds_err(
                "yolo.input",
                self.in_channels,
                channels,
                format!("expected {} channels, got {channels}", self.in_channels),
            ));
        }
        validate_chw_image("yolo.input", image_chw, channels, height, width)?;
        let img_w = u32::try_from(width)
            .map_err(|_| bounds_err("yolo.input", u32::MAX as usize, width, "width overflow"))?;
        let img_h = u32::try_from(height)
            .map_err(|_| bounds_err("yolo.input", u32::MAX as usize, height, "height overflow"))?;

        let head_out_ch = 4_usize
            .checked_add(self.num_classes as usize)
            .ok_or_else(|| bounds_err("yolo.head", usize::MAX, 0, "class channel overflow"))?;

        let mut candidates = Vec::new();
        for (scale_idx, &stride) in self.fpn_strides.iter().enumerate() {
            let st_name = format!("head.p{scale_idx}.weight");
            let gg_name = format!("yolo.head.{scale_idx}.weight");
            let w_view = lookup_first_tensor(
                weights,
                &[st_name.as_str(), gg_name.as_str()],
                &format!("yolo.fpn_scale_{scale_idx}"),
            )?;
            let shape = w_view.shape();
            if shape.len() != 4 || shape[0] != head_out_ch || shape[1] != self.in_channels {
                return Err(bounds_err(
                    w_view.name(),
                    head_out_ch,
                    shape.first().copied().unwrap_or(0),
                    format!(
                        "malformed YOLO head shape {shape:?}; expected [{head_out_ch}, {}, kh, kw]",
                        self.in_channels
                    ),
                ));
            }
            let (kh, kw) = (shape[2], shape[3]);
            let head_w = decode_all_finite(&w_view, self.architecture)?;
            let st_bias = format!("head.p{scale_idx}.bias");
            let gg_bias = format!("yolo.head.{scale_idx}.bias");
            let head_b = decode_optional_1d(
                weights,
                &[st_bias.as_str(), gg_bias.as_str()],
                head_out_ch,
                self.architecture,
            )?;

            let params = Conv2dParams {
                in_ch: self.in_channels,
                out_ch: head_out_ch,
                in_h: height,
                in_w: width,
                kh,
                kw,
                stride_h: stride,
                stride_w: stride,
                pad_h: kh / 2,
                pad_w: kw / 2,
                dil_h: 1,
                dil_w: 1,
                groups: 1,
            };
            let (out_h, out_w) = params.conv_out_hw()?;
            let mut pred = vec![0.0_f32; head_out_ch * out_h * out_w];
            conv2d_f32(&mut pred, image_chw, &head_w, head_b.as_deref(), &params)?;

            let hw = out_h * out_w;
            #[expect(clippy::cast_precision_loss, reason = "stride and coords fit in f32")]
            let stride_f = stride as f32;
            for gy in 0..out_h {
                for gx in 0..out_w {
                    let cell = gy * out_w + gx;
                    let mut best_cls = 0_u32;
                    let mut best_score = 0.0_f32;
                    for c in 0..self.num_classes {
                        let logit = pred[(4 + c as usize) * hw + cell];
                        let score = sigmoid_f32(logit);
                        if score > best_score {
                            best_score = score;
                            best_cls = c;
                        }
                    }
                    if best_score < self.score_threshold {
                        continue;
                    }
                    let dl = silu_f32(pred[cell]).abs().max(0.5);
                    let dt = silu_f32(pred[hw + cell]).abs().max(0.5);
                    let dr = silu_f32(pred[2 * hw + cell]).abs().max(0.5);
                    let db = silu_f32(pred[3 * hw + cell]).abs().max(0.5);
                    #[expect(clippy::cast_precision_loss, reason = "grid coords fit in f32")]
                    let (cx, cy) = ((gx as f32 + 0.5) * stride_f, (gy as f32 + 0.5) * stride_f);
                    let (x1, y1, x2, y2) = clamp_box_to_u32(
                        cx - dl * stride_f,
                        cy - dt * stride_f,
                        cx + dr * stride_f,
                        cy + db * stride_f,
                        img_w,
                        img_h,
                    );
                    if x2 <= x1 || y2 <= y1 {
                        continue;
                    }
                    #[expect(clippy::cast_precision_loss, reason = "pixel coords fit in f32")]
                    candidates.push(DetectionBox2d {
                        x1: x1 as f32,
                        y1: y1 as f32,
                        x2: x2 as f32,
                        y2: y2 as f32,
                        score: best_score,
                        class_id: best_cls,
                    });
                }
            }
        }

        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let keep = nms_boxes_iou_f32(&candidates, self.iou_threshold)?;
        let mut results = Vec::with_capacity(keep.len().min(self.max_detections));
        for idx_u32 in keep.into_iter().take(self.max_detections) {
            let b = candidates[idx_u32 as usize];
            let (x1, y1, x2, y2) = clamp_box_to_u32(b.x1, b.y1, b.x2, b.y2, img_w, img_h);
            results.push(to_normalized_detection(DetectionBox {
                class_id: b.class_id,
                score: b.score.clamp(0.0, 1.0),
                x1,
                y1,
                x2,
                y2,
                image_width: img_w,
                image_height: img_h,
            })?);
        }
        deterministic_sort(&mut results);
        Ok(results)
    }
}

impl ArchRecipe for YoloDetectorRecipe {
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
        let head_out_ch = 4_usize
            .checked_add(self.num_classes as usize)
            .ok_or_else(|| bounds_err("yolo.head", usize::MAX, 0, "class channel overflow"))?;
        for scale_idx in 0..self.fpn_strides.len() {
            let st_name = format!("head.p{scale_idx}.weight");
            let gg_name = format!("yolo.head.{scale_idx}.weight");
            let w_view = lookup_first_tensor(
                weights,
                &[st_name.as_str(), gg_name.as_str()],
                &format!("yolo.fpn_scale_{scale_idx}"),
            )?;
            let shape = w_view.shape();
            if shape.len() != 4 || shape[0] != head_out_ch || shape[1] != self.in_channels {
                return Err(bounds_err(
                    w_view.name(),
                    head_out_ch,
                    shape.first().copied().unwrap_or(0),
                    "malformed YOLO FPN head tensor shape",
                ));
            }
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
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "yolo.input")?;
        let dets = self.detect(weights, pixels, c, h, w)?;
        write_detections_to_ctx(ctx, &dets);
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture,
            "yolo is single-pass and does not support autoregressive decode_step",
        ))
    }
}

/// Bipartite query-based `RT-DETR` object detector recipe (`"rt_detr"`).
#[derive(Debug, Clone, PartialEq)]
pub struct RtDetrRecipe {
    /// Canonical architecture identifier (`"rt_detr"`).
    pub architecture: &'static str,
    /// Number of object queries emitted by the decoder.
    pub num_queries: usize,
    /// Hidden embedding width per query.
    pub hidden_dim: usize,
    /// Number of object classes.
    pub num_classes: u32,
    /// Confidence score threshold in `[0.0, 1.0]`.
    pub score_threshold: f32,
    /// Optional class-aware NMS `IoU` threshold (`None` keeps raw bipartite queries).
    pub nms_iou_threshold: Option<f32>,
}

impl Default for RtDetrRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl RtDetrRecipe {
    /// Creates a default `RT-DETR` recipe (300 queries, 256 hidden width, 80 classes).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "rt_detr",
            num_queries: 300,
            hidden_dim: 256,
            num_classes: 80,
            score_threshold: 0.3,
            nms_iou_threshold: Some(0.5),
        }
    }

    /// Configures core query head dimensions and thresholds.
    #[must_use]
    pub const fn with_config(
        mut self,
        num_queries: usize,
        hidden_dim: usize,
        num_classes: u32,
        score_threshold: f32,
        nms_iou_threshold: Option<f32>,
    ) -> Self {
        self.num_queries = num_queries;
        self.hidden_dim = hidden_dim;
        self.num_classes = num_classes;
        self.score_threshold = score_threshold;
        self.nms_iou_threshold = nms_iou_threshold;
        self
    }

    fn validate_config(&self) -> Result<(), K3Error> {
        if self.num_queries == 0 || self.hidden_dim == 0 || self.num_classes == 0 {
            return Err(mismatch_err(
                self.architecture,
                "num_queries, hidden_dim, and num_classes must be non-zero",
            ));
        }
        if !self.score_threshold.is_finite() || !(0.0..=1.0).contains(&self.score_threshold) {
            return Err(mismatch_err(
                self.architecture,
                "score_threshold must be finite in [0.0, 1.0]",
            ));
        }
        if let Some(iou) = self.nms_iou_threshold
            && (!iou.is_finite() || !(0.0..=1.0).contains(&iou))
        {
            return Err(mismatch_err(
                self.architecture,
                "nms_iou_threshold must be finite in [0.0, 1.0]",
            ));
        }
        Ok(())
    }

    /// Decodes bipartite object queries against `image_width x image_height` pixel bounds.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid configuration, missing/malformed weights, or non-finite inputs.
    #[expect(
        clippy::too_many_lines,
        reason = "decodes RT-DETR query embeddings, class/bbox heads, optional NMS, and sorted outputs"
    )]
    pub fn detect_from_features(
        &self,
        weights: &dyn ModelWeights,
        scene_features: &[f32],
        image_width: u32,
        image_height: u32,
    ) -> Result<Vec<NormalizedDetection>, K3Error> {
        self.validate_config()?;
        if image_width == 0 || image_height == 0 {
            return Err(bounds_err(
                "rt_detr.image",
                0,
                0,
                "image dimensions must be non-zero",
            ));
        }
        if scene_features.len() != self.hidden_dim {
            return Err(bounds_err(
                "rt_detr.scene_features",
                self.hidden_dim,
                scene_features.len(),
                "scene feature width must match hidden_dim",
            ));
        }
        validate_finite_slice("rt_detr.scene_features", scene_features)?;

        let q_view = lookup_first_tensor(
            weights,
            &["rtdetr.queries.weight", "decoder.query_embed.weight"],
            "rt_detr.queries",
        )?;
        let cls_view = lookup_first_tensor(
            weights,
            &["rtdetr.class_head.weight", "decoder.class_embed.weight"],
            "rt_detr.class_head",
        )?;
        let box_view = lookup_first_tensor(
            weights,
            &["rtdetr.bbox_head.weight", "decoder.bbox_embed.weight"],
            "rt_detr.bbox_head",
        )?;

        let queries = decode_all_finite(&q_view, self.architecture)?;
        let cls_w = decode_all_finite(&cls_view, self.architecture)?;
        let box_w = decode_all_finite(&box_view, self.architecture)?;
        if queries.len() != self.num_queries * self.hidden_dim {
            return Err(bounds_err(
                q_view.name(),
                self.num_queries * self.hidden_dim,
                queries.len(),
                "query embedding count mismatch",
            ));
        }
        if cls_w.len() != (self.num_classes as usize) * self.hidden_dim {
            return Err(bounds_err(
                cls_view.name(),
                (self.num_classes as usize) * self.hidden_dim,
                cls_w.len(),
                "class head shape mismatch",
            ));
        }
        if box_w.len() != 4 * self.hidden_dim {
            return Err(bounds_err(
                box_view.name(),
                4 * self.hidden_dim,
                box_w.len(),
                "bbox head shape mismatch",
            ));
        }

        let mut candidates = Vec::new();
        let mut fused = vec![0.0_f32; self.hidden_dim];
        #[expect(clippy::cast_precision_loss, reason = "image dims fit in f32")]
        let (wf, hf) = (image_width as f32, image_height as f32);

        for q_idx in 0..self.num_queries {
            let q_row = &queries[q_idx * self.hidden_dim..(q_idx + 1) * self.hidden_dim];
            for d in 0..self.hidden_dim {
                fused[d] = silu_f32(q_row[d] + scene_features[d]);
            }
            let mut best_cls = 0_u32;
            let mut best_score = 0.0_f32;
            for c in 0..self.num_classes {
                let row =
                    &cls_w[(c as usize) * self.hidden_dim..(c as usize + 1) * self.hidden_dim];
                let dot: f32 = row.iter().zip(fused.iter()).map(|(&a, &b)| a * b).sum();
                let score = sigmoid_f32(dot);
                if score > best_score {
                    best_score = score;
                    best_cls = c;
                }
            }
            if best_score < self.score_threshold {
                continue;
            }
            let mut cxcywh = [0.0_f32; 4];
            for (k, slot) in cxcywh.iter_mut().enumerate() {
                let row = &box_w[k * self.hidden_dim..(k + 1) * self.hidden_dim];
                let dot: f32 = row.iter().zip(fused.iter()).map(|(&a, &b)| a * b).sum();
                *slot = sigmoid_f32(dot);
            }
            let cx = cxcywh[0] * wf;
            let cy = cxcywh[1] * hf;
            let bw = cxcywh[2].max(0.05) * wf;
            let bh = cxcywh[3].max(0.05) * hf;
            let (x1, y1, x2, y2) = clamp_box_to_u32(
                cx - 0.5 * bw,
                cy - 0.5 * bh,
                cx + 0.5 * bw,
                cy + 0.5 * bh,
                image_width,
                image_height,
            );
            if x2 <= x1 || y2 <= y1 {
                continue;
            }
            #[expect(clippy::cast_precision_loss, reason = "pixel coords fit in f32")]
            candidates.push(DetectionBox2d {
                x1: x1 as f32,
                y1: y1 as f32,
                x2: x2 as f32,
                y2: y2 as f32,
                score: best_score,
                class_id: best_cls,
            });
        }

        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let retained_indices = if let Some(iou_thr) = self.nms_iou_threshold {
            nms_boxes_iou_f32(&candidates, iou_thr)?
        } else {
            (0..candidates.len())
                .map(|i| u32::try_from(i).unwrap_or(u32::MAX))
                .collect()
        };
        let mut results = Vec::with_capacity(retained_indices.len());
        for idx_u32 in retained_indices {
            let b = candidates[idx_u32 as usize];
            let (x1, y1, x2, y2) =
                clamp_box_to_u32(b.x1, b.y1, b.x2, b.y2, image_width, image_height);
            results.push(to_normalized_detection(DetectionBox {
                class_id: b.class_id,
                score: b.score.clamp(0.0, 1.0),
                x1,
                y1,
                x2,
                y2,
                image_width,
                image_height,
            })?);
        }
        deterministic_sort(&mut results);
        Ok(results)
    }
}

impl ArchRecipe for RtDetrRecipe {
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
            &["rtdetr.queries.weight", "decoder.query_embed.weight"],
            "rt_detr.queries",
        )?;
        let _ = lookup_first_tensor(
            weights,
            &["rtdetr.class_head.weight", "decoder.class_embed.weight"],
            "rt_detr.class_head",
        )?;
        let _ = lookup_first_tensor(
            weights,
            &["rtdetr.bbox_head.weight", "decoder.bbox_embed.weight"],
            "rt_detr.bbox_head",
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
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "rt_detr.input")?;
        validate_chw_image("rt_detr.input", pixels, c, h, w)?;
        // Pool spatial RGB into a deterministic hidden_dim descriptor.
        let mut pooled = vec![0.0_f32; self.hidden_dim];
        let hw = h * w;
        for (d, slot) in pooled.iter_mut().enumerate() {
            let ch = d % c;
            let p_idx = d % hw;
            *slot = pixels[ch * hw + p_idx];
        }
        let img_w = u32::try_from(w)
            .map_err(|_| bounds_err("rt_detr.input", u32::MAX as usize, w, "w overflow"))?;
        let img_h = u32::try_from(h)
            .map_err(|_| bounds_err("rt_detr.input", u32::MAX as usize, h, "h overflow"))?;
        let dets = self.detect_from_features(weights, &pooled, img_w, img_h)?;
        write_detections_to_ctx(ctx, &dets);
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture,
            "rt_detr is single-pass and does not support autoregressive decode_step",
        ))
    }
}

#[cfg(test)]
mod tests {
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::{ArchRecipe, ExecutionContext, QuantType, SafeTensorsFile};

    use super::{RtDetrRecipe, YoloDetectorRecipe};

    fn to_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn yolo_detects_deterministically_and_fails_closed_on_missing_scale() {
        let mut w_vals = vec![0.0_f32; 6 * 3];
        // Make class 1 strongly positive for channel 0 on scale 0
        w_vals[5 * 3] = 4.0;
        let w_bytes = to_bytes(&w_vals);
        let b_bytes = to_bytes(&[0.5, 0.5, 0.5, 0.5, -2.0, 1.0]);
        let st_bytes = create_synthetic_safetensors(
            &[("general.architecture", "yolo")],
            &[
                ("head.p0.weight", QuantType::F32, &[6, 3, 1, 1], &w_bytes),
                ("head.p0.bias", QuantType::F32, &[6], &b_bytes),
            ],
        );
        let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse yolo st");
        let recipe = YoloDetectorRecipe::new().with_config(3, 2, vec![4], 0.5, 0.45);
        assert!(!recipe.requires_kv_cache());

        let mut img = vec![0.0_f32; 3 * 8 * 8];
        img[0] = 2.0; // activates (0,0)
        img[5 * 8 + 5] = 1.5; // activates (5,5)
        let dets = recipe.detect(&st, &img, 3, 8, 8).expect("yolo detect");
        assert_ne!(dets.len(), 0);
        assert_eq!(dets[0].bbox.class_id, 1);
        for w in dets.windows(2) {
            assert!(w[0].bbox.score >= w[1].bbox.score);
        }

        // Empty scene with high threshold
        let empty = YoloDetectorRecipe::new()
            .with_config(3, 2, vec![4], 0.9999, 0.45)
            .detect(&st, &vec![-5.0; 3 * 8 * 8], 3, 8, 8)
            .expect("empty scene");
        assert_eq!(empty.len(), 0);

        // Missing second FPN scale must fail closed
        let missing = YoloDetectorRecipe::new().with_config(3, 2, vec![4, 8], 0.5, 0.45);
        assert!(missing.detect(&st, &img, 3, 8, 8).is_err());

        // ExecutionContext forward_classify
        let mut logits = [0.0_f32; 24];
        let mut kv = [];
        let mut ctx = ExecutionContext::new(&[], 64, &mut logits, &mut kv)
            .expect("ctx")
            .with_vision_input(&img, 3, 8, 8)
            .expect("vision");
        recipe.forward_classify(&mut ctx, &st).expect("classify");
        assert!(logits[1] >= 0.5);
    }

    #[test]
    fn rtdetr_bipartite_queries_and_negative_paths() {
        let q_bytes = to_bytes(&[0.5, 0.2, -0.3, 0.8, 0.1, 0.1, 0.1, 0.1]);
        let cls_bytes = to_bytes(&[0.2, 0.2, 0.2, 0.2, 2.0, 2.0, 2.0, 2.0]);
        let box_bytes = to_bytes(&[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5,
        ]);
        let st_bytes = create_synthetic_safetensors(
            &[("general.architecture", "rt_detr")],
            &[
                ("rtdetr.queries.weight", QuantType::F32, &[2, 4], &q_bytes),
                (
                    "rtdetr.class_head.weight",
                    QuantType::F32,
                    &[2, 4],
                    &cls_bytes,
                ),
                (
                    "rtdetr.bbox_head.weight",
                    QuantType::F32,
                    &[4, 4],
                    &box_bytes,
                ),
            ],
        );
        let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse rtdetr st");
        let recipe = RtDetrRecipe::new().with_config(2, 4, 2, 0.5, Some(0.5));
        assert!(!recipe.requires_kv_cache());

        let dets = recipe
            .detect_from_features(&st, &[1.0, 1.0, 1.0, 1.0], 64, 64)
            .expect("rtdetr detect");
        assert_ne!(dets.len(), 0);
        assert_eq!(dets[0].bbox.class_id, 1);

        // Zero image dims rejected
        assert!(
            recipe
                .detect_from_features(&st, &[1.0, 1.0, 1.0, 1.0], 0, 64)
                .is_err()
        );
        // Autoregressive decode rejected
        let mut logits = [0.0_f32; 8];
        let mut kv = [];
        let mut ctx = ExecutionContext::new(&[], 64, &mut logits, &mut kv).expect("ctx");
        assert!(recipe.decode_step(&mut ctx, &st).is_err());
    }
}
