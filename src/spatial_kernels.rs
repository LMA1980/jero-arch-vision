//! M12 dense spatial vision, restoration, `QoE`, and vertical kernel dispatch facade.
//!
//! Dispatches compute primitives to `jero-kernels-rvv` when `with-kernels` is enabled and provides
//! portable scalar equivalents under `--no-default-features`.

use jero_core::{ExecutionContext, K3Error};

use crate::kernels::{bounds_err, checked_mul, validate_finite_slice};

/// Extracts `(pixels, channels, height, width)` from an [`ExecutionContext`] or fails closed.
pub(crate) fn ctx_vision_input<'a>(
    ctx: &'a ExecutionContext<'_>,
    label: &str,
) -> Result<(&'a [f32], usize, usize, usize), K3Error> {
    let pixels = ctx
        .vision_input()
        .ok_or_else(|| bounds_err(label, 0, 0, "missing vision_input on ExecutionContext"))?;
    let (channels, height, width) = ctx
        .vision_dims()
        .ok_or_else(|| bounds_err(label, 0, 0, "missing vision_dims on ExecutionContext"))?;
    Ok((pixels, channels, height, width))
}

#[cfg(feature = "with-kernels")]
pub(crate) use jero_kernels_rvv::{
    BayerPattern, Conv2dParams, DetectionBox2d, ImageLayout, PointPillarsConfig, Se3Transform,
};

#[cfg(feature = "with-kernels")]
pub(crate) use jero_kernels_rvv::{
    anime4k_dw_sep_conv_pixel_shuffle_f32, bayer14_demosaic_rgb_f32, conv2d_f32,
    hounsfield_window_norm_i16_to_f32, lpips_channel_l2_distance_f32, mask_bilinear_threshold_f32,
    nms_boxes_iou_f32, pointpillars_scatter_f32, rife_flow_warp_bilinear_f32, roi_align_2d_f32,
    se3_compose, se3_transform_points_f32, tetrahedral_lut3d_f32, upsample_nearest_2x_f32,
};

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DetectionBox2d {
    pub(crate) x1: f32,
    pub(crate) y1: f32,
    pub(crate) x2: f32,
    pub(crate) y2: f32,
    pub(crate) score: f32,
    pub(crate) class_id: u32,
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ImageLayout {
    #[default]
    Chw,
    #[expect(dead_code, reason = "matches jero-kernels-rvv ImageLayout API parity")]
    Nhwc,
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BayerPattern {
    #[default]
    Rggb,
    Bggr,
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Se3Transform {
    pub(crate) rot: [f32; 9],
    pub(crate) trans: [f32; 3],
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PointPillarsConfig {
    pub(crate) grid_y: u32,
    pub(crate) grid_x: u32,
    pub(crate) num_features: u32,
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Conv2dParams {
    pub(crate) in_ch: usize,
    pub(crate) out_ch: usize,
    pub(crate) in_h: usize,
    pub(crate) in_w: usize,
    pub(crate) kh: usize,
    pub(crate) kw: usize,
    pub(crate) stride_h: usize,
    pub(crate) stride_w: usize,
    pub(crate) pad_h: usize,
    pub(crate) pad_w: usize,
    pub(crate) dil_h: usize,
    pub(crate) dil_w: usize,
    pub(crate) groups: usize,
}

#[cfg(not(feature = "with-kernels"))]
impl Conv2dParams {
    pub(crate) fn conv_out_hw(&self) -> Result<(usize, usize), K3Error> {
        if self.in_ch == 0
            || self.out_ch == 0
            || self.in_h == 0
            || self.in_w == 0
            || self.kh == 0
            || self.kw == 0
            || self.stride_h == 0
            || self.stride_w == 0
            || self.dil_h == 0
            || self.dil_w == 0
            || self.groups == 0
            || self.in_ch % self.groups != 0
            || self.out_ch % self.groups != 0
        {
            return Err(bounds_err("conv2d", 0, 0, "invalid Conv2dParams"));
        }
        let eff_rows = (self.kh - 1) * self.dil_h + 1;
        let eff_cols = (self.kw - 1) * self.dil_w + 1;
        let hp = self.in_h + 2 * self.pad_h;
        let wp = self.in_w + 2 * self.pad_w;
        if hp < eff_rows || wp < eff_cols {
            return Err(bounds_err(
                "conv2d",
                eff_rows,
                hp,
                "kernel exceeds padded input dimensions",
            ));
        }
        Ok((
            (hp - eff_rows) / self.stride_h + 1,
            (wp - eff_cols) / self.stride_w + 1,
        ))
    }
}

/// Validates a non-zero finite scalar sigmoid activation.
#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    if x >= 88.0 {
        1.0
    } else if x <= -88.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// Computes `SiLU(x) = x * sigmoid(x)`.
#[inline]
pub(crate) fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// Computes bilinearly interpolated coordinate matching `jero-kernels-rvv` half-pixel convention.
#[cfg(not(feature = "with-kernels"))]
#[inline]
fn bilinear_coord(dst_idx: usize, src_len: usize, dst_len: usize) -> f32 {
    if dst_len <= 1 || src_len <= 1 {
        return 0.0;
    }
    #[expect(clippy::cast_precision_loss, reason = "image dims fit in f32")]
    {
        let ratio = (src_len as f32) / (dst_len as f32);
        ((dst_idx as f32 + 0.5) * ratio - 0.5).clamp(0.0, (src_len - 1) as f32)
    }
}

/// Ensures image `CHW` slice matches `channels * height * width` with non-zero dims and finite data.
pub(crate) fn validate_chw_image(
    name: &str,
    data: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<(), K3Error> {
    if channels == 0 || height == 0 || width == 0 {
        return Err(bounds_err(
            name,
            0,
            0,
            format!("{name} dimensions must be non-zero, got ({channels}, {height}, {width})"),
        ));
    }
    let hw = checked_mul(name, height, width)?;
    let expected = checked_mul(name, channels, hw)?;
    if data.len() != expected {
        return Err(bounds_err(
            name,
            expected,
            data.len(),
            format!(
                "{name} length {} does not match {channels}x{height}x{width} ({expected})",
                data.len()
            ),
        ));
    }
    validate_finite_slice(name, data)
}

/// Validates a `u32` bounding box in pixel space (`x1 <= x2 <= w`, `y1 <= y2 <= h`).
pub(crate) fn validate_pixel_box_strict(
    name: &str,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    w: u32,
    h: u32,
) -> Result<(), K3Error> {
    if w == 0 || h == 0 || x1 >= x2 || y1 >= y2 || x2 > w || y2 > h {
        return Err(bounds_err(
            name,
            0,
            0,
            format!("invalid or degenerate box [{x1},{y1},{x2},{y2}] for image {w}x{h}"),
        ));
    }
    Ok(())
}

/// Clamps and converts a float box to valid `u32` pixel coordinates inside `[0, w] x [0, h]`.
pub(crate) fn clamp_box_to_u32(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    w: u32,
    h: u32,
) -> (u32, u32, u32, u32) {
    #[expect(clippy::cast_precision_loss, reason = "image bounds fit in f32")]
    let wf = w as f32;
    #[expect(clippy::cast_precision_loss, reason = "image bounds fit in f32")]
    let hf = h as f32;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "values clamped to non-negative image bounds"
    )]
    let cx1 = x1.clamp(0.0, wf).floor() as u32;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "values clamped to non-negative image bounds"
    )]
    let cy1 = y1.clamp(0.0, hf).floor() as u32;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "values clamped to non-negative image bounds"
    )]
    let cx2 = x2.clamp(0.0, wf).ceil() as u32;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "values clamped to non-negative image bounds"
    )]
    let cy2 = y2.clamp(0.0, hf).ceil() as u32;
    (cx1.min(cx2), cy1.min(cy2), cx2.max(cx1), cy2.max(cy1))
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn nms_boxes_iou_f32(
    boxes: &[DetectionBox2d],
    iou_threshold: f32,
) -> Result<Vec<u32>, K3Error> {
    if !iou_threshold.is_finite() || !(0.0..=1.0).contains(&iou_threshold) {
        return Err(bounds_err(
            "nms_iou_threshold",
            0,
            0,
            format!("iou_threshold must be in [0, 1], got {iou_threshold}"),
        ));
    }
    for b in boxes {
        if !b.x1.is_finite()
            || !b.y1.is_finite()
            || !b.x2.is_finite()
            || !b.y2.is_finite()
            || !b.score.is_finite()
            || b.x2 <= b.x1
            || b.y2 <= b.y1
        {
            return Err(bounds_err(
                "nms_box",
                0,
                boxes.len(),
                "degenerate or non-finite detection box",
            ));
        }
    }
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| {
        boxes[b]
            .score
            .total_cmp(&boxes[a].score)
            .then_with(|| a.cmp(&b))
    });
    let mut suppressed = vec![false; boxes.len()];
    let mut keep = Vec::new();
    for pos in 0..order.len() {
        let i = order[pos];
        if suppressed[i] {
            continue;
        }
        keep.push(u32::try_from(i).map_err(|_| bounds_err("nms_index", i, 0, "index overflow"))?);
        for &j in &order[pos + 1..] {
            if !suppressed[j] && boxes[i].class_id == boxes[j].class_id {
                let a = &boxes[i];
                let b = &boxes[j];
                let iw = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
                let ih = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
                let inter = iw * ih;
                let union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
                let iou = if union > 0.0 { inter / union } else { 0.0 };
                if iou > iou_threshold {
                    suppressed[j] = true;
                }
            }
        }
    }
    Ok(keep)
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches jero-kernels-rvv roi_align_2d_f32 signature"
)]
pub(crate) fn roi_align_2d_f32(
    out: &mut [f32],
    features: &[f32],
    rois: &[[f32; 4]],
    channels: usize,
    feat_h: usize,
    feat_w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<(), K3Error> {
    validate_chw_image("roi_features", features, channels, feat_h, feat_w)?;
    let o_hw = checked_mul("roi_out", out_h, out_w)?;
    let o_roi = checked_mul("roi_out", channels, o_hw)?;
    let o_len = checked_mul("roi_out", rois.len(), o_roi)?;
    if out.len() != o_len || out_h == 0 || out_w == 0 {
        return Err(bounds_err("roi_out", o_len, out.len(), "output mismatch"));
    }
    let f_hw = feat_h * feat_w;
    #[expect(clippy::cast_precision_loss, reason = "dims fit in f32")]
    let (max_x, max_y) = ((feat_w - 1) as f32, (feat_h - 1) as f32);
    for (r_idx, roi) in rois.iter().enumerate() {
        validate_finite_slice("roi_box", roi)?;
        let [x1, y1, x2, y2] = *roi;
        #[expect(clippy::cast_precision_loss, reason = "dims fit in f32")]
        let (bw, bh) = (
            (x2 - x1).max(1e-6) / out_w as f32,
            (y2 - y1).max(1e-6) / out_h as f32,
        );
        for oy in 0..out_h {
            for ox in 0..out_w {
                #[expect(clippy::cast_precision_loss, reason = "idx fits in f32")]
                let (by, bx) = (y1 + oy as f32 * bh, x1 + ox as f32 * bw);
                let ys = [by + 0.25 * bh, by + 0.75 * bh];
                let xs = [bx + 0.25 * bw, bx + 0.75 * bw];
                for c in 0..channels {
                    let fb = c * f_hw;
                    let mut sum = 0.0_f32;
                    for &sy in &ys {
                        let sy = sy.clamp(0.0, max_y);
                        #[expect(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            reason = "clamped"
                        )]
                        let y0 = sy.floor() as usize;
                        let y1i = (y0 + 1).min(feat_h - 1);
                        #[expect(clippy::cast_precision_loss, reason = "idx fits in f32")]
                        let wy = sy - y0 as f32;
                        for &sx in &xs {
                            let sx = sx.clamp(0.0, max_x);
                            #[expect(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss,
                                reason = "clamped"
                            )]
                            let x0 = sx.floor() as usize;
                            let x1i = (x0 + 1).min(feat_w - 1);
                            #[expect(clippy::cast_precision_loss, reason = "idx fits in f32")]
                            let wx = sx - x0 as f32;
                            let v00 = features[fb + y0 * feat_w + x0];
                            let v01 = features[fb + y0 * feat_w + x1i];
                            let v10 = features[fb + y1i * feat_w + x0];
                            let v11 = features[fb + y1i * feat_w + x1i];
                            sum += (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
                                + wy * ((1.0 - wx) * v10 + wx * v11);
                        }
                    }
                    out[r_idx * o_roi + c * o_hw + oy * out_w + ox] = sum * 0.25;
                }
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn mask_bilinear_threshold_f32(
    out_mask: &mut [u8],
    src_mask: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    threshold: f32,
) -> Result<(), K3Error> {
    validate_chw_image("mask_src", src_mask, 1, src_h, src_w)?;
    let dst_len = checked_mul("mask_out", dst_h, dst_w)?;
    if out_mask.len() != dst_len || !threshold.is_finite() {
        return Err(bounds_err(
            "mask_out",
            dst_len,
            out_mask.len(),
            "mask shape/threshold error",
        ));
    }
    for dy in 0..dst_h {
        let cy = bilinear_coord(dy, src_h, dst_h);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped"
        )]
        let y0 = cy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        #[expect(clippy::cast_precision_loss, reason = "idx fits in f32")]
        let wy = cy - y0 as f32;
        for dx in 0..dst_w {
            let cx = bilinear_coord(dx, src_w, dst_w);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped"
            )]
            let x0 = cx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            #[expect(clippy::cast_precision_loss, reason = "idx fits in f32")]
            let wx = cx - x0 as f32;
            let v00 = src_mask[y0 * src_w + x0];
            let v01 = src_mask[y0 * src_w + x1];
            let v10 = src_mask[y1 * src_w + x0];
            let v11 = src_mask[y1 * src_w + x1];
            let val =
                (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11);
            out_mask[dy * dst_w + dx] = u8::from(val >= threshold);
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn conv2d_f32(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    params: &Conv2dParams,
) -> Result<(), K3Error> {
    let (out_h, out_w) = params.conv_out_hw()?;
    let ic_pg = params.in_ch / params.groups;
    let oc_pg = params.out_ch / params.groups;
    validate_chw_image("c2d_in", input, params.in_ch, params.in_h, params.in_w)?;
    let out_len = checked_mul("c2d_out", params.out_ch, out_h * out_w)?;
    let w_len = checked_mul("c2d_w", params.out_ch, ic_pg * params.kh * params.kw)?;
    if out.len() != out_len || weight.len() != w_len {
        return Err(bounds_err("c2d", out_len, out.len(), "buffer mismatch"));
    }
    validate_finite_slice("c2d_w", weight)?;
    if let Some(b) = bias {
        if b.len() != params.out_ch {
            return Err(bounds_err("c2d_b", params.out_ch, b.len(), "bias mismatch"));
        }
        validate_finite_slice("c2d_b", b)?;
    }
    for g in 0..params.groups {
        for oc_local in 0..oc_pg {
            let oc = g * oc_pg + oc_local;
            let bval = bias.map_or(0.0, |b| b[oc]);
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let mut acc = bval;
                    for ic_local in 0..ic_pg {
                        let ic = g * ic_pg + ic_local;
                        for ky in 0..params.kh {
                            let row_s = isize::try_from(oy * params.stride_h + ky * params.dil_h)
                                .unwrap_or(0)
                                - isize::try_from(params.pad_h).unwrap_or(0);
                            if row_s < 0 || row_s >= isize::try_from(params.in_h).unwrap_or(0) {
                                continue;
                            }
                            let iy = usize::try_from(row_s).unwrap_or(0);
                            for kx in 0..params.kw {
                                let col_s =
                                    isize::try_from(ox * params.stride_w + kx * params.dil_w)
                                        .unwrap_or(0)
                                        - isize::try_from(params.pad_w).unwrap_or(0);
                                if col_s < 0 || col_s >= isize::try_from(params.in_w).unwrap_or(0) {
                                    continue;
                                }
                                let ix = usize::try_from(col_s).unwrap_or(0);
                                let x_idx = (ic * params.in_h + iy) * params.in_w + ix;
                                let w_idx =
                                    ((oc * ic_pg + ic_local) * params.kh + ky) * params.kw + kx;
                                acc += input[x_idx] * weight[w_idx];
                            }
                        }
                    }
                    out[(oc * out_h + oy) * out_w + ox] = acc;
                }
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn upsample_nearest_2x_f32(
    out: &mut [f32],
    input: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
) -> Result<(), K3Error> {
    validate_chw_image("up2x_in", input, channels, in_h, in_w)?;
    let (oh, ow) = (in_h * 2, in_w * 2);
    if out.len() != channels * oh * ow {
        return Err(bounds_err("up2x_out", channels * oh * ow, out.len(), "len"));
    }
    for c in 0..channels {
        for y in 0..oh {
            for x in 0..ow {
                out[(c * oh + y) * ow + x] = input[(c * in_h + y / 2) * in_w + x / 2];
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches jero-kernels-rvv anime4k_dw_sep_conv_pixel_shuffle_f32 signature"
)]
pub(crate) fn anime4k_dw_sep_conv_pixel_shuffle_f32(
    out: &mut [f32],
    input: &[f32],
    dw_weight: &[f32],
    dw_bias: &[f32],
    pw_weight: &[f32],
    pw_bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    h: usize,
    w: usize,
    upscale: usize,
    layout: ImageLayout,
) -> Result<(), K3Error> {
    if (upscale != 2 && upscale != 4) || in_ch == 0 || out_ch == 0 || h == 0 || w == 0 {
        return Err(bounds_err("anime4k", 0, 0, "invalid dimensions/upscale"));
    }
    let hw = checked_mul("anime4k", h, w)?;
    let r2 = upscale * upscale;
    let pw_out_ch = checked_mul("anime4k", out_ch, r2)?;
    let oh = checked_mul("anime4k", h, upscale)?;
    let ow = checked_mul("anime4k", w, upscale)?;
    let out_len = checked_mul("anime4k", out_ch, oh * ow)?;
    if input.len() != in_ch * hw
        || out.len() != out_len
        || dw_weight.len() != in_ch * 9
        || dw_bias.len() != in_ch
        || pw_weight.len() != pw_out_ch * in_ch
        || pw_bias.len() != pw_out_ch
    {
        return Err(bounds_err("anime4k", out_len, out.len(), "buffer mismatch"));
    }
    validate_finite_slice("anime4k_in", input)?;
    let idx = |c: usize, y: usize, x: usize, ch: usize, hh: usize, ww: usize| match layout {
        ImageLayout::Chw => (c * hh + y) * ww + x,
        ImageLayout::Nhwc => (y * ww + x) * ch + c,
    };
    let mut dw_out = vec![0.0_f32; in_ch * hw];
    for c in 0..in_ch {
        for y in 0..h {
            for x in 0..w {
                let mut acc = dw_bias[c];
                for ky in 0..3 {
                    let iy = (isize::try_from(y + ky).unwrap_or(0) - 1)
                        .clamp(0, isize::try_from(h - 1).unwrap_or(0));
                    for kx in 0..3 {
                        let ix = (isize::try_from(x + kx).unwrap_or(0) - 1)
                            .clamp(0, isize::try_from(w - 1).unwrap_or(0));
                        acc += input[idx(
                            c,
                            usize::try_from(iy).unwrap_or(0),
                            usize::try_from(ix).unwrap_or(0),
                            in_ch,
                            h,
                            w,
                        )] * dw_weight[c * 9 + ky * 3 + kx];
                    }
                }
                dw_out[(c * h + y) * w + x] = acc.max(0.0);
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            for oc in 0..out_ch {
                for ry in 0..upscale {
                    for rx in 0..upscale {
                        let pw_c = oc * r2 + ry * upscale + rx;
                        let mut acc = pw_bias[pw_c];
                        for ic in 0..in_ch {
                            acc += pw_weight[pw_c * in_ch + ic] * dw_out[(ic * h + y) * w + x];
                        }
                        out[idx(oc, y * upscale + ry, x * upscale + rx, out_ch, oh, ow)] = acc;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn rife_flow_warp_bilinear_f32(
    out: &mut [f32],
    src: &[f32],
    flow: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    layout: ImageLayout,
) -> Result<(), K3Error> {
    if channels == 0 || h == 0 || w == 0 {
        return Err(bounds_err("rife", 0, 0, "invalid dims"));
    }
    let hw = checked_mul("rife", h, w)?;
    let n = checked_mul("rife", channels, hw)?;
    if src.len() != n || out.len() != n || flow.len() != 2 * hw {
        return Err(bounds_err("rife", n, out.len(), "buffer mismatch"));
    }
    validate_finite_slice("rife_src", src)?;
    validate_finite_slice("rife_flow", flow)?;
    let idx = |c: usize, y: usize, x: usize| match layout {
        ImageLayout::Chw => (c * h + y) * w + x,
        ImageLayout::Nhwc => (y * w + x) * channels + c,
    };
    #[expect(clippy::cast_precision_loss, reason = "dims fit in f32")]
    let (max_x, max_y) = ((w - 1) as f32, (h - 1) as f32);
    for y in 0..h {
        for x in 0..w {
            let fi = y * w + x;
            #[expect(clippy::cast_precision_loss, reason = "coords fit in f32")]
            let sx = (x as f32 + flow[fi]).clamp(0.0, max_x);
            #[expect(clippy::cast_precision_loss, reason = "coords fit in f32")]
            let sy = (y as f32 + flow[hw + fi]).clamp(0.0, max_y);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped"
            )]
            let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
            #[expect(clippy::cast_precision_loss, reason = "idx fits in f32")]
            let (wx, wy) = (sx - x0 as f32, sy - y0 as f32);
            for c in 0..channels {
                let v00 = src[idx(c, y0, x0)];
                let v01 = src[idx(c, y0, x1)];
                let v10 = src[idx(c, y1, x0)];
                let v11 = src[idx(c, y1, x1)];
                out[idx(c, y, x)] =
                    (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11);
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn lpips_channel_l2_distance_f32(
    feat_a: &[f32],
    feat_b: &[f32],
    channel_weights: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    eps: f32,
) -> Result<f32, K3Error> {
    validate_chw_image("lpips_a", feat_a, channels, h, w)?;
    validate_chw_image("lpips_b", feat_b, channels, h, w)?;
    if channel_weights.len() != channels || !eps.is_finite() || eps <= 0.0 {
        return Err(bounds_err("lpips", channels, channel_weights.len(), "args"));
    }
    validate_finite_slice("lpips_w", channel_weights)?;
    let hw = h * w;
    let eps_d = f64::from(eps);
    let mut sum = 0.0_f64;
    for p in 0..hw {
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for c in 0..channels {
            let va = f64::from(feat_a[c * hw + p]);
            let vb = f64::from(feat_b[c * hw + p]);
            na += va * va;
            nb += vb * vb;
        }
        let inv_a = 1.0 / (na + eps_d).sqrt();
        let inv_b = 1.0 / (nb + eps_d).sqrt();
        for (c, &cw) in channel_weights.iter().enumerate() {
            let d = f64::from(feat_a[c * hw + p]) * inv_a - f64::from(feat_b[c * hw + p]) * inv_b;
            sum += f64::from(cw) * d * d;
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "hw fits in f64")]
    let avg = sum / hw as f64;
    #[expect(clippy::cast_possible_truncation, reason = "distance returned as f32")]
    Ok(avg as f32)
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::many_single_char_names,
    reason = "standard Bayer RGB channel and coordinate variables"
)]
pub(crate) fn bayer14_demosaic_rgb_f32(
    out_rgb: &mut [f32],
    raw: &[u16],
    h: usize,
    w: usize,
    pattern: BayerPattern,
) -> Result<(), K3Error> {
    if h == 0 || w == 0 || raw.len() != h * w || out_rgb.len() != h * w * 3 {
        return Err(bounds_err("bayer", h * w * 3, out_rgb.len(), "dims"));
    }
    let inv = 1.0_f32 / 16_383.0_f32;
    let s = |y: isize, x: isize| -> f32 {
        let cy = usize::try_from(y.clamp(0, isize::try_from(h - 1).unwrap_or(0))).unwrap_or(0);
        let cx = usize::try_from(x.clamp(0, isize::try_from(w - 1).unwrap_or(0))).unwrap_or(0);
        f32::from(raw[cy * w + cx].min(16_383)) * inv
    };
    for y in 0..h {
        let iy = isize::try_from(y).unwrap_or(0);
        for x in 0..w {
            let ix = isize::try_from(x).unwrap_or(0);
            let p = (y & 1, x & 1);
            let (r, g, b) = match (pattern, p) {
                (BayerPattern::Rggb, (0, 0)) | (BayerPattern::Bggr, (1, 1)) => {
                    let g = 0.25 * (s(iy - 1, ix) + s(iy + 1, ix) + s(iy, ix - 1) + s(iy, ix + 1));
                    let b = 0.25
                        * (s(iy - 1, ix - 1)
                            + s(iy - 1, ix + 1)
                            + s(iy + 1, ix - 1)
                            + s(iy + 1, ix + 1));
                    if pattern == BayerPattern::Rggb {
                        (s(iy, ix), g, b)
                    } else {
                        (b, g, s(iy, ix))
                    }
                }
                (BayerPattern::Rggb, (1, 1)) | (BayerPattern::Bggr, (0, 0)) => {
                    let g = 0.25 * (s(iy - 1, ix) + s(iy + 1, ix) + s(iy, ix - 1) + s(iy, ix + 1));
                    let r = 0.25
                        * (s(iy - 1, ix - 1)
                            + s(iy - 1, ix + 1)
                            + s(iy + 1, ix - 1)
                            + s(iy + 1, ix + 1));
                    if pattern == BayerPattern::Rggb {
                        (r, g, s(iy, ix))
                    } else {
                        (s(iy, ix), g, r)
                    }
                }
                (BayerPattern::Rggb, (0, 1)) | (BayerPattern::Bggr, (1, 0)) => (
                    f32::midpoint(s(iy, ix - 1), s(iy, ix + 1)),
                    s(iy, ix),
                    f32::midpoint(s(iy - 1, ix), s(iy + 1, ix)),
                ),
                _ => (
                    f32::midpoint(s(iy - 1, ix), s(iy + 1, ix)),
                    s(iy, ix),
                    f32::midpoint(s(iy, ix - 1), s(iy, ix + 1)),
                ),
            };
            let o = (y * w + x) * 3;
            out_rgb[o] = r;
            out_rgb[o + 1] = g;
            out_rgb[o + 2] = b;
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn tetrahedral_lut3d_f32(
    out_rgb: &mut [f32],
    in_rgb: &[f32],
    lut: &[f32],
    lut_size: usize,
) -> Result<(), K3Error> {
    if lut_size < 2 || in_rgb.len() != out_rgb.len() || in_rgb.len() % 3 != 0 {
        return Err(bounds_err("lut3d", in_rgb.len(), out_rgb.len(), "dims"));
    }
    let exp_lut = lut_size * lut_size * lut_size * 3;
    if lut.len() != exp_lut {
        return Err(bounds_err("lut3d_table", exp_lut, lut.len(), "table len"));
    }
    validate_finite_slice("lut3d_in", in_rgb)?;
    validate_finite_slice("lut3d_table", lut)?;
    #[expect(clippy::cast_precision_loss, reason = "lut_size fits in f32")]
    let max_idx = (lut_size - 1) as f32;
    let fetch = |ri: usize, gi: usize, bi: usize| -> [f32; 3] {
        let base = ((ri * lut_size + gi) * lut_size + bi) * 3;
        [lut[base], lut[base + 1], lut[base + 2]]
    };
    for i in (0..in_rgb.len()).step_by(3) {
        let rx = in_rgb[i].clamp(0.0, 1.0) * max_idx;
        let gx = in_rgb[i + 1].clamp(0.0, 1.0) * max_idx;
        let bx = in_rgb[i + 2].clamp(0.0, 1.0) * max_idx;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped"
        )]
        let (r0, g0, b0) = (
            (rx.floor() as usize).min(lut_size - 1),
            (gx.floor() as usize).min(lut_size - 1),
            (bx.floor() as usize).min(lut_size - 1),
        );
        let (r1, g1, b1) = (
            (r0 + 1).min(lut_size - 1),
            (g0 + 1).min(lut_size - 1),
            (b0 + 1).min(lut_size - 1),
        );
        #[expect(clippy::cast_precision_loss, reason = "idx fits in f32")]
        let (dr, dg, db) = (rx - r0 as f32, gx - g0 as f32, bx - b0 as f32);
        let c000 = fetch(r0, g0, b0);
        let c111 = fetch(r1, g1, b1);
        for ch in 0..3 {
            let val = if dr >= dg {
                if dg >= db {
                    (1.0 - dr) * c000[ch]
                        + (dr - dg) * fetch(r1, g0, b0)[ch]
                        + (dg - db) * fetch(r1, g1, b0)[ch]
                        + db * c111[ch]
                } else if dr >= db {
                    (1.0 - dr) * c000[ch]
                        + (dr - db) * fetch(r1, g0, b0)[ch]
                        + (db - dg) * fetch(r1, g0, b1)[ch]
                        + dg * c111[ch]
                } else {
                    (1.0 - db) * c000[ch]
                        + (db - dr) * fetch(r0, g0, b1)[ch]
                        + (dr - dg) * fetch(r1, g0, b1)[ch]
                        + dg * c111[ch]
                }
            } else if db >= dg {
                (1.0 - db) * c000[ch]
                    + (db - dg) * fetch(r0, g0, b1)[ch]
                    + (dg - dr) * fetch(r0, g1, b1)[ch]
                    + dr * c111[ch]
            } else if db >= dr {
                (1.0 - dg) * c000[ch]
                    + (dg - db) * fetch(r0, g1, b0)[ch]
                    + (db - dr) * fetch(r0, g1, b1)[ch]
                    + dr * c111[ch]
            } else {
                (1.0 - dg) * c000[ch]
                    + (dg - dr) * fetch(r0, g1, b0)[ch]
                    + (dr - db) * fetch(r1, g1, b0)[ch]
                    + db * c111[ch]
            };
            out_rgb[i + ch] = val;
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn pointpillars_scatter_f32(
    canvas: &mut [f32],
    pillar_features: &[f32],
    pillar_coords: &[(u32, u32)],
    cfg: &PointPillarsConfig,
) -> Result<(), K3Error> {
    let (gy, gx, nf) = (
        cfg.grid_y as usize,
        cfg.grid_x as usize,
        cfg.num_features as usize,
    );
    if gy == 0 || gx == 0 || nf == 0 {
        return Err(bounds_err("pointpillars", 0, 0, "zero grid dims"));
    }
    let hw = checked_mul("pointpillars", gy, gx)?;
    if canvas.len() != nf * hw || pillar_features.len() != pillar_coords.len() * nf {
        return Err(bounds_err(
            "pointpillars",
            nf * hw,
            canvas.len(),
            "buffer mismatch",
        ));
    }
    validate_finite_slice("pointpillars_feat", pillar_features)?;
    canvas.fill(0.0);
    for (p, &(py, px)) in pillar_coords.iter().enumerate() {
        if py >= cfg.grid_y || px >= cfg.grid_x {
            return Err(bounds_err("pointpillars", 0, 0, "pillar coord OOB"));
        }
        let s = (py as usize) * gx + (px as usize);
        for c in 0..nf {
            canvas[c * hw + s] += pillar_features[p * nf + c];
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn se3_compose(
    parent: &Se3Transform,
    child: &Se3Transform,
) -> Result<Se3Transform, K3Error> {
    validate_finite_slice("se3_parent_rot", &parent.rot)?;
    validate_finite_slice("se3_parent_t", &parent.trans)?;
    validate_finite_slice("se3_child_rot", &child.rot)?;
    validate_finite_slice("se3_child_t", &child.trans)?;
    let mut rot = [0.0_f32; 9];
    for r in 0..3 {
        for c in 0..3 {
            rot[r * 3 + c] = parent.rot[r * 3] * child.rot[c]
                + parent.rot[r * 3 + 1] * child.rot[3 + c]
                + parent.rot[r * 3 + 2] * child.rot[6 + c];
        }
    }
    let mut trans = [0.0_f32; 3];
    for (r, slot) in trans.iter_mut().enumerate() {
        *slot = parent.rot[r * 3] * child.trans[0]
            + parent.rot[r * 3 + 1] * child.trans[1]
            + parent.rot[r * 3 + 2] * child.trans[2]
            + parent.trans[r];
    }
    Ok(Se3Transform { rot, trans })
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn se3_transform_points_f32(
    out: &mut [f32],
    points: &[f32],
    tf: &Se3Transform,
) -> Result<(), K3Error> {
    if points.is_empty() || points.len() != out.len() || points.len() % 3 != 0 {
        return Err(bounds_err("se3", points.len(), out.len(), "points len"));
    }
    validate_finite_slice("se3_points", points)?;
    validate_finite_slice("se3_rot", &tf.rot)?;
    validate_finite_slice("se3_trans", &tf.trans)?;
    for i in (0..points.len()).step_by(3) {
        let (x, y, z) = (points[i], points[i + 1], points[i + 2]);
        out[i] = tf.rot[0] * x + tf.rot[1] * y + tf.rot[2] * z + tf.trans[0];
        out[i + 1] = tf.rot[3] * x + tf.rot[4] * y + tf.rot[5] * z + tf.trans[1];
        out[i + 2] = tf.rot[6] * x + tf.rot[7] * y + tf.rot[8] * z + tf.trans[2];
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn hounsfield_window_norm_i16_to_f32(
    out: &mut [f32],
    voxels_i16: &[i16],
    slope: f32,
    intercept: f32,
    window_center: f32,
    window_width: f32,
) -> Result<(), K3Error> {
    if voxels_i16.is_empty()
        || out.len() != voxels_i16.len()
        || !slope.is_finite()
        || !intercept.is_finite()
        || !window_center.is_finite()
        || !window_width.is_finite()
        || window_width <= 0.0
    {
        return Err(bounds_err(
            "hounsfield",
            voxels_i16.len(),
            out.len(),
            "invalid window parameters or buffer lengths",
        ));
    }
    let low = window_center - 0.5 * window_width;
    for (dst, &raw) in out.iter_mut().zip(voxels_i16.iter()) {
        let hu = f32::from(raw) * slope + intercept;
        *dst = ((hu - low) / window_width).clamp(0.0, 1.0);
    }
    Ok(())
}
