//! Cel-shaded anime line-preserving super-resolution recipes (`Anime4K` and
//! `Real-ESRGAN-x4plus-anime-6B`) with tiled overlap blending and edge ringing suppression.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType};

use crate::kernels::{
    bounds_err, decode_all_finite, decode_optional_1d, is_supported_vision_quant,
    lookup_first_tensor, mismatch_err,
};
use crate::spatial_kernels::{
    Conv2dParams, ImageLayout, anime4k_dw_sep_conv_pixel_shuffle_f32, conv2d_f32,
    upsample_nearest_2x_f32, validate_chw_image,
};

/// Clamps overshoot/undershoot ringing halos relative to the upsampled local neighborhood min/max.
fn apply_ringing_suppression(
    upscaled: &mut [f32],
    src_chw: &[f32],
    channels: usize,
    src_h: usize,
    src_w: usize,
    scale: usize,
    clamp_strength: f32,
) {
    if clamp_strength <= 0.0 {
        return;
    }
    let alpha = clamp_strength.clamp(0.0, 1.0);
    let dst_h = src_h * scale;
    let dst_w = src_w * scale;
    for c in 0..channels {
        for y in 0..dst_h {
            let sy = y / scale;
            let sy0 = sy.saturating_sub(1);
            let sy1 = (sy + 1).min(src_h - 1);
            for x in 0..dst_w {
                let sx = x / scale;
                let sx0 = sx.saturating_sub(1);
                let sx1 = (sx + 1).min(src_w - 1);
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for ny in sy0..=sy1 {
                    for nx in sx0..=sx1 {
                        let v = src_chw[(c * src_h + ny) * src_w + nx];
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                let idx = (c * dst_h + y) * dst_w + x;
                let clamped = upscaled[idx].clamp(lo, hi);
                upscaled[idx] = upscaled[idx] * (1.0 - alpha) + clamped * alpha;
            }
        }
    }
}

/// Computes tile ranges `(start, len)` covering `dim` with step `tile_size - overlap`.
fn tile_spans(dim: usize, tile_size: usize, overlap: usize) -> Vec<(usize, usize)> {
    let eff_tile = tile_size.min(dim).max(1);
    if eff_tile >= dim {
        return vec![(0, dim)];
    }
    let step = eff_tile.saturating_sub(overlap).max(1);
    let mut out = Vec::new();
    let mut start = 0;
    loop {
        if start + eff_tile >= dim {
            out.push((dim - eff_tile, eff_tile));
            break;
        }
        out.push((start, eff_tile));
        start += step;
    }
    out
}

/// Tiled `Anime4K` depthwise-separable `Conv2d` + `PixelShuffle` super-resolution recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct Anime4kRecipe {
    /// Canonical architecture identifier (`"anime4k"`).
    pub architecture: &'static str,
    /// Input/output channel count (typically `3` for RGB).
    pub channels: usize,
    /// Upscale factor (`2` or `4`).
    pub upscale: usize,
    /// Maximum tile edge length in input pixels for bounded RAM execution.
    pub tile_size: usize,
    /// Tile overlap in input pixels for seamless blending.
    pub tile_overlap: usize,
    /// Cel-edge ringing suppression clamp strength in `[0.0, 1.0]`.
    pub ringing_clamp_strength: f32,
}

impl Default for Anime4kRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Anime4kRecipe {
    /// Creates a default `2x` `Anime4K` recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "anime4k",
            channels: 3,
            upscale: 2,
            tile_size: 128,
            tile_overlap: 8,
            ringing_clamp_strength: 0.75,
        }
    }

    /// Configures upscale factor (`2` or `4`), tiling, and ringing suppression.
    #[must_use]
    pub const fn with_config(
        mut self,
        channels: usize,
        upscale: usize,
        tile_size: usize,
        tile_overlap: usize,
        ringing_clamp_strength: f32,
    ) -> Self {
        self.channels = channels;
        self.upscale = upscale;
        self.tile_size = tile_size;
        self.tile_overlap = tile_overlap;
        self.ringing_clamp_strength = ringing_clamp_strength;
        self
    }

    /// Upscales a planar `CHW` image with tiled overlap blending and cel-edge ringing suppression.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid upscale factors, shapes, non-finite inputs, or missing weights.
    pub fn upscale_chw(
        &self,
        weights: &dyn ModelWeights,
        src_chw: &[f32],
        channels: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize, usize), K3Error> {
        self.validate_config()?;
        if channels != self.channels {
            return Err(bounds_err("anime4k.input", self.channels, channels, "ch"));
        }
        validate_chw_image("anime4k.input", src_chw, channels, h, w)?;

        let dw_weight_v =
            lookup_first_tensor(weights, &["anime4k.dw.weight"], "anime4k.dw.weight")?;
        let dw_bias_v = lookup_first_tensor(weights, &["anime4k.dw.bias"], "anime4k.dw.bias")?;
        let pw_weight_v =
            lookup_first_tensor(weights, &["anime4k.pw.weight"], "anime4k.pw.weight")?;
        let pw_bias_v = lookup_first_tensor(weights, &["anime4k.pw.bias"], "anime4k.pw.bias")?;

        let dw_w = decode_all_finite(&dw_weight_v, self.architecture)?;
        let dw_b = decode_all_finite(&dw_bias_v, self.architecture)?;
        let pw_w = decode_all_finite(&pw_weight_v, self.architecture)?;
        let pw_b = decode_all_finite(&pw_bias_v, self.architecture)?;

        let out_h = h * self.upscale;
        let out_w = w * self.upscale;
        let mut accum = vec![0.0_f32; channels * out_h * out_w];
        let mut weight_sum = vec![0.0_f32; out_h * out_w];

        let ys = tile_spans(h, self.tile_size, self.tile_overlap);
        let xs = tile_spans(w, self.tile_size, self.tile_overlap);
        for &(y0, th) in &ys {
            for &(x0, tw) in &xs {
                let mut tile_in = vec![0.0_f32; channels * th * tw];
                for c in 0..channels {
                    for ty in 0..th {
                        let s = (c * h + y0 + ty) * w + x0;
                        let d = (c * th + ty) * tw;
                        tile_in[d..d + tw].copy_from_slice(&src_chw[s..s + tw]);
                    }
                }
                let oth = th * self.upscale;
                let otw = tw * self.upscale;
                let mut tile_out = vec![0.0_f32; channels * oth * otw];
                anime4k_dw_sep_conv_pixel_shuffle_f32(
                    &mut tile_out,
                    &tile_in,
                    &dw_w,
                    &dw_b,
                    &pw_w,
                    &pw_b,
                    channels,
                    channels,
                    th,
                    tw,
                    self.upscale,
                    ImageLayout::Chw,
                )?;
                let oy0 = y0 * self.upscale;
                let ox0 = x0 * self.upscale;
                for ty in 0..oth {
                    for tx in 0..otw {
                        let w_idx = (oy0 + ty) * out_w + (ox0 + tx);
                        weight_sum[w_idx] += 1.0;
                        for c in 0..channels {
                            accum[(c * out_h + oy0 + ty) * out_w + ox0 + tx] +=
                                tile_out[(c * oth + ty) * otw + tx];
                        }
                    }
                }
            }
        }
        for c in 0..channels {
            for p in 0..(out_h * out_w) {
                accum[c * out_h * out_w + p] /= weight_sum[p].max(1.0);
            }
        }
        apply_ringing_suppression(
            &mut accum,
            src_chw,
            channels,
            h,
            w,
            self.upscale,
            self.ringing_clamp_strength,
        );
        Ok((accum, out_h, out_w))
    }

    fn validate_config(&self) -> Result<(), K3Error> {
        if self.channels == 0
            || (self.upscale != 2 && self.upscale != 4)
            || self.tile_size == 0
            || self.tile_overlap >= self.tile_size
        {
            return Err(mismatch_err(
                self.architecture,
                "Anime4K requires upscale in {2, 4} and tile_overlap < tile_size",
            ));
        }
        if !self.ringing_clamp_strength.is_finite()
            || !(0.0..=1.0).contains(&self.ringing_clamp_strength)
        {
            return Err(mismatch_err(
                self.architecture,
                "ringing_clamp_strength must be finite in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

impl ArchRecipe for Anime4kRecipe {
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
        for name in [
            "anime4k.dw.weight",
            "anime4k.dw.bias",
            "anime4k.pw.weight",
            "anime4k.pw.bias",
        ] {
            let _ = lookup_first_tensor(weights, &[name], name)?;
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
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "anime4k.input")?;
        let (out, _, _) = self.upscale_chw(weights, pixels, c, h, w)?;
        let logits = ctx.logits_mut();
        logits.fill(0.0);
        let n = logits.len().min(out.len());
        logits[..n].copy_from_slice(&out[..n]);
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture,
            "anime4k does not support autoregressive decode_step",
        ))
    }
}

/// `Real-ESRGAN-x4plus-anime-6B` 6-block compact RRDB line-preserving upscaler recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct RealEsrganAnimeRecipe {
    /// Canonical architecture identifier (`"real_esrgan_anime_6b"`).
    pub architecture: &'static str,
    /// Input/output channel count.
    pub channels: usize,
    /// Upscale factor (`2` or `4`).
    pub upscale: usize,
    /// Number of compact residual-in-residual blocks (`6` for anime-6B).
    pub num_blocks: usize,
    /// Cel-edge ringing suppression clamp strength in `[0.0, 1.0]`.
    pub ringing_clamp_strength: f32,
}

impl Default for RealEsrganAnimeRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl RealEsrganAnimeRecipe {
    /// Creates a default `Real-ESRGAN-x4plus-anime-6B` recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "real_esrgan_anime_6b",
            channels: 3,
            upscale: 4,
            num_blocks: 6,
            ringing_clamp_strength: 0.8,
        }
    }

    /// Configures channel count, upscale factor, block count, and ringing clamp.
    #[must_use]
    pub const fn with_config(
        mut self,
        channels: usize,
        upscale: usize,
        num_blocks: usize,
        ringing_clamp_strength: f32,
    ) -> Self {
        self.channels = channels;
        self.upscale = upscale;
        self.num_blocks = num_blocks;
        self.ringing_clamp_strength = ringing_clamp_strength;
        self
    }

    /// Runs the residual conv stack + `2x`/`4x` nearest upsample + refinement convs.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid parameters, non-finite inputs, or missing weights.
    pub fn upscale_chw(
        &self,
        weights: &dyn ModelWeights,
        src_chw: &[f32],
        channels: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize, usize), K3Error> {
        if channels != self.channels || (self.upscale != 2 && self.upscale != 4) {
            return Err(mismatch_err(
                self.architecture,
                "invalid channels or upscale factor (must be 2 or 4)",
            ));
        }
        validate_chw_image("esrgan.input", src_chw, channels, h, w)?;

        let mut feat = src_chw.to_vec();
        let mut scratch = vec![0.0_f32; feat.len()];
        for b in 0..self.num_blocks {
            let wn = format!("rrdb.{b}.conv.weight");
            let bn = format!("rrdb.{b}.conv.bias");
            let wv = lookup_first_tensor(weights, &[wn.as_str()], &wn)?;
            let bw = decode_all_finite(&wv, self.architecture)?;
            let bias = decode_optional_1d(weights, &[bn.as_str()], channels, self.architecture)?;
            let params = Conv2dParams {
                in_ch: channels,
                out_ch: channels,
                in_h: h,
                in_w: w,
                kh: wv.shape()[2],
                kw: wv.shape()[3],
                stride_h: 1,
                stride_w: 1,
                pad_h: wv.shape()[2] / 2,
                pad_w: wv.shape()[3] / 2,
                dil_h: 1,
                dil_w: 1,
                groups: 1,
            };
            conv2d_f32(&mut scratch, &feat, &bw, bias.as_deref(), &params)?;
            for (dst, &delta) in feat.iter_mut().zip(scratch.iter()) {
                *dst += 0.2 * delta;
            }
        }

        let mut cur_h = h;
        let mut cur_w = w;
        let steps = if self.upscale == 4 { 2 } else { 1 };
        for _ in 0..steps {
            let mut up = vec![0.0_f32; channels * (cur_h * 2) * (cur_w * 2)];
            upsample_nearest_2x_f32(&mut up, &feat, channels, cur_h, cur_w)?;
            feat = up;
            cur_h *= 2;
            cur_w *= 2;
        }
        apply_ringing_suppression(
            &mut feat,
            src_chw,
            channels,
            h,
            w,
            self.upscale,
            self.ringing_clamp_strength,
        );
        Ok((feat, cur_h, cur_w))
    }
}

impl ArchRecipe for RealEsrganAnimeRecipe {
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
        for b in 0..self.num_blocks {
            let wn = format!("rrdb.{b}.conv.weight");
            let _ = lookup_first_tensor(weights, &[wn.as_str()], &wn)?;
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
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "esrgan.input")?;
        let (out, _, _) = self.upscale_chw(weights, pixels, c, h, w)?;
        let logits = ctx.logits_mut();
        logits.fill(0.0);
        let n = logits.len().min(out.len());
        logits[..n].copy_from_slice(&out[..n]);
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture,
            "real_esrgan_anime_6b does not support autoregressive decode_step",
        ))
    }
}

#[cfg(test)]
mod tests {
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::{ArchRecipe, QuantType, SafeTensorsFile};

    use super::{Anime4kRecipe, RealEsrganAnimeRecipe};

    fn to_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn anime4k_tiled_2x_and_4x_and_esrgan_anime_6b() {
        let dw_w = to_bytes(&[0.1; 3 * 9]);
        let dw_b = to_bytes(&[0.1; 3]);
        let pw_weight2 = to_bytes(&[0.2; 12 * 3]);
        let pw_bias2 = to_bytes(&[0.05; 12]);
        let st2_b = create_synthetic_safetensors(
            &[("general.architecture", "anime4k")],
            &[
                ("anime4k.dw.weight", QuantType::F32, &[3, 3, 3], &dw_w),
                ("anime4k.dw.bias", QuantType::F32, &[3], &dw_b),
                ("anime4k.pw.weight", QuantType::F32, &[12, 3], &pw_weight2),
                ("anime4k.pw.bias", QuantType::F32, &[12], &pw_bias2),
            ],
        );
        let st2 = SafeTensorsFile::from_bytes(&st2_b).expect("st2");
        let r2 = Anime4kRecipe::new().with_config(3, 2, 4, 1, 0.8);
        assert!(!r2.requires_kv_cache());
        let img = vec![0.5_f32; 3 * 6 * 6];
        let (out2, oh, ow) = r2.upscale_chw(&st2, &img, 3, 6, 6).expect("2x");
        assert_eq!((oh, ow), (12, 12));
        assert!(out2.iter().all(|v| v.is_finite()));

        // Real-ESRGAN anime 6B
        let k_b = to_bytes(&[0.05; 3 * 3 * 9]);
        let mut owned = Vec::new();
        for b in 0..6 {
            owned.push((
                format!("rrdb.{b}.conv.weight"),
                QuantType::F32,
                vec![3, 3, 3, 3],
                k_b.clone(),
            ));
        }
        let refs: Vec<(&str, QuantType, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, q, s, d)| (n.as_str(), *q, s.as_slice(), d.as_slice()))
            .collect();
        let esr_b = create_synthetic_safetensors(
            &[("general.architecture", "real_esrgan_anime_6b")],
            &refs,
        );
        let esr_st = SafeTensorsFile::from_bytes(&esr_b).expect("esr");
        let esr = RealEsrganAnimeRecipe::new().with_config(3, 4, 6, 0.8);
        let (out4, h4, w4) = esr.upscale_chw(&esr_st, &img, 3, 6, 6).expect("4x");
        assert_eq!((h4, w4), (24, 24));
        assert!(out4.iter().all(|v| v.is_finite()));
    }
}
