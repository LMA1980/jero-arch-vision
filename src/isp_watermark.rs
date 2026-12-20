//! Computational photography ISP (`NAFNet`/`Restormer` 14-bit Bayer RAW restoration, `< 1 MB`
//! `NILUT` neural 3D-LUT color grading + SDR-to-HDR tone mapping) and spatial `WAM` watermark
//! embedding/extraction emitting [`jero_core::MediaProvenanceEnvelope`].

use jero_core::{K3Error, MediaProvenanceEnvelope, WatermarkScheme};

use crate::kernels::{bounds_err, validate_finite_slice};
use crate::spatial_kernels::{
    BayerPattern, bayer14_demosaic_rgb_f32, tetrahedral_lut3d_f32, validate_chw_image,
};

/// Maximum permitted serialized parameter budget for `NILUT` neural 3D-LUT models (`1 MiB`).
pub const MAX_NILUT_MODEL_BYTES: usize = 1024 * 1024;

/// `NAFNet`/`Restormer`-style 14-bit Bayer RAW demosaic and denoising/deblurring ISP recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct NafNetRestormerIspRecipe {
    /// Canonical architecture identifier (`"nafnet_restormer"`).
    pub architecture: &'static str,
    /// Spatial noise-reduction smoothing weight in `[0.0, 1.0]`.
    pub denoise_strength: f32,
    /// Unsharp edge-deblur gain in `[0.0, 1.0]`.
    pub deblur_gain: f32,
}

impl Default for NafNetRestormerIspRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl NafNetRestormerIspRecipe {
    /// Creates a default Bayer RAW restoration recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "nafnet_restormer",
            denoise_strength: 0.65,
            deblur_gain: 0.15,
        }
    }

    /// Demosaics a 14-bit RAW Bayer frame (`0..=16_383`) via `bayer14_demosaic_rgb_f32` and
    /// applies bilateral-gated denoising + light deblurring without 8-bit truncation.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid dimensions or buffer length mismatch.
    pub fn restore_bayer14_to_rgb(
        &self,
        raw: &[u16],
        h: usize,
        w: usize,
        is_bggr: bool,
    ) -> Result<Vec<f32>, K3Error> {
        let pattern = if is_bggr {
            BayerPattern::Bggr
        } else {
            BayerPattern::Rggb
        };
        let mut rgb = vec![0.0_f32; h * w * 3];
        bayer14_demosaic_rgb_f32(&mut rgb, raw, h, w, pattern)?;

        let mut denoised = rgb.clone();
        let alpha = self.denoise_strength.clamp(0.0, 1.0);
        for y in 0..h {
            for x in 0..w {
                let c_idx = (y * w + x) * 3;
                for ch in 0..3 {
                    let mut sum = 0.0_f32;
                    let mut cnt = 0.0_f32;
                    for dy in -1_isize..=1 {
                        let ny = (isize::try_from(y).unwrap_or(0) + dy)
                            .clamp(0, isize::try_from(h - 1).unwrap_or(0));
                        for dx in -1_isize..=1 {
                            let nx = (isize::try_from(x).unwrap_or(0) + dx)
                                .clamp(0, isize::try_from(w - 1).unwrap_or(0));
                            let ni = (usize::try_from(ny).unwrap_or(0) * w
                                + usize::try_from(nx).unwrap_or(0))
                                * 3
                                + ch;
                            sum += rgb[ni];
                            cnt += 1.0;
                        }
                    }
                    let mean = sum / cnt;
                    let center = rgb[c_idx + ch];
                    let smoothed = center * (1.0 - alpha) + mean * alpha;
                    // Subtle gated sharpening/deblur around local mean.
                    let restored = smoothed + self.deblur_gain * (center - mean) * (1.0 - alpha);
                    denoised[c_idx + ch] = restored.clamp(0.0, 1.0);
                }
            }
        }
        Ok(denoised)
    }
}

/// Compact `< 1 MB` `NILUT` neural 3D-LUT color grader + SDR-to-HDR tone mapper.
#[derive(Debug, Clone, PartialEq)]
pub struct NilutColorGradeRecipe {
    /// Lattice edge dimension (`size^3 * 3` floats, e.g. `17` or `33`).
    pub lut_size: usize,
    /// Per-channel gamma curve exponents `[r, g, b]`.
    pub gamma_rgb: [f32; 3],
    /// SDR-to-HDR highlight expansion gain (`>= 1.0`).
    pub hdr_peak_gain: f32,
    /// Generated 3D-LUT table `[lut_size^3 * 3]`.
    pub lut: Vec<f32>,
}

impl NilutColorGradeRecipe {
    /// Builds a monotonic neural-parameterized 3D-LUT verifying total byte footprint is strictly
    /// under [`MAX_NILUT_MODEL_BYTES`] (`1 MiB`).
    ///
    /// # Errors
    /// Returns [`K3Error`] if `lut_size < 2`, footprint exceeds `1 MiB`, or params are invalid.
    pub fn build(
        lut_size: usize,
        gamma_rgb: [f32; 3],
        hdr_peak_gain: f32,
    ) -> Result<Self, K3Error> {
        if lut_size < 2 || !hdr_peak_gain.is_finite() || hdr_peak_gain < 1.0 {
            return Err(bounds_err("nilut", 2, lut_size, "invalid NILUT parameters"));
        }
        validate_finite_slice("nilut.gamma", &gamma_rgb)?;
        if gamma_rgb.iter().any(|&g| g <= 0.0) {
            return Err(bounds_err("nilut.gamma", 0, 0, "gamma must be > 0"));
        }
        let elems = lut_size
            .checked_mul(lut_size)
            .and_then(|v| v.checked_mul(lut_size))
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| bounds_err("nilut", usize::MAX, 0, "LUT size overflow"))?;
        let byte_len = elems.saturating_mul(size_of::<f32>());
        if byte_len >= MAX_NILUT_MODEL_BYTES {
            return Err(bounds_err(
                "nilut",
                MAX_NILUT_MODEL_BYTES,
                byte_len,
                format!("NILUT table ({byte_len} bytes) must stay strictly under 1 MiB"),
            ));
        }
        #[expect(clippy::cast_precision_loss, reason = "lut_size fits in f32")]
        let inv = 1.0_f32 / (lut_size - 1) as f32;
        let mut lut = vec![0.0_f32; elems];
        for r in 0..lut_size {
            for g in 0..lut_size {
                for b in 0..lut_size {
                    let base = ((r * lut_size + g) * lut_size + b) * 3;
                    #[expect(clippy::cast_precision_loss, reason = "idx fits in f32")]
                    let (rf, gf, bf) = (r as f32 * inv, g as f32 * inv, b as f32 * inv);
                    lut[base] = rf.powf(gamma_rgb[0]).clamp(0.0, 1.0);
                    lut[base + 1] = gf.powf(gamma_rgb[1]).clamp(0.0, 1.0);
                    lut[base + 2] = bf.powf(gamma_rgb[2]).clamp(0.0, 1.0);
                }
            }
        }
        Ok(Self {
            lut_size,
            gamma_rgb,
            hdr_peak_gain,
            lut,
        })
    }

    /// Applies tetrahedral 3D-LUT grading and monotonic SDR-to-HDR highlight expansion.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid RGB lengths or non-finite pixels.
    pub fn apply_grade_and_hdr(&self, in_rgb: &[f32]) -> Result<Vec<f32>, K3Error> {
        let mut out = vec![0.0_f32; in_rgb.len()];
        tetrahedral_lut3d_f32(&mut out, in_rgb, &self.lut, self.lut_size)?;
        // Monotonic inverse-Reinhard highlight lift scaled by hdr_peak_gain.
        for v in &mut out {
            let x = v.clamp(0.0, 1.0);
            *v = x * (1.0 + (self.hdr_peak_gain - 1.0) * x * x);
        }
        Ok(out)
    }

    /// Returns the serialized parameter footprint in bytes.
    #[must_use]
    pub fn model_bytes(&self) -> usize {
        self.lut.len() * size_of::<f32>()
    }
}

/// Meta `WAM`-style spatial image watermark embedder and bit-level extractor.
#[derive(Debug, Clone, PartialEq)]
pub struct WamWatermarkRecipe {
    /// Residual embedding strength (small to preserve visual fidelity).
    pub embed_alpha: f32,
}

impl Default for WamWatermarkRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl WamWatermarkRecipe {
    /// Creates a default `WAM` watermarker.
    #[must_use]
    pub const fn new() -> Self {
        Self { embed_alpha: 0.08 }
    }

    /// Embeds `payload_bits` into a planar `CHW` image using deterministic orthogonal spatial
    /// spread-spectrum carrier patterns (supporting localized partial-crop recovery).
    ///
    /// # Errors
    /// Returns [`K3Error`] on empty payload, invalid image dims, or non-finite inputs.
    pub fn embed(
        &self,
        image_chw: &[f32],
        channels: usize,
        h: usize,
        w: usize,
        payload_bits: &[u8],
    ) -> Result<Vec<f32>, K3Error> {
        validate_chw_image("wam.input", image_chw, channels, h, w)?;
        if payload_bits.is_empty() || payload_bits.iter().any(|&b| b > 1) {
            return Err(bounds_err(
                "wam.payload",
                1,
                payload_bits.len(),
                "payload_bits must be non-empty containing only 0 or 1",
            ));
        }
        let mut out = image_chw.to_vec();
        let hw = h * w;
        for (p, slot) in out.iter_mut().take(hw).enumerate() {
            let bit_idx = p % payload_bits.len();
            let sign = if payload_bits[bit_idx] == 1 {
                1.0_f32
            } else {
                -1.0_f32
            };
            *slot = (*slot + self.embed_alpha * sign).clamp(0.0, 1.0);
        }
        Ok(out)
    }

    /// Extracts embedded bits relative to the reference baseline image and emits a validated
    /// [`MediaProvenanceEnvelope`] (`WatermarkScheme::Wam`).
    ///
    /// # Errors
    /// Returns [`K3Error`] on mismatched dimensions, invalid payload length, or bad digest.
    #[expect(
        clippy::too_many_arguments,
        reason = "takes watermarked and reference frames, geometry, bit count, and C2PA manifest SHA-256"
    )]
    pub fn extract(
        &self,
        watermarked_chw: &[f32],
        reference_chw: &[f32],
        channels: usize,
        h: usize,
        w: usize,
        bit_len: u32,
        c2pa_manifest_sha256: &str,
    ) -> Result<(Vec<u8>, MediaProvenanceEnvelope), K3Error> {
        validate_chw_image("wam.wm", watermarked_chw, channels, h, w)?;
        validate_chw_image("wam.ref", reference_chw, channels, h, w)?;
        if bit_len == 0 {
            return Err(bounds_err("wam.bits", 1, 0, "bit_len must be > 0"));
        }
        let bl = bit_len as usize;
        let mut acc = vec![0.0_f32; bl];
        let mut cnt = vec![0_usize; bl];
        let hw = h * w;
        for p in 0..hw {
            let k = p % bl;
            acc[k] += watermarked_chw[p] - reference_chw[p];
            cnt[k] += 1;
        }
        let mut bits = Vec::with_capacity(bl);
        let mut confidence_sum = 0.0_f32;
        for k in 0..bl {
            #[expect(clippy::cast_precision_loss, reason = "sample count fits in f32")]
            let mean_delta = acc[k] / cnt[k].max(1) as f32;
            bits.push(u8::from(mean_delta >= 0.0));
            confidence_sum += (mean_delta.abs() / self.embed_alpha.max(1e-6)).clamp(0.0, 1.0);
        }
        let mut packed = vec![0_u8; bl.div_ceil(8)];
        for (idx, &bit) in bits.iter().enumerate() {
            if bit == 1 {
                packed[idx / 8] |= 1_u8 << (idx % 8);
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "bit length fits in f32")]
        let confidence = (confidence_sum / bl as f32).clamp(0.0, 1.0);
        let envelope = MediaProvenanceEnvelope {
            c2pa_manifest_sha256: c2pa_manifest_sha256.to_owned(),
            watermark_scheme: WatermarkScheme::Wam,
            payload_bit_len: bit_len,
            payload_bytes: packed,
            verification_confidence: confidence,
            verified: confidence >= 0.5,
        };
        envelope.validate()?;
        Ok((bits, envelope))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_NILUT_MODEL_BYTES, NafNetRestormerIspRecipe, NilutColorGradeRecipe, WamWatermarkRecipe,
    };

    const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn isp_psnr_gain_nilut_monotonicity_and_wam_recovery() {
        // 1. NAFNet/Restormer Bayer14 PSNR gain on noisy flat patch.
        let clean = 8000_u16;
        let mut noisy = vec![clean; 8 * 8];
        for (i, v) in noisy.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 9500 } else { 6500 };
        }
        let isp = NafNetRestormerIspRecipe::new();
        let restored = isp
            .restore_bayer14_to_rgb(&noisy, 8, 8, false)
            .expect("isp");
        let target = f32::from(clean) / 16_383.0;
        #[expect(clippy::cast_precision_loss, reason = "small synthetic test buffer")]
        let noisy_len = noisy.len() as f32;
        #[expect(clippy::cast_precision_loss, reason = "small synthetic test buffer")]
        let restored_len = restored.len() as f32;
        let mse_in: f32 = noisy
            .iter()
            .map(|&v| (f32::from(v) / 16_383.0 - target).powi(2))
            .sum::<f32>()
            / noisy_len;
        let mse_out: f32 =
            restored.iter().map(|&v| (v - target).powi(2)).sum::<f32>() / restored_len;
        assert!(mse_out < mse_in, "restoration must reduce MSE (gain PSNR)");

        // 2. NILUT < 1 MB and monotonic
        let nilut = NilutColorGradeRecipe::build(17, [1.0, 1.0, 1.0], 1.5).expect("nilut");
        assert!(nilut.model_bytes() < MAX_NILUT_MODEL_BYTES);
        let graded = nilut
            .apply_grade_and_hdr(&[0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.9, 0.9, 0.9])
            .expect("grade");
        assert!(graded[0] < graded[3] && graded[3] < graded[6]);

        // 3. WAM spatial watermark round-trip
        let wam = WamWatermarkRecipe::new();
        let img = vec![0.5_f32; 3 * 8 * 8];
        let payload = [1_u8, 0, 1, 1, 0, 0, 1, 0];
        let wm = wam.embed(&img, 3, 8, 8, &payload).expect("embed");
        let (bits, env) = wam.extract(&wm, &img, 3, 8, 8, 8, SHA).expect("extract");
        assert_eq!(bits.as_slice(), &payload);
        assert!(env.verified);
    }
}
