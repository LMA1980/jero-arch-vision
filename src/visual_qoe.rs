//! Perceptual image similarity (`LPIPS`/`DISTS`) and human-preference aesthetic scoring heads
//! (`HPSv2`/`ImageReward`) emitting validated [`jero_core::QoeScorecard`] payloads.

use jero_core::{CalibratedPreferenceScore, K3Error, PerceptualMetricKind, QoeScorecard};

use crate::kernels::validate_finite_slice;
use crate::spatial_kernels::{lpips_channel_l2_distance_f32, sigmoid_f32, validate_chw_image};

/// Default placeholder SHA-256 digest used when caller omits an explicit model artifact digest.
pub const DEFAULT_JUDGE_DIGEST: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

/// Multi-layer perceptual distance judge implementing `LPIPS` and `DISTS` scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct LpipsDistsJudge {
    /// Channel weights applied inside `lpips_channel_l2_distance_f32`.
    pub channel_weights: Vec<f32>,
    /// Numerical stabilization epsilon (`> 0.0`).
    pub eps: f32,
    /// `DISTS` structural vs textural blend weight in `[0.0, 1.0]`.
    pub dists_alpha: f32,
    /// 64-character hex SHA-256 model digest.
    pub model_digest: String,
}

impl LpipsDistsJudge {
    /// Creates a new `LPIPS`/`DISTS` judge with unit channel weights.
    #[must_use]
    pub fn new(channels: usize, model_digest: impl Into<String>) -> Self {
        Self {
            channel_weights: vec![1.0_f32; channels.max(1)],
            eps: 1e-6,
            dists_alpha: 0.5,
            model_digest: model_digest.into(),
        }
    }

    /// Computes `LPIPS` channel-normalized L2 perceptual distance (`0.0` for identical pairs).
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid image dimensions, lengths, or non-finite values.
    pub fn compute_lpips(
        &self,
        reference_chw: &[f32],
        candidate_chw: &[f32],
        channels: usize,
        h: usize,
        w: usize,
    ) -> Result<f32, K3Error> {
        validate_chw_image("lpips.a", reference_chw, channels, h, w)?;
        validate_chw_image("lpips.b", candidate_chw, channels, h, w)?;
        lpips_channel_l2_distance_f32(
            reference_chw,
            candidate_chw,
            &self.channel_weights,
            channels,
            h,
            w,
            self.eps,
        )
    }

    /// Computes `DISTS` structure/texture similarity distance (`0.0` for identical pairs).
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid image dimensions, lengths, or non-finite values.
    pub fn compute_dists(
        &self,
        reference_chw: &[f32],
        candidate_chw: &[f32],
        channels: usize,
        h: usize,
        w: usize,
    ) -> Result<f32, K3Error> {
        validate_chw_image("dists.a", reference_chw, channels, h, w)?;
        validate_chw_image("dists.b", candidate_chw, channels, h, w)?;
        let hw = h * w;
        #[expect(clippy::cast_precision_loss, reason = "hw fits in f64")]
        let inv_hw = 1.0_f64 / hw as f64;
        let c1 = 1e-4_f64;
        let c2 = 9e-4_f64;
        let mut l_sum = 0.0_f64;
        let mut s_sum = 0.0_f64;
        for c in 0..channels {
            let a = &reference_chw[c * hw..(c + 1) * hw];
            let b = &candidate_chw[c * hw..(c + 1) * hw];
            let mean_a = a.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_hw;
            let mean_b = b.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_hw;
            let var_a = a
                .iter()
                .map(|&v| (f64::from(v) - mean_a).powi(2))
                .sum::<f64>()
                * inv_hw;
            let var_b = b
                .iter()
                .map(|&v| (f64::from(v) - mean_b).powi(2))
                .sum::<f64>()
                * inv_hw;
            let cov = a
                .iter()
                .zip(b.iter())
                .map(|(&va, &vb)| (f64::from(va) - mean_a) * (f64::from(vb) - mean_b))
                .sum::<f64>()
                * inv_hw;
            l_sum += (2.0 * mean_a * mean_b + c1) / (mean_a * mean_a + mean_b * mean_b + c1);
            s_sum += (2.0 * cov + c2) / (var_a + var_b + c2);
        }
        #[expect(clippy::cast_precision_loss, reason = "channels fits in f64")]
        let inv_c = 1.0_f64 / channels as f64;
        let alpha = f64::from(self.dists_alpha.clamp(0.0, 1.0));
        let sim = alpha * (l_sum * inv_c) + (1.0 - alpha) * (s_sum * inv_c);
        #[expect(clippy::cast_possible_truncation, reason = "distance in [0, 1] as f32")]
        Ok((1.0 - sim).clamp(0.0, 1.0) as f32)
    }

    /// Evaluates both `LPIPS` and `DISTS` and emits a validated [`QoeScorecard`].
    ///
    /// # Errors
    /// Returns [`K3Error`] if inputs or scorecard validation fail.
    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates pair geometry, subject ID, and gate threshold"
    )]
    pub fn build_scorecard(
        &self,
        subject_id: &str,
        reference_chw: &[f32],
        candidate_chw: &[f32],
        channels: usize,
        h: usize,
        w: usize,
        threshold: f32,
    ) -> Result<QoeScorecard, K3Error> {
        let lpips = self.compute_lpips(reference_chw, candidate_chw, channels, h, w)?;
        let dists = self.compute_dists(reference_chw, candidate_chw, channels, h, w)?;
        let lpips_cal = (1.0 / (1.0 + lpips)).clamp(0.0, 1.0);
        let dists_cal = (1.0 - dists).clamp(0.0, 1.0);
        let scores = vec![
            CalibratedPreferenceScore {
                axis: "lpips_similarity".to_owned(),
                metric: PerceptualMetricKind::Lpips,
                direction: PerceptualMetricKind::Lpips.direction(),
                raw_value: lpips,
                calibrated_score: lpips_cal,
                model_digest: self.model_digest.clone(),
            },
            CalibratedPreferenceScore {
                axis: "dists_structure".to_owned(),
                metric: PerceptualMetricKind::Dists,
                direction: PerceptualMetricKind::Dists.direction(),
                raw_value: dists,
                calibrated_score: dists_cal,
                model_digest: self.model_digest.clone(),
            },
        ];
        let aggregate = f32::midpoint(lpips_cal, dists_cal);
        let card = QoeScorecard {
            subject_id: subject_id.to_owned(),
            scores,
            aggregate_score: aggregate,
            threshold,
            calibration_version: "1.0.0".to_owned(),
            passed: aggregate >= threshold,
        };
        card.validate()?;
        Ok(card)
    }
}

/// Linear CLIP-feature aesthetic preference head for `HPSv2` or `ImageReward`.
#[derive(Debug, Clone, PartialEq)]
pub struct PreferenceRewardHead {
    /// Metric kind (`HpsV2` or `ImageReward`).
    pub metric: PerceptualMetricKind,
    /// Linear weight vector matching embedding dimension.
    pub weights: Vec<f32>,
    /// Scalar bias term.
    pub bias: f32,
    /// 64-character hex SHA-256 model digest.
    pub model_digest: String,
}

impl PreferenceRewardHead {
    /// Constructs an `HPSv2` preference scoring head.
    #[must_use]
    pub fn new_hpsv2(weights: Vec<f32>, bias: f32, model_digest: impl Into<String>) -> Self {
        Self {
            metric: PerceptualMetricKind::HpsV2,
            weights,
            bias,
            model_digest: model_digest.into(),
        }
    }

    /// Constructs an `ImageReward` alignment/preference scoring head.
    #[must_use]
    pub fn new_image_reward(weights: Vec<f32>, bias: f32, model_digest: impl Into<String>) -> Self {
        Self {
            metric: PerceptualMetricKind::ImageReward,
            weights,
            bias,
            model_digest: model_digest.into(),
        }
    }

    /// Scores an image/text joint embedding vector and returns a validated
    /// [`CalibratedPreferenceScore`].
    ///
    /// # Errors
    /// Returns [`K3Error`] on mismatched dimensions, non-finite inputs, or invalid digest.
    pub fn score(
        &self,
        embedding: &[f32],
        axis: &str,
    ) -> Result<CalibratedPreferenceScore, K3Error> {
        validate_finite_slice("reward.weights", &self.weights)?;
        validate_finite_slice("reward.embedding", embedding)?;
        if embedding.len() != self.weights.len() || !self.bias.is_finite() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "reward.embedding".to_owned(),
                offset: 0,
                byte_len: self.weights.len(),
                buffer_len: embedding.len(),
                reason: "embedding width must match reward head weights".to_owned(),
            });
        }
        let raw: f32 = self
            .weights
            .iter()
            .zip(embedding.iter())
            .map(|(&w, &x)| w * x)
            .sum::<f32>()
            + self.bias;
        let cal = sigmoid_f32(raw);
        let entry = CalibratedPreferenceScore {
            axis: axis.to_owned(),
            metric: self.metric,
            direction: self.metric.direction(),
            raw_value: raw,
            calibrated_score: cal,
            model_digest: self.model_digest.clone(),
        };
        entry.validate()?;
        Ok(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_JUDGE_DIGEST, LpipsDistsJudge, PreferenceRewardHead};

    fn box_blur_1px(src: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; src.len()];
        for ch in 0..c {
            for y in 0..h {
                for x in 0..w {
                    let mut acc = 0.0_f32;
                    let mut cnt = 0.0_f32;
                    for dy in -1_isize..=1 {
                        let row_s = isize::try_from(y).unwrap_or(0) + dy;
                        let ny =
                            usize::try_from(row_s.clamp(0, isize::try_from(h - 1).unwrap_or(0)))
                                .unwrap_or(0);
                        for dx in -1_isize..=1 {
                            let col_s = isize::try_from(x).unwrap_or(0) + dx;
                            let nx = usize::try_from(
                                col_s.clamp(0, isize::try_from(w - 1).unwrap_or(0)),
                            )
                            .unwrap_or(0);
                            acc += src[(ch * h + ny) * w + nx];
                            cnt += 1.0;
                        }
                    }
                    out[(ch * h + y) * w + x] = acc / cnt;
                }
            }
        }
        out
    }

    #[test]
    fn lpips_dists_identity_and_blur_monotonicity() {
        let judge = LpipsDistsJudge::new(3, DEFAULT_JUDGE_DIGEST);
        let mut img = vec![0.1_f32; 3 * 6 * 6];
        for (i, slot) in img.iter_mut().enumerate() {
            if (i * 7) % 3 == 0 {
                *slot = 0.9;
            }
        }
        let d0 = judge.compute_lpips(&img, &img, 3, 6, 6).expect("lpips id");
        let dists0 = judge.compute_dists(&img, &img, 3, 6, 6).expect("dists id");
        assert!(d0.abs() < 1e-6);
        assert!(dists0.abs() < 1e-6);

        let blur1 = box_blur_1px(&img, 3, 6, 6);
        let blur2 = box_blur_1px(&blur1, 3, 6, 6);
        let d1 = judge.compute_lpips(&img, &blur1, 3, 6, 6).expect("blur1");
        let d2 = judge.compute_lpips(&img, &blur2, 3, 6, 6).expect("blur2");
        assert!(d1 > d0 && d2 >= d1);

        let card = judge
            .build_scorecard("frame-0", &img, &blur1, 3, 6, 6, 0.5)
            .expect("scorecard");
        card.validate().expect("valid scorecard");

        let hps = PreferenceRewardHead::new_hpsv2(vec![0.5, -0.2, 0.4], 0.1, DEFAULT_JUDGE_DIGEST);
        let ir =
            PreferenceRewardHead::new_image_reward(vec![0.3, 0.1, 0.2], -0.1, DEFAULT_JUDGE_DIGEST);
        let s1 = hps.score(&[0.5, 0.1, 0.8], "aesthetic").expect("hps");
        let s2 = ir.score(&[0.5, 0.1, 0.8], "alignment").expect("ir");
        assert!((0.0..=1.0).contains(&s1.calibrated_score));
        assert!((0.0..=1.0).contains(&s2.calibrated_score));
    }
}
