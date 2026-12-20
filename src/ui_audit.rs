//! `OmniParser-v2` GUI icon/control grounding, mobile tap-target spacing/crowding checks, and
//! `APCA` perceptual contrast verification emitting [`jero_core::UiAccessibilityFinding`] records.

use jero_core::{
    AccessibilityRuleKind, AccessibilitySeverity, ArchRecipe, ExecutionContext, K3Error,
    ModelMetadata, ModelWeights, QuantType, UiAccessibilityFinding,
};

use crate::kernels::{bounds_err, is_supported_vision_quant, mismatch_err};
use crate::spatial_kernels::validate_chw_image;

/// Interactive GUI control descriptor grounded by `OmniParser-v2`.
#[derive(Debug, Clone, PartialEq)]
pub struct GuiControlElement {
    /// Logical element label (e.g. `"Submit"`, `"Close icon"`).
    pub label: String,
    /// Element bounding box in logical CSS pixels `[x, y, width, height]`.
    pub x: u32,
    /// Top Y coordinate in CSS pixels.
    pub y: u32,
    /// Control width in CSS pixels.
    pub width: u32,
    /// Control height in CSS pixels.
    pub height: u32,
    /// Normalized box `[x1, y1, x2, y2]` in `0.0..=1.0` matching `SpatialBoxOverlay`.
    pub norm_xyxy: [f32; 4],
    /// Optional foreground sRGB color `[r, g, b]` in `0..=255`.
    pub fg_rgb: Option<[u8; 3]>,
    /// Optional background sRGB color `[r, g, b]` in `0..=255`.
    pub bg_rgb: Option<[u8; 3]>,
    /// Indicates whether rendered text is clipped against the control bounds.
    pub text_clipped: bool,
}

/// Computes `APCA` (`SA98G`) perceptual lightness contrast (`Lc`), returning signed polarity
/// (`positive` = dark text on light background, `negative` = light text on dark background).
#[must_use]
pub fn compute_apca_lc(fg_rgb: [u8; 3], bg_rgb: [u8; 3]) -> f32 {
    let srgb_to_y = |rgb: [u8; 3]| -> f64 {
        let lin = |c: u8| -> f64 { (f64::from(c) / 255.0).powf(2.4) };
        0.212_672_9 * lin(rgb[0]) + 0.715_152_2 * lin(rgb[1]) + 0.072_175_0 * lin(rgb[2])
    };
    let soft_clamp = |y: f64| -> f64 {
        if y < 0.022 {
            y + (0.022 - y).powf(1.414)
        } else {
            y
        }
    };
    let y_txt = soft_clamp(srgb_to_y(fg_rgb));
    let y_bg = soft_clamp(srgb_to_y(bg_rgb));
    if (y_bg - y_txt).abs() < 0.0005 {
        return 0.0;
    }
    let lc = if y_bg > y_txt {
        let sapc = (y_bg.powf(0.56) - y_txt.powf(0.57)) * 1.14;
        if sapc < 0.1 {
            0.0
        } else {
            (sapc - 0.027) * 100.0
        }
    } else {
        let sapc = (y_bg.powf(0.65) - y_txt.powf(0.62)) * 1.14;
        if sapc > -0.1 {
            0.0
        } else {
            (sapc + 0.027) * 100.0
        }
    };
    #[expect(clippy::cast_possible_truncation, reason = "APCA Lc in [-108, 106]")]
    {
        lc as f32
    }
}

/// `OmniParser-v2` interactive UI grounding and mobile ergonomics auditor (`"omniparser_v2"`).
#[derive(Debug, Clone, PartialEq)]
pub struct OmniParserV2Recipe {
    /// Canonical architecture identifier (`"omniparser_v2"`).
    pub architecture: &'static str,
    /// Minimum interactive tap-target dimension in logical CSS pixels (`44` px default).
    pub min_tap_target_px: u32,
    /// Minimum spacing gap between neighboring interactive controls (`8` px default).
    pub min_sibling_spacing_px: u32,
    /// Minimum absolute `APCA` contrast `|Lc|` required for readable text (`60.0` default).
    pub min_apca_lc: f32,
}

impl Default for OmniParserV2Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl OmniParserV2Recipe {
    /// Creates a default mobile-friendly `OmniParser-v2` UI accessibility auditor.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "omniparser_v2",
            min_tap_target_px: 44,
            min_sibling_spacing_px: 8,
            min_apca_lc: 60.0,
        }
    }

    /// Audits grounded controls for undersized tap targets, crowded/overlapping siblings, clipped
    /// text, and failing `APCA` perceptual contrast, returning validated
    /// [`UiAccessibilityFinding`] records.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if viewport dims are zero or a control exceeds bounds.
    #[expect(
        clippy::too_many_lines,
        reason = "audits tap-target sizing, clipped labels, APCA contrast, overlaps, and sibling crowding"
    )]
    pub fn audit_controls(
        &self,
        controls: &[GuiControlElement],
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<Vec<UiAccessibilityFinding>, K3Error> {
        if viewport_width == 0 || viewport_height == 0 {
            return Err(bounds_err(
                "omniparser.viewport",
                0,
                0,
                "viewport dimensions must be non-zero",
            ));
        }
        let mut findings = Vec::new();
        for ctrl in controls {
            let x_end = ctrl.x.checked_add(ctrl.width);
            let y_end = ctrl.y.checked_add(ctrl.height);
            if x_end.is_none_or(|e| e > viewport_width) || y_end.is_none_or(|e| e > viewport_height)
            {
                return Err(bounds_err(
                    "omniparser.control",
                    0,
                    0,
                    format!(
                        "control '{}' exceeds viewport {viewport_width}x{viewport_height}",
                        ctrl.label
                    ),
                ));
            }
            if ctrl.width < self.min_tap_target_px || ctrl.height < self.min_tap_target_px {
                let min_dim = ctrl.width.min(ctrl.height);
                #[expect(clippy::cast_precision_loss, reason = "px dims fit in f32")]
                let f = UiAccessibilityFinding {
                    rule_id: "mobile-tap-target-44px".to_owned(),
                    kind: AccessibilityRuleKind::TapTargetSize,
                    severity: AccessibilitySeverity::Error,
                    measured_value: min_dim as f32,
                    required_value: self.min_tap_target_px as f32,
                    x: ctrl.x,
                    y: ctrl.y,
                    width: ctrl.width,
                    height: ctrl.height,
                    viewport_width,
                    viewport_height,
                    message: format!(
                        "Control '{}' tap target {}x{}px is below {}x{}px minimum",
                        ctrl.label,
                        ctrl.width,
                        ctrl.height,
                        self.min_tap_target_px,
                        self.min_tap_target_px
                    ),
                };
                f.validate()?;
                findings.push(f);
            }
            if ctrl.text_clipped {
                let f = UiAccessibilityFinding {
                    rule_id: "clipped-label".to_owned(),
                    kind: AccessibilityRuleKind::Other,
                    severity: AccessibilitySeverity::Warning,
                    measured_value: 1.0,
                    required_value: 0.0,
                    x: ctrl.x,
                    y: ctrl.y,
                    width: ctrl.width,
                    height: ctrl.height,
                    viewport_width,
                    viewport_height,
                    message: format!("Control '{}' label text is clipped", ctrl.label),
                };
                f.validate()?;
                findings.push(f);
            }
            if let (Some(fg), Some(bg)) = (ctrl.fg_rgb, ctrl.bg_rgb) {
                let lc = compute_apca_lc(fg, bg).abs();
                if lc < self.min_apca_lc {
                    let f = UiAccessibilityFinding {
                        rule_id: "apca-lc-contrast".to_owned(),
                        kind: AccessibilityRuleKind::ApcaContrast,
                        severity: AccessibilitySeverity::Error,
                        measured_value: lc,
                        required_value: self.min_apca_lc,
                        x: ctrl.x,
                        y: ctrl.y,
                        width: ctrl.width,
                        height: ctrl.height,
                        viewport_width,
                        viewport_height,
                        message: format!(
                            "Control '{}' APCA |Lc|={lc:.1} below required {:.1}",
                            ctrl.label, self.min_apca_lc
                        ),
                    };
                    f.validate()?;
                    findings.push(f);
                }
            }
        }

        // Pairwise overlap and mobile tap-target crowding check.
        for i in 0..controls.len() {
            for j in (i + 1)..controls.len() {
                let a = &controls[i];
                let b = &controls[j];
                let dx = rect_axis_gap(a.x, a.x + a.width, b.x, b.x + b.width);
                let dy = rect_axis_gap(a.y, a.y + a.height, b.y, b.y + b.height);
                if dx == 0 && dy == 0 {
                    let f = UiAccessibilityFinding {
                        rule_id: "overlapping-controls".to_owned(),
                        kind: AccessibilityRuleKind::TapTargetSize,
                        severity: AccessibilitySeverity::Error,
                        measured_value: 0.0,
                        required_value: 1.0,
                        x: a.x,
                        y: a.y,
                        width: a.width,
                        height: a.height,
                        viewport_width,
                        viewport_height,
                        message: format!(
                            "Interactive controls '{}' and '{}' overlap",
                            a.label, b.label
                        ),
                    };
                    f.validate()?;
                    findings.push(f);
                } else {
                    let gap = dx.max(dy);
                    if gap < self.min_sibling_spacing_px {
                        #[expect(clippy::cast_precision_loss, reason = "px gap fits in f32")]
                        let f = UiAccessibilityFinding {
                            rule_id: "tap-target-crowding".to_owned(),
                            kind: AccessibilityRuleKind::TapTargetSize,
                            severity: AccessibilitySeverity::Warning,
                            measured_value: gap as f32,
                            required_value: self.min_sibling_spacing_px as f32,
                            x: a.x,
                            y: a.y,
                            width: a.width,
                            height: a.height,
                            viewport_width,
                            viewport_height,
                            message: format!(
                                "Controls '{}' and '{}' spaced {gap}px apart (< {}px)",
                                a.label, b.label, self.min_sibling_spacing_px
                            ),
                        };
                        f.validate()?;
                        findings.push(f);
                    }
                }
            }
        }
        Ok(findings)
    }

    /// Normalizes pixel bounds into `[x1, y1, x2, y2]` in `0.0..=1.0`.
    #[must_use]
    pub fn normalize_bounds(
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        viewport_width: u32,
        viewport_height: u32,
    ) -> [f32; 4] {
        #[expect(clippy::cast_precision_loss, reason = "viewport dims fit in f32")]
        let (vw, vh) = (viewport_width.max(1) as f32, viewport_height.max(1) as f32);
        #[expect(clippy::cast_precision_loss, reason = "coords fit in f32")]
        [
            (x as f32 / vw).clamp(0.0, 1.0),
            (y as f32 / vh).clamp(0.0, 1.0),
            (x.saturating_add(width) as f32 / vw).clamp(0.0, 1.0),
            (y.saturating_add(height) as f32 / vh).clamp(0.0, 1.0),
        ]
    }
}

const fn rect_axis_gap(a0: u32, a1: u32, b0: u32, b1: u32) -> u32 {
    if a1 <= b0 {
        b0 - a1
    } else {
        a0.saturating_sub(b1)
    }
}

impl ArchRecipe for OmniParserV2Recipe {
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
        let (pixels, c, h, w) = crate::spatial_kernels::ctx_vision_input(ctx, "omniparser.input")?;
        validate_chw_image("omniparser.input", pixels, c, h, w)?;
        ctx.logits_mut().fill(0.0);
        Ok(())
    }

    fn validate_model(
        &self,
        _metadata: &ModelMetadata,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture,
            "omniparser_v2 does not support autoregressive decode_step",
        ))
    }
}

#[cfg(test)]
mod tests {
    use jero_core::AccessibilityRuleKind;

    use super::{GuiControlElement, OmniParserV2Recipe, compute_apca_lc};

    #[test]
    fn apca_contrast_and_mobile_tap_target_audit() {
        let high = compute_apca_lc([0, 0, 0], [255, 255, 255]);
        let low = compute_apca_lc([180, 180, 180], [200, 200, 200]);
        assert!(high > 90.0);
        assert!(low.abs() < 20.0);

        let auditor = OmniParserV2Recipe::new();
        let controls = vec![
            GuiControlElement {
                label: "TinyBtn".to_owned(),
                x: 10,
                y: 10,
                width: 24,
                height: 24,
                norm_xyxy: OmniParserV2Recipe::normalize_bounds(10, 10, 24, 24, 390, 844),
                fg_rgb: Some([180, 180, 180]),
                bg_rgb: Some([200, 200, 200]),
                text_clipped: true,
            },
            GuiControlElement {
                label: "CrowdedNeighbor".to_owned(),
                x: 36,
                y: 10,
                width: 48,
                height: 48,
                norm_xyxy: OmniParserV2Recipe::normalize_bounds(36, 10, 48, 48, 390, 844),
                fg_rgb: Some([0, 0, 0]),
                bg_rgb: Some([255, 255, 255]),
                text_clipped: false,
            },
        ];
        let findings = auditor.audit_controls(&controls, 390, 844).expect("audit");
        assert!(
            findings
                .iter()
                .any(|f| f.kind == AccessibilityRuleKind::TapTargetSize)
        );
        assert!(
            findings
                .iter()
                .any(|f| f.kind == AccessibilityRuleKind::ApcaContrast)
        );
        assert!(findings.iter().any(|f| f.rule_id == "clipped-label"));
        assert!(findings.iter().any(|f| f.rule_id == "tap-target-crowding"));
    }
}
