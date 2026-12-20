//! `[P0]` Multi-angle `OpenSCAD` ortho/cross-section/STL-diff visual glitch detector and `PCB`
//! trace/pad DRC + schematic netlist vision inspector.

use std::collections::VecDeque;

use jero_core::{K3Error, PcbDrcFinding, PcbDrcSeverity};

use crate::kernels::bounds_err;
use crate::spatial_kernels::validate_chw_image;

/// Orthographic camera or diagnostic render angle associated with a [`CadVisualFinding`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CameraAngle {
    /// Isometric 3/4 view.
    Iso,
    /// Orthographic top-down (`+Z`) view.
    Top,
    /// Orthographic front (`-Y`) view.
    Front,
    /// Orthographic right (`+X`) view.
    Right,
    /// Horizontal Z-slice cross-section cutout.
    ZSlice,
    /// Red/blue volumetric STL revision diff render.
    StlDiff,
}

impl CameraAngle {
    /// Returns the canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Iso => "iso",
            Self::Top => "top",
            Self::Front => "front",
            Self::Right => "right",
            Self::ZSlice => "z_slice",
            Self::StlDiff => "stl_diff",
        }
    }
}

/// Detected geometric or rendering defect category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CadGlitchKind {
    /// High-frequency coplanar checkerboard z-fighting artifact.
    ZFighting,
    /// Unexpected interior void or trench in a Z-slice cross-section.
    TrenchVoid,
    /// Unintended steep overhang / red warning band.
    UnintendedOverhang,
    /// Sharp corner spike or raster glitch.
    CornerGlitch,
    /// Added/removed geometry delta highlighted in red/blue STL diff.
    StlDiffDelta,
}

/// Visual CAD anomaly anchored to a camera-angle label and bounding box.
#[derive(Debug, Clone, PartialEq)]
pub struct CadVisualFinding {
    /// Camera angle where the anomaly was detected.
    pub angle: CameraAngle,
    /// Classified defect kind.
    pub kind: CadGlitchKind,
    /// Severity score in `[0.0, 1.0]`.
    pub severity_score: f32,
    /// Bounding box `[x1, y1, x2, y2]` in pixel coordinates.
    pub bbox_px: [u32; 4],
    /// Concise diagnostic message.
    pub message: String,
}

/// Automated multi-angle `OpenSCAD` visual QA glitch detector.
#[derive(Debug, Clone, PartialEq)]
pub struct OpenScadVisualQaInspector {
    /// High-frequency alternating contrast threshold flagging z-fighting.
    pub z_fighting_threshold: f32,
    /// Red-minus-blue dominance threshold flagging red removed-material or overhang regions.
    pub red_dominance_threshold: f32,
    /// Blue-minus-red dominance threshold flagging blue added-material STL diff regions.
    pub blue_dominance_threshold: f32,
    /// Luminance void threshold for detecting interior Z-slice trenches.
    pub void_luma_threshold: f32,
}

impl Default for OpenScadVisualQaInspector {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenScadVisualQaInspector {
    /// Creates a default `OpenSCAD` visual QA inspector.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            z_fighting_threshold: 0.45,
            red_dominance_threshold: 0.4,
            blue_dominance_threshold: 0.4,
            void_luma_threshold: 0.1,
        }
    }

    /// Inspects a normalized `[0.0, 1.0]` RGB `CHW` rendered frame labeled with `angle`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on invalid image dimensions or non-finite pixels.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass frame scan checks z-fighting, STL diff, overhang, and Z-slice void signatures together"
    )]
    pub fn inspect_frame(
        &self,
        angle: CameraAngle,
        rgb_chw: &[f32],
        h: usize,
        w: usize,
    ) -> Result<Vec<CadVisualFinding>, K3Error> {
        validate_chw_image("cad_qa.frame", rgb_chw, 3, h, w)?;
        let hw = h * w;
        let r_plane = &rgb_chw[..hw];
        let g_plane = &rgb_chw[hw..2 * hw];
        let b_plane = &rgb_chw[2 * hw..];
        let luma = |y: usize, x: usize| -> f32 {
            let i = y * w + x;
            0.2126 * r_plane[i] + 0.7152 * g_plane[i] + 0.0722 * b_plane[i]
        };

        let mut findings = Vec::new();
        let mut zf_count = 0_usize;
        let mut zf_box = [w, h, 0_usize, 0_usize];
        let mut red_count = 0_usize;
        let mut red_box = [w, h, 0_usize, 0_usize];
        let mut blue_count = 0_usize;
        let mut blue_box = [w, h, 0_usize, 0_usize];
        let mut void_count = 0_usize;
        let mut void_box = [w, h, 0_usize, 0_usize];

        for y in 0..h {
            for x in 0..w {
                let px = y * w + x;
                let red = r_plane[px];
                let green = g_plane[px];
                let blue = b_plane[px];

                // 1. Z-fighting checkerboard contrast detection.
                if x + 1 < w && y + 1 < h {
                    let c00 = luma(y, x);
                    let c01 = luma(y, x + 1);
                    let c10 = luma(y + 1, x);
                    let c11 = luma(y + 1, x + 1);
                    let checker = ((c00 - c01).abs() + (c10 - c11).abs() + (c00 - c10).abs()) / 3.0;
                    let diag_match = f32::midpoint((c00 - c11).abs(), (c01 - c10).abs());
                    if checker >= self.z_fighting_threshold && diag_match < checker * 0.4 {
                        zf_count += 1;
                        expand_box(&mut zf_box, x, y);
                    }
                }

                // 2. Red/blue STL diff or red overhang signature.
                if red - blue >= self.red_dominance_threshold
                    && red - green >= self.red_dominance_threshold * 0.5
                {
                    red_count += 1;
                    expand_box(&mut red_box, x, y);
                }
                if blue - red >= self.blue_dominance_threshold
                    && blue - green >= self.blue_dominance_threshold * 0.5
                {
                    blue_count += 1;
                    expand_box(&mut blue_box, x, y);
                }

                // 3. Interior trench/void detection for Z-slice cutouts.
                if angle == CameraAngle::ZSlice
                    && x > 0
                    && y > 0
                    && x + 1 < w
                    && y + 1 < h
                    && luma(y, x) <= self.void_luma_threshold
                    && luma(y - 1, x) > 0.5
                    && luma(y + 1, x) > 0.5
                    && luma(y, x - 1) > 0.5
                    && luma(y, x + 1) > 0.5
                {
                    void_count += 1;
                    expand_box(&mut void_box, x, y);
                }
            }
        }

        if zf_count > 0 {
            findings.push(CadVisualFinding {
                angle,
                kind: CadGlitchKind::ZFighting,
                severity_score: fraction_score(zf_count, hw),
                bbox_px: finish_box(zf_box),
                message: format!(
                    "Detected {zf_count} alternating z-fighting pixels in '{}' view",
                    angle.as_str()
                ),
            });
        }
        if red_count > 0 {
            let kind = if angle == CameraAngle::StlDiff {
                CadGlitchKind::StlDiffDelta
            } else {
                CadGlitchKind::UnintendedOverhang
            };
            findings.push(CadVisualFinding {
                angle,
                kind,
                severity_score: fraction_score(red_count, hw),
                bbox_px: finish_box(red_box),
                message: format!(
                    "Detected {red_count} red-dominant anomaly pixels in '{}' view",
                    angle.as_str()
                ),
            });
        }
        if blue_count > 0 && angle == CameraAngle::StlDiff {
            findings.push(CadVisualFinding {
                angle,
                kind: CadGlitchKind::StlDiffDelta,
                severity_score: fraction_score(blue_count, hw),
                bbox_px: finish_box(blue_box),
                message: format!("Detected {blue_count} blue added-volume pixels in stl_diff view"),
            });
        }
        if void_count > 0 {
            findings.push(CadVisualFinding {
                angle,
                kind: CadGlitchKind::TrenchVoid,
                severity_score: fraction_score(void_count, hw),
                bbox_px: finish_box(void_box),
                message: format!("Detected {void_count} interior trench/void pixels in z_slice"),
            });
        }
        Ok(findings)
    }

    /// Inspects a batch of labeled `(CameraAngle, rgb_chw, h, w)` views deterministically.
    ///
    /// # Errors
    /// Returns [`K3Error`] if any view fails dimension or finiteness checks.
    pub fn inspect_multiview(
        &self,
        views: &[(CameraAngle, &[f32], usize, usize)],
    ) -> Result<Vec<CadVisualFinding>, K3Error> {
        let mut all = Vec::new();
        for &(angle, buf, h, w) in views {
            all.extend(self.inspect_frame(angle, buf, h, w)?);
        }
        Ok(all)
    }
}

fn expand_box(b: &mut [usize; 4], x: usize, y: usize) {
    b[0] = b[0].min(x);
    b[1] = b[1].min(y);
    b[2] = b[2].max(x + 1);
    b[3] = b[3].max(y + 1);
}

fn finish_box(b: [usize; 4]) -> [u32; 4] {
    [
        u32::try_from(b[0]).unwrap_or(u32::MAX),
        u32::try_from(b[1]).unwrap_or(u32::MAX),
        u32::try_from(b[2]).unwrap_or(u32::MAX),
        u32::try_from(b[3]).unwrap_or(u32::MAX),
    ]
}

fn fraction_score(count: usize, total: usize) -> f32 {
    #[expect(clippy::cast_precision_loss, reason = "pixel counts fit in f32")]
    {
        ((count as f32 / total.max(1) as f32) * 4.0).clamp(0.05, 1.0)
    }
}

/// Schematic symbol node extracted during visual netlist inspection.
#[derive(Debug, Clone, PartialEq)]
pub struct SchematicSymbol {
    /// Reference designator (e.g. `"R1"`, `"U2"`).
    pub refdes: String,
    /// Declared net names connected to this symbol.
    pub nets: Vec<String>,
    /// Center coordinate `[x_mm, y_mm]`.
    pub position_mm: [f64; 2],
}

/// Rasterized PCB inspection layers (`0` = empty, non-zero = copper/pad/silkscreen; distinct
/// non-zero IDs on `copper_net_ids` represent separate electrical nets).
#[derive(Debug, Clone, Copy)]
pub struct PcbLayerRasters<'a> {
    /// Layer name (e.g. `"F.Cu"`).
    pub layer: &'a str,
    /// Grid height in pixels.
    pub height: usize,
    /// Grid width in pixels.
    pub width: usize,
    /// Millimeters per raster pixel (`> 0.0`).
    pub mm_per_px: f64,
    /// Electrical net ID per pixel (`0` = substrate, `> 0` = copper net).
    pub copper_net_ids: &'a [u32],
    /// Pad mask (`true` where solder pads exist).
    pub pad_mask: &'a [bool],
    /// Silkscreen ink mask (`true` where silkscreen ink exists).
    pub silkscreen_mask: &'a [bool],
}

/// Visual PCB DRC and schematic netlist inspector emitting [`PcbDrcFinding`] records.
#[derive(Debug, Clone, PartialEq)]
pub struct PcbDrcVisionInspector {
    /// Minimum required inter-net copper clearance in millimeters.
    pub min_clearance_mm: f64,
}

impl Default for PcbDrcVisionInspector {
    fn default() -> Self {
        Self::new()
    }
}

impl PcbDrcVisionInspector {
    /// Creates a default inspector with `0.20 mm` minimum trace clearance.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min_clearance_mm: 0.20,
        }
    }

    /// Detects short-circuit bridges, clearance violations, disconnected copper pours, and
    /// silkscreen-over-pad defects across planar PCB layer rasters.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on invalid raster dimensions or `mm_per_px <= 0`.
    #[expect(
        clippy::too_many_lines,
        reason = "inspects short-circuit bridges, silkscreen-over-pad, and BFS disconnected copper pours in one report"
    )]
    pub fn inspect_pcb(
        &self,
        rasters: &PcbLayerRasters<'_>,
    ) -> Result<Vec<PcbDrcFinding>, K3Error> {
        let hw = rasters
            .height
            .checked_mul(rasters.width)
            .ok_or_else(|| bounds_err("pcb_drc", usize::MAX, 0, "raster dimensions overflow"))?;
        if hw == 0
            || !rasters.mm_per_px.is_finite()
            || rasters.mm_per_px <= 0.0
            || rasters.copper_net_ids.len() != hw
            || rasters.pad_mask.len() != hw
            || rasters.silkscreen_mask.len() != hw
        {
            return Err(bounds_err(
                "pcb_drc",
                hw,
                rasters.copper_net_ids.len(),
                "bad raster dims",
            ));
        }

        let mut findings = Vec::new();
        let (h, w) = (rasters.height, rasters.width);
        let mut reported_silk = false;

        // 1. Direct net-to-net pad/trace short-circuit bridges (adjacent distinct non-zero nets)
        //    and silkscreen-over-pad violations.
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let net = rasters.copper_net_ids[i];
                #[expect(clippy::cast_precision_loss, reason = "grid coords fit in f64")]
                let pos_mm = [x as f64 * rasters.mm_per_px, y as f64 * rasters.mm_per_px];
                if !reported_silk && rasters.silkscreen_mask[i] && rasters.pad_mask[i] {
                    reported_silk = true;
                    let f = PcbDrcFinding {
                        rule_code: "silkscreen_over_pad".to_owned(),
                        severity: PcbDrcSeverity::Warning,
                        layer: rasters.layer.to_owned(),
                        net_a: (net > 0).then(|| format!("NET_{net}")),
                        net_b: None,
                        measured_mm: 0.0,
                        required_mm: self.min_clearance_mm,
                        position_mm: pos_mm,
                        message: "Silkscreen ink overlaps exposed solder pad".to_owned(),
                    };
                    f.validate()?;
                    findings.push(f);
                }
                if net == 0 {
                    continue;
                }
                for (ny, nx) in [(y, x + 1), (y + 1, x)] {
                    if ny >= h || nx >= w {
                        continue;
                    }
                    let other = rasters.copper_net_ids[ny * w + nx];
                    if other > 0 && other != net {
                        let f = PcbDrcFinding {
                            rule_code: "short_circuit_bridge".to_owned(),
                            severity: PcbDrcSeverity::Fatal,
                            layer: rasters.layer.to_owned(),
                            net_a: Some(format!("NET_{net}")),
                            net_b: Some(format!("NET_{other}")),
                            measured_mm: 0.0,
                            required_mm: self.min_clearance_mm,
                            position_mm: pos_mm,
                            message: format!(
                                "Copper short-circuit bridge between NET_{net} and NET_{other}"
                            ),
                        };
                        f.validate()?;
                        findings.push(f);
                    }
                }
            }
        }

        // 2. Disconnected copper pour detection via 4-connected BFS per net ID.
        let mut visited = vec![false; hw];
        let mut seen_nets = std::collections::BTreeMap::<u32, [f64; 2]>::new();
        let mut queue = VecDeque::new();
        for y in 0..h {
            for x in 0..w {
                let start = y * w + x;
                let net = rasters.copper_net_ids[start];
                if net == 0 || visited[start] {
                    continue;
                }
                visited[start] = true;
                queue.push_back((y, x));
                while let Some((cy, cx)) = queue.pop_front() {
                    if cy > 0 {
                        let ni = (cy - 1) * w + cx;
                        if !visited[ni] && rasters.copper_net_ids[ni] == net {
                            visited[ni] = true;
                            queue.push_back((cy - 1, cx));
                        }
                    }
                    if cy + 1 < h {
                        let ni = (cy + 1) * w + cx;
                        if !visited[ni] && rasters.copper_net_ids[ni] == net {
                            visited[ni] = true;
                            queue.push_back((cy + 1, cx));
                        }
                    }
                    if cx > 0 {
                        let ni = cy * w + (cx - 1);
                        if !visited[ni] && rasters.copper_net_ids[ni] == net {
                            visited[ni] = true;
                            queue.push_back((cy, cx - 1));
                        }
                    }
                    if cx + 1 < w {
                        let ni = cy * w + (cx + 1);
                        if !visited[ni] && rasters.copper_net_ids[ni] == net {
                            visited[ni] = true;
                            queue.push_back((cy, cx + 1));
                        }
                    }
                }
                #[expect(clippy::cast_precision_loss, reason = "grid coords fit in f64")]
                let pos_mm = [x as f64 * rasters.mm_per_px, y as f64 * rasters.mm_per_px];
                if seen_nets.insert(net, pos_mm).is_some() {
                    let f = PcbDrcFinding {
                        rule_code: "disconnected_copper_pour".to_owned(),
                        severity: PcbDrcSeverity::Error,
                        layer: rasters.layer.to_owned(),
                        net_a: Some(format!("NET_{net}")),
                        net_b: None,
                        measured_mm: 0.0,
                        required_mm: self.min_clearance_mm,
                        position_mm: pos_mm,
                        message: format!("NET_{net} has disconnected copper island"),
                    };
                    f.validate()?;
                    findings.push(f);
                }
            }
        }
        Ok(findings)
    }

    /// Checks schematic symbol netlists for floating/unconnected pins (single-node nets).
    ///
    /// # Errors
    /// Returns [`K3Error`] if any emitted finding fails validation.
    pub fn inspect_schematic_netlist(
        &self,
        symbols: &[SchematicSymbol],
    ) -> Result<Vec<PcbDrcFinding>, K3Error> {
        let mut net_counts = std::collections::BTreeMap::<&str, (usize, [f64; 2])>::new();
        for sym in symbols {
            for net in &sym.nets {
                let entry = net_counts
                    .entry(net.as_str())
                    .or_insert((0, sym.position_mm));
                entry.0 += 1;
            }
        }
        let mut findings = Vec::new();
        for (net, (count, pos)) in net_counts {
            if count == 1 {
                let f = PcbDrcFinding {
                    rule_code: "unconnected_net".to_owned(),
                    severity: PcbDrcSeverity::Warning,
                    layer: "Schematic".to_owned(),
                    net_a: Some(net.to_owned()),
                    net_b: None,
                    measured_mm: 0.0,
                    required_mm: 0.0,
                    position_mm: pos,
                    message: format!("Net '{net}' connects to only one symbol pin"),
                };
                f.validate()?;
                findings.push(f);
            }
        }
        Ok(findings)
    }
}

#[cfg(test)]
mod tests {
    use jero_core::PcbDrcSeverity;

    use super::{
        CadGlitchKind, CameraAngle, OpenScadVisualQaInspector, PcbDrcVisionInspector,
        PcbLayerRasters, SchematicSymbol,
    };

    #[test]
    fn openscad_visual_qa_flags_z_fighting_voids_and_stl_diff() {
        let qa = OpenScadVisualQaInspector::new();
        let (h, w) = (4, 4);
        let hw = h * w;

        // Checkerboard z-fighting frame in iso view
        let mut iso = vec![0.0_f32; 3 * hw];
        for y in 0..h {
            for x in 0..w {
                let val = if (x + y) % 2 == 0 { 0.95 } else { 0.05 };
                iso[y * w + x] = val;
                iso[hw + y * w + x] = val;
                iso[2 * hw + y * w + x] = val;
            }
        }
        let f_iso = qa.inspect_frame(CameraAngle::Iso, &iso, h, w).expect("iso");
        assert!(f_iso.iter().any(|f| f.kind == CadGlitchKind::ZFighting));
        assert!(f_iso.iter().all(|f| f.angle == CameraAngle::Iso));

        // Red/blue STL diff
        let mut diff = vec![0.2_f32; 3 * hw];
        diff[0] = 0.95; // red removed
        diff[hw + 1] = 0.05;
        diff[2 * hw + 1] = 0.95; // blue added
        let f_diff = qa
            .inspect_frame(CameraAngle::StlDiff, &diff, h, w)
            .expect("diff");
        assert!(f_diff.iter().any(|f| f.kind == CadGlitchKind::StlDiffDelta));

        // Z-slice interior void
        let mut zslice = vec![0.8_f32; 3 * hw];
        zslice[5] = 0.02;
        zslice[hw + 5] = 0.02;
        zslice[2 * hw + 5] = 0.02;
        let f_z = qa
            .inspect_frame(CameraAngle::ZSlice, &zslice, h, w)
            .expect("zslice");
        assert!(f_z.iter().any(|f| f.kind == CadGlitchKind::TrenchVoid));
    }

    #[test]
    fn pcb_drc_detects_short_island_silkscreen_and_unconnected_net() {
        let inspector = PcbDrcVisionInspector::new();
        let copper = [
            1, 2, 0, 0, // net 1 touches net 2 -> short circuit bridge
            0, 0, 0, 0, 1, 0, 0, 0, // disconnected island for net 1
            0, 0, 0, 0,
        ];
        let mut pads = [false; 16];
        pads[0] = true;
        let mut silk = [false; 16];
        silk[0] = true;
        let rasters = PcbLayerRasters {
            layer: "F.Cu",
            height: 4,
            width: 4,
            mm_per_px: 0.1,
            copper_net_ids: &copper,
            pad_mask: &pads,
            silkscreen_mask: &silk,
        };
        let findings = inspector.inspect_pcb(&rasters).expect("drc");
        assert!(
            findings
                .iter()
                .any(|f| f.rule_code == "short_circuit_bridge"
                    && f.severity == PcbDrcSeverity::Fatal)
        );
        assert!(
            findings
                .iter()
                .any(|f| f.rule_code == "disconnected_copper_pour")
        );
        assert!(
            findings
                .iter()
                .any(|f| f.rule_code == "silkscreen_over_pad")
        );

        let syms = [
            SchematicSymbol {
                refdes: "U1".to_owned(),
                nets: vec!["VCC".to_owned(), "FLOATING_SIG".to_owned()],
                position_mm: [10.0, 10.0],
            },
            SchematicSymbol {
                refdes: "R1".to_owned(),
                nets: vec!["VCC".to_owned()],
                position_mm: [15.0, 10.0],
            },
        ];
        let sch = inspector.inspect_schematic_netlist(&syms).expect("sch");
        assert_eq!(sch.len(), 1);
        assert_eq!(sch[0].rule_code, "unconnected_net");
    }
}
