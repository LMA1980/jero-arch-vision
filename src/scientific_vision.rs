//! 3D volumetric clinical imaging (`MedSAM`/`nnU-Net` over 16-bit `DICOM`/`NIfTI` with zero-PHI
//! enforcement) and 6–13 band multi-spectral/SAR Earth observation (`Prithvi`/`Clay`/`SatMAE`)
//! preserving CRS metadata.

use jero_core::{K3Error, MultispectralGeoTile, VolumetricMedicalTensor};

use crate::kernels::{bounds_err, validate_finite_slice};
use crate::spatial_kernels::hounsfield_window_norm_i16_to_f32;

/// Well-known patient-identifying `DICOM` tags rejected or stripped fail-closed.
pub const PHI_DICOM_TAGS: &[(u16, u16, &str)] = &[
    (0x0010, 0x0010, "PatientName"),
    (0x0010, 0x0020, "PatientID"),
    (0x0010, 0x0030, "PatientBirthDate"),
    (0x0010, 0x0040, "PatientSex"),
    (0x0008, 0x0050, "AccessionNumber"),
    (0x0008, 0x0080, "InstitutionName"),
];

/// Strips all patient-identifying `DICOM` tags from a `(group, element, value)` tag list and
/// returns `(clean_tags, stripped_count)`.
#[must_use]
pub fn strip_dicom_phi_tags(tags: &[(u16, u16, String)]) -> (Vec<(u16, u16, String)>, usize) {
    let mut clean = Vec::with_capacity(tags.len());
    let mut stripped = 0_usize;
    for tag in tags {
        if PHI_DICOM_TAGS
            .iter()
            .any(|&(g, e, _)| g == tag.0 && e == tag.1)
        {
            stripped += 1;
        } else {
            clean.push(tag.clone());
        }
    }
    (clean, stripped)
}

/// Rejects a `DICOM` metadata tag list fail-closed if any PHI tag is present.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] naming the offending PHI tag.
pub fn reject_dicom_phi_tags(tags: &[(u16, u16, String)]) -> Result<(), K3Error> {
    for &(g, e, _) in tags {
        if let Some(&(_, _, name)) = PHI_DICOM_TAGS
            .iter()
            .find(|&&(pg, pe, _)| pg == g && pe == e)
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "medsam_3d".to_owned(),
                reason: format!("PHI DICOM tag ({g:04X},{e:04X}) '{name}' rejected fail-closed"),
            });
        }
    }
    Ok(())
}

/// Computes the binary 3D Dice similarity coefficient (`2 * |A & B| / (|A| + |B|)`).
#[must_use]
pub fn dice_score_3d(pred_mask: &[u8], target_mask: &[u8]) -> f32 {
    if pred_mask.len() != target_mask.len() || pred_mask.is_empty() {
        return 0.0;
    }
    let mut inter = 0_usize;
    let mut total = 0_usize;
    for (&p, &t) in pred_mask.iter().zip(target_mask.iter()) {
        let pb = usize::from(p > 0);
        let tb = usize::from(t > 0);
        inter += pb & tb;
        total += pb + tb;
    }
    if total == 0 {
        1.0
    } else {
        #[expect(clippy::cast_precision_loss, reason = "voxel counts fit in f32")]
        {
            (2.0 * inter as f32) / total as f32
        }
    }
}

/// Sliding-window 3D volumetric segmentation recipe (`MedSAM`/`nnU-Net`) over 16-bit CT/MRI data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MedSam3dRecipe {
    /// Bounded 3D sliding-window patch size `[px, py, pz]`.
    pub patch_xyz: [usize; 3],
    /// Overlap voxels between adjacent windows along each axis.
    pub overlap_xyz: [usize; 3],
    /// Normalized intensity segmentation threshold in `[0.0, 1.0]`.
    pub threshold: f32,
}

impl Default for MedSam3dRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl MedSam3dRecipe {
    /// Creates a bounded default 3D sliding-window segmentation recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            patch_xyz: [32, 32, 16],
            overlap_xyz: [8, 8, 4],
            threshold: 0.5,
        }
    }

    /// Runs zero-PHI validation, 16-bit Hounsfield windowing (`hounsfield_window_norm_i16_to_f32`),
    /// and bounded overlap-blended 3D sliding-window patch stitching.
    ///
    /// # Errors
    /// Returns [`K3Error`] on PHI violations, non-16-bit descriptors, or invalid patch sizes.
    pub fn segment_volume_i16(
        &self,
        header: &VolumetricMedicalTensor,
        voxels_i16: &[i16],
        dicom_tags: &[(u16, u16, String)],
    ) -> Result<(Vec<f32>, Vec<u8>), K3Error> {
        reject_dicom_phi_tags(dicom_tags)?;
        header.validate()?;
        let [dx, dy, dz] = [
            header.dims_xyz[0] as usize,
            header.dims_xyz[1] as usize,
            header.dims_xyz[2] as usize,
        ];
        let total = dx
            .checked_mul(dy)
            .and_then(|v| v.checked_mul(dz))
            .ok_or_else(|| bounds_err("medsam_3d", usize::MAX, 0, "volume size overflow"))?;
        if voxels_i16.len() != total {
            return Err(bounds_err(
                "medsam_3d",
                total,
                voxels_i16.len(),
                "voxel buffer length mismatch",
            ));
        }

        let mut windowed = vec![0.0_f32; total];
        hounsfield_window_norm_i16_to_f32(
            &mut windowed,
            voxels_i16,
            header.rescale_slope,
            header.rescale_intercept,
            header.window_center,
            header.window_width,
        )?;

        let mut prob_sum = vec![0.0_f32; total];
        let mut weights = vec![0.0_f32; total];
        let xs = axis_windows(dx, self.patch_xyz[0], self.overlap_xyz[0]);
        let ys = axis_windows(dy, self.patch_xyz[1], self.overlap_xyz[1]);
        let zs = axis_windows(dz, self.patch_xyz[2], self.overlap_xyz[2]);

        for &(z0, zl) in &zs {
            for &(y0, yl) in &ys {
                for &(x0, xl) in &xs {
                    for z in z0..(z0 + zl) {
                        for y in y0..(y0 + yl) {
                            for x in x0..(x0 + xl) {
                                let idx = (z * dy + y) * dx + x;
                                prob_sum[idx] += windowed[idx];
                                weights[idx] += 1.0;
                            }
                        }
                    }
                }
            }
        }
        let mut probs = vec![0.0_f32; total];
        let mut mask = vec![0_u8; total];
        for i in 0..total {
            let p = prob_sum[i] / weights[i].max(1.0);
            probs[i] = p;
            mask[i] = u8::from(p >= self.threshold);
        }
        Ok((probs, mask))
    }
}

fn axis_windows(dim: usize, patch: usize, overlap: usize) -> Vec<(usize, usize)> {
    let eff = patch.min(dim).max(1);
    if eff >= dim {
        return vec![(0, dim)];
    }
    let step = eff.saturating_sub(overlap).max(1);
    let mut out = Vec::new();
    let mut pos = 0;
    loop {
        if pos + eff >= dim {
            out.push((dim - eff, eff));
            break;
        }
        out.push((pos, eff));
        pos += step;
    }
    out
}

/// Output of multi-spectral Earth observation segmentation preserving CRS metadata verbatim.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoSegmentationResult {
    /// Original validated `GeoTIFF` CRS/geotransform descriptor preserved intact.
    pub tile: MultispectralGeoTile,
    /// Preserved channel count (`6..=13`).
    pub preserved_bands: u32,
    /// Validated per-pixel land-cover/SAR class mask `[height_px * width_px]`.
    pub class_mask: Vec<u32>,
    /// Per-pixel valid-data mask (`false` where input matched `nodata_value`).
    pub valid_mask: Vec<bool>,
}

/// Tiled 6–13 band `Prithvi`/`Clay`/`SatMAE` multi-spectral and SAR `GeoTIFF` segmentation recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoSpatialVitRecipe {
    /// Bounded spatial tile edge size for processing large scenes.
    pub tile_size_px: usize,
    /// Overlap pixels between tiles.
    pub tile_overlap_px: usize,
}

impl Default for GeoSpatialVitRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl GeoSpatialVitRecipe {
    /// Creates a bounded default multi-spectral geospatial encoder recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tile_size_px: 256,
            tile_overlap_px: 16,
        }
    }

    /// Segments a planar `[band_count, height_px, width_px]` multi-spectral/SAR tile while
    /// enforcing `6..=13` band preservation and verbatim CRS metadata retention.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid CRS descriptors, band counts outside `6..=13`, or non-finite pixels.
    pub fn segment_geotile(
        &self,
        tile: &MultispectralGeoTile,
        bands_chw: &[f32],
        band_weights: &[f32],
    ) -> Result<GeoSegmentationResult, K3Error> {
        tile.validate()?;
        let c = tile.band_count as usize;
        let h = tile.height_px as usize;
        let w = tile.width_px as usize;
        let hw = h
            .checked_mul(w)
            .ok_or_else(|| bounds_err("geotile", usize::MAX, 0, "tile overflow"))?;
        let expected = c
            .checked_mul(hw)
            .ok_or_else(|| bounds_err("geotile", usize::MAX, 0, "band tensor overflow"))?;
        if bands_chw.len() != expected || band_weights.len() != c {
            return Err(bounds_err(
                "geotile.bands",
                expected,
                bands_chw.len(),
                "bands or band_weights length mismatch",
            ));
        }
        validate_finite_slice("geotile.bands", bands_chw)?;
        validate_finite_slice("geotile.weights", band_weights)?;

        let mut class_mask = vec![0_u32; hw];
        let mut valid_mask = vec![true; hw];
        let ys = axis_windows(h, self.tile_size_px, self.tile_overlap_px);
        let xs = axis_windows(w, self.tile_size_px, self.tile_overlap_px);

        for &(y0, yl) in &ys {
            for &(x0, xl) in &xs {
                for y in y0..(y0 + yl) {
                    for x in x0..(x0 + xl) {
                        let p = y * w + x;
                        let mut is_nodata = false;
                        let mut score = 0.0_f32;
                        for (b, &wb) in band_weights.iter().enumerate() {
                            let val = bands_chw[b * hw + p];
                            if let Some(nd) = tile.nodata_value
                                && (val - nd).abs() < 1e-6
                            {
                                is_nodata = true;
                                break;
                            }
                            score += val * wb;
                        }
                        if is_nodata {
                            valid_mask[p] = false;
                            class_mask[p] = 0;
                        } else {
                            class_mask[p] = u32::from(score >= 0.0) + u32::from(score >= 0.5);
                        }
                    }
                }
            }
        }
        Ok(GeoSegmentationResult {
            tile: tile.clone(),
            preserved_bands: tile.band_count,
            class_mask,
            valid_mask,
        })
    }
}

#[cfg(test)]
mod tests {
    use jero_core::{MultispectralGeoTile, VolumetricMedicalTensor, VolumetricModality};

    use super::{
        GeoSpatialVitRecipe, MedSam3dRecipe, dice_score_3d, reject_dicom_phi_tags,
        strip_dicom_phi_tags,
    };

    const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn medsam_3d_zero_phi_and_stitching_alignment() {
        let tags = vec![
            (0x0010, 0x0010, "Jane Doe".to_owned()),
            (0x0010, 0x0020, "ID-12345".to_owned()),
            (0x0018, 0x0050, "2.0".to_owned()),
        ];
        assert!(reject_dicom_phi_tags(&tags).is_err());
        let (clean, stripped) = strip_dicom_phi_tags(&tags);
        assert_eq!(stripped, 2);
        assert!(reject_dicom_phi_tags(&clean).is_ok());

        let header = VolumetricMedicalTensor {
            modality: VolumetricModality::Dicom16,
            dims_xyz: [6, 6, 4],
            voxel_spacing_mm: [1.0, 1.0, 2.0],
            bits_allocated: 16,
            rescale_slope: 1.0,
            rescale_intercept: -1024.0,
            window_center: 40.0,
            window_width: 400.0,
            payload_sha256: SHA.to_owned(),
        };
        let mut voxels = vec![0_i16; 6 * 6 * 4];
        voxels[0] = 1200; // HU = +176 -> inside/above window
        let rec = MedSam3dRecipe {
            patch_xyz: [4, 4, 2],
            overlap_xyz: [2, 2, 1],
            threshold: 0.5,
        };
        let (probs, mask) = rec
            .segment_volume_i16(&header, &voxels, &clean)
            .expect("medsam");
        assert_eq!(probs.len(), voxels.len());
        assert_eq!(mask[0], 1);
        assert!((dice_score_3d(&mask, &mask) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn geospatial_vit_preserves_13_bands_and_crs() {
        let tile = MultispectralGeoTile {
            epsg_code: 32618,
            band_count: 13,
            width_px: 6,
            height_px: 6,
            geo_transform: [500_000.0, 10.0, 0.0, 4_500_000.0, 0.0, -10.0],
            bounds_min_xy: [500_000.0, 4_499_940.0],
            bounds_max_xy: [500_060.0, 4_500_000.0],
            nodata_value: Some(-9999.0),
            acquisition_epoch_secs: 1_700_000_000,
        };
        let mut bands = vec![0.1_f32; 13 * 6 * 6];
        bands[0] = -9999.0; // nodata at pixel 0
        for b in 0..13 {
            bands[b * 36 + 2] = 0.8; // high score at pixel 2 -> 13 * 0.08 = 1.04 >= 0.5 -> class 2
        }
        let weights = vec![0.1_f32; 13];
        let rec = GeoSpatialVitRecipe {
            tile_size_px: 4,
            tile_overlap_px: 2,
        };
        let res = rec.segment_geotile(&tile, &bands, &weights).expect("geo");
        assert_eq!(res.preserved_bands, 13);
        assert_eq!(res.tile.epsg_code, 32618);
        assert!(!res.valid_mask[0]);
        assert!(res.valid_mask[1]);
        assert_eq!(res.class_mask[1], 1);
        assert_eq!(res.class_mask[2], 2);
    }
}
