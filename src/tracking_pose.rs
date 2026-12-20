//! Multi-object tracking (`ByteTrack`/`BoT-SORT`), 3D `LiDAR` detection (`PointPillars`), metric
//! stereo pointmap alignment (`MASt3R`), and human/21-joint hand/gaze + sign-language pose
//! extraction (`RTMPose`/`HaMeR`).

use jero_core::{
    BLENDSHAPE_CHANNEL_COUNT, DetectionBox, HAND_JOINT_COUNT, K3Error, Se3Pose,
    SkeletalBlendshapeFrame,
};

use crate::kernels::bounds_err;
use crate::spatial_kernels::{
    PointPillarsConfig, Se3Transform, pointpillars_scatter_f32, se3_compose,
    se3_transform_points_f32,
};

/// Active or occluded multi-object track maintained by [`ByteTrackBotSortTracker`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrackedObject {
    /// Strictly monotonic persistent track identifier.
    pub track_id: u32,
    /// Latest associated bounding box.
    pub bbox: DetectionBox,
    /// Whether the object is currently occluded / unmatched in this frame.
    pub occluded: bool,
    /// Consecutive missed frames since last match.
    pub missed_frames: u32,
    /// Total matched observation count.
    pub hits: u32,
}

/// Two-stage `ByteTrack`/`BoT-SORT` multi-object tracker with optional camera-motion offset.
#[derive(Debug, Clone)]
pub struct ByteTrackBotSortTracker {
    /// High-score association threshold.
    pub high_score_threshold: f32,
    /// Low-score second-stage recovery threshold.
    pub low_score_threshold: f32,
    /// Minimum `IoU` required to associate a detection with an existing track.
    pub match_iou_threshold: f32,
    /// Maximum consecutive occluded frames before pruning a track.
    pub max_missed_frames: u32,
    next_track_id: u32,
    tracks: Vec<TrackedObject>,
}

impl Default for ByteTrackBotSortTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteTrackBotSortTracker {
    /// Creates a new tracker starting track IDs at `1`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            high_score_threshold: 0.5,
            low_score_threshold: 0.1,
            match_iou_threshold: 0.3,
            max_missed_frames: 5,
            next_track_id: 1,
            tracks: Vec::new(),
        }
    }

    /// Updates track states for a frame given detections and optional `(dx, dy)` camera-motion
    /// compensation (`BoT-SORT` mode).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any detection box fails validation.
    pub fn update(
        &mut self,
        detections: &[DetectionBox],
        camera_motion_xy: Option<(i32, i32)>,
    ) -> Result<&[TrackedObject], K3Error> {
        for d in detections {
            d.validate()?;
        }
        // Apply optional BoT-SORT camera motion shift to existing tracks.
        if let Some((dx, dy)) = camera_motion_xy {
            for t in &mut self.tracks {
                t.bbox.x1 = shift_clamped(t.bbox.x1, dx, t.bbox.image_width);
                t.bbox.x2 = shift_clamped(t.bbox.x2, dx, t.bbox.image_width).max(t.bbox.x1);
                t.bbox.y1 = shift_clamped(t.bbox.y1, dy, t.bbox.image_height);
                t.bbox.y2 = shift_clamped(t.bbox.y2, dy, t.bbox.image_height).max(t.bbox.y1);
            }
        }

        let mut matched_tracks = vec![false; self.tracks.len()];
        let mut high_dets = Vec::new();
        let mut low_dets = Vec::new();
        for d in detections {
            if d.score >= self.high_score_threshold {
                high_dets.push(*d);
            } else if d.score >= self.low_score_threshold {
                low_dets.push(*d);
            }
        }

        let mut unmatched_high = Vec::new();
        self.associate_stage(&high_dets, &mut matched_tracks, &mut unmatched_high);
        let mut unused = Vec::new();
        self.associate_stage(&low_dets, &mut matched_tracks, &mut unused);

        // Mark unmatched tracks occluded and prune expired tracks.
        for (i, t) in self.tracks.iter_mut().enumerate() {
            if !matched_tracks[i] {
                t.occluded = true;
                t.missed_frames = t.missed_frames.saturating_add(1);
            }
        }
        self.tracks
            .retain(|t| t.missed_frames <= self.max_missed_frames);

        // Spawn new tracks for unmatched high-confidence detections.
        for d in unmatched_high {
            let id = self.next_track_id;
            self.next_track_id = self.next_track_id.saturating_add(1);
            self.tracks.push(TrackedObject {
                track_id: id,
                bbox: d,
                occluded: false,
                missed_frames: 0,
                hits: 1,
            });
        }
        self.tracks.sort_by_key(|t| t.track_id);
        Ok(&self.tracks)
    }

    fn associate_stage(
        &mut self,
        dets: &[DetectionBox],
        matched_tracks: &mut [bool],
        unmatched_dets: &mut Vec<DetectionBox>,
    ) {
        for &d in dets {
            let mut best_idx = None;
            let mut best_iou = self.match_iou_threshold;
            for (i, t) in self.tracks.iter().enumerate() {
                if matched_tracks[i] || t.bbox.class_id != d.class_id {
                    continue;
                }
                let iou = detection_iou(t.bbox, d);
                if iou >= best_iou {
                    best_iou = iou;
                    best_idx = Some(i);
                }
            }
            if let Some(i) = best_idx {
                matched_tracks[i] = true;
                self.tracks[i].bbox = d;
                self.tracks[i].occluded = false;
                self.tracks[i].missed_frames = 0;
                self.tracks[i].hits = self.tracks[i].hits.saturating_add(1);
            } else {
                unmatched_dets.push(d);
            }
        }
    }
}

fn shift_clamped(val: u32, delta: i32, max_bound: u32) -> u32 {
    let v = i64::from(val) + i64::from(delta);
    let clamped = v.clamp(0, i64::from(max_bound));
    u32::try_from(clamped).unwrap_or(0)
}

fn detection_iou(a: DetectionBox, b: DetectionBox) -> f32 {
    let iw = a.x2.min(b.x2).saturating_sub(a.x1.max(b.x1));
    let ih = a.y2.min(b.y2).saturating_sub(a.y1.max(b.y1));
    #[expect(clippy::cast_precision_loss, reason = "box areas fit in f32")]
    let inter = (iw as f32) * (ih as f32);
    #[expect(clippy::cast_precision_loss, reason = "box areas fit in f32")]
    let area_a = ((a.x2 - a.x1) as f32) * ((a.y2 - a.y1) as f32);
    #[expect(clippy::cast_precision_loss, reason = "box areas fit in f32")]
    let area_b = ((b.x2 - b.x1) as f32) * ((b.y2 - b.y1) as f32);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Oriented 3D `LiDAR` bounding box produced by [`PointPillarsRecipe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LidarBox3d {
    /// Center `[x, y, z]` in meters.
    pub center_m: [f32; 3],
    /// Dimensions `[length, width, height]` in meters.
    pub size_m: [f32; 3],
    /// Yaw rotation in radians.
    pub yaw_rad: f32,
    /// Confidence score in `[0.0, 1.0]`.
    pub score: f32,
    /// Class identifier.
    pub class_id: u32,
}

/// `PointPillars` `LiDAR` 3D pillar scatter and BEV detection recipe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointPillarsRecipe {
    /// BEV pseudo-image grid height along `Y`.
    pub grid_y: u32,
    /// BEV pseudo-image grid width along `X`.
    pub grid_x: u32,
    /// Feature channels per pillar.
    pub num_features: u32,
    /// Meter resolution per grid cell.
    pub voxel_size_m: f32,
}

impl PointPillarsRecipe {
    /// Creates a compact `PointPillars` configuration.
    #[must_use]
    pub const fn new(grid_y: u32, grid_x: u32, num_features: u32, voxel_size_m: f32) -> Self {
        Self {
            grid_y,
            grid_x,
            num_features,
            voxel_size_m,
        }
    }

    /// Scatters pillar features into a BEV pseudo-image using `pointpillars_scatter_f32` and
    /// extracts deterministic 3D box proposals from occupied peak cells.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid coordinates, non-finite features, or zero dims.
    pub fn detect_pillars(
        &self,
        pillar_features: &[f32],
        pillar_coords: &[(u32, u32)],
        energy_threshold: f32,
    ) -> Result<(Vec<f32>, Vec<LidarBox3d>), K3Error> {
        let cfg = PointPillarsConfig {
            grid_y: self.grid_y,
            grid_x: self.grid_x,
            num_features: self.num_features,
        };
        let hw = (self.grid_y as usize) * (self.grid_x as usize);
        let mut canvas = vec![0.0_f32; (self.num_features as usize) * hw];
        pointpillars_scatter_f32(&mut canvas, pillar_features, pillar_coords, &cfg)?;

        let mut boxes = Vec::new();
        for y in 0..self.grid_y {
            for x in 0..self.grid_x {
                let s = (y as usize) * (self.grid_x as usize) + (x as usize);
                let mut energy = 0.0_f32;
                for c in 0..(self.num_features as usize) {
                    energy += canvas[c * hw + s].abs();
                }
                if energy >= energy_threshold {
                    #[expect(clippy::cast_precision_loss, reason = "grid coords fit in f32")]
                    boxes.push(LidarBox3d {
                        center_m: [
                            (x as f32 + 0.5) * self.voxel_size_m,
                            (y as f32 + 0.5) * self.voxel_size_m,
                            0.0,
                        ],
                        size_m: [self.voxel_size_m * 2.0, self.voxel_size_m, 1.5],
                        yaw_rad: 0.0,
                        score: (energy / (energy + 1.0)).clamp(0.0, 1.0),
                        class_id: 0,
                    });
                }
            }
        }
        Ok((canvas, boxes))
    }
}

/// `MASt3R` metric stereo pointmap alignment SLAM helper.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Mast3rSlamRecipe;

impl Mast3rSlamRecipe {
    /// Composes parent/child `SE(3)` transforms and transforms packed `[N, 3]` metric points into
    /// the global map frame using `se3_compose` and `se3_transform_points_f32`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid poses or point arrays.
    pub fn align_pointmap(
        &self,
        parent_rot: [f32; 9],
        parent_trans: [f32; 3],
        child_rot: [f32; 9],
        child_trans: [f32; 3],
        local_points_xyz: &[f32],
    ) -> Result<(Se3Pose, Vec<f32>), K3Error> {
        let parent = Se3Transform {
            rot: parent_rot,
            trans: parent_trans,
        };
        let child = Se3Transform {
            rot: child_rot,
            trans: child_trans,
        };
        let composed = se3_compose(&parent, &child)?;
        let mut world_pts = vec![0.0_f32; local_points_xyz.len()];
        se3_transform_points_f32(&mut world_pts, local_points_xyz, &composed)?;
        let pose = Se3Pose {
            translation_m: composed.trans,
            quaternion_xyzw: rot3x3_to_unit_quat(composed.rot),
        };
        pose.validate()?;
        Ok((pose, world_pts))
    }
}

fn rot3x3_to_unit_quat(rot: [f32; 9]) -> [f32; 4] {
    let trace = rot[0] + rot[4] + rot[8];
    let (qx, qy, qz, qw) = if trace > 0.0 {
        let scale = (trace + 1.0).sqrt() * 2.0;
        (
            (rot[7] - rot[5]) / scale,
            (rot[2] - rot[6]) / scale,
            (rot[3] - rot[1]) / scale,
            0.25 * scale,
        )
    } else if rot[0] > rot[4] && rot[0] > rot[8] {
        let scale = (1.0 + rot[0] - rot[4] - rot[8]).sqrt() * 2.0;
        (
            0.25 * scale,
            (rot[1] + rot[3]) / scale,
            (rot[2] + rot[6]) / scale,
            (rot[7] - rot[5]) / scale,
        )
    } else if rot[4] > rot[8] {
        let scale = (1.0 + rot[4] - rot[0] - rot[8]).sqrt() * 2.0;
        (
            (rot[1] + rot[3]) / scale,
            0.25 * scale,
            (rot[5] + rot[7]) / scale,
            (rot[2] - rot[6]) / scale,
        )
    } else {
        let scale = (1.0 + rot[8] - rot[0] - rot[4]).sqrt() * 2.0;
        (
            (rot[2] + rot[6]) / scale,
            (rot[5] + rot[7]) / scale,
            0.25 * scale,
            (rot[3] - rot[1]) / scale,
        )
    };
    let norm = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt().max(1e-8);
    [qx / norm, qy / norm, qz / norm, qw / norm]
}

/// Real-time `RTMPose`/`HaMeR` body, 21-joint hand, gaze, and sign-language sequence frame output.
#[derive(Debug, Clone, PartialEq)]
pub struct SignLanguagePoseFrame {
    /// Validated body + 21-joint hands + 52-channel blendshape record.
    pub skeleton: SkeletalBlendshapeFrame,
    /// Unit-length gaze direction vector `[gx, gy, gz]`.
    pub gaze_dir: [f32; 3],
    /// Per-hand occlusion flags `[left_occluded, right_occluded]`.
    pub hand_occluded: [bool; 2],
}

/// `RTMPose`/`HaMeR` body, 21-joint hand, gaze, and sign-language pose extractor.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RtmPoseHamerRecipe;

impl RtmPoseHamerRecipe {
    /// Builds and validates a [`SignLanguagePoseFrame`] ensuring exact 21-joint hand counts,
    /// 52 facial blendshape channels, normalized gaze vector, and finite coordinates.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if counts mismatch or values are non-finite.
    #[expect(
        clippy::too_many_arguments,
        reason = "constructs validated SkeletalBlendshapeFrame with gaze and hand occlusion flags"
    )]
    pub fn build_pose_frame(
        &self,
        frame_index: u32,
        timestamp_ms: u64,
        body_pose_xyz: Vec<[f32; 3]>,
        left_hand_xyz: Vec<[f32; 3]>,
        right_hand_xyz: Vec<[f32; 3]>,
        facial_blendshapes: Vec<f32>,
        raw_gaze: [f32; 3],
        hand_occluded: [bool; 2],
    ) -> Result<SignLanguagePoseFrame, K3Error> {
        if left_hand_xyz.len() != HAND_JOINT_COUNT || right_hand_xyz.len() != HAND_JOINT_COUNT {
            return Err(bounds_err(
                "rtmpose_hamer.hand",
                HAND_JOINT_COUNT,
                left_hand_xyz.len(),
                "expected 21 joints per hand",
            ));
        }
        if facial_blendshapes.len() != BLENDSHAPE_CHANNEL_COUNT {
            return Err(bounds_err(
                "rtmpose_hamer.blendshapes",
                BLENDSHAPE_CHANNEL_COUNT,
                facial_blendshapes.len(),
                "expected 52 facial blendshape channels",
            ));
        }
        let skeleton = SkeletalBlendshapeFrame {
            frame_index,
            timestamp_ms,
            body_pose_xyz,
            left_hand_xyz,
            right_hand_xyz,
            facial_blendshapes,
        };
        skeleton.validate()?;
        let gaze_norm =
            (raw_gaze[0] * raw_gaze[0] + raw_gaze[1] * raw_gaze[1] + raw_gaze[2] * raw_gaze[2])
                .sqrt();
        if !gaze_norm.is_finite() || gaze_norm < 1e-6 {
            return Err(bounds_err(
                "rtmpose_hamer.gaze",
                1,
                0,
                "zero/NaN gaze vector",
            ));
        }
        Ok(SignLanguagePoseFrame {
            skeleton,
            gaze_dir: [
                raw_gaze[0] / gaze_norm,
                raw_gaze[1] / gaze_norm,
                raw_gaze[2] / gaze_norm,
            ],
            hand_occluded,
        })
    }
}

#[cfg(test)]
mod tests {
    use jero_core::{BLENDSHAPE_CHANNEL_COUNT, DetectionBox, HAND_JOINT_COUNT};

    use super::{
        ByteTrackBotSortTracker, Mast3rSlamRecipe, PointPillarsRecipe, RtmPoseHamerRecipe,
    };

    #[test]
    fn bytetrack_preserves_ids_and_marks_occlusion() {
        let mut tracker = ByteTrackBotSortTracker::new();
        let d0 = DetectionBox {
            class_id: 1,
            score: 0.9,
            x1: 10,
            y1: 10,
            x2: 50,
            y2: 50,
            image_width: 200,
            image_height: 200,
        };
        let t0 = tracker.update(&[d0], None).expect("f0");
        assert_eq!(t0.len(), 1);
        let id = t0[0].track_id;

        // Slight motion matches same track ID.
        let d1 = DetectionBox {
            x1: 12,
            y1: 12,
            x2: 52,
            y2: 52,
            ..d0
        };
        let t1 = tracker.update(&[d1], None).expect("f1");
        assert_eq!(t1[0].track_id, id);
        assert!(!t1[0].occluded);

        // Missing detection marks occluded while preserving track ID.
        let t2 = tracker.update(&[], None).expect("f2");
        assert_eq!(t2[0].track_id, id);
        assert!(t2[0].occluded);
    }

    #[test]
    fn pointpillars_mast3r_and_rtmpose_validate() {
        let pp = PointPillarsRecipe::new(4, 4, 2, 0.5);
        let (_, boxes) = pp.detect_pillars(&[1.0, 2.0], &[(1, 2)], 1.0).expect("pp");
        assert_eq!(boxes.len(), 1);
        assert!(boxes[0].center_m.iter().all(|v| v.is_finite()));

        let slam = Mast3rSlamRecipe;
        let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let (pose, pts) = slam
            .align_pointmap(id, [1.0, 0.0, 0.0], id, [0.0, 2.0, 0.0], &[1.0, 1.0, 1.0])
            .expect("slam");
        assert_eq!(pose.translation_m, [1.0, 2.0, 0.0]);
        assert_eq!(pts, vec![2.0, 3.0, 1.0]);

        let pose_rec = RtmPoseHamerRecipe;
        let frame = pose_rec
            .build_pose_frame(
                0,
                33,
                vec![[0.0; 3]; 17],
                vec![[0.1; 3]; HAND_JOINT_COUNT],
                vec![[0.2; 3]; HAND_JOINT_COUNT],
                vec![0.5; BLENDSHAPE_CHANNEL_COUNT],
                [0.0, 0.0, 2.0],
                [false, true],
            )
            .expect("pose");
        assert_eq!(frame.gaze_dir, [0.0, 0.0, 1.0]);
        assert!(frame.hand_occluded[1]);
    }
}
