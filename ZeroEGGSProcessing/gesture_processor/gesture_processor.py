from scipy.signal import savgol_filter
import torch
from utils_zeggs import write_bvh
from anim import bvh, quat, txform
import sys
import json
import pdb
import numpy as np
from omegaconf import DictConfig
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

class GestureProcessor:
    """
    A class for processing gesture animation data from BVH files.
    Handles preprocessing, normalization, and BVH output generation.
    """

    BONE_NAMES = [
        "Hips", "Spine", "Spine1", "Spine2", "Spine3", "Neck", "Neck1", "Head", "HeadEnd",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumb1",
        "RightHandThumb2", "RightHandThumb3", "RightHandThumb4", "RightHandIndex1",
        "RightHandIndex2", "RightHandIndex3", "RightHandIndex4", "RightHandMiddle1",
        "RightHandMiddle2", "RightHandMiddle3", "RightHandMiddle4", "RightHandRing1",
        "RightHandRing2", "RightHandRing3", "RightHandRing4", "RightHandPinky1",
        "RightHandPinky2", "RightHandPinky3", "RightHandPinky4", "RightForeArmEnd",
        "RightArmEnd", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3", "LeftHandThumb4",
        "LeftHandIndex1", "LeftHandIndex2", "LeftHandIndex3", "LeftHandIndex4",
        "LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3", "LeftHandMiddle4",
        "LeftHandRing1", "LeftHandRing2", "LeftHandRing3", "LeftHandRing4",
        "LeftHandPinky1", "LeftHandPinky2", "LeftHandPinky3", "LeftHandPinky4",
        "LeftForeArmEnd", "LeftArmEnd", "RightUpLeg", "RightLeg", "RightFoot",
        "RightToeBase", "RightToeBaseEnd", "RightLegEnd", "RightUpLegEnd", "LeftUpLeg",
        "LeftLeg", "LeftFoot", "LeftToeBase", "LeftToeBaseEnd", "LeftLegEnd", "LeftUpLegEnd"
    ]

    PARENTS = np.array([
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 4, 9, 10, 11, 12, 13, 14, 15,
        12, 17, 18, 19, 12, 21, 22, 23, 12, 25, 26, 27, 12, 29, 30, 31, 12,
        11, 4, 35, 36, 37, 38, 39, 40, 41, 38, 43, 44, 45, 38, 47, 48, 49,
        38, 51, 52, 53, 38, 55, 56, 57, 38, 37, 0, 61, 62, 63, 64, 63, 62,
        0, 68, 69, 70, 71, 70, 69
    ], dtype=np.int32)

    def __init__(self, fps=60, gaze_distance=100):
        """
        Initialize the GestureProcessor.

        Args:
            fps: Target frames per second for processing
            gaze_distance: Distance assumption for gaze position calculation
        """
        self.fps = fps
        self.gaze_distance = gaze_distance

    def preprocess_animation(self, animation_file):
        """
        Preprocess animation data from a BVH file.

        Args:
            animation_file: Path to the BVH file

        Returns:
            Tuple of (all_poses, parents, dt, order, njoints)
        """
        anim_data = bvh.load(animation_file)
        nframes = len(anim_data["rotations"])

        # Handle frame rate conversion
        if self.fps != 60:
            rate = 60 // self.fps
            anim_data["rotations"] = anim_data["rotations"][0:nframes:rate]
            anim_data["positions"] = anim_data["positions"][0:nframes:rate]
            dt = 1 / self.fps
            nframes = anim_data["positions"].shape[0]
        else:
            dt = anim_data["frametime"]

        njoints = len(anim_data["parents"])

        # Convert to quaternions and compute forward kinematics
        lrot = quat.unroll(quat.from_euler(np.radians(
            anim_data["rotations"]), anim_data["order"]))
        lpos = anim_data["positions"]
        grot, gpos = quat.fk(lrot, lpos, anim_data["parents"])

        # Compute root transformations
        root_pos, root_rot, root_fwd = self._compute_root_transforms(
            grot, gpos, anim_data["names"])

        # Compute gaze direction
        gaze_dir = self._compute_gaze_direction(
            grot, root_pos, root_rot, anim_data["names"], nframes)

        # Make positions and rotations relative to root
        lrot[:, 0] = quat.mul(quat.inv(root_rot), lrot[:, 0])
        lpos[:, 0] = quat.mul_vec(quat.inv(root_rot), lpos[:, 0] - root_pos)

        # Compute velocities
        lvel, lvrt = self._compute_local_velocities(lpos, lrot, dt)
        root_vel, root_vrt = self._compute_root_velocities(
            root_pos, root_rot, dt)

        # Compute character space transformations
        crot, cpos, cvrt, cvel = quat.fk_vel(
            lrot, lpos, lvrt, lvel, anim_data["parents"])

        # Compute 2-axis transforms
        ltxy = self._compute_2axis_transforms(lrot, njoints)

        # Flatten and concatenate all pose data
        lpos = lpos.reshape(nframes, -1)
        ltxy = ltxy.reshape(nframes, -1)
        lvel = lvel.reshape(nframes, -1)
        lvrt = lvrt.reshape(nframes, -1)

        all_poses = np.concatenate(
            (root_pos, root_rot, root_vel, root_vrt,
             lpos, ltxy, lvel, lvrt, gaze_dir),
            axis=1
        )

        return all_poses, anim_data["parents"], dt, anim_data["order"], njoints

    def _compute_root_transforms(self, grot, gpos, names):
        """Compute root position, rotation, and forward direction."""
        root_pos = gpos[:, names.index("Spine2")] * np.array([1, 0, 1])

        root_fwd = quat.mul_vec(
            grot[:, names.index("Hips")], np.array([[0, 0, 1]]))
        root_fwd[:, 1] = 0
        root_fwd = root_fwd / \
            np.sqrt(np.sum(root_fwd * root_fwd, axis=-1))[..., np.newaxis]

        root_rot = quat.normalize(
            quat.between(np.array([[0, 0, 1]]).repeat(
                len(root_fwd), axis=0), root_fwd)
        )

        return root_pos, root_rot, root_fwd

    def _compute_gaze_direction(self, grot, root_pos, root_rot, names, nframes):
        """Compute gaze direction relative to root."""
        gaze_lookat = quat.mul_vec(
            grot[:, names.index("Head")], np.array([0, 0, 1]))
        gaze_lookat[:, 1] = 0
        gaze_lookat = gaze_lookat / \
            np.sqrt(np.sum(np.square(gaze_lookat), axis=-1))[..., np.newaxis]

        gaze_pos_all = root_pos + self.gaze_distance * gaze_lookat
        gaze_pos = np.median(gaze_pos_all, axis=0)
        gaze_pos = gaze_pos[np.newaxis].repeat(nframes, axis=0)

        gaze_dir = gaze_pos - root_pos
        gaze_dir = quat.mul_vec(quat.inv(root_rot), gaze_dir)

        return gaze_dir

    def _compute_local_velocities(self, lpos, lrot, dt):
        """Compute local linear and angular velocities."""
        lvel = np.zeros_like(lpos)
        lvel[1:] = (lpos[1:] - lpos[:-1]) / dt
        lvel[0] = lvel[1] - (lvel[3] - lvel[2])

        lvrt = np.zeros_like(lpos)
        lvrt[1:] = quat.to_helical(
            quat.abs(quat.mul(lrot[1:], quat.inv(lrot[:-1])))) / dt
        lvrt[0] = lvrt[1] - (lvrt[3] - lvrt[2])

        return lvel, lvrt

    def _compute_root_velocities(self, root_pos, root_rot, dt):
        """Compute root linear and angular velocities."""
        root_vrt = np.zeros_like(root_pos)
        root_vrt[1:] = quat.to_helical(
            quat.abs(quat.mul(root_rot[1:], quat.inv(root_rot[:-1])))) / dt
        root_vrt[0] = root_vrt[1] - (root_vrt[3] - root_vrt[2])
        root_vrt[1:] = quat.mul_vec(quat.inv(root_rot[:-1]), root_vrt[1:])
        root_vrt[0] = quat.mul_vec(quat.inv(root_rot[0]), root_vrt[0])

        root_vel = np.zeros_like(root_pos)
        root_vel[1:] = (root_pos[1:] - root_pos[:-1]) / dt
        root_vel[0] = root_vel[1] - (root_vel[3] - root_vel[2])
        root_vel[1:] = quat.mul_vec(quat.inv(root_rot[:-1]), root_vel[1:])
        root_vel[0] = quat.mul_vec(quat.inv(root_rot[0]), root_vel[0])

        return root_vel, root_vrt

    def _compute_2axis_transforms(self, lrot, njoints):
        """Compute 2-axis transformation matrices."""
        ltxy = np.zeros(dtype=np.float32, shape=[len(lrot), njoints, 2, 3])
        ltxy[..., 0, :] = quat.mul_vec(lrot, np.array([1.0, 0.0, 0.0]))
        ltxy[..., 1, :] = quat.mul_vec(lrot, np.array([0.0, 1.0, 0.0]))
        return ltxy

    def pose2bvh(self, poses, outpath, length, smoothing=False, smooth_foot=False):
        """
        Convert pose data to BVH format and save to file.

        Args:
            poses: Pose data array
            outpath: Output file path
            length: Number of frames
            smoothing: Whether to apply Savitzky-Golay smoothing
            smooth_foot: Whether to smooth foot rotations
        """
        order = 'zyx'
        dt = 0.05
        njoints = 75

        # Apply smoothing if requested
        if smoothing:
            out_poses = self._apply_smoothing(poses)
        else:
            out_poses = poses

        # Extract pose components
        P_root_pos = out_poses[:, 0:3]
        P_root_rot = out_poses[:, 3:7]
        P_lpos = out_poses[:, 13 + njoints * 0: 13 +
                           njoints * 3].reshape([length, njoints, 3])
        P_ltxy = out_poses[:, 13 + njoints * 3: 13 +
                           njoints * 9].reshape([length, njoints, 2, 3])

        # Convert to rotation quaternions
        P_ltxy = torch.as_tensor(P_ltxy, dtype=torch.float32)
        P_lrot = quat.from_xform(
            txform.xform_orthogonalize_from_xy(P_ltxy).cpu().numpy())

        # Apply foot smoothing if requested
        if smooth_foot:
            P_lrot = self._smooth_foot_rotations(P_lrot)

        # Upsample from 20fps to 60fps
        dt = 1 / 60
        P_root_pos = P_root_pos.repeat(3, axis=0)
        P_root_rot = P_root_rot.repeat(3, axis=0)
        P_lpos = P_lpos.repeat(3, axis=0)
        P_lrot = P_lrot.repeat(3, axis=0)

        # Write BVH file
        write_bvh(
            outpath, P_root_pos, P_root_rot, P_lpos, P_lrot,
            self.PARENTS, self.BONE_NAMES, order, dt
        )

    def _apply_smoothing(self, poses):
        """Apply Savitzky-Golay filter for smoothing."""
        n_poses = poses.shape[0]
        out_poses = np.zeros((n_poses, poses.shape[1]))
        for i in range(out_poses.shape[1]):
            out_poses[:, i] = savgol_filter(poses[:, i], 15, 2)
        return out_poses

    def _smooth_foot_rotations(self, lrot):
        """Zero out foot rotations for smoothing."""
        lrot[:, -7] = np.zeros_like(lrot[:, -7])   # LeftToeBase
        lrot[:, -14] = np.zeros_like(lrot[:, -14])  # RightToeBase
        return lrot

    def batch_process(self, input_dir, output_dir, subfolder='train'):
        """
        Batch process multiple BVH files.

        Args:
            input_dir: Input directory containing BVH files
            output_dir: Output directory for processed files
            subfolder: Subfolder name within input_dir containing BVH files
        """
        os.makedirs(output_dir, exist_ok=True)
        input_path = os.path.join(input_dir, subfolder)

        for filename in os.listdir(input_path):
            if not filename.endswith('.bvh'):
                continue

            print(f"Processing: {filename}")
            input_file = os.path.join(input_path, filename)
            output_file = os.path.join(output_dir, filename)

            try:
                all_poses, parents, dt, order, njoints = self.preprocess_animation(
                    input_file)
                self.pose2bvh(
                    poses=all_poses,
                    outpath=output_file,
                    length=all_poses.shape[0],
                    smoothing=True,
                    smooth_foot=False
                )
            except Exception as e:
                print(f"Error processing {filename}: {str(e)}")


if __name__ == '__main__':
    '''
    python gesture_processor.py
    '''
    processor = GestureProcessor(fps=60)
    data_files = "./data/"
    output_dir = os.path.join(data_files, 'processed')

    # processor.batch_process(
    #     input_dir=data_files,
    #     output_dir=output_dir,
    #     subfolder='train'
    # )

    sample_animation_file = "data/train/001_Neutral_0_x_1_0.bvh"
    all_poses, anim_data_parents, dt, anim_data_order, njoints = processor.preprocess_animation(sample_animation_file)

    print("all_poses", np.shape(all_poses))
    print("anim_data_parents", anim_data_parents)
    print("dt", dt)
    print("anim_data_order", anim_data_order)
    print("njoints", njoints)