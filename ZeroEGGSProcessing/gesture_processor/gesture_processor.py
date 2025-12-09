from scipy.signal import savgol_filter
import torch
from utils_zeggs import write_bvh
from anim import bvh, quat, txform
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

    PARENT_INDICES = np.array([
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 4, 9, 10, 11, 12, 13, 14, 15,
        12, 17, 18, 19, 12, 21, 22, 23, 12, 25, 26, 27, 12, 29, 30, 31, 12,
        11, 4, 35, 36, 37, 38, 39, 40, 41, 38, 43, 44, 45, 38, 47, 48, 49,
        38, 51, 52, 53, 38, 55, 56, 57, 38, 37, 0, 61, 62, 63, 64, 63, 62,
        0, 68, 69, 70, 71, 70, 69
    ], dtype=np.int32)

    def __init__(self, frames_per_second=60, gaze_distance=100):
        """
        Initialize the GestureProcessor.

        Args:
            frames_per_second: Target frames per second for processing
            gaze_distance: Distance assumption for gaze position calculation
        """
        self.frames_per_second = frames_per_second
        self.gaze_distance = gaze_distance

    def preprocess_animation(self, animation_file_path):
        """
        Preprocess animation data from a BVH file.

        Args:
            animation_file_path: Path to the BVH file

        Returns:
            Tuple of (all_poses, parent_indices, delta_time, rotation_order, num_joints)
        """
        animation_data = bvh.load(animation_file_path)
        num_frames = len(animation_data["rotations"])

        # Handle frame rate conversion
        if self.frames_per_second != 60:
            sampling_rate = 60 // self.frames_per_second
            animation_data["rotations"] = animation_data["rotations"][0:num_frames:sampling_rate]
            animation_data["positions"] = animation_data["positions"][0:num_frames:sampling_rate]
            delta_time = 1 / self.frames_per_second
            num_frames = animation_data["positions"].shape[0]
        else:
            delta_time = animation_data["frametime"]

        num_joints = len(animation_data["parents"])

        # Convert to quaternions and compute forward kinematics
        local_rotations = quat.unroll(quat.from_euler(
            np.radians(animation_data["rotations"]),
            animation_data["order"]
        ))
        local_positions = animation_data["positions"]
        global_rotations, global_positions = quat.fk(
            local_rotations,
            local_positions,
            animation_data["parents"]
        )

        # Compute root transformations
        root_position, root_rotation, root_forward = self._compute_root_transforms(
            global_rotations,
            global_positions,
            animation_data["names"]
        )

        # Compute gaze direction
        gaze_direction = self._compute_gaze_direction(
            global_rotations,
            root_position,
            root_rotation,
            animation_data["names"],
            num_frames
        )

        # Make positions and rotations relative to root
        local_rotations[:, 0] = quat.mul(quat.inv(root_rotation), local_rotations[:, 0])
        local_positions[:, 0] = quat.mul_vec(
            quat.inv(root_rotation),
            local_positions[:, 0] - root_position
        )

        # Compute velocities
        local_velocities, local_angular_velocities = self._compute_local_velocities(
            local_positions,
            local_rotations,
            delta_time
        )
        root_velocity, root_angular_velocity = self._compute_root_velocities(
            root_position,
            root_rotation,
            delta_time
        )

        # Compute character space transformations
        character_rotations, character_positions, character_angular_velocities, character_velocities = quat.fk_vel(
            local_rotations,
            local_positions,
            local_angular_velocities,
            local_velocities,
            animation_data["parents"]
        )

        # Compute 2-axis transforms
        local_transform_xy = self._compute_2axis_transforms(local_rotations, num_joints)

        # Flatten and concatenate all pose data
        local_positions = local_positions.reshape(num_frames, -1)
        local_transform_xy = local_transform_xy.reshape(num_frames, -1)
        local_velocities = local_velocities.reshape(num_frames, -1)
        local_angular_velocities = local_angular_velocities.reshape(num_frames, -1)

        all_poses = np.concatenate(
            (root_position, root_rotation, root_velocity, root_angular_velocity,
             local_positions, local_transform_xy, local_velocities, local_angular_velocities, gaze_direction),
            axis=1
        )

        return all_poses, animation_data["parents"], delta_time, animation_data["order"], num_joints

    def _compute_root_transforms(self, global_rotations, global_positions, bone_names):
        """Compute root position, rotation, and forward direction."""
        root_position = global_positions[:, bone_names.index("Spine2")] * np.array([1, 0, 1])

        root_forward = quat.mul_vec(
            global_rotations[:, bone_names.index("Hips")],
            np.array([[0, 0, 1]])
        )
        root_forward[:, 1] = 0
        root_forward = root_forward / np.sqrt(
            np.sum(root_forward * root_forward, axis=-1)
        )[..., np.newaxis]

        root_rotation = quat.normalize(
            quat.between(
                np.array([[0, 0, 1]]).repeat(len(root_forward), axis=0),
                root_forward
            )
        )

        return root_position, root_rotation, root_forward

    def _compute_gaze_direction(self, global_rotations, root_position, root_rotation, bone_names, num_frames):
        """Compute gaze direction relative to root."""
        gaze_lookat = quat.mul_vec(
            global_rotations[:, bone_names.index("Head")],
            np.array([0, 0, 1])
        )
        gaze_lookat[:, 1] = 0
        gaze_lookat = gaze_lookat / np.sqrt(
            np.sum(np.square(gaze_lookat), axis=-1)
        )[..., np.newaxis]

        gaze_position_all = root_position + self.gaze_distance * gaze_lookat
        gaze_position = np.median(gaze_position_all, axis=0)
        gaze_position = gaze_position[np.newaxis].repeat(num_frames, axis=0)

        gaze_direction = gaze_position - root_position
        gaze_direction = quat.mul_vec(quat.inv(root_rotation), gaze_direction)

        return gaze_direction

    def _compute_local_velocities(self, local_positions, local_rotations, delta_time):
        """Compute local linear and angular velocities."""
        local_velocities = np.zeros_like(local_positions)
        local_velocities[1:] = (local_positions[1:] - local_positions[:-1]) / delta_time
        local_velocities[0] = local_velocities[1] - (local_velocities[3] - local_velocities[2])

        local_angular_velocities = np.zeros_like(local_positions)
        local_angular_velocities[1:] = quat.to_helical(
            quat.abs(quat.mul(local_rotations[1:], quat.inv(local_rotations[:-1])))
        ) / delta_time
        local_angular_velocities[0] = local_angular_velocities[1] - (
            local_angular_velocities[3] - local_angular_velocities[2]
        )

        return local_velocities, local_angular_velocities

    def _compute_root_velocities(self, root_position, root_rotation, delta_time):
        """Compute root linear and angular velocities."""
        root_angular_velocity = np.zeros_like(root_position)
        root_angular_velocity[1:] = quat.to_helical(
            quat.abs(quat.mul(root_rotation[1:], quat.inv(root_rotation[:-1])))
        ) / delta_time
        root_angular_velocity[0] = root_angular_velocity[1] - (
            root_angular_velocity[3] - root_angular_velocity[2]
        )
        root_angular_velocity[1:] = quat.mul_vec(
            quat.inv(root_rotation[:-1]),
            root_angular_velocity[1:]
        )
        root_angular_velocity[0] = quat.mul_vec(
            quat.inv(root_rotation[0]),
            root_angular_velocity[0]
        )

        root_velocity = np.zeros_like(root_position)
        root_velocity[1:] = (root_position[1:] - root_position[:-1]) / delta_time
        root_velocity[0] = root_velocity[1] - (root_velocity[3] - root_velocity[2])
        root_velocity[1:] = quat.mul_vec(quat.inv(root_rotation[:-1]), root_velocity[1:])
        root_velocity[0] = quat.mul_vec(quat.inv(root_rotation[0]), root_velocity[0])

        return root_velocity, root_angular_velocity

    def _compute_2axis_transforms(self, local_rotations, num_joints):
        """Compute 2-axis transformation matrices."""
        local_transform_xy = np.zeros(
            dtype=np.float32,
            shape=[len(local_rotations), num_joints, 2, 3]
        )
        local_transform_xy[..., 0, :] = quat.mul_vec(local_rotations, np.array([1.0, 0.0, 0.0]))
        local_transform_xy[..., 1, :] = quat.mul_vec(local_rotations, np.array([0.0, 1.0, 0.0]))
        return local_transform_xy

    def pose_to_bvh(self, poses, output_path, sequence_length, apply_smoothing=False, smooth_foot_rotations=False):
        """
        Convert pose data to BVH format and save to file.

        Args:
            poses: Pose data array
            output_path: Output file path
            sequence_length: Number of frames
            apply_smoothing: Whether to apply Savitzky-Golay smoothing
            smooth_foot_rotations: Whether to smooth foot rotations
        """
        rotation_order = 'zyx'
        delta_time = 0.05
        num_joints = 75

        # Apply smoothing if requested
        if apply_smoothing:
            output_poses = self._apply_smoothing(poses)
        else:
            output_poses = poses

        # Extract pose components
        processed_root_position = output_poses[:, 0:3]
        processed_root_rotation = output_poses[:, 3:7]
        processed_local_positions = output_poses[:, 13 + num_joints * 0: 13 + num_joints * 3].reshape(
            [sequence_length, num_joints, 3]
        )
        processed_local_transform_xy = output_poses[:, 13 + num_joints * 3: 13 + num_joints * 9].reshape(
            [sequence_length, num_joints, 2, 3]
        )

        # Convert to rotation quaternions
        processed_local_transform_xy = torch.as_tensor(processed_local_transform_xy, dtype=torch.float32)
        processed_local_rotations = quat.from_xform(
            txform.xform_orthogonalize_from_xy(processed_local_transform_xy).cpu().numpy()
        )

        # Apply foot smoothing if requested
        if smooth_foot_rotations:
            processed_local_rotations = self._smooth_foot_rotations(processed_local_rotations)

        # Upsample from 20fps to 60fps
        delta_time = 1 / 60
        processed_root_position = processed_root_position.repeat(3, axis=0)
        processed_root_rotation = processed_root_rotation.repeat(3, axis=0)
        processed_local_positions = processed_local_positions.repeat(3, axis=0)
        processed_local_rotations = processed_local_rotations.repeat(3, axis=0)

        # Write BVH file
        write_bvh(
            output_path,
            processed_root_position,
            processed_root_rotation,
            processed_local_positions,
            processed_local_rotations,
            self.PARENT_INDICES,
            self.BONE_NAMES,
            rotation_order,
            delta_time
        )

    def _apply_smoothing(self, poses):
        """Apply Savitzky-Golay filter for smoothing."""
        num_poses = poses.shape[0]
        output_poses = np.zeros((num_poses, poses.shape[1]))
        for dimension_index in range(output_poses.shape[1]):
            output_poses[:, dimension_index] = savgol_filter(poses[:, dimension_index], 15, 2)
        return output_poses

    def _smooth_foot_rotations(self, local_rotations):
        """Zero out foot rotations for smoothing."""
        local_rotations[:, -7] = np.zeros_like(local_rotations[:, -7])   # LeftToeBase
        local_rotations[:, -14] = np.zeros_like(local_rotations[:, -14])  # RightToeBase
        return local_rotations

    def batch_process(self, input_directory, output_directory, subfolder_name='train'):
        """
        Batch process multiple BVH files.

        Args:
            input_directory: Input directory containing BVH files
            output_directory: Output directory for processed files
            subfolder_name: Subfolder name within input_directory containing BVH files
        """
        os.makedirs(output_directory, exist_ok=True)
        input_path = os.path.join(input_directory, subfolder_name)

        for filename in os.listdir(input_path):
            if not filename.endswith('.bvh'):
                continue

            print(f"Processing: {filename}")
            input_file_path = os.path.join(input_path, filename)
            output_file_path = os.path.join(output_directory, filename)

            try:
                all_poses, parent_indices, delta_time, rotation_order, num_joints = self.preprocess_animation(
                    input_file_path
                )
                self.pose_to_bvh(
                    poses=all_poses,
                    output_path=output_file_path,
                    sequence_length=all_poses.shape[0],
                    apply_smoothing=True,
                    smooth_foot_rotations=False
                )
            except Exception as error:
                print(f"Error processing {filename}: {str(error)}")


if __name__ == '__main__':
    '''
    python gesture_processor.py
    '''
    processor = GestureProcessor(frames_per_second=60)
    data_directory = "./data/"
    output_directory = os.path.join(data_directory, 'processed')

    # processor.batch_process(
    #     input_directory=data_directory,
    #     output_directory=output_directory,
    #     subfolder_name='train'
    # )

    sample_animation_file_path = "data/train/001_Neutral_0_x_1_0.bvh"
    all_poses, animation_parent_indices, delta_time, animation_rotation_order, num_joints = processor.preprocess_animation(
        sample_animation_file_path
    )

    print("all_poses", np.shape(all_poses))
    print("animation_parent_indices", animation_parent_indices)
    print("delta_time", delta_time)
    print("animation_rotation_order", animation_rotation_order)
    print("num_joints", num_joints)
