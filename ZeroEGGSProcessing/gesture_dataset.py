import os
import glob
import subprocess
import numpy as np
# from mfcc import MFCC
import soundfile as sf
import sys
import h5py

from process_zeggs_bvh import preprocess_animation, pose2bvh

# [sys.path.append(i) for i in ['.', '..', '../process']]


class GestureProcessor:
    """
    A class for processing gesture and audio data from ZEGGS dataset format
    and converting it to HDF5 format for training.
    """
    
    STYLE_TO_ONEHOT = {
        'Happy': [1, 0, 0, 0, 0, 0],
        'Sad': [0, 1, 0, 0, 0, 0],
        'Neutral': [0, 0, 1, 0, 0, 0],
        'Old': [0, 0, 0, 1, 0, 0],
        'Angry': [0, 0, 0, 0, 1, 0],
        'Relaxed': [0, 0, 0, 0, 0, 1],
    }
    
    def __init__(self, root_path):
        """
        Initialize the GestureProcessor.
        
        Args:
            root_path: Root directory containing the processed dataset
        """
        self.root_path = root_path
        
    def make_h5_gesture_dataset(self):
        """
        Create HDF5 datasets for both training and validation sets.
        """
        train_path = os.path.join(self.root_path, 'train')
        train_h5_name = 'datasets_train.h5'
        self._make_h5_subdataset(train_path, train_h5_name)

        test_path = os.path.join(self.root_path, 'valid')
        valid_h5_name = 'datasets_valid.h5'
        self._make_h5_subdataset(test_path, valid_h5_name)
    
    def _make_h5_subdataset(self, base_path, h5_name):
        """
        Create an HDF5 dataset from preprocessed gesture and audio data.
        
        Args:
            base_path: Base path containing the preprocessed data
            h5_name: Name of the HDF5 file to create
        """
        h5_dataset_path = os.path.join(base_path, h5_name)

        gesture_path = os.path.join(base_path, 'gesture_npz')
        audio_path = os.path.join(base_path, 'normalize_audio_npz')
        embedding_path = os.path.join(base_path, 'embedding')
        mfcc_path = os.path.join(base_path, 'mfcc')

        bvh_files = sorted(glob.glob(gesture_path + "/*.npz"))
        total_bvh_files = len(bvh_files)
        v_i = 0
        print(f"Processing total {total_bvh_files} bvh files")

        gesture_mean = np.load(os.path.join(self.root_path, 'mean.npz'))['mean']
        gesture_std = np.load(os.path.join(self.root_path, 'std.npz'))['std']

        with h5py.File(h5_dataset_path, 'w') as hdf:
            print("Created ", h5_dataset_path)

            for _, bvh_file in enumerate(bvh_files):
                name = os.path.split(bvh_file)[1][:-4]
                print('processing: ' + name)
                
                if name.split('_')[1] in self.STYLE_TO_ONEHOT:
                    style = self.STYLE_TO_ONEHOT[name.split('_')[1]]
                else:
                    continue

                # Load data
                poses = np.load(bvh_file)['gesture']
                audio_raw = np.load(os.path.join(audio_path, name + '.npz'))['wav']
                mfcc_raw = np.load(os.path.join(mfcc_path, name + '.npz'))['mfcc']

                # Normalize poses
                data_mean = np.array(gesture_mean).squeeze()
                data_std = np.array(gesture_std).squeeze()
                std = np.clip(data_std, a_min=0.01, a_max=None)
                poses = (poses - data_mean) / std
                gesture_normalize = np.asarray(poses)

                # Load embedding
                embedding = np.load(os.path.join(embedding_path, f"{name}.npy"))

                print("embedding", embedding.shape, "audio_raw", audio_raw.shape, 
                      "poses", gesture_normalize.shape)

                # Write data to HDF5
                g_data = hdf.create_group(name)
                g_data.create_dataset('gesture', data=gesture_normalize)
                g_data.create_dataset('speech', data=audio_raw)
                g_data.create_dataset('mfcc_raw', data=mfcc_raw)
                g_data.create_dataset('emotion', data=np.array(style))
                g_data.create_dataset('text', data=embedding)

                v_i += 1

            print('total length of dataset: ' + str(v_i))

        assert total_bvh_files == v_i
    
    @staticmethod
    def process_zeggs_dataset(source_path, target_path):
        """
        Process raw ZEGGS dataset files into preprocessed format.
        
        Args:
            source_path: Path to raw ZEGGS dataset
            target_path: Path where processed data will be saved
        """
        if not os.path.exists(target_path):
            os.mkdir(target_path)

        source_path_train = os.path.join(source_path, 'train')
        target_train = os.path.join(target_path, 'train')
        
        all_poses = []
        all_poses = GestureProcessor._process_zeggs_subdataset(
            source_path_train, target_train, all_poses
        )

        # Calculate and save mean and std
        all_poses = np.vstack(all_poses)
        pose_mean = np.mean(all_poses, axis=0, dtype=np.float32)
        pose_std = np.std(all_poses, axis=0, dtype=np.float32)
        np.savez_compressed(os.path.join(target_path, 'mean.npz'), mean=pose_mean)
        np.savez_compressed(os.path.join(target_path, 'std.npz'), std=pose_std)
    
    @staticmethod
    def _process_zeggs_subdataset(source_path, target, all_poses):
        """
        Process a subset of the ZEGGS dataset (train or valid).
        
        Args:
            source_path: Source directory containing .wav and .bvh files
            target: Target directory for processed files
            all_poses: List to accumulate all pose data
            
        Returns:
            Updated all_poses list
        """
        if not os.path.exists(target):
            os.mkdir(target)

        target_audio_path = os.path.join(target, 'normalize_audio')
        target_audionpz_path = os.path.join(target, 'normalize_audio_npz')
        target_gesture_path = os.path.join(target, 'gesture_npz')
        target_mfcc_path = os.path.join(target, 'mfcc')

        for path in [target_audio_path, target_mfcc_path, 
                     target_audionpz_path, target_gesture_path]:
            if not os.path.exists(path):
                os.mkdir(path)

        wav_files = sorted(glob.glob(source_path + "/*.wav"))
        print("Processing total " + str(len(wav_files)) + " wav files")

        for _, wav_file in enumerate(wav_files):
            name = os.path.split(wav_file)[1][:-4]
            print(name)

            # Normalize audio
            print('normalize audio: ' + name + '.wav')
            normalize_wav_path = os.path.join(target_audio_path, name + '.wav')
            cmd = ['ffmpeg-normalize', wav_file, '-o', normalize_wav_path, 
                   '-ar', '16000', '--keep-loudness-range-target']
            subprocess.call(cmd)

            # Extract MFCC
            # print('extract MFCC...')
            # obj = MFCC(frate=20)
            wav, fs = sf.read(normalize_wav_path)
            # mfcc = obj.sig2s2mfc_energy(wav, None)
            # np.savez_compressed(os.path.join(target_mfcc_path, name + '.npz'), 
            #                     mfcc=mfcc[:, :-2])
            np.savez_compressed(os.path.join(target_audionpz_path, name + '.npz'), 
                                wav=wav)

            # Process BVH
            print('extract gesture...')
            bvh_file = os.path.join(source_path, name + '.bvh')
            pose, parents, dt, order, njoints = preprocess_animation(bvh_file, fps=20)
            print(pose.shape)
            np.savez_compressed(os.path.join(target_gesture_path, name + '.npz'), 
                                gesture=pose)
            all_poses.append(pose)

        return all_poses


if __name__ == '__main__':
    '''
    Usage:
    python gesture_processor.py
    '''
    source_path = './data/'
    target = './processed/'
    
    # Process raw dataset
    GestureProcessor.process_zeggs_dataset(source_path, target)
    
    # Create HDF5 datasets
    processor = GestureProcessor(target)
    processor.make_h5_gesture_dataset()