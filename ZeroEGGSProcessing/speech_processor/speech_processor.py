import numpy as np
import math
import librosa
import os


def frequency_to_mel(frequency):
    """Convert frequency in Hz to mel scale."""
    return 2595. * np.log10(1. + frequency / 700.)


def mel_to_frequency(mel):
    """Convert mel scale to frequency in Hz."""
    return 700. * (np.power(10., mel / 2595.) - 1.)


def sphinx_dct_matrix(num_filters, num_cepstral, frequency_step):
    """Return the 'legacy' not-quite-DCT matrix used by Sphinx"""
    mel_cosine = np.empty((num_cepstral, num_filters), 'double')
    for cepstral_index in range(0, num_cepstral):
        frequency = np.pi * float(cepstral_index) / num_filters
        mel_cosine[cepstral_index] = np.cos(
            frequency * np.arange(0.5, float(num_filters) + 0.5, 1.0, 'double')
        )
    mel_cosine[:, 0] = mel_cosine[:, 0] * 0.5
    return mel_cosine


def log_spectrum_to_mfcc(log_spectrum, num_cepstral=13):
    """Convert log-power-spectrum bins to MFCC using the 'legacy'
    Sphinx transform"""
    num_frames, num_filters = log_spectrum.shape
    mel_cosine = sphinx_dct_matrix(num_filters, num_cepstral, 1. / num_filters)
    return np.dot(log_spectrum, mel_cosine.T) / num_filters


def discrete_cosine_transform_matrix(num_bins, num_coefficients, frequency_step, orthogonalize=True):
    """Return the orthogonal DCT-II/DCT-III matrix of size num_bins x num_coefficients.
    For computing or inverting MFCCs, num_bins is the number of
    log-power-spectrum bins while num_coefficients is the number of cepstra."""
    cosine_matrix = np.zeros((num_bins, num_coefficients), 'double')
    for bin_index in range(0, num_bins):
        for coefficient_index in range(0, num_coefficients):
            cosine_matrix[bin_index, coefficient_index] = np.cos(
                frequency_step * (bin_index + 0.5) * coefficient_index
            )
    if orthogonalize:
        cosine_matrix[:, 0] = cosine_matrix[:, 0] * 1. / np.sqrt(2)
    return cosine_matrix


def discrete_cosine_transform(input_data, num_coefficients=13):
    """Convert log-power-spectrum to MFCC using the orthogonal DCT-II"""
    num_frames, num_bins = input_data.shape
    frequency_step = np.pi / num_bins
    cosine_matrix = discrete_cosine_transform_matrix(num_bins, num_coefficients, frequency_step)
    return np.dot(input_data, cosine_matrix) * np.sqrt(2.0 / num_bins)


def discrete_cosine_transform_normalized(input_data, num_coefficients=13):
    """Convert log-power-spectrum to MFCC using the normalized DCT-II"""
    num_frames, num_bins = input_data.shape
    frequency_step = np.pi / num_bins
    cosine_matrix = discrete_cosine_transform_matrix(num_bins, num_coefficients, frequency_step, False)
    return np.dot(input_data, cosine_matrix) * (2.0 / num_bins)


def inverse_discrete_cosine_transform(input_data, num_bins=40):
    """Convert MFCC to log-power-spectrum using the orthogonal DCT-III"""
    num_frames, num_coefficients = input_data.shape
    frequency_step = np.pi / num_bins
    cosine_matrix = discrete_cosine_transform_matrix(num_bins, num_coefficients, frequency_step).T
    return np.dot(input_data, cosine_matrix) * np.sqrt(2.0 / num_bins)


def discrete_cosine_transform_type3(input_data, num_bins=40):
    """Convert MFCC to log-power-spectrum using the unnormalized DCT-III"""
    num_frames, num_coefficients = input_data.shape
    frequency_step = np.pi / num_bins
    cosine_matrix = discrete_cosine_transform_matrix(num_bins, num_coefficients, frequency_step, False)
    cosine_matrix[:, 0] = cosine_matrix[:, 0] * 0.5
    return np.dot(input_data, cosine_matrix.T)


class SpeechProcessor(object):
    def __init__(self,
                 num_filters=40,
                 num_cepstral_coefficients=13,
                 lower_frequency=133.3333,
                 upper_frequency=6855.4976,
                 preemphasis_coefficient=0.97,
                 sample_rate=16000,
                 frame_rate=100,
                 window_length=0.0256,
                 fft_size=512):
        """
        Initialize Speech Processor for MFCC extraction.

        Parameters:
            num_filters: Number of mel-scale filters
            num_cepstral_coefficients: Number of cepstral coefficients to extract
            lower_frequency: Lower frequency bound in Hz
            upper_frequency: Upper frequency bound in Hz
            preemphasis_coefficient: Pre-emphasis filter coefficient (typically 0.97)
            sample_rate: Audio sample rate in Hz
            frame_rate: Number of frames per second
            window_length: Window length in seconds
            fft_size: FFT size (number of points)
        """
        # Store parameters
        self.sample_rate = sample_rate
        self.lower_frequency = lower_frequency
        self.upper_frequency = upper_frequency
        self.fft_size = fft_size
        self.num_cepstral_coefficients = num_cepstral_coefficients
        self.num_filters = num_filters
        self.frame_rate = frame_rate
        self.frame_shift = float(sample_rate) / frame_rate

        # Build Hamming window
        self.window_length_samples = int(window_length * sample_rate)
        self.hamming_window = np.hamming(self.window_length_samples)

        # Prior sample for pre-emphasis
        self.prior_sample = 0
        self.preemphasis_coefficient = preemphasis_coefficient

        # Build mel filter matrix
        self.mel_filters = np.zeros((fft_size // 2 + 1, num_filters), 'd')
        frequency_resolution = float(sample_rate) / fft_size

        if upper_frequency > sample_rate / 2:
            raise Exception(
                "Upper frequency %f exceeds Nyquist %f" % (upper_frequency, sample_rate / 2)
            )

        mel_max = frequency_to_mel(upper_frequency)
        mel_min = frequency_to_mel(lower_frequency)
        mel_bandwidth = (mel_max - mel_min) / (num_filters + 1)

        # Filter edges, in Hz
        filter_edges = mel_to_frequency(
            mel_min + mel_bandwidth * np.arange(num_filters + 2, dtype='d')
        )

        for filter_index in range(0, num_filters):
            # Filter triangles, in DFT points
            left_frequency_bin = round(filter_edges[filter_index] / frequency_resolution)
            center_frequency_bin = round(filter_edges[filter_index + 1] / frequency_resolution)
            right_frequency_bin = round(filter_edges[filter_index + 2] / frequency_resolution)

            filter_width = (right_frequency_bin - left_frequency_bin) * frequency_resolution
            triangle_height = 2. / filter_width

            if center_frequency_bin != left_frequency_bin:
                left_slope = triangle_height / (center_frequency_bin - left_frequency_bin)
            else:
                left_slope = 0

            frequency_bin = left_frequency_bin + 1
            while frequency_bin < center_frequency_bin:
                self.mel_filters[frequency_bin, filter_index] = (
                        (frequency_bin - left_frequency_bin) * left_slope
                )
                frequency_bin = frequency_bin + 1

            if frequency_bin == center_frequency_bin:  # This is always true
                self.mel_filters[frequency_bin, filter_index] = triangle_height
                frequency_bin = frequency_bin + 1

            if center_frequency_bin != right_frequency_bin:
                right_slope = triangle_height / (center_frequency_bin - right_frequency_bin)

            while frequency_bin < right_frequency_bin:
                self.mel_filters[frequency_bin, filter_index] = (
                        (frequency_bin - right_frequency_bin) * right_slope
                )
                frequency_bin = frequency_bin + 1

        # Build DCT matrix
        self.sphinx_dct_matrix = sphinx_dct_matrix(
            num_filters,
            num_cepstral_coefficients,
            1. / num_filters
        )
        self.dct_matrix = discrete_cosine_transform_matrix(
            num_filters,
            num_cepstral_coefficients,
            np.pi / num_filters
        )

    def signal_to_mfcc(self, signal):
        """Extract MFCC features from audio signal."""
        num_frames = int(len(signal) / self.frame_shift + 1)
        mfcc_features = np.zeros((num_frames, self.num_cepstral_coefficients), 'd')

        for frame_index in range(num_frames):
            start_sample = round(frame_index * self.frame_shift)
            end_sample = min(len(signal), start_sample + self.window_length_samples)
            frame = signal[start_sample:end_sample]

            if len(frame) < self.window_length_samples:
                frame = np.resize(frame, self.window_length_samples)
                frame[self.window_length_samples:] = 0

            mfcc_features[frame_index] = self.frame_to_mfcc(frame)

        return mfcc_features

    def signal_to_log_spectrum(self, signal):
        """Extract log mel-spectrum from audio signal."""
        num_frames = int(len(signal) / self.frame_shift + 1)
        log_spectrum = np.zeros((num_frames, self.num_filters), 'd')

        for frame_index in range(num_frames):
            start_sample = round(frame_index * self.frame_shift)
            end_sample = min(len(signal), start_sample + self.window_length_samples)
            frame = signal[start_sample:end_sample]

            if len(frame) < self.window_length_samples:
                frame = np.resize(frame, self.window_length_samples)
                frame[self.window_length_samples:] = 0

            log_spectrum[frame_index] = self.frame_to_log_spectrum(frame)

        return log_spectrum

    def apply_preemphasis(self, frame):
        """Apply pre-emphasis filter to a frame."""
        output_frame = np.empty(len(frame), 'd')
        output_frame[0] = frame[0] - self.preemphasis_coefficient * self.prior_sample

        for sample_index in range(1, len(frame)):
            output_frame[sample_index] = (
                    frame[sample_index] - self.preemphasis_coefficient * frame[sample_index - 1]
            )

        self.prior_sample = frame[-1]
        return output_frame

    def frame_to_log_spectrum(self, frame):
        """Convert a single frame to log mel-spectrum."""
        frame = self.apply_preemphasis(frame) * self.hamming_window
        fft_result = np.fft.rfft(frame, self.fft_size)

        # Square of absolute value (power spectrum)
        power_spectrum = fft_result.real * fft_result.real + fft_result.imag * fft_result.imag

        # Apply mel filters and take logarithm
        mel_spectrum = np.dot(power_spectrum, self.mel_filters)
        return np.log(mel_spectrum.clip(1e-5, np.inf))

    def frame_to_mfcc(self, frame):
        """Convert a single frame to MFCC coefficients."""
        log_spectrum = self.frame_to_log_spectrum(frame)
        return np.dot(log_spectrum, self.sphinx_dct_matrix.T) / self.num_filters

    def signal_to_mfcc_with_energy(self, signal, unused_parameter):
        """
        Extract MFCC features with energy and timestamp information.

        Returns array with shape (num_frames, num_cepstral_coefficients + 2)
        where the last two columns are energy and timestamp.
        """
        num_frames = int(len(signal) / self.frame_shift + 1)
        mfcc_with_energy = np.zeros((num_frames, self.num_cepstral_coefficients + 2), 'd')

        for frame_index in range(num_frames):
            start_sample = int(round(frame_index * self.frame_shift))
            end_sample = min(len(signal), start_sample + self.window_length_samples)
            frame = signal[start_sample:end_sample]

            if len(frame) < self.window_length_samples:
                frame = np.resize(frame, self.window_length_samples)
                frame[self.window_length_samples:] = 0

            # MFCC coefficients
            mfcc_with_energy[frame_index, :-2] = self.frame_to_mfcc(frame)

            # Log energy
            frame_energy = np.mean(np.power(frame.astype(float), 2))
            mfcc_with_energy[frame_index, -2] = math.log(1 + frame_energy)

            # Timestamp (center of frame in seconds)
            frame_center = 0.5 * (start_sample + end_sample - 1)
            mfcc_with_energy[frame_index, -1] = frame_center / self.sample_rate

        return mfcc_with_energy


if __name__ == '__main__':
    '''
    python speech_processor.py
    '''
    processor = SpeechProcessor(frame_rate=20)

    root_directory = "./data"
    training_directory = os.path.join(root_directory, "train")
    output_directory = os.path.join(root_directory, "processed")

    os.makedirs(output_directory, exist_ok=True)

    # List all .wav files
    wav_filenames = [
        filename for filename in os.listdir(training_directory)
        if filename.lower().endswith(".wav")
    ]

    for filename in wav_filenames:
        input_path = os.path.join(training_directory, filename)

        # Load waveform
        waveform, sampling_rate = librosa.load(input_path, sr=16000)

        # MFCC extraction with energy
        mfcc_features = processor.signal_to_mfcc_with_energy(waveform, None)

        # Remove last two columns (energy and timestamp)
        mfcc_output = mfcc_features[:, :-2]

        # Save compressed
        output_path = os.path.join(output_directory, filename.replace(".wav", ".npz"))
        np.savez_compressed(output_path, mfcc=mfcc_output)

        print(f"Processed: {filename} -> {output_path}")
