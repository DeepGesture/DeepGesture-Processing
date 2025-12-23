import concurrent.futures
import multiprocessing
import os
import signal
import sys
from contextlib import contextmanager
from pathlib import Path

import argparse
import csv
import json
import numpy as np
import librosa
import torch
from tqdm import tqdm

# Configuration constants
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 13
SAMPLE_RATE = 22050
MAX_WORKERS = max(1, multiprocessing.cpu_count() - 1)
CHUNK_SIZE = 50

executor = None


@contextmanager
def graceful_exit():
    """Context manager for graceful shutdown on signals"""

    def signal_handler(signum, frame):
        print("\nReceived signal to terminate. Cleaning up...")
        if executor is not None:
            print("Shutting down executor...")
            executor.shutdown(wait=False, cancel_futures=True)
        sys.exit(1)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        yield
    finally:
        if executor is not None:
            executor.shutdown(wait=False)


def extract_mel_spectrogram(audio_path, sr=SAMPLE_RATE, n_fft=N_FFT,
                            hop_length=HOP_LENGTH, n_mels=N_MELS):
    """
    Extract mel-spectrogram from audio file.

    Returns:
        mel_spec: Mel-spectrogram in dB scale (n_mels, time_steps)
    """
    try:
        # Load audio
        y, _ = librosa.load(audio_path, sr=sr)

        # Compute mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=n_fft,
            hop_length=hop_length, n_mels=n_mels
        )

        # Convert to dB scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        return mel_spec_db
    except Exception as e:
        raise RuntimeError(f"Failed to extract mel-spectrogram from {audio_path}: {e}")


def extract_mfcc(audio_path, sr=SAMPLE_RATE, n_mfcc=N_MFCC,
                 n_fft=N_FFT, hop_length=HOP_LENGTH):
    """
    Extract MFCC features from audio file.

    Returns:
        mfcc: MFCC features (n_mfcc, time_steps)
    """
    try:
        # Load audio
        y, _ = librosa.load(audio_path, sr=sr)

        # Compute MFCC
        mfcc = librosa.feature.mfcc(
            y=y, sr=sr, n_mfcc=n_mfcc,
            n_fft=n_fft, hop_length=hop_length
        )

        return mfcc
    except Exception as e:
        raise RuntimeError(f"Failed to extract MFCC from {audio_path}: {e}")


def process_audio_file(audio_path, text, output_dir):
    """
    Process a single audio file: extract mel-spectrogram and MFCC, save them.

    Returns:
        Dict with paths and metadata, or None if failed
    """
    if not Path(audio_path).exists():
        print(f"Audio {audio_path} not found, skipping")
        return None

    try:
        # Extract features
        mel_spec = extract_mel_spectrogram(audio_path)
        mfcc = extract_mfcc(audio_path)

        # Get duration
        duration = mel_spec.shape[1] * HOP_LENGTH / SAMPLE_RATE

        # Create output paths
        audio_name = Path(audio_path).stem
        mel_path = output_dir / "mel_spectrograms" / f"{audio_name}.npy"
        mfcc_path = output_dir / "mfcc" / f"{audio_name}.npy"

        # Save features
        mel_path.parent.mkdir(parents=True, exist_ok=True)
        mfcc_path.parent.mkdir(parents=True, exist_ok=True)

        np.save(mel_path, mel_spec)
        np.save(mfcc, mfcc)

        return {
            "audio_path": audio_path,
            "mel_path": str(mel_path),
            "mfcc_path": str(mfcc_path),
            "text": text,
            "duration": duration,
            "mel_shape": mel_spec.shape,
            "mfcc_shape": mfcc.shape
        }

    except Exception as e:
        print(f"Warning: Failed to process {audio_path}: {e}")
        return None


def read_audio_text_pairs(csv_file_path):
    """Read audio file paths and corresponding text from CSV."""
    audio_text_pairs = []
    parent = Path(csv_file_path).parent

    with open(csv_file_path, mode="r", newline="", encoding="utf-8-sig") as csvfile:
        reader = csv.reader(csvfile, delimiter="|")
        next(reader)  # Skip header

        for row in reader:
            if len(row) >= 2:
                audio_file = row[0].strip()
                text = row[1].strip()
                audio_file_path = parent / audio_file
                audio_text_pairs.append((audio_file_path.as_posix(), text))

    return audio_text_pairs


def process_dataset(input_dir, output_dir, num_workers=None):
    """
    Process entire dataset: read all WAV files and extract features.
    """
    global executor

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read metadata
    metadata_path = input_dir / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.csv not found in {input_dir}")

    audio_text_pairs = read_audio_text_pairs(metadata_path)
    total_files = len(audio_text_pairs)

    worker_count = num_workers if num_workers else min(MAX_WORKERS, total_files)
    print(f"\nProcessing {total_files} audio files using {worker_count} workers...")
    print(f"Configuration: SR={SAMPLE_RATE}, N_MELS={N_MELS}, N_MFCC={N_MFCC}")

    results = []

    with graceful_exit():
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix="AudioProcessor"
        ) as exec:
            executor = exec

            for i in range(0, len(audio_text_pairs), CHUNK_SIZE):
                chunk = audio_text_pairs[i:i + CHUNK_SIZE]

                futures = [
                    executor.submit(process_audio_file, pair[0], pair[1], output_dir)
                    for pair in chunk
                ]

                for future in tqdm(
                        futures,
                        total=len(chunk),
                        desc=f"Chunk {i // CHUNK_SIZE + 1}/{(total_files + CHUNK_SIZE - 1) // CHUNK_SIZE}"
                ):
                    try:
                        result = future.result()
                        if result is not None:
                            results.append(result)
                    except Exception as e:
                        print(f"Error: {e}")

            executor = None

    if not results:
        raise RuntimeError("No valid audio files were processed!")

    # Save metadata
    metadata_output = output_dir / "processed_metadata.json"
    with open(metadata_output, "w", encoding="utf-8") as f:
        json.dump({
            "total_samples": len(results),
            "total_duration": sum(r["duration"] for r in results),
            "config": {
                "sample_rate": SAMPLE_RATE,
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH,
                "n_mels": N_MELS,
                "n_mfcc": N_MFCC
            },
            "samples": results
        }, f, indent=2, ensure_ascii=False)

    # Statistics
    total_duration = sum(r["duration"] for r in results)
    print(f"\n{'=' * 60}")
    print(f"Processing complete!")
    print(f"Total samples: {len(results)}")
    print(f"Total duration: {total_duration / 3600:.2f} hours")
    print(f"Mel-spectrograms saved to: {output_dir / 'mel_spectrograms'}")
    print(f"MFCC features saved to: {output_dir / 'mfcc'}")
    print(f"Metadata saved to: {metadata_output}")
    print(f"{'=' * 60}\n")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Extract mel-spectrograms and MFCC from audio files",
        epilog="""
Example:
    python audio_processor.py /path/to/dataset /path/to/output --workers 8
        """
    )
    parser.add_argument("input_dir", type=str,
                        help="Input directory containing metadata.csv and wavs/")
    parser.add_argument("output_dir", type=str,
                        help="Output directory for processed features")
    parser.add_argument("--workers", type=int, default=None,
                        help=f"Number of workers (default: {MAX_WORKERS})")
    parser.add_argument("--sr", type=int, default=SAMPLE_RATE,
                        help=f"Sample rate (default: {SAMPLE_RATE})")
    parser.add_argument("--n-mels", type=int, default=N_MELS,
                        help=f"Number of mel bands (default: {N_MELS})")
    parser.add_argument("--n-mfcc", type=int, default=N_MFCC,
                        help=f"Number of MFCC coefficients (default: {N_MFCC})")

    args = parser.parse_args()

    # Update global configs
    global SAMPLE_RATE, N_MELS, N_MFCC
    SAMPLE_RATE = args.sr
    N_MELS = args.n_mels
    N_MFCC = args.n_mfcc

    try:
        process_dataset(args.input_dir, args.output_dir, args.workers)
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()