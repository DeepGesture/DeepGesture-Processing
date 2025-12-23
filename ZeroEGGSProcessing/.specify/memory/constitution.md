# ZeroEGGS Processing Pipeline Constitution

## Core Principles

### I. Data Processing Pipeline Architecture

Every processing stage must be modular and independently executable:

- Audio processing (`speech_processor`) operates independently from gesture processing (`gesture_processor`)
- Each processor must handle its own normalization and feature extraction
- Pipeline stages must be reusable across different datasets with minimal configuration changes
- Clear separation between raw data loading, preprocessing, feature extraction, and dataset creation

### II. Data Integrity & Reproducibility

Preserve data quality and ensure reproducible results:

- Always save normalization statistics (mean/std) for reversibility
- Use frame-accurate synchronization between audio and motion data (60fps motion, 16kHz audio)
- Validate data alignment before processing (check lengths match expected ratios)
- Support both normalized and denormalized data exports for validation
- All interpolation and resampling methods must be explicitly documented

### III. Processor Modularity

Each processor is self-contained with clear interfaces:

- `SpeechProcessor`: Extracts MFCC, mel-spectrogram, and energy features from audio
- `GestureProcessor`: Converts BVH motion capture to pose representations with velocities
- Data pipeline orchestrates processors but doesn't implement domain logic
- Processors must work both standalone (CLI) and as importable modules

### IV. Configuration Over Hardcoding

All dataset-specific parameters must be configurable:

- Sample rates, frame rates, window sizes
- Feature dimensions (MFCC coefficients, mel filters, pose features)
- File paths and directory structures
- Processing options (smoothing, normalization, visualization)
- Use configuration files (JSON/YAML) for reproducible experiments

### V. HDF5 Dataset Standards

Maintain consistent dataset structure:

- Group names must be meaningful (filename-based keys)
- Required fields per sample: `gesture`, `speech`, `emotion`, `text`
- Store metadata alongside datasets (bone hierarchy, frame rates, emotion mappings)
- Support both train/validation splits with separate HDF5 files
- Maintain backward compatibility when adding new features

## Data Format Requirements

### Input Data Standards

- **Motion**: BVH format at 60fps with consistent skeleton hierarchy (75 joints)
- **Audio**: WAV format at 16kHz mono, normalized using loudness normalization
- **Annotations**: CSV format for speaker timing, emotion labels as categorical
- **Embeddings**: Pre-computed numpy arrays aligned with motion frames

### Output Data Standards

- **Gestures**: Normalized pose vectors including root position/rotation, local positions, velocities, and gaze
- **Audio Features**: Interpolated to match motion frame rate (default 20fps for training)
- **Storage**: HDF5 for efficient batch loading, NPZ for intermediate checkpoints
- **Metadata**: JSON files for skeleton definitions, statistics, and data splits

## Processing Workflow

### Stage 1: Raw Data Validation

- Verify file existence and format compatibility
- Check audio-motion synchronization markers
- Validate skeleton structure matches expected hierarchy
- Report any missing or corrupted files

### Stage 2: Preprocessing

- Audio normalization and silence removal based on speaker timing
- Motion data trimming to acting segments
- Time alignment synchronization between modalities

### Stage 3: Feature Extraction

- MFCC/mel-spectrogram extraction with configurable parameters
- BVH → pose representation (positions, rotations, velocities, gaze direction)
- Root-relative coordinate transformations
- Temporal resampling to target frame rate

### Stage 4: Dataset Creation

- Compute dataset-wide statistics (mean/std over training set only)
- Apply normalization transformations
- Generate HDF5 datasets with proper chunking
- Save metadata and configuration for reproducibility

## Governance

### Quality Standards

- All processing scripts must include example usage in docstrings
- Breaking changes to data format require version bumps and migration scripts
- New features must not break existing dataset loading code
- Validate output shapes and ranges after processing changes

### Documentation Requirements

- Update README when adding new processors or changing pipeline flow
- Document all configuration parameters with units and valid ranges
- Include example commands for common use cases
- Maintain changelog for dataset format versions

**Version**: 1.0.0 | **Ratified**: 2025-12-23 | **Last Amended**: 2025-12-23
