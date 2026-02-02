"""
Audio processing service for feature extraction.

This service provides functionality for processing audio data,
extracting features like MFCCs, and preparing data for model training.
"""

import base64
import io
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class AudioProcessor:
    """
    Processes audio data and extracts features for ML models.

    This class handles PCM audio data processing, including
    feature extraction using librosa.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 13,
        n_fft: int = 2048,
        hop_length: int = 512,
    ) -> None:
        """
        Initialize the AudioProcessor.

        Args:
            sample_rate: Target sample rate for audio.
            n_mfcc: Number of MFCC coefficients to extract.
            n_fft: FFT window size.
            hop_length: Number of samples between frames.
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self._librosa: Optional[Any] = None

    def _get_librosa(self) -> Any:
        """
        Lazy load librosa module.

        Returns:
            The librosa module.

        Raises:
            ImportError: If librosa is not installed.
        """
        if self._librosa is None:
            try:
                import librosa

                self._librosa = librosa
            except ImportError as e:
                logger.error("librosa not installed")
                raise ImportError(
                    "librosa is required for audio processing. "
                    "Install with: pip install librosa"
                ) from e
        return self._librosa

    def decode_base64_audio(self, audio_base64: str) -> np.ndarray:
        """
        Decode base64-encoded audio data.

        Args:
            audio_base64: Base64-encoded audio bytes.

        Returns:
            numpy array of audio samples.
        """
        librosa = self._get_librosa()
        audio_bytes = base64.b64decode(audio_base64)
        audio_io = io.BytesIO(audio_bytes)

        # Load audio with librosa
        audio, _ = librosa.load(audio_io, sr=self.sample_rate, mono=True)
        return audio

    def extract_mfcc(
        self,
        audio: np.ndarray,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Extract MFCC features from audio.

        Args:
            audio: Audio samples as numpy array.
            normalize: Whether to normalize MFCCs.

        Returns:
            MFCC feature matrix.
        """
        librosa = self._get_librosa()

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )

        if normalize:
            mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)

        return mfcc

    def extract_features(
        self,
        audio: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Extract comprehensive audio features.

        Args:
            audio: Audio samples as numpy array.

        Returns:
            Dictionary containing various audio features.
        """
        librosa = self._get_librosa()

        # Extract MFCC
        mfcc = self.extract_mfcc(audio)

        # Calculate RMS energy
        rms = librosa.feature.rms(
            y=audio,
            frame_length=self.n_fft,
            hop_length=self.hop_length,
        )[0]

        # Calculate zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(
            y=audio,
            frame_length=self.n_fft,
            hop_length=self.hop_length,
        )[0]

        return {
            "mfcc": mfcc.tolist(),
            "mfcc_mean": np.mean(mfcc, axis=1).tolist(),
            "mfcc_std": np.std(mfcc, axis=1).tolist(),
            "rms_mean": float(np.mean(rms)),
            "rms_max": float(np.max(rms)),
            "zcr_mean": float(np.mean(zcr)),
            "duration_seconds": float(len(audio) / self.sample_rate),
            "sample_rate": self.sample_rate,
        }

    def prepare_for_training(
        self,
        audio_samples: List[np.ndarray],
        labels: List[int],
        max_length: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare audio samples for model training.

        Args:
            audio_samples: List of audio sample arrays.
            labels: Corresponding labels (1=positive, 0=negative).
            max_length: Maximum MFCC frame length (pads/truncates).

        Returns:
            Tuple of (features, labels) as numpy arrays.
        """
        features = []
        for audio in audio_samples:
            mfcc = self.extract_mfcc(audio)

            if max_length is not None:
                if mfcc.shape[1] > max_length:
                    mfcc = mfcc[:, :max_length]
                elif mfcc.shape[1] < max_length:
                    pad_width = max_length - mfcc.shape[1]
                    mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode="constant")

            features.append(mfcc)

        return np.array(features), np.array(labels)

    def detect_voice_activity(
        self,
        audio: np.ndarray,
        threshold: float = 0.02,
    ) -> List[Tuple[int, int]]:
        """
        Detect voice activity segments in audio.

        Args:
            audio: Audio samples as numpy array.
            threshold: RMS threshold for voice activity.

        Returns:
            List of (start_sample, end_sample) tuples.
        """
        librosa = self._get_librosa()

        # Calculate frame-wise RMS
        rms = librosa.feature.rms(
            y=audio,
            frame_length=self.n_fft,
            hop_length=self.hop_length,
        )[0]

        # Find active frames
        active_frames = rms > threshold

        # Convert to sample indices
        segments = []
        in_segment = False
        start_frame = 0

        for i, is_active in enumerate(active_frames):
            if is_active and not in_segment:
                start_frame = i
                in_segment = True
            elif not is_active and in_segment:
                start_sample = start_frame * self.hop_length
                end_sample = i * self.hop_length
                segments.append((start_sample, end_sample))
                in_segment = False

        # Handle segment that extends to end
        if in_segment:
            start_sample = start_frame * self.hop_length
            segments.append((start_sample, len(audio)))

        return segments


# Global processor instance
_processor: Optional[AudioProcessor] = None


def get_audio_processor() -> AudioProcessor:
    """
    Get the global AudioProcessor instance.

    Returns:
        AudioProcessor: The processor instance.
    """
    global _processor
    if _processor is None:
        _processor = AudioProcessor()
    return _processor
