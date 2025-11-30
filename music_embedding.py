import os
import numpy as np
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor
import librosa
from pathlib import Path
from typing import Union, Tuple
import dotenv

dotenv.load_dotenv()

# Simple cache to avoid reloading the model on each call
_CACHE = {
    "model": None,
    "processor": None,
    "device": ("cuda" if torch.cuda.is_available()  else "cpu"),
    "target_sr": 24000,
}

def _find_local_snapshot_dir() -> Union[str, None]:
    """
    Locate a local snapshot under:
    ./models--m-a-p--MERT-v1-330M/snapshots/<commit_hash>
    Returns the snapshot path or None if not found.
    """
    project_root = Path(__file__).resolve().parent
    base_dir = project_root / "models--m-a-p--MERT-v1-330M" / "snapshots"
    if not base_dir.is_dir():
        return None
    candidates = [p for p in base_dir.iterdir() if p.is_dir()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return str(candidates[0])

def _get_mert() -> Tuple[AutoModel, Wav2Vec2FeatureExtractor, str, int]:
	model = _CACHE["model"]
	processor = _CACHE["processor"]
	device = _CACHE["device"]
	target_sr = _CACHE["target_sr"]
	if model is None or processor is None:
		model = AutoModel.from_pretrained(
			"m-a-p/MERT-v1-330M",
			trust_remote_code=True
		).to(device).eval()
		processor = Wav2Vec2FeatureExtractor.from_pretrained(
			"m-a-p/MERT-v1-330M",
			trust_remote_code=True
		)
		_CACHE["model"] = model
		_CACHE["processor"] = processor
	return model, processor, device, target_sr

def _load_audio_mono_resampled(audio_path: Union[str, Path], target_sr: int) -> torch.Tensor:
    # Load with librosa, resampling to target_sr and mono
    y, sr = librosa.load(str(audio_path), sr=target_sr, mono=True)
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    y = np.asarray(y, dtype=np.float32)
    waveform = torch.from_numpy(y).unsqueeze(0)  # [1, T]
    return waveform  # [1, T]

def music_embedding(audio_path: Union[str, Path]) -> np.ndarray:
    """
    Generate MERT embeddings for a local audio file, mean-pooled to 0.1s intervals.
    Returns: np.ndarray of shape [num_frames_0p1s, embedding_dim]
    """
    model, processor, device, target_sr = _get_mert()
    waveform = _load_audio_mono_resampled(audio_path, target_sr)  # [1, T]
    total_samples = int(waveform.shape[-1])
    inputs = processor(
        waveform.squeeze().numpy(),
        sampling_rate=target_sr,
        return_tensors="pt"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    features = outputs.last_hidden_state.squeeze(0)  # [time_steps, dim]
    time_steps, dim = features.shape
    if time_steps == 0:
        return np.zeros((0, dim), dtype=np.float32)
    samples_per_step = max(1.0, float(total_samples) / float(time_steps))
    steps_per_window = int(round(0.1 * target_sr / samples_per_step))
    steps_per_window = max(1, steps_per_window)
    if time_steps % steps_per_window != 0:
        n_windows = int(np.ceil(time_steps / steps_per_window))
        pad_steps = n_windows * steps_per_window - time_steps
        # Pad along time dimension: convert to [1, T, D], pad last two dims (time then dim), then squeeze back
        features = features.unsqueeze(0)  # [1, T, D]
        features = torch.nn.functional.pad(features, (0, 0, 0, pad_steps), mode="replicate")  # pad time on the right
        features = features.squeeze(0)  # [T, D]
        time_steps = features.shape[0]
    n_windows = time_steps // steps_per_window
    features = features.view(n_windows, steps_per_window, dim).mean(dim=1)  # [n_windows, dim]
    return features.cpu().numpy()


