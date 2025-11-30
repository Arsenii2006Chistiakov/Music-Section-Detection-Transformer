import json
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
from torch.utils.data import Dataset
SECTION_MAP = {
	"Bridge": "Bridge",
	"Build-up": "Pre-Chorus",
	"Chant": "Chorus",
	"Chorus": "Chorus",
	"Climax": "Chorus",
	"Coda": "Outro",
	"Drop": "Drop",
	"Hook": "Chorus",
	"Instrumental": "Bridge",
	"Interlude": "Bridge",
	"Intro": "Intro",
	"Outro": "Outro",
	"Post-Chorus": "Post-Chorus",
	"Pre-Chorus": "Pre-Chorus",
	"Rap": "Verse",
	"Refrain": "Chorus",
	"Skit 1": "Bridge",
	"Skit 2": "Bridge",
	"Skit 3": "Bridge",
	"Skit 4": "Bridge",
	"Spoken Word": "Bridge",
	"Transition": "Bridge",
	"Turnaround": "Bridge",
	"Verse": "Verse",
	"Beat Switch 1": "Bridge",
	"Beat Switch 2": "Bridge",
	"Bridge": "Bridge",
	"Build-up": "Chorus",
	"Chorus": "Chorus",
	"Drop": "Chorus",
	"Instrumental": "Bridge",
	"Interlude": "Bridge",
	"Intro": "Intro",
	"Outro": "Outro",
	"Post-Chorus": "Chorus",
	"Pre-Chorus": "Chorus",
	"Refrain": "Chorus",
	"Verse": "Verse"
}



def _normalize_section_type(raw: str) -> str:
	"""
	Map variant section labels to a canonical set.
	Examples:
	- 'Verse 1', 'Verse 2 Reprise', 'Rap Verse' -> 'Verse'
	- 'Chorus 1', 'Quiet Chorus' -> 'Chorus'
	- 'Pre-Chorus 2' -> 'Pre-Chorus'
	- 'Post-Chorus 3' -> 'Post-Chorus'
	- 'Instrumental Solo', 'Guitar Solo', 'Instrumental Break' -> 'Instrumental'
	- 'Spoken Intro' -> 'Intro'
	- 'Bridge 1' -> 'Bridge'
	Unrecognized labels are returned with original casing trimmed.
	"""
	s = (raw or "").strip()
	low = s.lower()
	# Direct mapping first (case-sensitive as provided), then try case-insensitive match
	if s in SECTION_MAP:
		return SECTION_MAP[s]
	for k, v in SECTION_MAP.items():
		if k.lower() == low:
			return v
	# Instrumental family first (collapse to Bridge)
	if "instrumental" in low or "solo" in low or "break" in low:
		return "Bridge"
	# Verse family
	if "verse" in low:
		return "Verse"
	# Pre/Post/Chorus family
	# Collapse Pre-/Post- to Chorus
	if "pre-chorus" in low or ("pre" in low and "chorus" in low):
		return "Chorus"
	if "post-chorus" in low or ("post" in low and "chorus" in low):
		return "Chorus"
	if "chorus" in low:
		return "Chorus"
	# Bridge
	if "bridge" in low:
		return "Bridge"
	# Intro/Outro
	if "intro" in low:
		return "Intro"
	if "outro" in low:
		return "Outro"
	# Other common structures
	# Collapse Interlude to Bridge
	if "interlude" in low:
		return "Bridge"
	if "breakdown" in low:
		return "Bridge"
	if "transition" in low:
		return "Bridge"
	if "refrain" in low:
		return "Chorus"
	if "build" in low:
		return "Chorus"
	if "drop" in low:
		return "Chorus"
	if "chant" in low:
		return "Chorus"
	# Fallback: keep original trimmed
	return s


def _load_section_types(meta_dir: Path) -> List[str]:
	"""
	Scan all JSON files in meta_dir and collect the unique section_type values.
	Returns a sorted list of unique section types.
	"""
	unique: set[str] = set()
	for meta_file in meta_dir.glob("*.json"):
		try:
			with open(meta_file, "r", encoding="utf-8") as f:
				data = json.load(f)
			# Each file is expected to be a list[dict] with 'section_type'
			if isinstance(data, list):
				for item in data:
					if isinstance(item, dict):
						st = _normalize_section_type(item.get("section_type"))
						if isinstance(st, str) and st.strip():
							unique.add(st.strip())
		except Exception:
			continue
	types = sorted(unique)
	return types


def _parse_timestamp(ts: str) -> Optional[float]:
	"""
	Parse 'MM:SS.ms' into seconds as float. Returns None if invalid.
	"""
	if not isinstance(ts, str):
		return None
	ts = ts.strip()
	try:
		min_part, sec_ms = ts.split(":")
		sec_part = sec_ms
		if "." in sec_ms:
			sec_str, ms_str = sec_ms.split(".", 1)
			seconds = int(sec_str)
			millis = int(ms_str[:3].ljust(3, "0"))
		else:
			seconds = int(sec_ms)
			millis = 0
		minutes = int(min_part)
		return minutes * 60.0 + seconds + millis / 1000.0
	except Exception:
		return None


class MusicStructureDataset(Dataset):
	"""
	PyTorch Dataset that pairs each song's embedding tensor (.pt) with per-frame labels.
	- X: torch.Tensor [T, D] loaded from Dataset/tensors/{stem}.pt (10 Hz frames)
	- y: torch.FloatTensor [T, C] where C is number of canonical section types.
	     For each time frame within [start_time, end_time) of a section in meta,
	     y[frame_idx, class_idx] = 1. Frames can be multi-hot if sections overlap.
	- y_transitions: torch.FloatTensor [T] where 1 marks frames at which a section transition starts.
	"""
	def __init__(self, root: str = ".", meta_subdir: str = "Dataset/meta", tensor_subdir: str = "Dataset/tensors", max_datapoints: int | None = None):
		self.root = Path(root)
		self.meta_dir = self.root / meta_subdir
		self.tensor_dir = self.root / tensor_subdir
		self._max_datapoints = max_datapoints

		if not self.meta_dir.is_dir():
			raise FileNotFoundError(f"Meta directory not found: {self.meta_dir}")
		if not self.tensor_dir.is_dir():
			raise FileNotFoundError(f"Tensors directory not found: {self.tensor_dir}")

		# Optional dataset configuration with explicit train/val song name lists
		self._config_path = self.root / "dataset_config.json"
		self._config: Dict[str, list] | None = None
		self._train_names: set[str] = set()
		self._val_names: set[str] = set()
		self._allowed_names: set[str] = set()
		if self._config_path.exists():
			try:
				with open(self._config_path, "r", encoding="utf-8") as f:
					self._config = json.load(f)
				train_list = self._config.get("train", []) if isinstance(self._config, dict) else []
				val_list = self._config.get("val", []) if isinstance(self._config, dict) else []
				if isinstance(train_list, list):
					self._train_names = {str(x) for x in train_list}
				if isinstance(val_list, list):
					self._val_names = {str(x) for x in val_list}
				self._allowed_names = set(self._train_names) | set(self._val_names)
				if not self._allowed_names:
					# fallback to 'all' if provided
					all_list = self._config.get("all", []) if isinstance(self._config, dict) else []
					if isinstance(all_list, list):
						self._allowed_names = {str(x) for x in all_list}
				print(f"Loaded dataset_config.json with counts: train={len(self._train_names)} val={len(self._val_names)} allowed={len(self._allowed_names)}")
			except Exception as e:
				print(f"Warning: failed to load dataset_config.json: {e}")

		# Build the global set of section types and index mapping
		self.section_types: List[str] = _load_section_types(self.meta_dir)
		self.type_to_index: Dict[str, int] = {t: i for i, t in enumerate(self.section_types)}

		# Compute overall counts per section type across all meta files
		section_counts: Dict[str, int] = {t: 0 for t in self.section_types}
		try:
			for meta_file in self.meta_dir.glob("*.json"):
				with open(meta_file, "r", encoding="utf-8") as f:
					data = json.load(f)
				if isinstance(data, list):
					for item in data:
						if isinstance(item, dict):
							st = _normalize_section_type(item.get("section_type"))
							if isinstance(st, str) and st.strip() in section_counts:
								section_counts[st.strip()] += 1
		except Exception:
			pass

		# Print mapping: index -> section_type with overall counts
		print("Section type index mapping (one-hot order):")
		for i, t in enumerate(self.section_types):
			cnt = section_counts.get(t, 0)
			print(f"  {i}: {t} (count={cnt})")

		# Build list of (tensor_path, meta_path) pairs for songs present in both
		self.samples: List[Tuple[Path, Path]] = []
		self._is_validation: List[bool] = []
		meta_files = list(self.meta_dir.glob("*.json"))
		tensor_stems = {p.stem for p in self.tensor_dir.glob("*.pt")}

		for mf in meta_files:
			stem = mf.stem
			# If a config is provided, restrict to allowed names
			if self._allowed_names and stem not in self._allowed_names:
				continue
			if stem in tensor_stems:
				self.samples.append((self.tensor_dir / f"{stem}.pt", mf))
				# Prefer dataset_config.json split if present, otherwise detect from meta tag
				if self._allowed_names:
					is_val = stem in self._val_names
				else:
					is_val = False
					try:
						with open(mf, "r", encoding="utf-8") as f:
							data = json.load(f)
						if isinstance(data, list):
							for item in data:
								if isinstance(item, dict) and bool(item.get("validation", False)):
									is_val = True
									break
					except Exception:
						is_val = False
				self._is_validation.append(is_val)

		# Optionally limit number of datapoints while preserving global properties
		if isinstance(self._max_datapoints, int) and self._max_datapoints is not None and self._max_datapoints >= 0:
			limit = min(self._max_datapoints, len(self.samples))
			self.samples = self.samples[:limit]
			self._is_validation = self._is_validation[:limit]

		if not self.samples:
			print("Warning: No paired (tensor, meta) samples found.")

	def __len__(self) -> int:
		return len(self.samples)

	def _build_frame_labels(self, meta_path: Path, num_frames: int, fps: float = 10.7) -> torch.FloatTensor:
		"""
		Construct per-frame multi-hot labels [T, C] based on start/end times.
		"""
		C = len(self.section_types)
		y = torch.zeros((num_frames, C), dtype=torch.float32)
		seconds_to_frame = lambda s: int(max(0, round(s * fps)))
		with open(meta_path, "r", encoding="utf-8") as f:
			data = json.load(f)
		if isinstance(data, list):
			for item in data:
				if not isinstance(item, dict):
					continue
				st = _normalize_section_type(item.get("section_type"))
				if not (isinstance(st, str) and st.strip() in self.type_to_index):
					continue
				start_s = _parse_timestamp(item.get("start_time"))
				end_s = _parse_timestamp(item.get("end_time"))
				if start_s is None or end_s is None:
					continue
				if end_s <= start_s:
					continue
				start_idx = seconds_to_frame(start_s)
				# end is exclusive; use ceil via round up approach
				end_idx = seconds_to_frame(end_s)
				start_idx = max(0, min(num_frames, start_idx))
				end_idx = max(start_idx, min(num_frames, end_idx))
				if end_idx > start_idx:
					y[start_idx:end_idx, self.type_to_index[st.strip()]] = 1.0
		return y

	def _build_transition_vector(self, meta_path: Path, num_frames: int, fps: float = 10.7) -> torch.FloatTensor:
		"""
		Construct per-frame transition vector [T], with a 1-second span marked starting
		at each section start (excluding frame 0). With fps≈10.7, this marks ~11 frames.
		"""
		t = torch.zeros((num_frames,), dtype=torch.float32)
		seconds_to_frame = lambda s: int(max(0, round(s * fps)))
		try:
			with open(meta_path, "r", encoding="utf-8") as f:
				data = json.load(f)
		except Exception:
			return t
		if isinstance(data, list):
			# Sort by start time if available
			def start_sec(item):
				return _parse_timestamp(item.get("start_time")) or 0.0
			for item in sorted([d for d in data if isinstance(d, dict)], key=start_sec):
				start_s = _parse_timestamp(item.get("start_time"))
				end_s = _parse_timestamp(item.get("end_time"))
				if start_s is None or end_s is None:
					continue
				if end_s <= start_s:
					continue
				start_idx = seconds_to_frame(start_s)
				if 0 < start_idx < num_frames:
					# Mark a small window around the transition: start_idx ± 2 frames
					left = max(0, start_idx - 2)
					right = min(num_frames, start_idx + 3)  # exclusive
					t[left:right] = 1.0
		return t

	def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.FloatTensor, str]:
		"""
		Returns:
			- x: torch.Tensor [T, D]
			- y: torch.FloatTensor [T, C] per-frame multi-hot
			- y_transitions: torch.FloatTensor [T] per-frame transition indicator
			- stem: str file stem (useful for debugging)
		"""
		tensor_path, meta_path = self.samples[idx]
		x = torch.load(tensor_path)  # expect [T, D]
		if not isinstance(x, torch.Tensor):
			x = torch.tensor(x)
		T = int(x.shape[0])
		# Empirically observed frame rate ~10.7 Hz from durations_report
		y = self._build_frame_labels(meta_path, num_frames=T, fps=10.7)
		y_transitions = self._build_transition_vector(meta_path, num_frames=T, fps=10.7)
		return x, y, y_transitions, tensor_path.stem

	@property
	def validation_indices(self) -> List[int]:
		"""Indices of samples tagged for validation."""
		return [i for i, v in enumerate(self._is_validation) if v]

	@property
	def train_indices(self) -> List[int]:
		"""Indices of samples not tagged for validation."""
		return [i for i, v in enumerate(self._is_validation) if not v]


if __name__ == "__main__":
	# Basic smoke test
	ds = MusicStructureDataset(root=".")
	# If a config exists, report configured vs initialized counts
	if hasattr(ds, "_config_path") and getattr(ds, "_config_path", None) and ds._config_path.exists():
		cfg_train = len(getattr(ds, "_train_names", set()))
		cfg_val = len(getattr(ds, "_val_names", set()))
		init_train = len(ds.train_indices)
		init_val = len(ds.validation_indices)
		# Compute missing names by split
		try:
			init_train_names = {Path(ds.samples[i][0]).stem for i in ds.train_indices}
			init_val_names = {Path(ds.samples[i][0]).stem for i in ds.validation_indices}
		except Exception:
			init_train_names = set()
			init_val_names = set()
		cfg_train_names = set(getattr(ds, "_train_names", set()))
		cfg_val_names = set(getattr(ds, "_val_names", set()))
		missing_train = sorted(cfg_train_names - init_train_names)
		missing_val = sorted(cfg_val_names - init_val_names)
		print(f"dataset_config.json present at {ds._config_path}")
		print(f"Configured counts: train={cfg_train}, val={cfg_val}")
		print(f"Initialized counts: train={init_train}, val={init_val}")
		if missing_train:
			print(f"Missing train ({len(missing_train)}): {missing_train}")
		if missing_val:
			print(f"Missing val ({len(missing_val)}): {missing_val}")
	print(f"Dataset size: {len(ds)}")
	if len(ds) > 0:
		x, y, yt, name = ds[0]
		print(f"Sample[0]: {name}, x.shape={tuple(x.shape)}, y.shape={tuple(y.shape)}, yt.sum()={float(yt.sum())}")


