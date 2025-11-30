#!/usr/bin/env python3
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from model import build_model, show_transition_scores
from music_embedding import music_embedding
from dataset import MusicStructureDataset
import matplotlib.patches as mpatches
from typing import List, Dict, Optional, Iterable


def load_best_checkpoint(ckpt_path: Path) -> dict:
	"""
	Load checkpoint dict from disk.
	"""
	if not ckpt_path.exists():
		raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
	ckpt = torch.load(ckpt_path, map_location="cpu")
	if not isinstance(ckpt, dict) or "model_state" not in ckpt:
		raise ValueError(f"Invalid checkpoint format at {ckpt_path}")
	return ckpt


def infer_device() -> str:
	if torch.cuda.is_available():
		return "cuda"
	if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
		return "mps"
	return "cpu"


def detect_derivative_transitions(
	class_prob_tc,
	classes,
	fps: float = 10.7,
	neg_thresh: float = 0.05,
	pos_thresh: float = 0.05,
	rest_abs_max: float = 0.02,
	smooth: int = 3,
) -> list:
	"""
	Detect transition fragments from class probability time-series using derivatives.
	Args:
		- class_prob_tc: array-like [T, C] of probabilities in [0,1]
		- classes: list[str] class names length C
		- fps: frames per second to convert frames to seconds
		- neg_thresh: minimum negative derivative magnitude for the 'from' class
		- pos_thresh: minimum positive derivative magnitude for the 'to' class
		- rest_abs_max: maximum absolute derivative allowed on other classes (near 0)
		- smooth: moving-average window size along time before derivative (>=1)
	Returns:
		- List[dict] with detected fragments:
		  { start_time_s, end_time_s, from_class, to_class, max_drop, max_rise, strength }
	"""
	prob = np.asarray(class_prob_tc, dtype=np.float32)  # [T, C]
	if prob.ndim != 2:
		raise ValueError(f"class_prob_tc must be [T, C], got shape {tuple(prob.shape)}")
	T, C = prob.shape
	if len(classes) != C:
		raise ValueError(f"classes length {len(classes)} != C={C}")
	if T < 3:
		return []
	# Optional smoothing
	if smooth and smooth > 1:
		k = np.ones((smooth,), dtype=np.float32) / float(smooth)
		smoothed = np.vstack([np.convolve(prob[:, c], k, mode="same") for c in range(C)]).T  # [T, C]
	else:
		smoothed = prob
	# Derivative along time
	deriv = np.diff(smoothed, axis=0)  # [T-1, C], corresponds to between frames t and t+1
	Td = deriv.shape[0]
	events = []
	# Identify candidate indices where one class sharply decreases and another sharply increases,
	# while others stay near 0 derivative.
	candidate_mask = np.zeros((Td,), dtype=bool)
	min_idx_arr = np.zeros((Td,), dtype=int)
	max_idx_arr = np.zeros((Td,), dtype=int)
	min_val_arr = np.zeros((Td,), dtype=np.float32)
	max_val_arr = np.zeros((Td,), dtype=np.float32)
	for t in range(Td):
		row = deriv[t]  # [C]
		min_idx = int(np.argmin(row))
		max_idx = int(np.argmax(row))
		min_val = float(row[min_idx])
		max_val = float(row[max_idx])
		rest_mask = np.ones((C,), dtype=bool)
		rest_mask[min_idx] = False
		rest_mask[max_idx] = False
		rest_ok = True
		if rest_mask.any():
			if float(np.max(np.abs(row[rest_mask]))) > rest_abs_max:
				rest_ok = False
		cond = (min_val <= -neg_thresh) and (max_val >= pos_thresh) and (min_idx != max_idx) and rest_ok
		candidate_mask[t] = cond
		min_idx_arr[t] = min_idx
		max_idx_arr[t] = max_idx
		min_val_arr[t] = min_val
		max_val_arr[t] = max_val
	# Group contiguous candidates with the same (from,to) class pair
	i = 0
	while i < Td:
		if not candidate_mask[i]:
			i += 1
			continue
		from_idx = min_idx_arr[i]
		to_idx = max_idx_arr[i]
		start = i
		j = i + 1
		while j < Td and candidate_mask[j] and min_idx_arr[j] == from_idx and max_idx_arr[j] == to_idx:
			j += 1
		# Aggregate segment [start, j-1]
		seg_min = float(np.min(min_val_arr[start:j]))
		seg_max = float(np.max(max_val_arr[start:j]))
		# Convert derivative index to time seconds; derivative at t is between frames t..t+1
		start_s = (start + 1) / float(fps)
		end_s = (j + 1) / float(fps)
		events.append({
			"start_time_s": round(start_s, 3),
			"end_time_s": round(end_s, 3),
			"from_class": classes[from_idx],
			"to_class": classes[to_idx],
			"max_drop": round(seg_min, 6),
			"max_rise": round(seg_max, 6),
			"strength": round(0.5 * (abs(seg_min) + abs(seg_max)), 6),
		})
		i = j
	return events


def detect_peaks_1d(
	signal_1d: np.ndarray,
	fps: float = 10.7,
	min_prominence: float = 0.05,
	min_distance_s: float = 1.0,
	window_s: float = 2.0,
) -> np.ndarray:
	"""
	Detect peaks using SciPy's find_peaks.
	- min_prominence: required peak prominence
	- min_distance_s: minimum distance between peaks in seconds
	Returns: indices of peaks (int array)
	"""
	x = np.asarray(signal_1d, dtype=np.float32).flatten()
	T = x.shape[0]
	if T < 3:
		return np.array([], dtype=np.int64)
	distance = max(1, int(round(float(min_distance_s) * float(fps))))
	peaks, _ = find_peaks(x, prominence=float(min_prominence), distance=distance)
	return peaks.astype(np.int64, copy=False)


def plot_derivative_diagnostics(
	class_prob_tc,
	classes,
	events: list,
	fps: float = 10.7,
	smooth: int = 3,
):
	"""
	Plot per-class derivative time series with detected transition fragments overlaid.
	Args:
		- class_prob_tc: array-like [T, C] probabilities
		- classes: list[str] length C
		- events: list from detect_derivative_transitions(...)
		- fps: frames per second
		- smooth: moving-average window size prior to derivative
	"""
	prob = np.asarray(class_prob_tc, dtype=np.float32)  # [T, C]
	T, C = prob.shape
	# Smooth
	if smooth and smooth > 1:
		k = np.ones((smooth,), dtype=np.float32) / float(smooth)
		smoothed = np.vstack([np.convolve(prob[:, c], k, mode="same") for c in range(C)]).T
	else:
		smoothed = prob
	# Derivative and time axis (between frames)
	deriv = np.diff(smoothed, axis=0)  # [T-1, C]
	Td = deriv.shape[0]
	time_s = (np.arange(Td, dtype=np.float32) + 0.5) / float(fps)  # center between frames
	# Figure with one subplot per class
	height = max(4, int(1.2 * C))
	fig, axes = plt.subplots(C, 1, figsize=(12, height), sharex=True)
	if C == 1:
		axes = [axes]
	for c_idx, ax in enumerate(axes):
		ax.plot(time_s, deriv[:, c_idx], linewidth=0.9, color="tab:blue")
		ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
		ax.set_ylabel(classes[c_idx])
		# Overlay detected fragments
		for ev in events:
			start_s = ev["start_time_s"]
			end_s = ev["end_time_s"]
			from_cls = ev["from_class"]
			to_cls = ev["to_class"]
			# Color code: red band if this class is 'from', green if 'to', gray otherwise
			if classes[c_idx] == from_cls:
				color = "red"
				alpha = 0.2
			elif classes[c_idx] == to_cls:
				color = "green"
				alpha = 0.2
			else:
				color = "gray"
				alpha = 0.05
			ax.axvspan(start_s, end_s, color=color, alpha=alpha)
	# Labels
	axes[-1].set_xlabel("Time (s)")
	fig.suptitle("Per-class derivative diagnostics with detected transition fragments", y=0.995)
	plt.tight_layout(rect=[0, 0, 1, 0.98])
	plt.show()


class ClassProbTimeSeries:
	"""
	Convenience wrapper over per-class probabilities over time.
	Expects probs as array-like of shape [T, C] with values in [0,1].
	"""
	def __init__(self, probs_tc, classes: Iterable[str], fps: float):
		prob = np.asarray(probs_tc, dtype=np.float32)
		if prob.ndim != 2:
			raise ValueError(f"probs_tc must be [T, C], got shape {tuple(prob.shape)}")
		self.prob_tc: np.ndarray = prob
		self.classes: List[str] = list(classes)
		if self.prob_tc.shape[1] != len(self.classes):
			raise ValueError("Number of classes must match probs' C dimension")
		self.fps: float = float(fps)

	def segments_from_peaks(self, peak_indices: np.ndarray, min_frames: int = 1) -> List[Dict]:
		"""
		Given peak indices on transition probability, build segments between peaks
		and assign each segment to the class with highest average probability.
		Adjacent segments with the same class are merged.
		Returns list of dicts with: { name, start_time_s, end_time_s }.
		"""
		T, C = self.prob_tc.shape
		if T == 0:
			return []
		# Normalize and sort unique peaks within [0, T-1]
		if peak_indices is None:
			peak_indices = np.array([], dtype=np.int64)
		peaks = np.asarray(peak_indices, dtype=np.int64)
		peaks = peaks[(peaks >= 0) & (peaks < T)]
		if peaks.size > 0:
			peaks = np.unique(peaks)
		# Build cut points: start(0), peaks+1 as starts of next segments, end(T)
		cuts = [0]
		for p in peaks.tolist():
			start_next = int(p) + 1
			if 0 < start_next < T:
				if len(cuts) == 0 or cuts[-1] != start_next:
					cuts.append(start_next)
		if cuts[-1] != T:
			cuts.append(T)
		# Convert consecutive cuts to segments [s:e)
		raw_segments = []
		for i in range(len(cuts) - 1):
			s = cuts[i]
			e = cuts[i + 1]
			if e - s < min_frames:
				continue
			# Average probs over time in segment, choose class with max mean
			seg_probs = self.prob_tc[s:e]  # [L, C]
			avg = np.mean(seg_probs, axis=0) if (e > s) else np.zeros((C,), dtype=np.float32)
			class_idx = int(np.argmax(avg))
			raw_segments.append((s, e, class_idx))
		# Merge adjacent with same class
		merged: List[Dict] = []
		for s, e, ci in raw_segments:
			if not merged:
				merged.append({"start": s, "end": e, "ci": ci})
			else:
				last = merged[-1]
				if last["ci"] == ci and last["end"] == s:
					last["end"] = e
				else:
					merged.append({"start": s, "end": e, "ci": ci})
		# Materialize output with times and names
		out: List[Dict] = []
		for seg in merged:
			start_s = float(seg["start"]) / self.fps
			end_s = float(seg["end"]) / self.fps
			out.append({
				"name": self.classes[seg["ci"]],
				"start_time_s": round(start_s, 3),
				"end_time_s": round(end_s, 3),
			})
		return out


def segments_from_transition_peaks(
	transition_prob_t: np.ndarray,
	class_prob_tc: np.ndarray,
	classes: Iterable[str],
	fps: float = 10.7,
	min_prominence: float = 0.05,
	min_distance_s: float = 1.0,
) -> List[Dict]:
	"""
	Helper: detect peaks on transition probability, then compute and return merged
	class segments as JSON-like dicts using average class probability per segment.
	"""
	trans = np.asarray(transition_prob_t, dtype=np.float32).flatten()
	peaks = detect_peaks_1d(
		trans,
		fps=fps,
		min_prominence=min_prominence,
		min_distance_s=min_distance_s,
	)
	ts = ClassProbTimeSeries(class_prob_tc, classes, fps=fps)
	return ts.segments_from_peaks(peaks)


def main():
	parser = argparse.ArgumentParser(description="Evaluate best checkpoint on a tensor or audio. Plots transition probs and class probs over time.")
	src = parser.add_mutually_exclusive_group(required=True)
	src.add_argument("--tensor", dest="tensor_path", type=str, help="Path to the input tensor (.pt) of shape [T, D].")
	src.add_argument("--audio", dest="audio_path", type=str, help="Path to an audio file to embed and evaluate.")
	parser.add_argument("--checkpoint", type=str, default=str(Path("checkpoints") / "best.pt"), help="Path to best checkpoint file (default: checkpoints/best.pt).")
	parser.add_argument("--device", type=str, default=None, help="Device to run on: cpu | cuda | mps (default: auto).")
	parser.add_argument("--dataset_root", type=str, default=".", help="Dataset root (expects Dataset/meta and Dataset/tensors inside).")
	args = parser.parse_args()

	# Prepare input tensor [T, D]
	if args.tensor_path:
		tensor_path = Path(args.tensor_path)
		if not tensor_path.exists():
			raise FileNotFoundError(f"Tensor file not found: {tensor_path}")
		x_2d = torch.load(tensor_path)
		if not isinstance(x_2d, torch.Tensor):
			x_2d = torch.tensor(x_2d)
		title_stem = tensor_path.stem
	else:
		audio_path = Path(args.audio_path)
		if not audio_path.exists():
			raise FileNotFoundError(f"Audio file not found: {audio_path}")
		emb = music_embedding(str(audio_path))  # np.ndarray [T, D]
		if not isinstance(emb, np.ndarray):
			emb = np.asarray(emb, dtype=np.float32)
		x_2d = torch.from_numpy(emb)  # [T, D]
		title_stem = audio_path.stem

	ckpt_path = Path(args.checkpoint)
	ckpt = load_best_checkpoint(ckpt_path)

	classes = ckpt.get("classes", None)
	if classes is None:
		raise ValueError("Checkpoint missing 'classes' metadata required to build the model.")
	num_classes = len(classes)

	device = args.device or infer_device()
	print(f"Using device: {device}")

	# Build and load model
	model = build_model(num_classes=num_classes)
	model.load_state_dict(ckpt["model_state"])
	model.to(device)
	model.eval()

	# Validate input tensor [T, D]
	x = x_2d
	if x.dim() != 2:
		raise ValueError(f"Expected input tensor with shape [T, D], got {tuple(x.shape)}")

	x = x.to(device).unsqueeze(0)  # [1, T, D]
	with torch.no_grad():
		class_logits, transition_logit = model(x)  # [1, T, C], [1, T, 1]

	# Compute probabilities and prepare time axis in seconds (fps ≈ 10.7)
	title = f"Evaluation: {title_stem}"
	with torch.no_grad():
		prob = torch.sigmoid(transition_logit.squeeze(0).squeeze(-1)).float().cpu()  # [T]
	t_len = len(prob)
	fps = 10.7
	time_s = np.arange(t_len, dtype=np.float32) / float(fps)  # [T] seconds
	min_v = float(prob.min().item())
	max_v = float(prob.max().item())

	# Class probabilities over time: heatmap [C, T]
	with torch.no_grad():
		class_prob = torch.sigmoid(class_logits.squeeze(0)).float().cpu()  # [T, C]
	class_prob_np = class_prob.numpy()  # [T, C]
	class_prob_heat = class_prob_np.T  # [C, T] for heatmap
	# Initialize dataset and locate matching song by stem
	ds = None
	try:
		ds = MusicStructureDataset(root=args.dataset_root)
	except Exception as e:
		print(f"Warning: failed to initialize dataset at {args.dataset_root}: {e}")
	gt_sections = []
	gt_transition_times = []
	gt_transition_series = None  # [T] 0/1 series from dataset
	if ds is not None and hasattr(ds, "samples"):
		match_idx = None
		for i, pair in enumerate(ds.samples):
			# pair is (tensor_path, meta_path)
			try:
				stem = pair[0].stem
			except Exception:
				stem = None
			if stem == title_stem:
				match_idx = i
				break
		if match_idx is not None:
			tensor_path, meta_path = ds.samples[match_idx]
			# Build per-frame labels and transition vector to align with model T
			try:
				y_gt = ds._build_frame_labels(meta_path, num_frames=t_len, fps=fps)  # [T, C]
				yt_gt = ds._build_transition_vector(meta_path, num_frames=t_len, fps=fps)  # [T]
				# Extract transition start times from yt rising edges
				yt_np = yt_gt.numpy().astype(np.float32)
				gt_transition_series = yt_np  # keep full sequence for plotting (0/1)
				on = yt_np > 0.5
				starts = []
				prev = False
				for t in range(t_len):
					if on[t] and not prev:
						starts.append(t)
					prev = on[t]
				gt_transition_times = [float(s) / float(fps) for s in starts]
				# Build GT section spans per class from y_gt runs
				y_np = y_gt.numpy().astype(np.float32)  # [T, C]
				for ci, cname in enumerate(classes):
					active = y_np[:, ci] > 0.5
					s = None
					for t in range(t_len):
						if active[t] and s is None:
							s = t
						if (not active[t] and s is not None) or (t == t_len - 1 and s is not None and active[t]):
							e = t if not active[t] else (t + 1)
							gt_sections.append({
								"name": cname,
								"start_time_s": float(s) / float(fps),
								"end_time_s": float(e) / float(fps),
							})
							s = None
			except Exception as e:
				print(f"Warning: failed to build GT from dataset for {title_stem}: {e}")

	# Compute JSON segments based on peaks and class probabilities (merged regions)
	segments = segments_from_transition_peaks(
		prob.numpy(),
		class_prob_np,
		classes,
		fps=fps,
		min_prominence=0.035,
		min_distance_s=5.0,
	)
	# Post-process segments: reassign short (<5s) to next segment's class, then merge adjacents
	def _reassign_and_merge_short(segs: list, min_duration_s: float = 5.0) -> list:
		if not segs:
			return segs
		# Reassign short segments (except last) to next's name
		mod = []
		for i, seg in enumerate(segs):
			s = float(seg["start_time_s"])
			e = float(seg["end_time_s"])
			name = seg["name"]
			if i < len(segs) - 1:
				if (e - s) < float(min_duration_s):
					name = segs[i + 1]["name"]
			mod.append({"name": name, "start_time_s": s, "end_time_s": e})
		# Merge adjacent with same name
		merged = []
		for seg in mod:
			s = float(seg["start_time_s"])
			e = float(seg["end_time_s"])
			name = seg["name"]
			if not merged:
				merged.append({"name": name, "start_time_s": s, "end_time_s": e})
			else:
				last = merged[-1]
				# If same class and contiguous or overlapping, merge
				if last["name"] == name and s <= last["end_time_s"] + 1e-6:
					last["end_time_s"] = max(last["end_time_s"], e)
				else:
					merged.append({"name": name, "start_time_s": s, "end_time_s": e})
		return merged
	segments = _reassign_and_merge_short(segments, min_duration_s=5.0)
	# Plot derivative diagnostics first (optional)
	# plot_derivative_diagnostics(class_prob_np, classes, transition_fragments, fps=fps, smooth=3)
	# Create combined figure with two subplots sharing x (seconds)
	height = max(5, 3 + 0.3 * num_classes)
	fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(12, height), sharex=True, gridspec_kw={"height_ratios": [1, max(1, int(0.5 * num_classes))]})
	# Top: transition probability line (plot smoothed)
	
	# Detect and overlay peaks on transition probability
	# Apply slight smoothing with a rolling window of size 5 (±2) before peak detection
	_prob_np = prob.numpy()
	_k = np.ones((15,), dtype=np.float32) / 15.0
	_smoothed_prob = np.convolve(_prob_np, _k, mode="same")
	peak_idx = detect_peaks_1d(_smoothed_prob, fps=fps, min_prominence=0.035, min_distance_s=1.0, window_s=2.0)
	if peak_idx.size > 0:
		ax_top.scatter(time_s[peak_idx], _smoothed_prob[peak_idx], color="red", s=15, zorder=3, label="peaks")
	# Overlay ground-truth transition vertical lines (section starts)
	if gt_transition_times:
		for start_s in gt_transition_times:
			if start_s <= time_s[-1] if len(time_s) > 0 else False:
				ax_top.axvline(x=start_s, color="cyan", linestyle="--", linewidth=0.8, alpha=0.7)
	# Overlay the dataset transition 0/1 function as a step plot
	if gt_transition_series is not None and len(gt_transition_series) == len(time_s):
		ax_top.step(time_s, gt_transition_series, where="post", color="cyan", alpha=0.6, linewidth=1.0, label="GT transition (0/1)")
	# Build legend entries conditionally
	legend_handles = []
	if peak_idx.size > 0:
		legend_handles.append(mpatches.Patch(color="red", label="peaks"))
	if gt_transition_times:
		legend_handles.append(mpatches.Patch(color="cyan", label="GT transitions (dataset)"))
	if legend_handles:
		ax_top.legend(handles=legend_handles, loc="upper right")
	# Bottom: per-class heatmap, x in seconds via extent
	extent = [0.0, float(t_len) / float(fps), float(num_classes) - 0.5, -0.5]
	im = ax_bot.imshow(class_prob_heat, aspect="auto", interpolation="nearest", cmap="magma", vmin=0.0, vmax=1.0, extent=extent)
	ax_top.plot(time_s, _smoothed_prob, linewidth=1.25)
	ax_top.set_ylim(float(np.min(_smoothed_prob)), float(np.max(_smoothed_prob)))
	ax_top.set_xlim(0.0, time_s[-1] if len(time_s) > 0 else 0.0)
	ax_top.set_ylabel("Transition prob")
	ax_top.grid(True, alpha=0.3)
	ax_top.set_title(title)
	ax_bot.set_yticks(np.arange(num_classes))
	ax_bot.set_yticklabels(classes)
	ax_bot.set_xlabel("Time (s)")
	ax_bot.set_ylabel("Section type")
	# Overlay boxes on the heatmap:
	# - Green: ground-truth from meta data
	# - Red: merged segments obtained after uniting regions
	if gt_sections:
		for sec in gt_sections:
			name = sec["name"]
			# Only draw if class exists in current checkpoint classes
			if name not in classes:
				continue
			ci = classes.index(name)
			x0 = max(0.0, float(sec["start_time_s"]))
			x1 = max(x0, float(sec["end_time_s"]))
			width = x1 - x0
			y0 = ci - 0.5
			rect = mpatches.Rectangle((x0, y0), width, 1.0, fill=False, edgecolor="green", linewidth=3.0, alpha=0.9)
			ax_bot.add_patch(rect)
	# Overlay merged segments (red)
	if segments:
		for seg in segments:
			name = seg["name"]
			if name not in classes:
				continue
			ci = classes.index(name)
			x0 = max(0.0, float(seg["start_time_s"]))
			x1 = max(x0, float(seg["end_time_s"]))
			width = x1 - x0
			y0 = ci - 0.5
			rect = mpatches.Rectangle((x0, y0), width, 1.0, fill=False, edgecolor="red", linewidth=3.0, alpha=0.9)
			ax_bot.add_patch(rect)
	cbar = fig.colorbar(im, ax=ax_bot, orientation="vertical", pad=0.01)
	cbar.set_label("Class prob")
	plt.tight_layout()
	plt.show()

	# Print compact JSON-like summary
	for seg in segments:
		print({"name": seg["name"], "start_time_s": seg["start_time_s"], "end_time_s": seg["end_time_s"]})

if __name__ == "__main__":
	main()


