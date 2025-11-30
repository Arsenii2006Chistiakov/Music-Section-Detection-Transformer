#!/usr/bin/env python3
import os
import random
from pathlib import Path
from typing import List, Tuple, Dict
import time
import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from dataset import MusicStructureDataset
from model import build_model


def set_seed(seed: int = 42):
	random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


def collate_batch(batch):
	"""
	Batch is a list of tuples: (x [T,D], y [T,C], yt [T], stem)
	Pads along time to the max T in the batch and builds padding masks.
	"""
	xs, ys, yts, stems = [], [], [], []
	max_t = 0
	d = None
	c = None
	for x, y, yt, stem in batch:
		T = int(x.shape[0])
		max_t = max(max_t, T)
		d = int(x.shape[1])
		c = int(y.shape[1])
		xs.append(x)
		ys.append(y)
		yts.append(yt)
		stems.append(stem)
	B = len(xs)
	x_pad = torch.zeros((B, max_t, d), dtype=xs[0].dtype)
	y_pad = torch.zeros((B, max_t, c), dtype=ys[0].dtype)
	yt_pad = torch.zeros((B, max_t), dtype=yts[0].dtype)
	pad_mask = torch.ones((B, max_t), dtype=torch.bool)  # True means PAD for Transformer
	for i in range(B):
		T = int(xs[i].shape[0])
		x_pad[i, :T] = xs[i]
		y_pad[i, :T] = ys[i]
		yt_pad[i, :T] = yts[i]
		pad_mask[i, :T] = False
	return x_pad, y_pad, yt_pad, pad_mask, stems


def masked_bce_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
	"""
	logits: [B,T,C] (raw)
	targets: [B,T,C]
	mask: [B,T] where True=pad (ignored)
	"""
	bce = nn.BCEWithLogitsLoss(reduction="none")
	loss = bce(logits, targets)  # [B,T,C]
	valid = (~mask).unsqueeze(-1).float()  # [B,T,1]
	loss = (loss * valid).sum() / valid.sum().clamp_min(1.0)
	return loss


def masked_bce_loss_1d(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
	"""
	logits: [B,T,1]
	targets: [B,T]
	mask: [B,T]
	"""
	# Compute dynamic positive weight to address class imbalance on valid frames
	valid_mask = (~mask)  # [B,T] bool
	targets_valid = targets[valid_mask]  # [N]
	num_pos = targets_valid.sum().item()
	num_total = targets_valid.numel()
	num_neg = max(0, num_total - int(num_pos))

	if num_pos > 0:
		# Cap positive weight to avoid overly aggressive transition predictions
		ratio = float(num_neg) / float(num_pos)
		pos_w_value = float(max(1.0, math.sqrt(ratio)))
	else:
		pos_w_value = 1.0
	pos_weight = torch.tensor(pos_w_value, dtype=logits.dtype, device=logits.device)

	bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
	per_elem = bce(logits.squeeze(-1), targets)  # [B,T]
	valid = valid_mask.float()  # [B,T]
	loss = (per_elem * valid).sum() / valid.sum().clamp_min(1.0)
	return loss


def masked_focal_loss_1d(
	logits: torch.Tensor,
	targets: torch.Tensor,
	mask: torch.Tensor,
	alpha: float = 0.25,
	gamma: float = 2.0,
) -> torch.Tensor:
	"""
	Binary focal loss with logits for sequence data.
	Args:
		- logits: [B,T,1] raw scores
		- targets: [B,T] in {0,1}
		- mask: [B,T] bool where True marks PAD (ignored)
		- alpha: balancing factor between positive and negative classes
		- gamma: focusing parameter
	Returns:
		scalar loss averaged over non-pad positions
	"""
	valid_mask = (~mask)  # [B,T]
	logits_bt = logits.squeeze(-1)  # [B,T]
	targets_bt = targets  # [B,T]
	# BCE with logits per element (stable) without reduction
	bce = nn.functional.binary_cross_entropy_with_logits(logits_bt, targets_bt, reduction="none")  # [B,T]
	# Probabilities
	prob = torch.sigmoid(logits_bt)  # [B,T]
	# p_t = p if y=1 else (1-p)
	p_t = prob * targets_bt + (1.0 - prob) * (1.0 - targets_bt)
	# alpha weighting: alpha for positives, (1-alpha) for negatives
	alpha_factor = alpha * targets_bt + (1.0 - alpha) * (1.0 - targets_bt)
	# focal modulating factor
	focal_weight = alpha_factor * (1.0 - p_t).pow(gamma)
	per_elem = focal_weight * bce  # [B,T]
	valid = valid_mask.float()
	loss = (per_elem * valid).sum() / valid.sum().clamp_min(1.0)
	return loss


def main():
	from torch.utils.data import Subset
	set_seed(42)
	device = "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
	print(f"Using device: {device}")
	# Load dataset
	ds = MusicStructureDataset(root=".")
	num_classes = len(ds.section_types)
	print(f"Classes ({num_classes}): {ds.section_types}")
	# Prefer explicit validation split from dataset_config.json or meta tags
	val_indices = ds.validation_indices
	train_indices = ds.train_indices
	# Pretty-print stems instead of full paths
	val_song_names = [Path(ds.samples[i][0]).stem for i in val_indices]
	train_song_names = [Path(ds.samples[i][0]).stem for i in train_indices]
	print(f"Validation set songs: {val_song_names}")
	if len(train_song_names)<=20:
		print(f"Train set songs: {train_song_names}")
	train_ds = Subset(ds, train_indices)
	val_ds = Subset(ds, val_indices)
	print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

	# Dataloaders
	train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, collate_fn=collate_batch)
	val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_batch)

	# Model
	model = build_model(num_classes=num_classes).to(device)
	optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

	epochs = 30
	best_val = float("inf")
	out_dir = Path("./checkpoints")
	out_dir.mkdir(parents=True, exist_ok=True)
	# Load best checkpoint if available
	best_ckpt_path = out_dir / "best.pt"
	load_model=False
	if load_model:
		if best_ckpt_path.exists():
			try:
				ckpt = torch.load(best_ckpt_path, map_location="cpu")
				model.load_state_dict(ckpt["model_state"])
				if "optimizer_state" in ckpt:
					optimizer.load_state_dict(ckpt["optimizer_state"])
				if "best_val" in ckpt:
					best_val = float(ckpt["best_val"])
				print(f"Loaded best checkpoint from {best_ckpt_path} (best_val={best_val:.4f})")
			except Exception as e:
				print(f"Warning: failed to load checkpoint {best_ckpt_path}: {e}")
	validation=True
	try:
		for epoch in range(1, epochs + 1):
			model.train()
			total_loss = 0.0
			total_class = 0.0
			total_trans = 0.0
			total_steps = 0
			for step_idx, (x, y, yt, pad_mask, stems) in enumerate(train_loader, 1):
				batch_start = time.time()
				x = x.to(device)
				y = y.to(device)
				yt = yt.to(device)
				pad_mask = pad_mask.to(device)

				optimizer.zero_grad()
				class_logits, trans_logit = model(x, src_key_padding_mask=pad_mask)
				l_class = masked_bce_loss(class_logits, y, pad_mask)
				# Focal loss for transition probabilities to focus on hard examples
				#l_trans = masked_focal_loss_1d(trans_logit, yt, pad_mask, alpha=0.9, gamma=3.0)
				l_trans=masked_bce_loss_1d(trans_logit, yt, pad_mask)
				# Reduce contribution of transition loss to discourage overconfident switch predictions
				loss = 1.0*l_class + 1.0* l_trans
				loss.backward()
				torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
				optimizer.step()

				total_loss += float(loss.item())
				total_class += float(l_class.item())
				total_trans += float(l_trans.item())
				total_steps += 1
				batch_time = time.time() - batch_start
				if step_idx % 10 == 0:
					print(f"Epoch {epoch} Step {step_idx}: loss={loss.item():.4f} class={l_class.item():.4f} trans={l_trans.item():.4f} time_per_batch={batch_time:.3f}s")
			avg_train = total_loss / max(1, total_steps)
			avg_train_class = total_class / max(1, total_steps)
			avg_train_trans = total_trans / max(1, total_steps)
			print(f"Epoch {epoch}: train_loss={avg_train:.4f} (class={avg_train_class:.4f}, trans={avg_train_trans:.4f})")
			if validation: 

				# Validation
				model.eval()
				val_loss = 0.0
				val_class = 0.0
				val_trans = 0.0
				val_steps = 0
				with torch.no_grad():
					for vstep_idx, (x, y, yt, pad_mask, stems) in enumerate(val_loader, 1):
						batch_start = time.time()
						x = x.to(device)
						y = y.to(device)
						yt = yt.to(device)
						pad_mask = pad_mask.to(device)
						class_logits, trans_logit = model(x, src_key_padding_mask=pad_mask)
						l_class = masked_bce_loss(class_logits, y, pad_mask)
						#l_trans = masked_focal_loss_1d(trans_logit, yt, pad_mask, alpha=0.25, gamma=2.0)
						l_trans=masked_bce_loss_1d(trans_logit, yt, pad_mask)
						loss = l_class + 2.0 * l_trans
						val_loss += float(loss.item())
						val_class += float(l_class.item())
						val_trans += float(l_trans.item())
						val_steps += 1
						if vstep_idx % 10 == 0:
							batch_time = time.time() - batch_start
							print(f"[VAL] Epoch {epoch} Step {vstep_idx}: loss={loss.item():.4f} class={l_class.item():.4f} trans={l_trans.item():.4f} time_per_batch={batch_time:.3f}s")
				avg_val = val_loss / max(1, val_steps)
				avg_val_class = val_class / max(1, val_steps)
				avg_val_trans = val_trans / max(1, val_steps)

				print(f"Epoch {epoch}: train_loss={avg_train:.4f} (class={avg_train_class:.4f}, trans={avg_train_trans:.4f}) | val_loss={avg_val:.4f} (class={avg_val_class:.4f}, trans={avg_val_trans:.4f})")
				# Save best
				if avg_val < best_val:
					best_val = avg_val
					ckpt = {
						"model_state": model.state_dict(),
						"optimizer_state": optimizer.state_dict(),
						"epoch": epoch,
						"best_val": best_val,
						"classes": ds.section_types,
					}
					torch.save(ckpt, out_dir / "best.pt")
					print(f"Saved new best checkpoint to {out_dir / 'best.pt'} (val_loss={best_val:.4f})")
	except KeyboardInterrupt:
		ckpt = {
			"model_state": model.state_dict(),
			"optimizer_state": optimizer.state_dict(),
			"epoch": epoch if 'epoch' in locals() else 0,
			"best_val": best_val,
			"classes": ds.section_types,
		}
		torch.save(ckpt, out_dir / "best.pt")
		print("\nTraining interrupted. Saved checkpoint to", out_dir / "best.pt")
		return


if __name__ == "__main__":
	main()


