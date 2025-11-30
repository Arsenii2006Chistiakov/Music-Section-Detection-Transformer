import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


class PositionalEncoding(nn.Module):
	def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 10000):
		super().__init__()
		self.dropout = nn.Dropout(p=dropout)

		pe = torch.zeros(max_len, d_model)
		position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
		div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
		pe[:, 0::2] = torch.sin(position * div_term)
		pe[:, 1::2] = torch.cos(position * div_term)
		self.register_buffer("pe", pe)  # [max_len, d_model]

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# x: [B, T, D]
		t = x.size(1)
		x = x + self.pe[:t].unsqueeze(0)
		return self.dropout(x)


class MusicTransformer(nn.Module):
	"""
	Transformer encoder for per-frame classification and transition detection.
	- Input: [B, T, 1024]
	- Hidden: 512, FFN: 2048, Heads: 8
	- Outputs:
	  - class_logits: [B, T, num_classes]
	  - transition_logit: [B, T, 1]
	"""
	def __init__(
		self,
		num_classes: int,
		input_dim: int = 1024,
		hidden_dim: int = 512,
		ffn_dim: int = 2048,
		num_heads: int = 8,
		num_layers: int = 6,
		dropout: float = 0.1
	):
		super().__init__()
		self.input_proj = nn.Linear(input_dim, hidden_dim)
		self.pos_enc = PositionalEncoding(hidden_dim, dropout=dropout)
		encoder_layer = nn.TransformerEncoderLayer(
			d_model=hidden_dim,
			nhead=num_heads,
			dim_feedforward=ffn_dim,
			dropout=dropout,
			activation="gelu",
			batch_first=True,
			norm_first=True,
		)
		self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
		self.norm = nn.LayerNorm(hidden_dim)
		self.class_head = nn.Linear(hidden_dim, num_classes)
		self.transition_head = nn.Linear(hidden_dim, 1)

	def forward(
		self,
		x: torch.Tensor,
		src_key_padding_mask: Optional[torch.Tensor] = None
	) -> Tuple[torch.Tensor, torch.Tensor]:
		"""
		Args:
			x: [B, T, 1024] input sequence
			src_key_padding_mask: [B, T] bool mask, True for padded positions
		Returns:
			class_logits: [B, T, num_classes]
			transition_logit: [B, T, 1]
		"""
		h = self.input_proj(x)
		h = self.pos_enc(h)
		h = self.encoder(h, src_key_padding_mask=src_key_padding_mask)
		h = self.norm(h)
		class_logits = self.class_head(h)
		transition_logit = self.transition_head(h)
		return class_logits, transition_logit


def build_model(num_classes: int) -> MusicTransformer:
	return MusicTransformer(num_classes=num_classes)

def visualize_transition_scores(transition_logit: torch.Tensor, height: int = 64) -> np.ndarray:
	"""
	Convert transition logits/probabilities over time to a grayscale image array scaled to [0, 1].
	
	Args:
		transition_logit: torch.Tensor
			- Shape can be [T], [T, 1], [B, T, 1] or [B, T]. If batched, first example is used.
			- Values can be raw logits or probabilities; we apply sigmoid to be safe.
		height: int - vertical size of the image (rows).
	
	Returns:
		numpy.ndarray of shape [height, T] with float32 values in [0, 1],
		where brighter values indicate higher transition probability.
	"""
	# Normalize input to shape [T]
	t = transition_logit
	if t.dim() == 3:
		# [B, T, 1] or [B, T, C]
		t = t[0]
	if t.dim() == 2:
		# [T, 1] or [T,]
		if t.shape[-1] == 1:
			t = t.squeeze(-1)
		elif t.shape[0] == 1:
			t = t.squeeze(0)
	if t.dim() != 1:
		raise ValueError(f"Expected 1D time vector after normalization, got shape {tuple(t.shape)}")
	# Convert logits to probabilities
	with torch.no_grad():
		prob = torch.sigmoid(t).float().cpu().clamp_(0.0, 1.0)  # [T]
	# Build image by vertical tiling
	img = prob.unsqueeze(0).repeat(height, 1)  # [height, T]
	return img.numpy().astype(np.float32)

def show_transition_scores(transition_logit: torch.Tensor, height: int = 64, title: str = "Transition probabilities"):
	"""
	Visualize transition scores with matplotlib. Scales to [0,1] and displays.
	"""
	img = visualize_transition_scores(transition_logit, height=height)  # [H, T] in [0,1]
	plt.figure(figsize=(12, 3))
	plt.imshow(img, cmap="gray", aspect="auto", vmin=0.0, vmax=1.0)
	plt.colorbar(label="probability")
	plt.xlabel("Time frames")
	plt.ylabel("Intensity")
	plt.title(title)
	plt.tight_layout()
	plt.show()


