# Music Structure Analysis Transformer

A deep learning model for analyzing music structure using transformer architecture. This project automatically identifies and segments musical sections (verse, chorus, bridge, etc.) and detects transitions between sections in audio files.

## 🎵 Overview

This transformer-based model processes audio embeddings to:
- **Classify musical sections** into canonical types (Intro, Verse, Chorus, Bridge, Outro, etc.)
- **Detect section transitions** with precise timing
- **Visualize music structure** with interactive plots and heatmaps

The model uses MERT (Music Understanding Model with Large-Scale Self-supervised Training) embeddings as input features and employs a transformer encoder architecture for sequence modeling.

## 🏗️ Architecture

- **Input**: MERT-v1-330M embeddings (1024-dim vectors at ~10.7 Hz)
- **Model**: Transformer encoder with positional encoding
- **Outputs**: 
  - Per-frame section classification probabilities
  - Per-frame transition detection probabilities
- **Training**: Multi-task learning with masked BCE loss and optional focal loss

## 📋 Features

- **Multi-class section detection**: Supports 7 canonical section types
- **Transition detection**: Identifies precise moments when sections change
- **Robust preprocessing**: Handles variable-length sequences with padding
- **Visualization tools**: Rich plotting capabilities for analysis
- **Flexible evaluation**: Works with both pre-computed tensors and raw audio files

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/music-transformer.git
cd music-transformer

# Install dependencies
pip install -r requirements.txt

# Optional: Install with development dependencies
pip install -e .
```

### Basic Usage

#### 1. Training a Model

```bash
python train.py
```

The training script will:
- Load the dataset from `Dataset/` directory
- Split into train/validation based on `dataset_config.json`
- Train for 30 epochs with early stopping
- Save the best checkpoint to `checkpoints/best.pt`

#### 2. Evaluating on Audio Files

```bash
# Evaluate on a pre-computed tensor
python eval.py --tensor Dataset/tensors/song_name.pt

# Evaluate on raw audio (requires MERT model)
python eval.py --audio /path/to/audio.mp3

# Use custom checkpoint
python eval.py --audio song.wav --checkpoint my_model.pt
```

#### 3. Programmatic Usage

```python
import torch
from model import build_model
from music_embedding import music_embedding

# Load trained model
checkpoint = torch.load('checkpoints/best.pt')
model = build_model(num_classes=len(checkpoint['classes']))
model.load_state_dict(checkpoint['model_state'])
model.eval()

# Process audio file
embeddings = music_embedding('song.mp3')  # Shape: [T, 1024]
x = torch.from_numpy(embeddings).unsqueeze(0)  # Add batch dim

# Get predictions
with torch.no_grad():
    class_logits, transition_logits = model(x)
    
# Convert to probabilities
class_probs = torch.sigmoid(class_logits)
transition_probs = torch.sigmoid(transition_logits)
```

## 📊 Dataset Format

### Directory Structure
```
Dataset/
├── meta/           # JSON files with section annotations
│   ├── song1.json
│   ├── song2.json
│   └── ...
├── tensors/        # Pre-computed MERT embeddings
│   ├── song1.pt
│   ├── song2.pt
│   └── ...
└── dataset_config.json  # Train/validation split
```

### Annotation Format (JSON)
```json
[
  {
    "section_type": "Intro",
    "start_time": "00:00.000",
    "end_time": "00:15.500"
  },
  {
    "section_type": "Verse 1", 
    "start_time": "00:15.500",
    "end_time": "00:45.200"
  }
]
```

### Supported Section Types
The model recognizes these canonical section types:
- **Intro**: Song introduction
- **Verse**: Main narrative sections
- **Chorus**: Repeated refrain sections  
- **Bridge**: Contrasting middle sections
- **Outro**: Song conclusion
- **Pre-Chorus**: Build-up before chorus
- **Post-Chorus**: Follow-up after chorus

## 🔧 Configuration

### Model Hyperparameters
```python
# Default architecture (in model.py)
MusicTransformer(
    num_classes=7,      # Number of section types
    input_dim=1024,     # MERT embedding dimension
    hidden_dim=512,     # Transformer hidden size
    ffn_dim=2048,       # Feed-forward network size
    num_heads=8,        # Multi-head attention heads
    num_layers=6,       # Transformer encoder layers
    dropout=0.1         # Dropout rate
)
```

### Training Parameters
```python
# Key training settings (in train.py)
batch_size = 2
learning_rate = 2e-4
weight_decay = 1e-4
epochs = 30
gradient_clipping = 1.0
```

## 📈 Evaluation Metrics

The model outputs detailed visualizations including:

1. **Transition Probability Timeline**: Shows likelihood of section changes over time
2. **Section Classification Heatmap**: Per-class probabilities across the song
3. **Ground Truth Comparison**: Overlays predicted vs. actual section boundaries
4. **Peak Detection**: Automatically identifies transition points
5. **Segment Analysis**: Outputs structured JSON with detected sections

### Sample Output
```json
{"name": "Verse", "start_time_s": 15.5, "end_time_s": 45.2}
{"name": "Chorus", "start_time_s": 45.2, "end_time_s": 75.8}
{"name": "Verse", "start_time_s": 75.8, "end_time_s": 105.1}
```

## 🛠️ Advanced Usage

### Custom Dataset Preparation

1. **Prepare audio files** in common formats (MP3, WAV, FLAC)
2. **Create annotations** following the JSON format above
3. **Generate embeddings**:
   ```python
   from music_embedding import music_embedding
   embeddings = music_embedding('song.mp3')
   torch.save(embeddings, 'Dataset/tensors/song.pt')
   ```
4. **Update dataset_config.json** with train/val splits

### Model Customization

```python
# Custom model configuration
from model import MusicTransformer

model = MusicTransformer(
    num_classes=10,        # More section types
    hidden_dim=768,        # Larger model
    num_layers=12,         # Deeper architecture
    dropout=0.2            # Higher regularization
)
```

### Loss Function Options

The training script supports multiple loss configurations:
- **Standard BCE**: Balanced binary cross-entropy
- **Weighted BCE**: Handles class imbalance
- **Focal Loss**: Focuses on hard examples (commented out)

## 🔍 Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or sequence length
2. **Missing MERT model**: First run will download ~1.3GB model automatically
3. **Audio loading errors**: Ensure librosa can read your audio format
4. **Inconsistent results**: Check that fps=10.7 matches your embedding rate

### Performance Tips

- **Use GPU**: Significantly faster training and inference
- **Batch processing**: Process multiple files together when possible  
- **Pre-compute embeddings**: Avoid re-extracting MERT features
- **Optimize sequence length**: Trim very long songs if memory constrained

## 📚 Dependencies

### Core Requirements
- `torch >= 1.9.0`
- `transformers >= 4.20.0`
- `librosa >= 0.9.0`
- `numpy >= 1.21.0`
- `matplotlib >= 3.5.0`
- `scipy >= 1.7.0`

### Optional Dependencies
- `jupyter`: For interactive notebooks
- `tensorboard`: Training visualization
- `torchaudio`: Alternative audio loading

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup
```bash
# Install in development mode
pip install -e .

# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **MERT Model**: [m-a-p/MERT-v1-330M](https://huggingface.co/m-a-p/MERT-v1-330M) for audio embeddings
- **Transformer Architecture**: Based on PyTorch's transformer implementation
- **Dataset**: Thanks to all contributors who provided music annotations

## 📞 Contact

- **Author**: [Your Name]
- **Email**: [your.email@domain.com]
- **Project Link**: [https://github.com/yourusername/music-transformer](https://github.com/yourusername/music-transformer)

## 🔬 Research

If you use this work in your research, please cite:

```bibtex
@software{music_transformer_2024,
  author = {Your Name},
  title = {Music Structure Analysis Transformer},
  url = {https://github.com/yourusername/music-transformer},
  year = {2024}
}
```

---

**Note**: This model is designed for research and educational purposes. For commercial applications, please ensure you have appropriate licenses for the audio content you're analyzing.
