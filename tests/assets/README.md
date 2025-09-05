# Test Assets

This directory contains test assets for the multimodal transformer demo.

## Sample Files

For testing purposes, you can create sample files here:

### Images
- `sample_face1.jpg` - Sample face image for testing
- `sample_face2.jpg` - Another sample face image for comparison

### Audio
- `sample_audio.wav` - Sample audio file for emotion analysis

### Text
- `sample_text.txt` - Sample text for summarization

## Creating Test Assets

### Sample Images
You can create simple test images using Python:
```python
from PIL import Image
import numpy as np

# Create a simple test image
img = Image.new('RGB', (224, 224), color='red')
img.save('sample_face1.jpg')
```

### Sample Audio
You can create test audio using librosa:
```python
import librosa
import soundfile as sf

# Generate a simple sine wave
sr = 16000
duration = 3.0
t = np.linspace(0, duration, int(sr * duration))
audio = np.sin(2 * np.pi * 440 * t)  # 440 Hz tone

sf.write('sample_audio.wav', audio, sr)
```

## Note
These are placeholder files for testing. In a real deployment, you would use actual sample data that represents the expected input types.
