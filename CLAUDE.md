# Adaptive Attention Implementation

## Project Overview
This repository contains a PyTorch implementation of the Adaptive Attention mechanism for image captioning, based on the paper "Knowing When to Look: Adaptive Attention via A Visual Sentinel for Image Captioning" (https://arxiv.org/pdf/1612.01887.pdf).

## Codebase Structure

### Files
- `adaptive_attention.py` - Main implementation file containing all model components
- `README.md` - Basic project description and paper reference

### Key Components

#### Core Classes
1. **AdaptiveAttention** (`adaptive_attention.py:17-51`)
   - Implements the adaptive attention mechanism
   - Computes attention weights over image regions
   - Integrates visual sentinel for determining when to attend to image vs language model

2. **ExtendedLSTM** (`adaptive_attention.py:53-62`)
   - Enhanced LSTM cell with visual sentinel integration
   - Processes combined word embeddings and global image features

3. **VisualSentinel** (`adaptive_attention.py:64-76`)
   - Generates sentinel vector for adaptive attention
   - Gates information flow based on input and hidden states

4. **AdaptiveAttentionLSTMNetwork** (`adaptive_attention.py:78-90`)
   - Complete network combining all components
   - Produces vocabulary predictions for caption generation

#### Utility Functions
- `get_start_states()` (`adaptive_attention.py:103-107`) - Initializes LSTM hidden and cell states
- `main()` (`adaptive_attention.py:93-101`) - Test function for model verification

## Dependencies

### Python Libraries
- **torch** - Core PyTorch framework
- **torch.nn** - Neural network modules
- **torch.nn.functional** - Functional operations (softmax, etc.)

### System Requirements
- CUDA-capable GPU (optional, falls back to CPU)
- Python 3.x
- PyTorch (version not specified, likely 1.x or 2.x compatible)

## Configuration Parameters

### Model Hyperparameters
- `HIDDEN_DIM`: 512 - LSTM hidden state dimension
- `N_IMAGE_DESCRIPTOR`: 49 - Number of spatial image features (7x7 grid)
- `IMAGE_RAW_DIM`: 2048 - Raw image feature dimension
- `EMB_DIM`: 512 - Word embedding dimension
- `N_VOCAB`: 40,000 - Vocabulary size for caption generation (60,000 for hashtags)

### Hardware Configuration
- Default CUDA device: GPU 3 (hardcoded in line 2)
- Automatic fallback to CPU if CUDA unavailable

## Technical Implementation Details

### Attention Mechanism
The implementation follows equations from the original paper:
- Equation 6: Image-text attention computation
- Equation 7: Attention weight normalization
- Equation 8: Context vector calculation
- Equations 9-12: Visual sentinel and adaptive attention

### Model Architecture Flow
1. Input: Image features V (49 x 2048) and word embeddings
2. ExtendedLSTM processes sequential inputs with visual sentinel
3. AdaptiveAttention computes context vectors using both image features and sentinel
4. Final MLP projects to vocabulary space for word prediction

## Testing
Run the test function with:
```bash
python adaptive_attention.py
```

This executes a forward pass with random inputs (batch size 32) to verify model functionality.

## Notes for Development

### Current State
- Implementation complete for core adaptive attention mechanism
- Model uses cross-entropy loss (comment in line 89)
- Test script available for basic functionality verification

### Potential Improvements
- Add training loop implementation
- Include data loading utilities
- Implement beam search for caption generation
- Add evaluation metrics (BLEU, METEOR, CIDEr)
- Make CUDA device configurable via command line
- Add model checkpointing and loading functionality

### Code Style
- Uses functional programming style for operations
- Parameter initialization with random values
- Device management handled globally
- Comments reference paper equations for clarity