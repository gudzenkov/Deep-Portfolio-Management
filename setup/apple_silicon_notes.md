# Apple Silicon (M1/M2/M3) Setup Notes

## TensorFlow on Apple Silicon

**Good news!** You don't need `tensorflow-gpu` on Apple Silicon Macs. Here's why:

### What's Different on Apple Silicon

1. **No CUDA Support**: Apple Silicon doesn't support NVIDIA CUDA
2. **Built-in GPU Acceleration**: TensorFlow uses **Metal Performance Shaders (MPS)** for GPU acceleration
3. **Single Package**: Regular `tensorflow` includes Apple Silicon optimizations

### GPU Acceleration Setup

TensorFlow will automatically use your M1/M2/M3 GPU via Metal:

```python
import tensorflow as tf

# Check if Metal (GPU) is available
print("GPU Available: ", len(tf.config.experimental.list_physical_devices('GPU')) > 0)
print("Built with CUDA: ", tf.test.is_built_with_cuda())  # Should be False
print("Devices: ", tf.config.list_physical_devices())
```

### Force GPU Usage (if needed)

```python
# Force operations to run on GPU
with tf.device('/GPU:0'):
    # Your model operations here
    pass

# Or set memory growth (recommended)
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)
```

### Performance Tips for Apple Silicon

1. **Use ARM-optimized packages**:
   ```bash
   # Install Apple's optimized packages if available
   uv sync  # Our pyproject.toml is already optimized
   ```

2. **Enable mixed precision** (for M1 Pro/Max/Ultra):
   ```python
   policy = tf.keras.mixed_precision.Policy('mixed_float16')
   tf.keras.mixed_precision.set_global_policy(policy)
   ```

3. **Monitor GPU usage**:
   ```bash
   # In terminal, watch GPU usage
   sudo powermetrics --samplers gpu_power -n 1 -i 1000
   ```

### Installation Commands for Apple Silicon

```bash
# Standard installation (includes Apple GPU support)
uv sync --dev

# No need for GPU extras on macOS
# uv sync --extra gpu  # ← Skip this on macOS

# Test GPU availability
uv run python -c "import tensorflow as tf; print('GPU Available:', len(tf.config.experimental.list_physical_devices('GPU')) > 0)"
```

### Common Issues & Solutions

1. **"No GPU devices found"**:
   - Update to latest TensorFlow: `uv add "tensorflow>=2.12.0"`
   - Restart Python kernel

2. **Performance slower than expected**:
   - Check Activity Monitor → GPU tab
   - Ensure you're not running other GPU-intensive apps
   - Use `tf.config.experimental.set_memory_growth()` to avoid memory issues

3. **Model loading errors**:
   - Some old models may need retraining on Apple Silicon
   - Use `tf.saved_model.load()` instead of pickle for model persistence

### Verification Script

Create and run this test:

```python
# test_gpu.py
import tensorflow as tf
import numpy as np

print("TensorFlow version:", tf.__version__)
print("Built with Apple Silicon optimizations:", tf.test.is_built_with_cuda() == False)

# List all devices
print("Available devices:")
for device in tf.config.list_physical_devices():
    print(f"  {device}")

# Simple computation test
if len(tf.config.experimental.list_physical_devices('GPU')) > 0:
    with tf.device('/GPU:0'):
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[2.0, 1.0], [1.0, 2.0]])
        c = tf.matmul(a, b)
        print("GPU computation successful:", c.numpy())
else:
    print("No GPU detected, using CPU")
```

Run with: `uv run python test_gpu.py`
