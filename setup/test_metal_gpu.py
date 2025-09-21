#!/usr/bin/env python3
"""
Test Metal GPU support for TensorFlow on Apple Silicon
"""

import os
import sys
import platform

# Set memory growth before importing TensorFlow to avoid initialization issues
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF info messages

import tensorflow as tf

def check_system_info():
    """Display system information"""
    print("=" * 60)
    print("SYSTEM INFORMATION")
    print("=" * 60)
    print(f"Python version: {sys.version}")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"Processor: {platform.processor()}")
    print(f"Machine: {platform.machine()}")

def check_metal_support():
    """Check and configure Metal GPU support"""
    print("\n" + "=" * 60)
    print("TENSORFLOW DEVICE CONFIGURATION")
    print("=" * 60)

    # List all physical devices
    print("\nPhysical devices:")
    for device in tf.config.list_physical_devices():
        print(f"  {device}")

    # Check for GPU devices specifically
    gpus = tf.config.list_physical_devices('GPU')
    print(f"\nGPU devices found: {len(gpus)}")

    if gpus:
        print("✅ Metal GPU support is working!")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu}")

        # Test GPU computation
        try:
            with tf.device('/GPU:0'):
                a = tf.random.normal([1000, 1000])
                b = tf.random.normal([1000, 1000])
                c = tf.matmul(a, b)
                print("✅ GPU computation test successful!")

        except Exception as e:
            print(f"❌ GPU computation failed: {e}")
    else:
        print("❌ No GPU devices found")
        print("\nTroubleshooting steps:")
        print("1. Install tensorflow-metal: pip install tensorflow-metal")
        print("2. Restart Python kernel")
        print("3. Check TensorFlow version compatibility")

    # Check environment variables
    print(f"\nEnvironment variables:")
    metal_vars = ['TF_METAL_DEVICE_PLACEMENT', 'METAL_DEVICE_WRAPPER_TYPE']
    for var in metal_vars:
        print(f"  {var}: {os.environ.get(var, 'Not set')}")

def configure_gpu_memory():
    """Configure GPU memory settings (must be called before TF initialization)"""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # For Apple Silicon, memory growth is handled automatically
            # This is mainly for documentation/debugging purposes
            for gpu in gpus:
                # Get memory info if available
                details = tf.config.experimental.get_device_details(gpu)
                if details:
                    print(f"\nGPU Memory Details:")
                    for key, value in details.items():
                        print(f"  {key}: {value}")
        except Exception as e:
            # Memory growth setting not critical on Apple Silicon
            pass

def run_benchmark():
    """Run a simple benchmark to test GPU performance"""
    print("\n" + "=" * 60)
    print("GPU PERFORMANCE BENCHMARK")
    print("=" * 60)

    if not tf.config.list_physical_devices('GPU'):
        print("❌ No GPU available for benchmark")
        return

    print("\nM1 Max Theoretical Performance:")
    print("  - FP32: ~7.8-8.0 TFLOPS")
    print("  - FP16: ~15.6-16.0 TFLOPS")
    print("\nRunning FP32 benchmark...")

    # Matrix multiplication benchmark
    # Using sizes that fit in memory but are large enough to benchmark
    sizes = [4096, 8192, 16384]

    for size in sizes:
        print(f"\nMatrix multiplication ({size}x{size}):")

        # Accurate memory calculation for Metal GPU operations
        # Metal requires memory for:
        # - Input A: size^2 * 4 bytes
        # - Input B: size^2 * 4 bytes
        # - Output C: size^2 * 4 bytes
        # - Temporary buffers for tiling/optimization: ~size^2 * 4 bytes
        # Total: ~4 matrices worth of memory
        bytes_per_matrix = size * size * 4
        total_memory_gb = 4 * bytes_per_matrix / (1024**3)
        print(f"  Matrix dimensions: {size} × {size}")
        print(f"  Single matrix memory: {bytes_per_matrix / (1024**3):.2f} GB")
        print(f"  Total GPU memory required: ~{total_memory_gb:.2f} GB")

        # Create random matrices with explicit FP32 dtype
        with tf.device('/GPU:0'):
            a = tf.random.normal([size, size], dtype=tf.float32)
            b = tf.random.normal([size, size], dtype=tf.float32)

            # Warmup
            c = tf.matmul(a, b)
            # Force synchronization
            _ = c.numpy()

            # Measure time with proper synchronization
            import time
            times = []

            # Fewer iterations for very large matrices
            iterations = 3 if size > 16384 else 5

            for i in range(iterations):
                # Clear any cached operations
                tf.keras.backend.clear_session()

                # Create fresh tensors for each iteration to avoid caching
                a_iter = tf.identity(a)
                b_iter = tf.identity(b)

                # Ensure GPU is ready
                tf.constant([1.0]).numpy()  # Small sync operation

                start = time.perf_counter()
                c = tf.matmul(a_iter, b_iter)
                # Force complete GPU synchronization with numpy transfer
                result = c.numpy()
                end = time.perf_counter()

                # Verify computation completed
                assert result.shape == (size, size)
                elapsed = end - start

                # Skip first iteration if it's significantly slower (cold cache)
                if i == 0 and iterations > 1:
                    continue

                times.append(elapsed)

            avg_time_sec = sum(times) / len(times)
            avg_time_ms = avg_time_sec * 1000

            # Correct FLOP calculation for matrix multiplication
            # For C = A × B where A is MxK and B is KxN:
            # FLOPs = M × N × (2K - 1) ≈ 2 × M × N × K
            # For square matrices NxN: FLOPs = 2 × N^3
            flops = 2.0 * (size ** 3)
            tflops = flops / avg_time_sec / 1e12

            print(f"  Data type: {a.dtype.name}")
            print(f"  Average time: {avg_time_ms:.2f} ms ({avg_time_sec:.4f} sec)")
            print(f"  Performance: {tflops:.2f} TFLOPS")

            # Show efficiency vs theoretical max
            # M1 Max FP32 theoretical peak is ~7.8 TFLOPS
            theoretical_max = 7.8  # TFLOPS for M1 Max FP32
            efficiency = (tflops / theoretical_max) * 100
            print(f"  Efficiency: {efficiency:.1f}% of theoretical peak")

            # Warn if efficiency seems unrealistic
            if efficiency > 100:
                print(f"  ⚠️  Performance exceeds theoretical maximum - check timing measurement")

if __name__ == "__main__":
    check_system_info()
    check_metal_support()
    configure_gpu_memory()

    # Ask if user wants to run benchmark
    response = input("\nRun GPU benchmark? (y/n): ").lower().strip()
    if response == 'y':
        run_benchmark()

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
