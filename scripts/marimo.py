#!/usr/bin/env python3
"""
Development server startup script for DPM project.
Starts both Marimo server and Claude Code ACP WebSocket bridge.
"""

import subprocess
import sys
import time
import signal
import os
import requests
from pathlib import Path


def main():
    """Start both Marimo server and Claude Code ACP WebSocket bridge."""
    print("🚀 Starting DPM Development Server...")
    print("   - Marimo server (headless)")
    print("   - Claude Code ACP WebSocket bridge")
    print()

    processes = []

    try:
        # Start Marimo server in headless mode
        print("📚 Starting Marimo server...")
        marimo_process = subprocess.Popen(
            ["uv", "run", "python", "-m", "marimo", "edit", "--headless", "--host", "0.0.0.0", "--port", "8080", "--no-token"],
            cwd=Path(__file__).parent.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        processes.append(marimo_process)

        # Wait for Marimo to be ready
        print("   Waiting for Marimo server to be ready...")
        marimo_ready = False
        for i in range(30):  # Wait up to 30 seconds
            try:
                response = requests.get("http://localhost:8080", timeout=1)
                if response.status_code == 200:
                    marimo_ready = True
                    break
            except (requests.exceptions.RequestException, requests.exceptions.ConnectionError):
                pass
            time.sleep(1)

        if not marimo_ready:
            print("   ⚠️  Marimo server didn't start properly")
            # Show any error output
            if marimo_process.poll() is not None:
                stderr_output = marimo_process.stderr.read() if marimo_process.stderr else "No error output"
                print(f"   ❌ Marimo error: {stderr_output}")
            raise Exception("Failed to start Marimo server")

        print("   ✅ Marimo server is ready!")

        # Start Claude Code ACP WebSocket bridge
        print("🤖 Starting Claude Code ACP WebSocket bridge...")
        acp_process = subprocess.Popen(
            ["npx", "stdio-to-ws", "npx @zed-industries/claude-code-acp", "--port", "3017"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        processes.append(acp_process)

        print()
        print("✅ Development server is running!")
        print("   📚 Marimo: http://localhost:8080")
        print("   🤖 Claude ACP: ws://localhost:3017")
        print()
        print("Press Ctrl+C to stop all services...")

        # Wait for processes
        while True:
            time.sleep(1)
            # Check if any process has died
            for i, process in enumerate(processes):
                if process.poll() is not None:
                    # Show error output if process failed
                    stderr_output = process.stderr.read().decode('utf-8') if process.stderr else "No error output"
                    stdout_output = process.stdout.read().decode('utf-8') if process.stdout else "No output"
                    print(f"⚠️  Process {i} has stopped with exit code {process.returncode}")
                    if stderr_output.strip():
                        print(f"❌ Error: {stderr_output.strip()}")
                    if stdout_output.strip():
                        print(f"📝 Output: {stdout_output.strip()}")
                    raise KeyboardInterrupt

    except KeyboardInterrupt:
        print("\n🛑 Stopping development server...")

        # Terminate all processes
        for process in processes:
            try:
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()

        print("✅ All services stopped.")
        sys.exit(0)


if __name__ == "__main__":
    main()
