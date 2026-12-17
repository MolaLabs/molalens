# Offline fixtures

Run `python fixtures/generate.py` from the workspace with NumPy, Pillow, PyArrow, ONNX, safetensors and PyTorch installed. The generated inputs are small enough to run through native Lens, the WASM worker and a registry sandbox. The intentionally broken images, mask, repeated names and empty turns exercise checks. Never load the pickle fixtures with pickle or PyTorch. The adapter in classes raises if invoked.

The 10 GB benchmark is generated separately. Its pages contain int64 zeros stored as sparse extents. It measures footer identification, not throughput reading 10 GB from a disk.
