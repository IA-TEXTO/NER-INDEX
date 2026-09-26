import torch

print(f"PyTorch: {torch.__version__}")
print(f"CUDA compilado: {torch.version.cuda}")
print(f"CUDA disponível: {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    raise RuntimeError("PyTorch CUDA não encontrou uma GPU NVIDIA.")

print(f"Dispositivo: {torch.cuda.get_device_name(0)}")
torch.zeros(1, device="cuda")
print("PyTorch GPU OK")
