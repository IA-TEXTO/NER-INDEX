import paddle

print(f"Paddle: {paddle.__version__}")
print(f"CUDA compilado: {paddle.is_compiled_with_cuda()}")
print(f"Dispositivo: {paddle.device.get_device()}")

if not paddle.is_compiled_with_cuda():
    raise RuntimeError("PaddlePaddle GPU não está instalado.")

paddle.utils.run_check()
print("Paddle GPU OK")
