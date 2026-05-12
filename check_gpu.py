import torch

def verify_environment():
    print("--- Environment Verification ---")
    print(f"PyTorch Version: {torch.__version__}")

    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")

    if cuda_available:
        print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"Total VRAM: {round(vram, 2)} GB")
    else:
        print("WARNING: CUDA is not available. PyTorch will use the CPU.")

if __name__ == "__main__":
    verify_environment()
