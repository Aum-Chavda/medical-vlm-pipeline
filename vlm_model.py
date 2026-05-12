 
import os
# Hack 1: Prevent 'Parking Lot' fragmentation
# 'expandable_segments' allows PyTorch to use memory in smaller, flexible chunks
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image

class MedicalVLM:
    def __init__(self):
        # 1. Reset peak stats at the very start of the object's life
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        self.model_id = "vikhyatk/moondream2"
        self.stable_version = "2024-08-26"

        print("1. Initializing Tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            revision=self.stable_version,
        )

        print("2. Loading Model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            revision=self.stable_version,
            torch_dtype=torch.float16,
            device_map={"": "cuda"},
        )

        # 2. Monitor memory immediately after the 'Blueprint' is loaded into VRAM
        self.report_memory("After Loading Model")

    def report_memory(self, stage_name):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            wasted = reserved - allocated  # <--- This is your "Reserved Unallocated"
        else:
            allocated = 0.0
            reserved = 0.0
            wasted = 0.0

        print(f"--- {stage_name} ---")
        print(f"Used by AI: {allocated:.2f} MB")
        print(f"Reserved:   {reserved:.2f} MB")
        print(f"WASTED:     {wasted:.2f} MB")  # This should be as close to 0 as possible

    def analyze_image(self, image_path):
        image = Image.open(image_path)

        with torch.no_grad():
            enc_image = self.model.encode_image(image)
            result = self.model.answer_question(enc_image, "Analyze.", self.tokenizer)

        # Hack 2: The Manual Flush
        # 1. Delete temporary math tensors
        del enc_image
        # 2. Force PyTorch to release 'Reserved' memory back to Ubuntu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.report_memory("Post-Inference (After Flush)")
        return result

if __name__ == "__main__":
    from PIL import ImageDraw
    
    # --- STEP A: Create the physical image file ---
    print("Creating test image...")
    # Create a 224x224 pixel black square
    img = Image.new('RGB', (224, 224), color='black')
    
    # Use the 'Draw' tool to write text on the image
    d = ImageDraw.Draw(img)
    d.text((10, 10), "Test Medical Scan - Ubuntu", fill="white")
    
    # Save it to your current folder
    img.save("test_scan.jpg")
    print("✅ Image 'test_scan.jpg' generated in your folder.")

    # --- STEP B: Initialize the AI Object ---
    vision_ai = MedicalVLM()
    
    # --- STEP C: Run the analysis ---
    print("\n--- Running Inference Test ---")
    result = vision_ai.analyze_image("test_scan.jpg")
    
    print(f"\nAI ANALYSIS RESULT: {result}")