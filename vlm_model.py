import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image

# 1. Define the exact model and the specific stable version (revision)
model_id = "vikhyatk/moondream2"
stable_version = "2024-08-26"

print("1. Initializing Tokenizer (The Translator)...")
# The tokenizer translates English words into numbers the AI can process.
tokenizer = AutoTokenizer.from_pretrained(model_id, revision=stable_version)

print("2. Loading Moondream2 in FP16 (3.6GB VRAM Mode)...")
# We use the AutoModelForCausalLM Class blueprint to build our model Object.
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,         # Allows the author's custom architecture to run
    revision=stable_version,        # Locks in a specific, unbroken version of the code
    torch_dtype=torch.float16,      # The New Hack: Forces 16-bit math to fit in 4GB VRAM
    device_map={"": "cuda"}         # Forces the Object directly onto your NVIDIA GPU
)
print("Model loaded successfully into VRAM!")

def analyze_image(image_path):
    """
    This function takes an image path, converts the image into numbers,
    and asks the AI model Object to analyze it using its built-in Methods.
    """
    print(f"Analyzing {image_path}...")
    
    # Create an Image Object using the Pillow (PIL) library
    image = Image.open(image_path)
    
    # Tell the model Object to execute its 'encode_image' method
    enc_image = model.encode_image(image)
    
    prompt = "Describe the anatomical structures and any visible anomalies."
    
    # Tell the model Object to execute its 'answer_question' method
    return model.answer_question(enc_image, prompt, tokenizer)

# --- TESTING BLOCK ---
if __name__ == "__main__":
    from PIL import ImageDraw
    # Generate a dummy image to test the pipeline
    img = Image.new('RGB', (224, 224), color='black')
    d = ImageDraw.Draw(img)
    d.text((10,10), "Test Medical Scan", fill="white")
    img.save("test_scan.jpg")
    
    print("\n--- Running Inference Test ---")
    result = analyze_image("test_scan.jpg")
    print(f"RESULT: {result}")