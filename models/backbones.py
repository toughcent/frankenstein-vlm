import torch
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, AutoModelForCausalLM

# --- Configuration ---
DINO_MODEL_PATH = "facebook/dinov3-vits16-pretrain-lvd1689m" 
GEMMA_MODEL_PATH = "google/gemma-3-270m-it"  

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# --- Load and Test the Vision Encoder ---
print("\n--- Loading Vision Model ---")
vision_processor = AutoImageProcessor.from_pretrained(DINO_MODEL_PATH)
vision_encoder = AutoModel.from_pretrained(
    DINO_MODEL_PATH,
    trust_remote_code=True
).to(DEVICE)
print("Vision model loaded successfully.")

dummy_image = torch.randn(1, 3, 224, 224).to(DEVICE)

with torch.no_grad():
    outputs = vision_encoder(dummy_image)
    vision_features = outputs.last_hidden_state

print(f"Vision features shape: {vision_features.shape}")
VISION_HIDDEN_DIM = vision_features.shape[-1]
print(f"Detected Vision Hidden Dimension: {VISION_HIDDEN_DIM}")

# --- Load and Test the LLM ---
print("\n--- Loading Language Model ---")
tokenizer = AutoTokenizer.from_pretrained(GEMMA_MODEL_PATH)
llm = AutoModelForCausalLM.from_pretrained(
    GEMMA_MODEL_PATH,
    device_map=DEVICE,
    attn_implementation='eager',
)
print("Language model loaded successfully.")

dummy_input_ids = tokenizer("Hello, world!", return_tensors="pt").input_ids.to(DEVICE)
with torch.no_grad():
    outputs = llm(input_ids=dummy_input_ids)

LLM_HIDDEN_DIM = llm.config.hidden_size
print(f"Detected LLM Hidden Dimension: {LLM_HIDDEN_DIM}")