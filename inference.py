# FILE: inference.py (Final Corrected Version)

import torch
from pathlib import Path
from PIL import Image

# Adjust these imports to your project structure
from models.backbones import llm, tokenizer, vision_encoder, vision_processor, VISION_HIDDEN_DIM, LLM_HIDDEN_DIM
from models.vlm import VisionLanguageModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SFT_CHECKPOINT_DIR = Path("checkpoints_sft")
# --- IMPORTANT: Update these paths to your final trained checkpoint ---
FINAL_EPOCH = 5 # Your model was trained for 1 epoch
FINAL_STEP = 10166 # The step number of your final checkpoint
# ---
CHECKPOINT_PATH = SFT_CHECKPOINT_DIR / f"vlm_sft_checkpoint_epoch{FINAL_EPOCH}_step{FINAL_STEP}.pt"
LORA_PATH = SFT_CHECKPOINT_DIR / f"lora_epoch{FINAL_EPOCH}_step{FINAL_STEP}"

def setup_tokenizer(tokenizer_to_setup):
    print("=== CONFIGURING TOKENIZER ===")
    special_tokens = ["<image>", "<start_of_turn>", "<end_of_turn>"]
    tokens_to_add = [tok for tok in special_tokens if tok not in tokenizer_to_setup.get_vocab()]
    if tokens_to_add:
        tokenizer_to_setup.add_special_tokens({"additional_special_tokens": tokens_to_add})
    
    if tokenizer_to_setup.pad_token is None:
        tokenizer_to_setup.pad_token = tokenizer_to_setup.eos_token
    print("Tokenizer configured.")
    return tokenizer_to_setup

def prepare_prompt_and_image(text_prompt, image_path, configured_tokenizer, vision_proc):
    prompt_string = (
        f"<start_of_turn>user\n<image>\n{text_prompt}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    inputs = configured_tokenizer(prompt_string, return_tensors="pt")
    image = Image.open(image_path).convert("RGB")
    pixel_values = vision_proc(images=image, return_tensors="pt")["pixel_values"]
    return inputs.to(DEVICE), pixel_values.to(DEVICE)

def main():
    configured_tokenizer = setup_tokenizer(tokenizer)
    model = VisionLanguageModel(vision_encoder, llm, configured_tokenizer, VISION_HIDDEN_DIM, LLM_HIDDEN_DIM).to(DEVICE)
    model.eval()

    try:
        # Use map_location to ensure checkpoint loads to the correct device
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.projection.load_state_dict(ckpt["projection_state_dict"])
        print("Projection head loaded.")
        
        model.llm.load_adapter(LORA_PATH, adapter_name='default')
        model.llm.set_adapter('default')
        print("LoRA adapters loaded.")
    except Exception as e:
        print(f"Error loading weights: {e}")
        return

    text_prompt = "Describe the image in full detail."
    image_path = "Screenshot 2025-09-04 221016.png"
    # image_path = 'unnamed.jpg'
    inputs, pixel_values = prepare_prompt_and_image(text_prompt, image_path, configured_tokenizer, vision_processor)

    print("\n=== GENERATING RESPONSE ===")
    with torch.no_grad():
        model_inputs = model(
            pixel_values=pixel_values,
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask
        )
        
        output_ids = model.llm.generate(
            **model_inputs,
            max_new_tokens=512,
            eos_token_id=configured_tokenizer.convert_tokens_to_ids("<end_of_turn>"),
            pad_token_id=configured_tokenizer.pad_token_id,
            do_sample=True,
            temperature=0.6,
            top_p=0.9
        )

    response_ids = output_ids[0]
    response_text = configured_tokenizer.decode(response_ids, skip_special_tokens=True)

    print(f"\nPrompt: {text_prompt}")
    print(f"Model Response: {response_text.strip()}")

if __name__ == "__main__":
    main()