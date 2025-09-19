# FILE: dataloader.py

import torch
from torch.utils.data import Dataset
from datasets import load_dataset, concatenate_datasets, load_from_disk
from PIL import Image
import json
from io import BytesIO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

class LazyVLMDataset(Dataset):
    def __init__(self, processor, tokenizer, split="train"):
        cache_path = PROJECT_ROOT / f"unified_dataset_{split}"
        if cache_path.exists():
            print(f"Loading cached unified dataset from {cache_path}...")
            self.dataset = load_from_disk(str(cache_path))
        else:
            print("Building unified dataset (this may take a while)...")
            # Load RLHF-V
            rlhf_v = load_dataset(
                "parquet",
                data_files=str(PROJECT_ROOT / "RLHF-V-Dataset/RLHF-V-Dataset.parquet"),
                split=split,
            )
            def unify_rlhf(sample):
                text = json.loads(sample["text"])
                return {
                    "prompt_text": text["question"],
                    "chosen_response": text["chosen"],
                    "image_bytes": sample["image"]["bytes"],
                }
            rlhf_v = rlhf_v.map(unify_rlhf, remove_columns=rlhf_v.column_names)

            # Load RLAIF-V
            rlaif_v = load_dataset(
                "parquet",
                data_files=str(PROJECT_ROOT / "RLAIF-V-Dataset/RLAIF-V-Dataset_*.parquet"),
                split=split,
            )
            def unify_rlaif(sample):
                return {
                    "prompt_text": sample["question"],
                    "chosen_response": sample["chosen"],
                    "image_bytes": sample["image"]["bytes"],
                }
            rlaif_v = rlaif_v.map(unify_rlaif, remove_columns=rlaif_v.column_names)

            # Concatenate
            self.dataset = concatenate_datasets([rlhf_v, rlaif_v])
            self.dataset.save_to_disk(str(cache_path))
            print(f"Unified dataset cached at {cache_path}")

        self.processor = processor
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        image = Image.open(BytesIO(sample["image_bytes"])).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)

        # ==================================================================
        # CRITICAL FIX 1: The <image> token is now added to the prompt.
        # The model needs a placeholder in the text to know where the
        # visual information belongs.
        # ==================================================================
        prompt = (
            f"<start_of_turn>user\n<image>\n{sample['prompt_text']}<end_of_turn>\n"
            f"<start_of_turn>model\n{sample['chosen_response']}<end_of_turn>" # Added end_of_turn for model
        )
        return {"pixel_values": pixel_values, "prompt": prompt}


def vlm_sft_collate_fn(batch, tokenizer, max_length=1024):
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    prompts = [item['prompt'] for item in batch]

    text_inputs = tokenizer(
        prompts,
        padding="longest",
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )
    
    input_ids = text_inputs.input_ids
    attention_mask = text_inputs.attention_mask
    labels = input_ids.clone()

    # ==================================================================
    # CRITICAL FIX 2: Robust label masking.
    # This new logic works with token IDs directly, preventing misalignment
    # from padding or string manipulation. The model only learns to predict
    # the tokens that come after the "<start_of_turn>model\n" sequence.
    # ==================================================================

    # Find the token sequence for the model's turn prompt
    model_prompt_tokens = tokenizer(
        "<start_of_turn>model\n",
        add_special_tokens=False
    ).input_ids

    for i in range(input_ids.size(0)):
        # Find where the model's response begins
        input_ids_list = input_ids[i].tolist()
        
        model_start_index = -1
        # Search for the model prompt token sequence
        for k in range(len(input_ids_list) - len(model_prompt_tokens)):
            if input_ids_list[k : k + len(model_prompt_tokens)] == model_prompt_tokens:
                model_start_index = k
                break
        
        if model_start_index != -1:
            # Mask all tokens up to and including the model prompt
            labels[i, : model_start_index + len(model_prompt_tokens)] = -100
        else:
            # If the model prompt is not found (e.g., due to truncation),
            # mask the entire sequence to be safe.
            labels[i, :] = -100

    # Ensure padding tokens are not included in loss calculation
    labels[labels == tokenizer.pad_token_id] = -100

    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }