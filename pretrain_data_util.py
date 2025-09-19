from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import torch
import json

class VLMJsonlDataset(Dataset):
    def __init__(self, jsonl_path, vision_processor, tokenizer):
        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                try:
                    ex = json.loads(line.strip())
                    if "translated_to" in ex:
                        ex.pop('translated_to')
                    self.samples.append(ex)
                except json.JSONDecodeError as e:
                    print(i+1, e)
                    continue

        self.vision_processor = vision_processor
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ex = self.samples[idx]

        # 1. Load image
        image_path = Path(ex["image"])
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.vision_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)

        # 2. Build prompt using the CORRECT special tokens
        conv = ex["conversations"]
        prompt = ""
        # Gemma's official instruction-tuning format is <start_of_turn>role\n...<end_of_turn>
        for turn in conv:
            role = "user" if turn["from"] == "human" else "model"
            prompt += f"<start_of_turn>{role}\n{turn['value']}<end_of_turn>\n"

        # For training, the final turn (the model's response) is what we want to predict.
        # We remove the final <end_of_turn> and trailing newline to follow convention,
        # and the tokenizer will often add a final EOS token anyway.
        if prompt.endswith("<end_of_turn>\n"):
            prompt = prompt[:-len("<end_of_turn>\n")]

        return {"pixel_values": image_tensor, "prompt": prompt}


def vlm_collate_fn(batch, tokenizer, max_length=512):
    # 1. Stack images
    pixel_values = [ex["pixel_values"] for ex in batch]
    pixel_values = torch.stack(pixel_values, dim=0)

    # 2. Collect prompts
    prompts = [ex["prompt"] for ex in batch]

    # 3. Tokenize with dynamic padding
    text_inputs = tokenizer(
        prompts,
        padding=True,  
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    # Labels = input_ids (can mask later if needed)
    labels = text_inputs["input_ids"].clone()

    return {
        "pixel_values": pixel_values,
        "input_ids": text_inputs["input_ids"],
        "attention_mask": text_inputs["attention_mask"],
        "labels": labels,
    }