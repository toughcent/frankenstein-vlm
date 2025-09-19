import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from pathlib import Path
import logging

from models.backbones import llm, tokenizer, vision_encoder, vision_processor, VISION_HIDDEN_DIM, LLM_HIDDEN_DIM
from models.vlm import VisionLanguageModel
from pretrain_data_util import VLMJsonlDataset, vlm_collate_fn

torch.cuda.empty_cache()

# --- Hyperparams ---
BATCH_SIZE = 2
ACCUM_STEPS = 8  
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

# --- Dataset + DataLoader ---
train_dataset = VLMJsonlDataset("cleaned_translated_dataset.jsonl", vision_processor, tokenizer)
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=lambda b: vlm_collate_fn(b, tokenizer)
)

# --- Model ---
model = VisionLanguageModel(
    vision_encoder, llm, tokenizer, VISION_HIDDEN_DIM, LLM_HIDDEN_DIM
).to(DEVICE)
model.train()

# --- Optimizer ---
optimizer = AdamW(model.projection.parameters(), lr=LR)

# --- Loss tracking ---
losses = []
total_steps = 1 + len(train_dataset)//BATCH_SIZE
# --- Checkpoint saving function ---
def save_checkpoint(step):
    ckpt_path = CHECKPOINT_DIR / f"vlm_checkpoint_step{step}.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "losses": losses
    }, ckpt_path)
    logging.info(f"---Checkpoint saved at step {step} → {ckpt_path}---")

# --- Training loop (1 epoch) ---
logging.critical("\n--- Starting Training ---")
optimizer.zero_grad()

for step, batch in enumerate(train_loader, start=1):
    pixel_values = batch["pixel_values"].to(DEVICE)
    # print(pixel_values.min(), pixel_values.max())
    input_ids = batch["input_ids"].to(DEVICE)
    # print(input_ids.min(), input_ids.max())
    attention_mask = batch["attention_mask"].to(DEVICE)
    labels = batch["labels"].to(DEVICE)

    outputs = model(
        pixel_values=pixel_values,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels
    )
    loss = outputs.loss / ACCUM_STEPS
    loss.backward()

    # Gradient accumulation
    if (step + 1) % ACCUM_STEPS == 0:
        optimizer.step()
        optimizer.zero_grad()

    scaled_loss = loss.item() * ACCUM_STEPS
    losses.append(scaled_loss)

    # Print loss every 100th step
    if step % 100 == 0:
        logging.info(f"Step {step + 1}/{total_steps}: Loss = {scaled_loss:.4f}")

    # Save checkpoint every 1000 batches
    if step % 1000 == 0:
        save_checkpoint(step)

save_checkpoint(step)
print("\n--- Training Complete ---")