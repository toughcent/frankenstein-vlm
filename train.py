# FILE: train_sft.py

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
import logging
import matplotlib.pyplot as plt
import numpy as np
import os
from torch.amp import autocast, GradScaler
import time

from models.backbones import llm, tokenizer, vision_encoder, vision_processor, VISION_HIDDEN_DIM, LLM_HIDDEN_DIM
from models.vlm import VisionLanguageModel
from sft_data_util import LazyVLMDataset, vlm_sft_collate_fn

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.cuda.empty_cache()

# --- Tokenizer Setup ---
print("--- Configuring Tokenizer with Special Tokens ---")
special_tokens_to_add = ["<image>", "<start_of_turn>", "<end_of_turn>"]
tokenizer.add_special_tokens({"additional_special_tokens": special_tokens_to_add})
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print("Tokenizer configuration complete.")

# --- Hyperparams ---
BATCH_SIZE = 4
ACCUM_STEPS = 8
LR = 1e-5
NUM_EPOCHS = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_SEQ_LENGTH = 1024

# --- Paths ---
SFT_CHECKPOINT_DIR = Path("checkpoints_sft")
SFT_CHECKPOINT_DIR.mkdir(exist_ok=True)
LOSS_PLOT_PATH = SFT_CHECKPOINT_DIR / "sft_loss_plot.png"

RESUME_EPOCH = 5 
RESUME_STEP = 10166 

SFT_CHECKPOINT_TO_RESUME = SFT_CHECKPOINT_DIR / f"vlm_sft_checkpoint_epoch{RESUME_EPOCH}_step{RESUME_STEP}.pt"
LORA_ADAPTERS_TO_RESUME = SFT_CHECKPOINT_DIR / f"lora_epoch{RESUME_EPOCH}_step{RESUME_STEP}"

# Path for starting a brand new training run
PRETRAINED_CHECKPOINT_PATH = Path('checkpoints_pt') / "vlm_checkpoint_step100000.pt"

# --- Dataset + DataLoader ---
print("Creating lazy-loading dataset...")
train_dataset = LazyVLMDataset(vision_processor, tokenizer)
train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
    collate_fn=lambda x: vlm_sft_collate_fn(x, tokenizer, MAX_SEQ_LENGTH),
    pin_memory=True
)

# --- Model ---
print("Initializing VLM model...")
model = VisionLanguageModel(vision_encoder, llm, tokenizer, VISION_HIDDEN_DIM, LLM_HIDDEN_DIM).to(DEVICE)

# --- Optimizer & Scaler ---
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = AdamW(trainable_params, lr=LR)
scaler = GradScaler('cuda') if DEVICE == "cuda" else None
# --- State Initialization ---
current_step = 0
start_epoch = 1
losses = []
loss_steps = []

# --- Memory Management ---
def cleanup_memory():
    """Clean up GPU and system memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # gc.collect()

def log_memory_usage():
    """Log current memory usage."""
    if torch.cuda.is_available():
        memory_allocated = torch.cuda.memory_allocated() / 1024**3  
        memory_reserved = torch.cuda.memory_reserved() / 1024**3  
        print(f"GPU Memory: {memory_allocated:.2f}GB allocated, {memory_reserved:.2f}GB reserved",)

if SFT_CHECKPOINT_TO_RESUME is not None and SFT_CHECKPOINT_TO_RESUME.exists():
    print(f"\n--- Resuming Supervised Fine-Tuning from: {SFT_CHECKPOINT_TO_RESUME} ---")
    ckpt = torch.load(SFT_CHECKPOINT_TO_RESUME, map_location=DEVICE)

    # Load Projection Head and LoRA Adapters
    model.projection.load_state_dict(ckpt["projection_state_dict"])
    model.llm.load_adapter(LORA_ADAPTERS_TO_RESUME, adapter_name='default')
    model.llm.set_adapter('default')
    
    # Load Optimizer and Scaler states
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scaler and "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    
    # Restore training progress
    current_step = ckpt.get("step", 0)
    start_epoch = ckpt.get("epoch", 0) + 1
    losses = ckpt.get("losses", [])
    loss_steps = ckpt.get("loss_steps", [])    
    print(f"✓ Resumed successfully. Starting from Epoch {start_epoch}, Step {current_step + 1}. Best val loss so far: {best_val_loss:.4f}")
    del ckpt

elif PRETRAINED_CHECKPOINT_PATH.exists():
    print(f"\n--- Starting new SFT from pre-trained weights: {PRETRAINED_CHECKPOINT_PATH} ---")
    ckpt = torch.load(PRETRAINED_CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print("✓ Successfully loaded pre-trained weights for new SFT run.")
    del ckpt

else:
    print("\n--- WARNING: No checkpoint found. Starting SFT from scratch. ---")

total_training_steps = len(train_loader) * (NUM_EPOCHS - start_epoch) 
scheduler = CosineAnnealingLR(optimizer, T_max=total_training_steps, eta_min=0)
model.train()

# --- Optimizer ---
trainable_params = [p for p in model.parameters() if p.requires_grad]
total_trainable = sum(p.numel() for p in trainable_params)
print(f"Found {len(trainable_params)} trainable parameter groups.")
print(f"Total trainable parameters: {total_trainable:,}")

optimizer = AdamW(trainable_params, lr=LR, weight_decay=0.01)

# --- Mixed Precision Scaler ---
scaler = GradScaler('cuda') if DEVICE == "cuda" else None

# --- Enhanced checkpoint saving ---
def save_checkpoint(step, epoch, loss_history, step_history):
    """Save checkpoint with better organization."""
    checkpoint_data = {
        "projection_state_dict": model.projection.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "step": step,
        "epoch": epoch,
        "losses": loss_history,
        "loss_steps": step_history,
        "hyperparams": {
            "batch_size": BATCH_SIZE,
            "accum_steps": ACCUM_STEPS,
            "learning_rate": LR,
            "max_seq_length": MAX_SEQ_LENGTH
        }
    }
    
    lora_path = SFT_CHECKPOINT_DIR / f"lora_epoch{epoch}_step{step}"
    model.llm.save_pretrained(lora_path)
    
    ckpt_path = SFT_CHECKPOINT_DIR / f"vlm_sft_checkpoint_epoch{epoch}_step{step}.pt"
    torch.save(checkpoint_data, ckpt_path)
    
    print(f"--- SFT Checkpoint saved at step {step} (epoch {epoch}) ---")

def plot_losses(steps, loss_list, window_size: int = 100):
    if not loss_list: return
    plt.figure(figsize=(12, 6))
    losses_array = np.array(loss_list)
    steps_array = np.array(steps)

    if len(losses_array) >= window_size:
        moving_avg = np.convolve(losses_array, np.ones(window_size) / window_size, mode="valid")
        avg_steps = steps_array[window_size - 1:]
        plt.plot(avg_steps, moving_avg, label=f"Smoothed Loss (window={window_size})", color='red', linewidth=2)
        plt.plot(steps_array, losses_array, alpha=0.3, label="Raw Loss", color='blue')
    else:
        plt.plot(steps_array, losses_array, label="Loss", color='blue')

    plt.xlabel("Training Step")
    plt.ylabel("Loss")
    plt.title("Supervised Fine-Tuning Loss Curve")
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH)
    plt.close()


# --- Training Loop ---
logging.critical("\n--- Starting Optimized Supervised Fine-Tuning ---")
log_memory_usage()

total_batches = len(train_loader)
start_time = time.time()

for epoch in range(start_epoch, NUM_EPOCHS + 1):
    print(f"\n--- Starting Epoch {epoch}/{NUM_EPOCHS} ---")
    model.train()
    
    for batch_idx, batch in enumerate(train_loader):
        step_start_time = time.time()
        
        if batch is None:
            print(f"Skipping empty batch {batch_idx + 1}")
            continue
        
        pixel_values = batch["pixel_values"].to(DEVICE, non_blocking=True)
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)

        if scaler:
            with autocast('cuda'):
                outputs = model(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / ACCUM_STEPS
            scaler.scale(loss).backward()
        else:
            outputs = model(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / ACCUM_STEPS
            loss.backward()

        if (batch_idx + 1) % ACCUM_STEPS == 0 or (batch_idx + 1) == total_batches:
            current_step += 1
            if scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

            scaled_loss = loss.item() * ACCUM_STEPS
            losses.append(scaled_loss)
            loss_steps.append(current_step)
            
            step_duration = time.time() - step_start_time

            # --- Logging ---
            if current_step % 100 == 0:
                print(f"Epoch {epoch} | Step {current_step} | Batch {batch_idx + 1}/{total_batches}")
                print(f"Loss: {scaled_loss:.4f} | Time/Step: {step_duration:.2f}s")
                plot_losses(loss_steps, losses)
                log_memory_usage()
            
            # --- Checkpointing ---
            if current_step % 600 == 0:
                save_checkpoint(current_step, epoch, losses, loss_steps)
                cleanup_memory()

    print(f"Epoch {epoch} completed.")
    save_checkpoint(current_step, epoch, losses, loss_steps)


# --- Final save and cleanup ---
total_time = time.time() - start_time
print(f"\n--- SFT Complete ---")
print(f"Total training time: {total_time/3600:.2f} hours")
save_checkpoint(current_step, NUM_EPOCHS, losses, loss_steps)
plot_losses(loss_steps, losses)
print(f"Loss plot saved to: {LOSS_PLOT_PATH}")
cleanup_memory()
print("Training completed successfully!")