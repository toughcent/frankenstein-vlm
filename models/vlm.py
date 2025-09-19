import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from typing import Optional, Dict

class VisionLanguageModel(nn.Module):
    def __init__(self, vision_encoder, llm, tokenizer, vision_hidden_dim, llm_hidden_dim):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.llm = llm
        self.tokenizer = tokenizer

        print("=== TOKENIZER AND EMBEDDING SETUP ===")
        if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        
        self.image_token_id = self.tokenizer.convert_tokens_to_ids("<image>")
        
        print("Applying LoRA adapters to the language model...")
        peft_config = LoraConfig(
            r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
        )
        self.llm = get_peft_model(llm, peft_config)
        self.llm.resize_token_embeddings(len(self.tokenizer))
        print(f"Resized token embeddings to: {len(self.tokenizer)}")

        # MLP Projection Layer
        self.projection = nn.Sequential(
            nn.Linear(vision_hidden_dim, 2 * vision_hidden_dim),
            nn.GELU(),
            nn.Linear(2 * vision_hidden_dim, 2 * llm_hidden_dim),
            nn.GELU(),
            nn.Linear(2 * llm_hidden_dim, llm_hidden_dim),
        )

        for p in self.vision_encoder.parameters():
            p.requires_grad = False

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        
        # Prepare combined embeddings
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        image_token_positions = (input_ids == self.image_token_id)
        
        # If there's no image, just use the text embeddings
        if not image_token_positions.any():
            inputs_embeds = text_embeds
        else:
            with torch.no_grad():
                vision_outputs = self.vision_encoder(pixel_values)
                vision_features = vision_outputs.last_hidden_state
            projected_vision_features = self.projection(vision_features)
            
            final_embeds = []
            final_attention_mask = []
            
            for i in range(text_embeds.size(0)):
                image_idx = (input_ids[i] == self.image_token_id).nonzero(as_tuple=True)[0][0]
                num_vision_tokens = projected_vision_features.size(1)

                final_embeds.append(torch.cat([
                    text_embeds[i, :image_idx],
                    projected_vision_features[i],
                    text_embeds[i, image_idx + 1:]
                ], dim=0))
                
                if attention_mask is not None:
                    final_attention_mask.append(torch.cat([
                        attention_mask[i, :image_idx],
                        torch.ones(num_vision_tokens, device=attention_mask.device, dtype=attention_mask.dtype),
                        attention_mask[i, image_idx + 1:]
                    ], dim=0))

            inputs_embeds = torch.stack(final_embeds, dim=0)
            if attention_mask is not None:
                attention_mask = torch.stack(final_attention_mask, dim=0)

        if labels is not None:
            final_labels = []
            for i in range(labels.size(0)):
                image_idx = (input_ids[i] == self.image_token_id).nonzero(as_tuple=True)[0][0]
                num_vision_tokens = projected_vision_features.size(1)
                final_labels.append(torch.cat([
                    labels[i, :image_idx],
                    torch.full((num_vision_tokens,), -100, device=labels.device, dtype=labels.dtype),
                    labels[i, image_idx + 1:]
                ], dim=0))
            labels = torch.stack(final_labels, dim=0)
            # For training
            return self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
            )
        else:
            # For inference
            return {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask
            }