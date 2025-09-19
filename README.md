# frankenstein-vlm
vlm finetuned using DINOv3 as the frozen vision encoder and Gemma3 270M as the LLM backbone

- Used a custom translated version of LLAVA CC3M 595K dataset translated using Facebook's NLLB model for pretraining
- Used RLHF-V and RLAIF-V datasets by openbmb for QA finetuning

The model could do with more finetuning on high quality data as the model still doesn't get descriptions and QA results quite right
