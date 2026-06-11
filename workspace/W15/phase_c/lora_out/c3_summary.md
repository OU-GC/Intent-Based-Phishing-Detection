# Phase C3 - LoRA fine-tuning summary

Base: `meta-llama/Llama-3.1-8B-Instruct` (BF16), backend: transformers Trainer + PEFT. LoRA r=16, alpha=32, dropout=0.05. optim=adamw_torch, lr=0.0002, epochs=3.0, effective batch=16.

- Trainable params: 41,943,040 / 8,072,204,288 (0.520%)
- Train / val examples: 3,659 / 176
- Final train loss: 0.4981
- Final eval loss: 0.6727167367935181
- Best eval loss: 0.6666700839996338

Adapter saved to `lora_adapter/`. Loss history in `training_log.{json,csv}` for plotting the training curve.
