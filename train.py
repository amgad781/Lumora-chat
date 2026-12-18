"""Fine-tune a chat model with Unsloth (QLoRA) on data/train.jsonl.
Run on a GPU machine (Google Colab T4 is enough for 3B/7B in 4-bit):

    pip install unsloth        # (in Colab: !pip install unsloth)
    python train.py --model unsloth/Qwen2.5-7B-Instruct-bnb-4bit --epochs 2

Model names change often - check https://huggingface.co/unsloth for the current list.
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
ap.add_argument("--train", default="data/train.jsonl")
ap.add_argument("--val", default="data/val.jsonl")
ap.add_argument("--out", default="lumora_lora")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--max_seq_length", type=int, default=2048)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--export_gguf", action="store_true", help="also export q4_k_m GGUF for Ollama / llama.cpp")
a = ap.parse_args()

from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: E402  (must be imported first)
from unsloth.chat_templates import train_on_responses_only  # noqa: E402
from datasets import load_dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length=a.max_seq_length, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=3407)

ds = load_dataset("json", data_files={"train": a.train, "val": a.val})
ds = ds.map(lambda ex: {"text": tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)})

trainer = SFTTrainer(
    model=model, tokenizer=tok, train_dataset=ds["train"], eval_dataset=ds["val"],
    args=SFTConfig(
        dataset_text_field="text", per_device_train_batch_size=2, gradient_accumulation_steps=4,
        num_train_epochs=a.epochs, learning_rate=a.lr, warmup_steps=10, lr_scheduler_type="linear",
        optim="adamw_8bit", weight_decay=0.01, logging_steps=10, eval_strategy="steps", eval_steps=50,
        fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(), seed=3407,
        output_dir="outputs", report_to="none"))

# Learn only from the assistant's answers (not from the system/user text) - the part markers depend on the model family.
name = a.model.lower()
if "llama" in name:
    parts = ("<|start_header_id|>user<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n\n")
elif "gemma" in name:
    parts = ("<start_of_turn>user\n", "<start_of_turn>model\n")
else:  # Qwen / ChatML style
    parts = ("<|im_start|>user\n", "<|im_start|>assistant\n")
trainer = train_on_responses_only(trainer, instruction_part=parts[0], response_part=parts[1])

trainer.train()
model.save_pretrained(a.out)      # LoRA adapter folder -> use with chatbot.py --model lumora_lora
tok.save_pretrained(a.out)
print("saved to", a.out)
if a.export_gguf:
    model.save_pretrained_gguf(a.out + "_gguf", tok, quantization_method="q4_k_m")
