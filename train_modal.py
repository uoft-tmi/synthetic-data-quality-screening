"""Run the club's Qwen3.5-9B LoRA template. See docs/qwen-fine-tuning.md."""

import re
from pathlib import Path

import modal


APP_NAME = "qwen35-finetune"
VOLUME_NAME = "qwen35-training"
MODEL_ID = "Qwen/Qwen3.5-9B"
MOUNT = Path("/training")
MAX_LENGTH = 2048
SEED = 3407

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "git")
    .pip_install("unsloth==2026.11.13", "torchvision")
    .env({"HF_HOME": "/training/huggingface", "TOKENIZERS_PARALLELISM": "false"})
)


def to_conversation(example):
    """Build the prompt and target answer. The baseline gives each example equal sampling probability."""
    instruction = example.get("instruction")
    output = example.get("output")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Every row needs a nonempty string in 'instruction'.")
    if not isinstance(output, str) or not output.strip():
        raise ValueError("Every row needs a nonempty string in 'output'.")
    context = (example.get("input") or "").strip()
    if context:
        instruction = f"{instruction}\n\n{context}"
    return {
        "prompt": [{"role": "user", "content": instruction}],
        "completion": [{"role": "assistant", "content": output}],
        "chat_template_kwargs": {"enable_thinking": False},
    }


@app.function(image=image, gpu="L4", timeout=8 * 60 * 60, volumes={str(MOUNT): volume})
def train(run_name: str, smoke_test: bool, dataset_path: str = "data/train.jsonl"):
    from unsloth import FastLanguageModel
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    volume.reload()
    input_path = MOUNT / dataset_path
    if not input_path.is_file():
        raise FileNotFoundError(f"Dataset missing at {input_path}. Pass a local JSONL file with --data.")

    data = load_dataset("json", data_files=str(input_path), split="train")
    if smoke_test:
        data = data.select(range(min(16, len(data))))
    data = data.map(to_conversation, remove_columns=data.column_names)

    run_dir = MOUNT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=MAX_LENGTH,
        load_in_4bit=True,
        full_finetuning=False,
    )
    volume.commit()
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    # For methods that reweight examples during training, keep the weight in
    # to_conversation and apply it in a custom trainer's loss or sampler here.
    trainer = SFTTrainer(
        model=model,
        train_dataset=data,
        processing_class=tokenizer,
        args=SFTConfig(
            output_dir=str(run_dir / "checkpoints"),
            num_train_epochs=1,
            max_steps=2 if smoke_test else -1,
            max_length=MAX_LENGTH,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            completion_only_loss=True,
            eos_token="<|im_end|>",
            learning_rate=2e-4,
            optim="adamw_8bit",
            save_steps=100,
            save_total_limit=2,
            logging_steps=1 if smoke_test else 10,
            seed=SEED,
            report_to="none",
        ),
    )
    trainer.train()

    adapter_dir = run_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    volume.commit()
    print(f"Adapter saved. Run: python -m modal volume get {VOLUME_NAME} runs/{run_name}/adapter ./{run_name}-adapter")


@app.local_entrypoint()
def main(run_name: str, smoke_test: bool = False, data: str = ""):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_name):
        raise ValueError("Use 1–64 letters, numbers, hyphens, or underscores for run-name.")
    dataset_path = "data/train.jsonl"  # Also accepts the original manual upload workflow.
    if data:
        from src.validate import validate_file

        count, errors = validate_file(data)
        if errors:
            raise ValueError(f"Invalid dataset {data}: {errors[0]}")
        if count == 0:
            raise ValueError(f"Empty dataset: {data}")
        dataset_path = f"inputs/{run_name}.jsonl"
        with volume.batch_upload() as upload:
            upload.put_file(data, "/" + dataset_path)
        print(f"Uploaded {count} examples for {run_name}.")
    train.remote(run_name, smoke_test, dataset_path)
