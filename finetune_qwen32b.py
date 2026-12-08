#pip install -U transformers trl peft datasets bitsandbytes accelerate mlflow optuna pydantic psutil
import torch
import mlflow
import mlflow.pytorch
import numpy as np
import os
import json
import time
from typing import Union, List, Optional
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict

try:
    import psutil
except ImportError:
    psutil = None

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback
)
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

# ─────────────────────────────────────────────
# 1. Configuration
# ─────────────────────────────────────────────
model_id = "./Qwen3-32B" # Assuming this is your base/instruct 32B model path
dataset_path = "updated_train_set_v2.jsonl"
output_dir = "./qwen-medical-extractor-32b"
metrics_file_path = "performance_metrics_32b_finetune.json"

# --- SMOKE TEST CONFIGURATION ---
# Set to True to test the pipeline on 20 examples, False for full training
SMOKE_TEST = False

# ─────────────────────────────────────────────
# 2. MLflow Setup (Offline SQLite)
# ─────────────────────────────────────────────
MLFLOW_EXPERIMENT = "qwen32b-medical-finetuning"

local_db_path = f"sqlite:///{os.path.abspath('mlflow_tracking.db')}"
mlflow.set_tracking_uri(local_db_path)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

class MLflowCallback(TrainerCallback):
    def __init__(self):
        self.train_start_time = None
        self.epoch_start_time = None
        self.step_times = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.train_start_time = time.time()
        mlflow.log_params({
            "output_dir":                   args.output_dir,
            "per_device_train_batch_size":  args.per_device_train_batch_size,
            "gradient_accumulation_steps":  args.gradient_accumulation_steps,
            "effective_batch_size":         args.per_device_train_batch_size * args.gradient_accumulation_steps,
            "learning_rate":                args.learning_rate,
            "lr_scheduler_type":            str(args.lr_scheduler_type),
            "num_train_epochs":             args.num_train_epochs,
            "optim":                        args.optim,
            "fp16":                         args.fp16,
            "bf16":                         args.bf16,
            "lora_rank":                    32, # Hardcoded log for clarity
            "max_seq_length":               getattr(args, "max_length", None),
            "smoke_test_enabled":           SMOKE_TEST,
        })

    def on_train_end(self, args, state, control, **kwargs):
        total_time = time.time() - self.train_start_time
        mlflow.log_metrics({
            "total_training_time_seconds": total_time,
            "total_training_time_minutes": total_time / 60,
            "avg_step_time_seconds":       float(np.mean(self.step_times)) if self.step_times else 0.0,
        })

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch_start_time = time.time()

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch_time = time.time() - self.epoch_start_time
        mlflow.log_metrics({f"epoch_time_seconds": epoch_time}, step=int(state.epoch))

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_start = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        self.step_times.append(time.time() - self._step_start)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs: return
        metrics = {k: v for k, v in logs.items() if k in ("loss", "grad_norm", "learning_rate", "epoch")}
        if metrics: mlflow.log_metrics(metrics, step=state.global_step)

    def on_save(self, args, state, control, **kwargs):
        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if os.path.isdir(checkpoint_dir):
            mlflow.log_artifacts(checkpoint_dir, artifact_path=f"checkpoints/step-{state.global_step}")

# ─────────────────────────────────────────────
# 3. Pydantic Schema Definition (Unified Leaflet)
# ─────────────────────────────────────────────
class Manufacturer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name_uk: str = Field(alias="назва українською")
    country: str = Field(alias="країна")

class ExpiryUnit(str, Enum):
    year  = "рік"
    month = "місяць"
    day   = "день"

class Expiry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: Union[int, float] = Field(alias="значення")
    unit: ExpiryUnit = Field(
        alias="одиниця вимірювання",
        description="Завжди використовуй однину: 'рік', 'місяць' або 'день', навіть якщо в тексті множина."
    )

class Dosage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: Union[int, float] = Field(alias="значення")
    unit:  str               = Field(alias="одиниця")

class Packaging(BaseModel):
    model_config = ConfigDict(extra="forbid")
    units_count:         List[Union[int, float]] = Field(alias="кількість_одиниць")
    unit:                str                      = Field(alias="одиниця")
    primary_container:   List[str]                = Field(alias="первинний_контейнер")
    primary_count:       List[Union[int, float]]  = Field(alias="кількість_первинних_контейнерів")
    secondary_container: str                      = Field(alias="вторинний_контейнер")
    extras:              List[str] = Field(
        alias="комплектація",
        description="Обов'язкове поле. Додаткові предмети в упаковці. Якщо додаткових предметів немає, обов'язково повертай порожній масив []."
    )

class TabletForm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    form:      str             = Field(alias="лікарська_форма")
    dosage:    List[Dosage]    = Field(alias="дозування")
    packaging: List[Packaging] = Field(alias="варіанти_фасування")

class Leaflet(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    trade_name:     str                     = Field(alias="Торгівельне найменування")
    dosage_form:    Union[TabletForm, str]  = Field(alias="Форма випуску")
    by_rx:          bool                    = Field(alias="Умови відпуску: за рецептом")
    composition:    str                     = Field(alias="Склад (діючі)")
    pharma_group:   str                     = Field(alias="Фармакотерапевтична група")
    manufacturer_1: Manufacturer            = Field(alias="Виробник 1")
    expiry:         Expiry                  = Field(alias="Термін придатності")

json_schema_dict = Leaflet.model_json_schema()
SCHEMA_STRING = json.dumps(json_schema_dict, indent=2, ensure_ascii=False)

BASE_SYSTEM_PROMPT = """Ти — медичний асистент. Витягни структуровану інформацію з інструкції до лікарського засобу.
Ти ПОВИНЕН повернути чистий JSON, який суворо відповідає наступній JSON Schema:

{schema}

ВАЖЛИВО: 
- Якщо лікарська форма препарату НЕ таблетки, поле "Форма випуску" має бути виключно рядком (string).
- Виводь лише чистий JSON-об'єкт, без пояснень, без markdown."""

# ─────────────────────────────────────────────
# 4. Text Truncation Utilities
# ─────────────────────────────────────────────
HEAD, TAIL = 4500, 5000
MARK = "\n[... фрагмент пропущено ...]\n"

def cut_russian(t):
    idx = t.upper().find("ИНСТРУКЦИЯ", 2000)
    return t[:idx] if idx != -1 else t

def cap(t):
    if len(t) > HEAD + TAIL + len(MARK):
        return t[:HEAD] + MARK + t[-TAIL:]
    return t

# ─────────────────────────────────────────────
# 5. Tokenizer & Dataset
# ─────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset("json", data_files=dataset_path, split="train")

if SMOKE_TEST:
    print(f"⚠️ RUNNING IN SMOKE TEST MODE (20 examples) ⚠️", flush=True)
    dataset = dataset.select(range(min(20, len(dataset))))

def format_chat_template(example):
    system_prompt = BASE_SYSTEM_PROMPT.format(schema=SCHEMA_STRING)
    clean_input_text = cap(cut_russian(example["input_text"]))
    clean_output_json = json.dumps(json.loads(example["output_json"]), ensure_ascii=False, indent=2)

    messages = [
        {"role": "system",    "content": system_prompt},
        {"role": "user",      "content": f"Витягни дані з цього документа:\n\n{clean_input_text}"},
        {"role": "assistant", "content": clean_output_json},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}

formatted_dataset = dataset.map(format_chat_template)

# ─────────────────────────────────────────────
# 6. Quantization & Model (Multi-GPU setup)
# ─────────────────────────────────────────────
# 32B model requires 4-bit quantization and device_map="auto" to split across GPUs
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto", # Crucial for 32B: Splits model automatically across available GPUs
)

# ─────────────────────────────────────────────
# 7. LoRA Configuration
# ─────────────────────────────────────────────
peft_config = LoraConfig(
    r=32,                   # Increased capacity for complex task
    lora_alpha=64,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ─────────────────────────────────────────────
# 8. Training Arguments
# ─────────────────────────────────────────────
training_args = SFTConfig(
    output_dir=output_dir,
    dataset_text_field="text",
    max_length=4096, 
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,  # Increased to compensate for batch_size=1
    optim="paged_adamw_32bit",
    learning_rate=1e-5,             # EXTREMELY CRITICAL: Lower LR for massive 32B model
    lr_scheduler_type="cosine",
    num_train_epochs=1,
    logging_steps=10,
    save_strategy="epoch",
    fp16=False,
    bf16=True,
    report_to="none",   
)

# ─────────────────────────────────────────────
# 9. Main MLflow Run & Execution
# ─────────────────────────────────────────────
with mlflow.start_run(run_name=f"sft-{model_id.split('/')[-1]}") as run:
    print(f"MLflow run ID: {run.info.run_id}", flush=True)

    sample_path = "dataset_sample.json"
    with open(sample_path, "w", encoding="utf-8") as f:
        json.dump(formatted_dataset[:3]["text"], f, ensure_ascii=False, indent=2)
    mlflow.log_artifact(sample_path, artifact_path="dataset")

    trainer = SFTTrainer(
        model=model,
        train_dataset=formatted_dataset,
        peft_config=peft_config,
        args=training_args,
        processing_class=tokenizer,
        callbacks=[MLflowCallback()],
    )

    trainable, total = trainer.model.get_nb_trainable_parameters()
    mlflow.log_params({
        "trainable_parameters":     trainable,
        "total_parameters":         total,
        "trainable_pct":            round(100 * trainable / total, 4),
        "gpu_count":                torch.cuda.device_count(),
    })

    print("Starting 32B fine-tuning...", flush=True)
    train_result = trainer.train()

    # ── LOG METRICS FILE ──
    metrics = {
        "training_performance": train_result.metrics,
        "hardware": {
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        },
        "model_info": {
            "base_model": model_id,
            "trainable_parameters": trainable,
            "total_parameters": total,
            "percent_trainable": round(trainable/total * 100, 4)
        }
    }
    
    with open(metrics_file_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
        
    print(f"\n🚀 METRICS SAVED TO {metrics_file_path}", flush=True)

    adapter_dir = f"{output_dir}/final_adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    mlflow.log_artifacts(adapter_dir, artifact_path="final_adapter")

    print(f"\n✅ 32B Training complete. Adapters saved to {adapter_dir}", flush=True)
