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
model_id = "./Qwen3-4B-Instruct-2507"
dataset_path = "updated_train_set_v2.jsonl"
output_dir = "./qwen-medical-extractor_qwen4binstr_lower_lr_higher_rank_64"
metrics_file_path = "performance_metrics_4b_finetune.json"

# --- SMOKE TEST CONFIGURATION ---
# Set to True to test the pipeline on 20 examples, False for full training
SMOKE_TEST = True

# ─────────────────────────────────────────────
# 2. MLflow Setup (Offline SQLite)
# ─────────────────────────────────────────────
MLFLOW_EXPERIMENT = "qwen4binstr-medical-finetuning"

# Force MLflow to use a local SQLite database file for offline clusters
local_db_path = f"sqlite:///{os.path.abspath('mlflow_tracking.db')}"
mlflow.set_tracking_uri(local_db_path)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

class MLflowCallback(TrainerCallback):
    """
    Custom callback that hooks into every Trainer event and logs
    metrics, system stats, and artefacts to MLflow.
    """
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
            "max_grad_norm":                args.max_grad_norm,
            "warmup_ratio":                 args.warmup_ratio,
            "warmup_steps":                 args.warmup_steps,
            "weight_decay":                 args.weight_decay,
            "logging_steps":                args.logging_steps,
            "save_strategy":                str(args.save_strategy),
            "dataloader_num_workers":       args.dataloader_num_workers,
            "seed":                         args.seed,
            "max_seq_length":               getattr(args, "max_length", None)
                                            or getattr(args, "max_seq_length", None),
            "dataset_text_field":           getattr(args, "dataset_text_field", None),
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
        epoch = int(state.epoch)
        mlflow.log_metrics({
            f"epoch_time_seconds": epoch_time,
        }, step=epoch)

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_start = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        step_time = time.time() - self._step_start
        self.step_times.append(step_time)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return

        step = state.global_step
        metrics = {}

        for key in ("loss", "grad_norm", "learning_rate", "epoch",
                    "train_loss", "train_runtime", "train_samples_per_second",
                    "train_steps_per_second"):
            if key in logs:
                metrics[key] = logs[key]

        if "train_samples_per_second" in logs:
            metrics["tokens_per_second_approx"] = (
                logs["train_samples_per_second"]
                * (getattr(args, "max_length", None) or getattr(args, "max_seq_length", 512))
            )

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / 1024**3
                reserved  = torch.cuda.memory_reserved(i)  / 1024**3
                metrics[f"gpu{i}_memory_allocated_gb"] = allocated
                metrics[f"gpu{i}_memory_reserved_gb"]  = reserved
                metrics[f"gpu{i}_memory_utilization"]  = allocated / reserved if reserved > 0 else 0.0

        if metrics:
            mlflow.log_metrics(metrics, step=step)

    def on_save(self, args, state, control, **kwargs):
        checkpoint_dir = os.path.join(
            args.output_dir,
            f"checkpoint-{state.global_step}"
        )
        mlflow.log_metric("checkpoint_saved_at_step", state.global_step, step=state.global_step)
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
    units_count:         List[Union[int, float]] = Field(
        alias="кількість_одиниць",
        description="Кількість таблеток. Якщо упаковки ідентичні для різних дозувань, згрупуй їх кількості в один масив (наприклад, [6, 3, 4])."
    )
    unit:                str                      = Field(alias="одиниця")
    primary_container:   List[str]                = Field(alias="первинний_контейнер")
    primary_count:       List[Union[int, float]]  = Field(
        alias="кількість_первинних_контейнерів",
        description="Якщо типи первинних контейнерів однакові, згрупуй їх кількості в один масив (наприклад, [2, 4]). Створюй окремі об'єкти фасування лише якщо відрізняється сам тип контейнера, інакше роби запис компактним."
    )
    secondary_container: str                      = Field(alias="вторинний_контейнер")
    extras:              List[str] = Field(
        alias="комплектація",
        description=(
            "Обов'язкове поле. Додаткові предмети в упаковці. "
            "Якщо додаткових предметів немає, обов'язково повертай порожній масив []. "
            "Приклади: аплікатор, футляр, саше, тижневий календар-стікер, інструкція, пакетики вологопоглинача тощо."
        )
    )

class TabletForm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    form:      str             = Field(alias="лікарська_форма")
    dosage:    List[Dosage]    = Field(
        alias="дозування",
        description="Якщо препарат має кілька дозувань (наприклад, 250 мг та 500 мг), перелічи їх усі як окремі об'єкти у цьому масиві."
    )
    packaging: List[Packaging] = Field(
        alias="варіанти_фасування",
        description="Якщо різні дозування мають однаковий тип упаковки (тільки блістери), об'єднай їх в один об'єкт, вказавши кількості одиниць як масив [6, 3]. Якщо ж типи контейнерів відрізняються (наприклад, флакон для одного дозування і блістер для іншого), розбий їх на окремі об'єкти фасування."
    )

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
# 5. Tokenizer
# ─────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ─────────────────────────────────────────────
# 6. Dataset Processing
# ─────────────────────────────────────────────
dataset = load_dataset("json", data_files=dataset_path, split="train")

if SMOKE_TEST:
    print(f"⚠️ RUNNING IN SMOKE TEST MODE (20 examples) ⚠️", flush=True)
    dataset = dataset.select(range(min(20, len(dataset))))

def format_chat_template(example):
    # 1. Inject schema into prompt
    system_prompt = BASE_SYSTEM_PROMPT.format(schema=SCHEMA_STRING)
    
    # 2. Truncate input text to prevent OOM
    clean_input_text = cap(cut_russian(example["input_text"]))
    
    # 3. Clean JSON string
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
# 7. Quantization (QLoRA)
# ─────────────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# ─────────────────────────────────────────────
# 8. Model
# ─────────────────────────────────────────────
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
)

# ─────────────────────────────────────────────
# 9. LoRA
# ─────────────────────────────────────────────
peft_config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ─────────────────────────────────────────────
# 10. Training Arguments
# ─────────────────────────────────────────────
training_args = SFTConfig(
    output_dir=output_dir,
    dataset_text_field="text",
    max_length=4096, # Set optimally for ~9,500 character truncated sequences
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    optim="paged_adamw_32bit",
    learning_rate=5e-5,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    num_train_epochs=4,
    logging_steps=10,
    save_strategy="epoch",
    fp16=False,
    bf16=True,
    report_to="none",   # we handle logging ourselves via MLflowCallback
)

# ─────────────────────────────────────────────
# 11. Main MLflow Run & Execution
# ─────────────────────────────────────────────
with mlflow.start_run(run_name=f"sft-{model_id.split('/')[-1]}") as run:

    print(f"MLflow run ID: {run.info.run_id}", flush=True)

    # ── Log model & experiment config ──────────────────────────────
    mlflow.log_params({
        "model_id":           model_id,
        "dataset_path":       dataset_path,
        "dataset_size":       len(formatted_dataset),
        "quantization":       "4bit-nf4",
        "double_quant":       True,
        "compute_dtype":      "bfloat16",
        # LoRA params
        "lora_r":             peft_config.r,
        "lora_alpha":         peft_config.lora_alpha,
        "lora_dropout":       peft_config.lora_dropout,
        "lora_bias":          peft_config.bias,
        "lora_target_modules": ",".join(peft_config.target_modules),
        "lora_task_type":     str(peft_config.task_type),
        # Hardware
        "cuda_available":     torch.cuda.is_available(),
        "gpu_count":          torch.cuda.device_count(),
        "gpu_name":           torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    })

    # ── Log dataset sample as artifact ─────────────────────────────
    sample_path = "dataset_sample_qwen4_instr.json"
    with open(sample_path, "w", encoding="utf-8") as f:
        json.dump(formatted_dataset[:3]["text"], f, ensure_ascii=False, indent=2)
    mlflow.log_artifact(sample_path, artifact_path="dataset")

    # ── Trainer ────────────────────────────────────────────────────
    # The Trainer safely handles wrapping the 4-bit model with the peft_config
    trainer = SFTTrainer(
        model=model,
        train_dataset=formatted_dataset,
        peft_config=peft_config,
        args=training_args,
        processing_class=tokenizer,
        callbacks=[MLflowCallback()],
    )

    # ── Log LoRA trainable parameter count ─────────────────────────
    # Safely query the parameters after the Trainer has applied PEFT
    trainable, total = trainer.model.get_nb_trainable_parameters()
    mlflow.log_params({
        "trainable_parameters":     trainable,
        "total_parameters":         total,
        "trainable_pct":            round(100 * trainable / total, 4),
    })

    # ── Train ──────────────────────────────────────────────────────
    print("Starting fine-tuning...", flush=True)
    train_result = trainer.train()

    # ── LOG METRICS FILE ──
    metrics = {
        "training_performance": train_result.metrics,
        "hardware": {
            "gpu": {
                "count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
            }
        },
        "model_info": {
            "base_model": model_id,
            "trainable_parameters": trainable,
            "total_parameters": total,
            "percent_trainable": round(trainable/total * 100, 4)
        },
        "json_schema_used": json_schema_dict
    }

    if psutil:
        metrics["hardware"]["cpu"] = {
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "usage_percent": psutil.cpu_percent(interval=1.0)
        }
        metrics["hardware"]["ram"] = {
            "total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "used_percent": psutil.virtual_memory().percent
        }
    
    # Save the training stats locally
    with open(metrics_file_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
        
    print(f"\n🚀 PERFORMANCE & HARDWARE METRICS SAVED TO {metrics_file_path}", flush=True)
    # ──────────────────────

    # ── Log final summary metrics ───────────────────────────────────
    mlflow.log_metrics({
        "final_train_loss":         train_result.training_loss,
        "total_steps":              train_result.global_step,
        "total_flos":               train_result.metrics.get("total_flos", 0),
        "train_runtime_seconds":    train_result.metrics.get("train_runtime", 0),
        "train_samples_per_second": train_result.metrics.get("train_samples_per_second", 0),
        "train_steps_per_second":   train_result.metrics.get("train_steps_per_second", 0),
    })

    # ── Save adapters & log to MLflow ──────────────────────────────
    adapter_dir = f"{output_dir}/final_adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    mlflow.log_artifacts(adapter_dir, artifact_path="final_adapter")

    print(f"\nTraining complete.")
    print(f"Adapters saved to {adapter_dir}")
    print(f"MLflow run: {run.info.run_id}  |  experiment: {MLFLOW_EXPERIMENT}", flush=True)
