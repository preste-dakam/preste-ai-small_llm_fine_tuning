#pip install -U transformers trl peft datasets bitsandbytes accelerate mlflow pydantic psutil
import torch
import mlflow
import mlflow.pytorch
import numpy as np
import os
import json
import time
from enum import Enum
from typing import Union, List, Optional

try:
    import psutil
except ImportError:
    psutil = None

try:
    import pynvml
    pynvml.nvmlInit()
except ImportError:
    pynvml = None
except pynvml.NVMLError:
    pynvml = None

from datasets import load_dataset
from pydantic import BaseModel, Field, ConfigDict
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
model_id = "./Mistral-Nemo-12B-Instruct" 

dataset_path = "updated_train_set_v2.jsonl"
output_dir = "./mistral-12b-medical-extractor"
metrics_file_path = "performance_metrics_mistral_12b_finetune.json"

# --- SMOKE TEST CONFIGURATION ---
SMOKE_TEST = False

# ─────────────────────────────────────────────
# 2. MLflow Setup (Offline SQLite)
# ─────────────────────────────────────────────
MLFLOW_EXPERIMENT = "mistral-medical-finetuning"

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
            "learning_rate":                args.learning_rate,
            "num_train_epochs":             args.num_train_epochs,
            "max_seq_length":               getattr(args, "max_length", None),
            "smoke_test_enabled":           SMOKE_TEST,
        })

    def on_train_end(self, args, state, control, **kwargs):
        total_time = time.time() - self.train_start_time
        mlflow.log_metrics({"total_training_time_minutes": total_time / 60})

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_start = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        self.step_times.append(time.time() - self._step_start)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs: return
        metrics = {k: v for k, v in logs.items() if k in ("loss", "grad_norm", "learning_rate", "epoch")}
        
        # --- ADD HARDWARE MONITORING HERE ---
        if psutil:
            metrics["sys_cpu_util_percent"] = psutil.cpu_percent(None)
            metrics["sys_ram_util_percent"] = psutil.virtual_memory().percent
            
        if pynvml:
            try:
                num_gpus = pynvml.nvmlDeviceGetCount()
                for i in range(num_gpus):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    
                    metrics[f"gpu_{i}_compute_util_percent"] = util.gpu
                    metrics[f"gpu_{i}_vram_used_gb"] = round(mem.used / (1024**3), 2)
                    metrics[f"gpu_{i}_vram_util_percent"] = round((mem.used / mem.total) * 100, 2)
            except pynvml.NVMLError:
                pass
        # ------------------------------------

        if metrics: mlflow.log_metrics(metrics, step=state.global_step)

    def on_save(self, args, state, control, **kwargs):
        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if os.path.isdir(checkpoint_dir):
            mlflow.log_artifacts(checkpoint_dir, artifact_path=f"checkpoints/step-{state.global_step}")

# ─────────────────────────────────────────────
# 3. Pydantic Schema Definition (Original Nested Schema)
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
    
    try:
        clean_output_json = json.dumps(json.loads(example["output_json"]), ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"⚠️ JSON parsing error in dataset: {e}")
        clean_output_json = example["output_json"]

    messages = [
        {"role": "system",    "content": system_prompt},
        {"role": "user",      "content": f"Витягни дані з цього документа:\n\n{clean_input_text}"},
        {"role": "assistant", "content": clean_output_json},
    ]
    
    # Mistral NeMo natively handles ChatML-style system/user/assistant templates via apply_chat_template
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}

formatted_dataset = dataset.map(format_chat_template)

# ─────────────────────────────────────────────
# 6. Quantization (QLoRA)
# ─────────────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# ─────────────────────────────────────────────
# 7. Model loading
# ─────────────────────────────────────────────
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)

# ─────────────────────────────────────────────
# 8. LoRA Configuration
# ─────────────────────────────────────────────
peft_config = LoraConfig(
    r=32,                   
    lora_alpha=64,
    # Standard linear layer targets for Mistral/Llama architecture
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ─────────────────────────────────────────────
# 9. Training Arguments
# ─────────────────────────────────────────────
training_args = SFTConfig(
    output_dir=output_dir,
    dataset_text_field="text",
    max_length=4096, 
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8, 
    optim="paged_adamw_32bit",
    learning_rate=2e-5, # Gentle LR for 12B model
    warmup_ratio=0.1,   
    lr_scheduler_type="cosine",
    num_train_epochs=3,
    logging_steps=10,
    save_strategy="epoch",
    fp16=False,
    bf16=True,
    report_to="none",   
)

# ─────────────────────────────────────────────
# 10. Main MLflow Run & Execution
# ─────────────────────────────────────────────
with mlflow.start_run(run_name=f"sft-mistral-nemo-12B") as run:

    print(f"MLflow run ID: {run.info.run_id}", flush=True)

    mlflow.log_params({
        "model_id":           model_id,
        "dataset_path":       dataset_path,
        "lora_r":             peft_config.r,
        "lora_alpha":         peft_config.lora_alpha,
    })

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
    })

    print("Starting Mistral NeMo 12B fine-tuning...", flush=True)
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
    
    with open(metrics_file_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
        
    print(f"\n🚀 PERFORMANCE METRICS SAVED TO {metrics_file_path}", flush=True)

    # ── Save adapters & log to MLflow ──────────────────────────────
    adapter_dir = f"{output_dir}/final_adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    mlflow.log_artifacts(adapter_dir, artifact_path="final_adapter")

    print(f"\n✅ Training complete. Adapters saved to {adapter_dir}")
