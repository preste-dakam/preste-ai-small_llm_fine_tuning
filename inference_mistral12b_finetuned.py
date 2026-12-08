import os
import json
import random
import time
from enum import Enum
from typing import Union, List

# Import our new continuous hardware monitor!
from hardware_monitor import HardwareMonitor

import torch
from pydantic import BaseModel, Field, ConfigDict, ValidationError
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams
from vllm.lora.request import LoRARequest

# ─────────────────────────────────────────────
# 1. Configuration
# ─────────────────────────────────────────────
base_model_id    = "./Mistral-Nemo-12B-Instruct" 
adapter_path     = "./mistral-12b-medical-extractor/final_adapter" 

input_file_path  = "updated_test_set_v2.jsonl" 
output_file_path = "inference_results_mistral_12b_finetuned.jsonl"
metrics_file_path = "performance_metrics_mistral_12b_finetuned.json"

# --- SMOKE TEST CONFIGURATION ---
SMOKE_TEST = False
MAX_EXAMPLES = 10 
SEED = 42

MAX_TOKENS    = 4096
MAX_MODEL_LEN = 16384 # 16k is safe for 12B on a 64GB A100
TP_SIZE       = 1     # 1 GPU is sufficient

# ─────────────────────────────────────────────
# 2. Pydantic Schema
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
    reasoning:      str                     = Field(
        alias="міркування",
        description="Крок за кроком проаналізуй текст. Знайди діючі речовини, дозування, варіанти пакування, виробника так країну виробництва та термін придатності ПЕРЕД тим, як заповнювати наступні поля. Виріши яким має бути формат Форми випуску. Якщо мова йде про таблетки, обирай dict. Якщо будь-який інший тип ліків, обирай str."
    )
    trade_name:     str                     = Field(alias="Торгівельне найменування")
    dosage_form:    Union[TabletForm, str]  = Field(alias="Форма випуску")
    by_rx:          bool                    = Field(alias="Умови відпуску: за рецептом")
    composition:    str                     = Field(alias="Склад (діючі)")
    pharma_group:   str                     = Field(alias="Фармакотерапевтична група")
    manufacturer_1: Manufacturer            = Field(alias="Виробник 1")
    expiry:         Expiry                  = Field(alias="Термін придатності")

json_schema_dict = Leaflet.model_json_schema()
schema_string = json.dumps(json_schema_dict, indent=2, ensure_ascii=False)

# ─────────────────────────────────────────────
# 3. Dynamic System Prompt
# ─────────────────────────────────────────────
BASE_SYSTEM_PROMPT = """Ти — медичний асистент. Витягни структуровану інформацію з інструкції до лікарського засобу.
Ти ПОВИНЕН повернути чистий JSON, який суворо відповідає наступній JSON Schema:

{schema}

ВАЖЛИВО: 
- Спочатку детально розпиши свій хід думок у полі "міркування", спираючись на текст інструкції.
- Якщо лікарська форма препарату НЕ таблетки, поле "Форма випуску" має бути виключно рядком (string).
- Виводь лише чистий JSON-об'єкт, без пояснень, без markdown."""

system_prompt = BASE_SYSTEM_PROMPT.format(schema=schema_string)

# ─────────────────────────────────────────────
# 4. Preprocessing Functions 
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

def fix_mojibake(s):
    if not isinstance(s, str): return s
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s

# ─────────────────────────────────────────────
# 5. Main Execution
# ─────────────────────────────────────────────
def main():
    if not os.path.exists(input_file_path):
        print(f"Error: Input file '{input_file_path}' not found.")
        return

    with open(input_file_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    if SMOKE_TEST:
        print(f"⚠️ RUNNING IN SMOKE TEST MODE ({MAX_EXAMPLES} examples) ⚠️", flush=True)
        random.seed(SEED)
        rows = random.sample(rows, min(MAX_EXAMPLES, len(rows)))

    for ex in rows:
        ex["_input_text"] = cap(cut_russian(ex["input_text"]))

    print(f"Loaded {len(rows)} examples for Mistral NeMo Fine-tuned inference.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt},
             {"role": "user",   "content": f"Витягни дані з цього документа:\n\n{ex['_input_text']}"}],
            tokenize=False,
            add_generation_prompt=True
        )
        for ex in rows
    ]

    print("\n" + "="*40)
    print("📄 JSON SCHEMA PROVIDED TO THE MODEL:")
    print("="*40)
    print(schema_string, flush=True)
    print("="*40 + "\n", flush=True)

    print(f"Initializing vLLM Engine ({base_model_id}) with LoRA...", flush=True)
    
    llm = LLM(
        model=base_model_id,
        dtype="bfloat16",
        tensor_parallel_size=TP_SIZE,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        enable_lora=True,          # MUST BE TRUE TO LOAD ADAPTERS
        max_lora_rank=32,          # MUST MATCH 'r' FROM PEFT_CONFIG in mistral_finetune_12b.py
        trust_remote_code=True,
        guided_decoding_backend="xgrammar"
    )

    # Apply vLLM constraint decoding with the loop-breaking settings
    sampling_params = SamplingParams(
        temperature=0.0,               
        #top_p=0.95,
        max_tokens=MAX_TOKENS,
        seed=SEED,
        guided_decoding=GuidedDecodingParams(json=json_schema_dict)
    )

    print(f"Starting generation with LoRA adapters from {adapter_path}...", flush=True)
    
    # 1. Start the hardware profiler thread
    monitor = HardwareMonitor(interval=0.5)
    monitor.start()

    start_time = time.time()
    
    outputs = llm.generate(
        prompts, 
        sampling_params,
        lora_request=LoRARequest("medical_adapter", 1, adapter_path)
    )

    end_time = time.time()
    
    # 2. Stop the profiler
    monitor.stop()
    
    total_time = end_time - start_time

    # --- PERFORMANCE & SYSTEM METRICS ---
    total_tokens_generated = sum(len(out.outputs[0].token_ids) for out in outputs)
    tokens_per_second = total_tokens_generated / total_time if total_time > 0 else 0
    avg_latency_per_req = total_time / len(rows) if len(rows) > 0 else 0

    metrics = {
        "generation": {
            "total_time_seconds": round(total_time, 2),
            "total_tokens_generated": total_tokens_generated,
            "tokens_per_second": round(tokens_per_second, 2),
            "avg_latency_per_request_sec": round(avg_latency_per_req, 2)
        },
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
            "profiler_stats": monitor.get_summary() # 3. Inject continuous averages here!
        },
        "json_schema_used": json_schema_dict
    }

    print("\n" + "="*40)
    print("🚀 PERFORMANCE METRICS & SETTINGS")
    print("="*40)
    print(json.dumps(metrics, indent=2, ensure_ascii=False).encode("utf-8", "replace").decode("utf-8"))
    print("="*40 + "\n", flush=True)

    with open(metrics_file_path, "w", encoding="utf-8", errors="replace") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    n_ok = n_parse_fail = n_schema_fail = 0
    
    with open(output_file_path, "w", encoding="utf-8", errors="replace") as outfile:
        for ex, out in zip(rows, outputs):
            text = out.outputs[0].text
            try:
                parsed = json.loads(text)
                
                # Check for mojibake inside Expiry constraints
                tp = parsed.get("Термін придатності") if isinstance(parsed, dict) else None
                if isinstance(tp, dict) and "одиниця вимірювання" in tp:
                    tp["одиниця вимірювання"] = fix_mojibake(tp["одиниця вимірювання"])
                
                try:
                    Leaflet.model_validate(parsed)
                    status = "success"
                    n_ok += 1
                except ValidationError as e:
                    status = "schema_fail"
                    n_schema_fail += 1
                    print(f"Validation Error on record: {e}".encode("utf-8", "replace").decode("utf-8"))
            except json.JSONDecodeError:
                parsed = text
                status = "failed_parse"
                n_parse_fail += 1
                
            print(f"\n[{status.upper()}] Result for an example:", flush=True)
            if isinstance(parsed, dict):
                safe_json = json.dumps(parsed, indent=2, ensure_ascii=False).encode("utf-8", "replace").decode("utf-8")
                print(safe_json, flush=True)
            else:
                safe_text = str(parsed).encode("utf-8", "replace").decode("utf-8")
                print(safe_text, flush=True)
            print("-" * 40, flush=True)

            outfile.write(json.dumps(
                {"input_text": ex["_input_text"], "predicted_json": parsed, "status": status},
                ensure_ascii=False) + "\n")

    print(f"\n✅ Done: {n_ok} ok, {n_schema_fail} schema_fail, {n_parse_fail} failed_parse -> {output_file_path}", flush=True)

if __name__ == "__main__":
    main()
