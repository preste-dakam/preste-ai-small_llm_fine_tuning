import os
import json
import random
import time
from enum import Enum
from typing import Union, List

from hardware_monitor import HardwareMonitor
import torch
from pydantic import BaseModel, Field, ConfigDict, ValidationError
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams

# ─────────────────────────────────────────────
# 1. Configuration
# ─────────────────────────────────────────────
base_model_id    = "./Mistral-Nemo-12B-Instruct" 

input_file_path  = "translated_test_set_v3_english.jsonl" 
output_file_path = "inference_results_mistral_12b_base_english.jsonl"
metrics_file_path = "performance_metrics_mistral_12b_base_english.json"

# --- SMOKE TEST CONFIGURATION ---
SMOKE_TEST = False
MAX_EXAMPLES = 10 
SEED = 42

MAX_TOKENS    = 2048
MAX_MODEL_LEN = 16384 # 16k is safe for 12B on a 64GB A100
TP_SIZE       = 1     # 1 GPU is sufficient

# ─────────────────────────────────────────────
# 2. Pydantic Schema (Fully English)
# ─────────────────────────────────────────────
class Manufacturer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Name of the manufacturer")
    country: str = Field(description="Country of the manufacturer")

class ExpiryUnit(str, Enum):
    year = "year"
    month = "month"
    day = "day"
    years = "years"
    months = "months"
    days = "days"

class Expiry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: Union[int, float] = Field(description="Numeric value of shelf life")
    unit: ExpiryUnit = Field(
        description="Always use singular form: 'year', 'month', or 'day', even if the text is plural."
    )

class Dosage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: Union[int, float] = Field(description="Numeric value of dosage")
    unit:  str               = Field(description="Unit of measurement for dosage (e.g., mg, ml)")

class Packaging(BaseModel):
    model_config = ConfigDict(extra="forbid")
    units_count:         List[Union[int, float]] = Field(
        description="Number of tablets/units. Group arrays if identical across dosages."
    )
    unit:                str                     = Field(description="The unit item (e.g., tablet, capsule)")
    primary_container:   List[str]               = Field(description="Primary container type (e.g., blister)")
    primary_count:       List[Union[int, float]] = Field(
        description="Number of primary containers. Group arrays if types are identical."
    )
    secondary_container: str                     = Field(description="Secondary container type (e.g., carton box)")
    extras:              List[str]               = Field(
        description="Mandatory field. Additional items in the package. Return [] if none. Examples: applicator, case, sachet, desiccant."
    )

class TabletForm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    form:      str             = Field(description="Dosage form (e.g., tablets, capsules)")
    dosage:    List[Dosage]    = Field(
        description="If the drug has multiple dosages, list all of them as separate objects in this array."
    )
    packaging: List[Packaging] = Field(
        description="If different dosages have the same packaging type, combine them into one object. If container types differ, split them."
    )

class Leaflet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    #reasoning:      str                     = Field(
        #description="Analyze the text step by step. Find active substances, dosages, packaging, and shelf life BEFORE filling in the following fields."
    #)
    trade_name:     str                     = Field(description="Trade name of the medicine")
    dosage_form:    Union[TabletForm, str]  = Field(description="Form of the medicine and packaging details")
    by_rx:          bool                    = Field(description="Is it available by prescription only? (true/false)")
    composition:    str                     = Field(description="Active ingredients and composition")
    pharma_group:   str                     = Field(description="Pharmacotherapeutic group")
    manufacturer_1: Manufacturer            = Field(description="Primary manufacturer details")
    expiry:         Expiry                  = Field(description="Shelf life details")

json_schema_dict = Leaflet.model_json_schema()
schema_string = json.dumps(json_schema_dict, indent=2, ensure_ascii=False)

# ─────────────────────────────────────────────
# 3. Dynamic System Prompt
# ─────────────────────────────────────────────
BASE_SYSTEM_PROMPT = """You are a medical assistant. Extract structured information from the drug instruction leaflet.
You MUST return a pure JSON object that strictly conforms to the following JSON Schema:

{schema}

IMPORTANT: 
- If the dosage form of the drug is NOT tablets or capsules, the "dosage_form" field must be exclusively a string.
- Output ONLY the pure JSON object, without explanations, without markdown."""

system_prompt = BASE_SYSTEM_PROMPT.format(schema=schema_string)

# ─────────────────────────────────────────────
# 4. Preprocessing Functions 
# ─────────────────────────────────────────────
HEAD, TAIL = 4500, 5000
MARK = "\n[... fragment omitted ...]\n"

def cut_english(t):
    idx = t.upper().find("INSTRUCTION", 2000)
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

    print(f"Loaded {len(rows)} examples for Mistral NeMo Base English inference.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    
    # --- TOKEN SAFETY NET ---
    MAX_PROMPT_TOKENS = MAX_MODEL_LEN - MAX_TOKENS - 500 

    for ex in rows:
        clean_text = cap(cut_english(ex["input_text"]))
        tokens = tokenizer.encode(clean_text)
        
        if len(tokens) > MAX_PROMPT_TOKENS:
            print(f"⚠️ Warning: Truncating record from {len(tokens)} down to {MAX_PROMPT_TOKENS} tokens.", flush=True)
            clean_text = tokenizer.decode(tokens[:MAX_PROMPT_TOKENS])
            
        ex["_input_text"] = clean_text
    # ------------------------

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt},
             {"role": "user",   "content": f"Extract data from this document:\n\n{ex['_input_text']}"}],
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

    print(f"Initializing vLLM Engine ({base_model_id})...", flush=True)
    
    # NO LoRA arguments here, purely testing the base model capabilities
    llm = LLM(
        model=base_model_id,
        dtype="bfloat16",
        tensor_parallel_size=TP_SIZE,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )

    # Apply vLLM constraint decoding
    sampling_params = SamplingParams(
        temperature=0.0,               # Deterministic for base baseline
        max_tokens=MAX_TOKENS,
        seed=SEED,
        guided_decoding=GuidedDecodingParams(json=json_schema_dict)
    )

    print("Starting generation with Mistral NeMo Base Model...", flush=True)
    
    # 1. Start the hardware profiler thread
    monitor = HardwareMonitor(interval=0.5)
    monitor.start()

    start_time = time.time()
    
    outputs = llm.generate(
        prompts, 
        sampling_params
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
            "profiler_stats": monitor.get_summary()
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
                
                # Check for mojibake inside Expiry constraints using the English key
                tp = parsed.get("expiry") if isinstance(parsed, dict) else None
                if isinstance(tp, dict) and "unit" in tp:
                    tp["unit"] = fix_mojibake(tp["unit"])
                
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
