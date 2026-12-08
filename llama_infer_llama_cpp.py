import json
import time
from multiprocessing import Pool
from typing import Union, List
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict
from llama_cpp import Llama

# ─────────────────────────────────────────────
# 1. Pydantic Schema Definition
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
    unit: ExpiryUnit = Field(alias="одиниця вимірювання")

class Dosage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: Union[int, float] = Field(alias="значення")
    unit:  str               = Field(alias="одиниця")

class Packaging(BaseModel):
    model_config = ConfigDict(extra="forbid")
    units_count:         List[Union[int, float]] = Field(alias="кількість_одиниць")
    unit:                str                     = Field(alias="одиниця")
    primary_container:   List[str]               = Field(alias="первинний_контейнер")
    primary_count:       List[Union[int, float]] = Field(alias="кількість_первинних_контейнерів")
    secondary_container: str                     = Field(alias="вторинний_контейнер")
    extras:              List[str]               = Field(alias="комплектація")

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
schema_string = json.dumps(json_schema_dict, ensure_ascii=False)

BASE_SYSTEM_PROMPT = f"""Ти — медичний асистент. Витягни структуровану інформацію. 
Ти ПОВИНЕН повернути чистий JSON. Schema: {schema_string}"""

# ─────────────────────────────────────────────
# 2. Worker Initialization
# ─────────────────────────────────────────────
worker_llm = None

def init_worker(model_path, ctx_len):
    """Initializes Llama 3.1 inside each multiprocessing worker."""
    global worker_llm
    worker_llm = Llama(
        model_path=model_path,
        n_ctx=ctx_len,
        n_gpu_layers=-1,        # Offload 100% of layers to the A100
        flash_attn=True,        # Boost speed for long contexts
        verbose=False,          # Keep logs clean
        chat_format="llama-3"   # CRITICAL: Formats prompts specifically for Llama 3/3.1
    )

# ─────────────────────────────────────────────
# 3. Inference Logic
# ─────────────────────────────────────────────
def process_document(row):
    """Processes a single document and returns the JSON extraction."""
    global worker_llm
    
    messages = [
        {"role": "system", "content": BASE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Витягни дані з цього документа:\n\n{row['_input_text']}"}
    ]
    
    try:
        response = worker_llm.create_chat_completion(
            messages=messages,
            temperature=0.0,
            response_format={
                "type": "json_object",
                "schema": json_schema_dict
            }
        )
        row["_raw_output"] = response["choices"][0]["message"]["content"]
        row["_tokens_used"] = response["usage"]["completion_tokens"]
    except Exception as e:
        row["_raw_output"] = f'{{"error": "{str(e)}" }}'
        row["_tokens_used"] = 0
        
    return row

# ─────────────────────────────────────────────
# 4. Main Execution
# ─────────────────────────────────────────────
def main():
    input_file_path = "updated_test_set_v2.jsonl"
    output_file_path = "inference_results_llama3_1.jsonl"
    model_path = "./Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf"
    
    # Load dataset
    with open(input_file_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    
    # Truncate text to fit context limits safely
    for ex in rows:
        ex["_input_text"] = ex["input_text"][:4500] 

    print(f"Starting extraction for {len(rows)} documents using Llama 3.1 8B...")
    start_time = time.time()
    
    # Launch 5 workers (matches A100 VRAM and CPU core limits safely)
    with Pool(processes=5, initializer=init_worker, initargs=(model_path, 8192)) as pool:
        completed_rows = []
        for i, result in enumerate(pool.imap_unordered(process_document, rows)):
            completed_rows.append(result)
            print(f"Processed {i+1}/{len(rows)} documents...", flush=True)

    end_time = time.time()
    print(f"\n✅ Finished processing {len(rows)} documents in {round(end_time - start_time, 2)} seconds.")

    # Save outputs to disk
    with open(output_file_path, "w", encoding="utf-8") as outfile:
        for ex in completed_rows:
            try:
                parsed = json.loads(ex["_raw_output"])
            except:
                parsed = {"failed_parse": ex["_raw_output"]}
            outfile.write(json.dumps({"input_text": ex["_input_text"], "predicted_json": parsed}, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()