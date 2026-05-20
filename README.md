*This project has been created as part of the 42 curriculum by [hamezoua, ].*

# Call Me Maybe - Introduction to Function Calling in LLMs

## Description
This project implements a lightweight, precise, and fully local **Function Calling System** using a small parameter Large Language Model (`Qwen/Qwen3-0.6B`). The primary goal is to reliably translate unstructured natural language prompts into highly structured, syntactically valid JSON function arguments. 

Unlike large commercial APIs that rely on massive models to inherently generate structured output, this solution leverages a local constrained decoding architecture to enforce schema adherence directly during the token generation phase.

---

## Features
- **Deterministic Routing:** Guarantees selection of valid, existing functions.
- **Strict Grammar Enforcement:** Eliminates JSON formatting errors at the logit level.
- **Local Enforcement:** Runs completely on small-footprint models without external API dependencies.

---

## Algorithm Explanation
The system operates on a custom **Constrained Decoding** mechanism divided into two core sequential phases:

### 1. Function Selection (Routing)
Before generating arguments, the model must commit to a valid function name. 
- The system pre-encodes all available function names from `functions_definition.json` into token ID sequences.
- During generation, the `FunctionCaller` class evaluates the `input_ids` and applies a prefix-matching tree (Trie-like logic).
- Logits for any token that does not perfectly match a valid continuation of an existing function name are forced to `-inf`. 

### 2. Parameter & Value Constraint
Once the function is locked, the `BuildJson` class takes over to construct the arguments block:
- **Structural Tokens:** The JSON boilerplate (`{ "prompt": "...", "name": "...", "parameters": {`) is safely managed to maintain proper context framing.
- **Type-Safe Value Injection:** The system checks the function definition schema for each expected key. 
  - If the expected type is a `number`, logits are heavily masked to only allow numerical tokens (`.0123456789`) and control trailing structures (like `, ` or `} `).
  - If the expected type is a `string`, a tracking state ensures proper double-quote balancing while forcing specific character handling to avoid structural breakage.

---

## Design Decisions
- **Logit Masking over Post-Parsing:** Instead of letting the model freely generate text and using complex regex or parsing libraries to fix it retroactively, we manipulate probabilities at every single token step. If a token violates the target state structure, its probability becomes zero.
- **State-Driven Tokenization Boundaries:** We isolated states like `ALL_JSON`, `N_VALUES`, and `N_LAST_VALUES` into a dedicated state tracker (`__get_state`). This separation keeps the decoding loop modular and clean.
- **Static In-Memory Function Indexing:** Functions are indexed by position at startup, transforming search complexities into fast $O(1)$ array lookups during the main generation loop.

---

## Performance Analysis
- **Accuracy:** Reaches virtually **100% syntactic JSON validity**. Because the decoding loop physically prevents illegal characters from being selected, formatting failures or missing brackets are structurally impossible.
- **Speed:** Highly optimized for local execution. By feeding pre-calculated parameter strings (`parametr_id`) directly back into the context, we significantly reduce unnecessary model forward passes.
- **Reliability:** Safely bypasses the common "infinite loop" or "repetition trap" vulnerabilities inherent to small models when they encounter invalid JSON structures.

---

## Challenges Faced
- **The Scrambled Context Trap:** Initially, the model would occasionally trap itself in a `while True` loop, repeatedly outputting identical tokens (e.g., `0`). Through rigid debugging, we discovered that generating structurally malformed initial strings polluted the model's key-value cache. Resolving the syntax formatting in the base text variable restored perfect token distribution behavior.
- **Floating Point Boundaries:** Ensuring small models cleanly exit numerical generation loops without omitting trailing zeros or mangling commas required strict look-ahead matching patterns inside the token filtering layer.

---

## Testing Strategy
The solution was thoroughly validated using a comprehensive automation pipeline:
1. **Schema Compliance Verification:** Outputs were systematically piped into `json.loads()` to verify formatting compliance.
2. **Boundary Testing:** Fed complex, ambiguous user prompts designed to trigger false routing matches.
3. **Execution Profiling:** Leveraged high-precision monotonic counters (`time.perf_counter()`) to track generation latency per query token.

---

## Instructions

### Prerequisites
Make sure you have `uv` installed on your system. If not, you can install it via:
```bash
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
uv venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
uv sync
uv run python -m src.main --functions_definition data/input/functions_definition.json --input data/input/function_calling_tests.json --output data/output/function_calling_results.json