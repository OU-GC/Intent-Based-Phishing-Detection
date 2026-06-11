"""W15 Phase A2 — vLLM basic inference test (offline, no server needed)."""
from vllm import LLM, SamplingParams

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

print("Loading model (BF16, max_model_len=4096) ...")
llm = LLM(
    model=MODEL_ID,
    dtype="bfloat16",
    max_model_len=4096,
    gpu_memory_utilization=0.85,
    enforce_eager=True,
)
print("Model loaded successfully.")

sampling_params = SamplingParams(
    temperature=0.1,
    max_tokens=256,
)

test_prompt = (
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    "You are a helpful assistant.<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n"
    "What is phishing? Answer in 2 sentences.<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)

outputs = llm.generate([test_prompt], sampling_params)
for output in outputs:
    print("\n--- Generated Output ---")
    print(output.outputs[0].text)
    print(f"\n--- Stats ---")
    print(f"Prompt tokens: {len(output.prompt_token_ids)}")
    print(f"Output tokens: {len(output.outputs[0].token_ids)}")

print("\nA2 basic inference test PASSED")
