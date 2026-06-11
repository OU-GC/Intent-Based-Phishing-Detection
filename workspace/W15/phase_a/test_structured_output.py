import json
from vllm import LLM, SamplingParams

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

CLASSIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "label":    {"type": "string", "enum": ["phishing", "benign"]},
        "intent":   {"type": "string", "enum": ["BEC", "credential_theft", "malware", "benign"]},
        "evidence": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
        },
    },
    "required": ["label", "intent", "evidence"],
}

SYSTEM_PROMPT = """You are a cybersecurity analyst classifying emails as phishing or benign.

For every email the user provides, output ONLY one JSON object matching:
{
  "label":    "phishing" | "benign",
  "intent":   "BEC" | "credential_theft" | "malware" | "benign",
  "evidence": [string, string, ...]
}

Output rules:
- Output the JSON object only — no preamble, no markdown fences, no trailing text.
- "evidence" must contain at least 2 items. Each item MUST be a direct verbatim
  quote of <= 15 words copied EXACTLY from the email's Subject, From, or Body.

Intent rules:
- If "label" is "benign", "intent" must also be "benign".
- Use "BEC" ONLY when ALL of these hold: (a) specific financial request, (b) urgent framing, (c) sender impersonation.
- Use "credential_theft" for fake login/account verification traps.
- Use "malware" for malicious attachment/link delivery."""

TEST_EMAILS = [
    {
        "name": "phishing_credential",
        "text": "Subject: Your PayPal account has been limited\nFrom: service@paypa1-secure.com\nBody:\nDear Customer, We have noticed unusual activity on your account. Please verify your identity immediately by clicking the link below or your account will be permanently suspended within 24 hours.\nhttps://paypa1-secure.com/verify",
        "expected_label": "phishing",
    },
    {
        "name": "benign_newsletter",
        "text": "Subject: Team standup notes - May 28\nFrom: alice@company.com\nBody:\nHi everyone, here are the notes from today's standup. Bob will finish the API refactor by Thursday. Carol is on PTO next week. Please update your Jira tickets before EOD.",
        "expected_label": "benign",
    },
]

print("Loading model for Structured Output test...")
llm = LLM(
    model=MODEL_ID,
    dtype="bfloat16",
    max_model_len=4096,
    gpu_memory_utilization=0.85,
    enforce_eager=True,
)

try:
    from vllm.sampling_params import GuidedDecodingParams
    guided_params = GuidedDecodingParams(json=CLASSIFICATION_SCHEMA)
    structured_params = SamplingParams(temperature=0.1, max_tokens=512, guided_decoding=guided_params)
except ImportError:
    structured_params = SamplingParams(temperature=0.1, max_tokens=512)
    setattr(structured_params, 'guided_json', json.dumps(CLASSIFICATION_SCHEMA))

prompts = []
for em in TEST_EMAILS:
    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{em['text']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    prompts.append(prompt)

outputs_structured = llm.generate(prompts, structured_params)

results = []
for em, output in zip(TEST_EMAILS, outputs_structured):
    raw = output.outputs[0].text.strip()
    print(f"\n--- {em['name']} (expected: {em['expected_label']}) ---")
    print(f"Raw output:\n{raw}")
    try:
        parsed = json.loads(raw)
        ok = (parsed.get("label") == em["expected_label"])
        results.append(True)
    except json.JSONDecodeError as e:
        print(f"❌ JSON parse failed: {e}")
        results.append(False)

print("\n" + "="*70)
print(f"SUMMARY: {sum(results)}/{len(results)} valid JSONs")
print("="*70)
print(f"\n{'' if all(results) else ''} A3 structured output test {'PASSED' if all(results) else 'FAILED'}")
