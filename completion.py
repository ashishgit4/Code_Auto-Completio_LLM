"""Local model loading and code-completion generation."""

from functools import lru_cache
from typing import Dict, List


MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
MAX_NEW_TOKENS = 512
LANGUAGE_OPTIONS = (
    "Python",
    "JavaScript",
    "TypeScript",
    "Java",
    "C#",
    "C++",
    "Go",
    "Rust",
    "SQL",
    "Other",
)
CODE_LANGUAGES = {
    "Python": "python",
    "JavaScript": "javascript",
    "TypeScript": "typescript",
    "Java": "java",
    "C#": "csharp",
    "C++": "cpp",
    "Go": "go",
    "Rust": "rust",
    "SQL": "sql",
    "Other": "text",
}
SYSTEM_PROMPT = (
    "You are a code completion assistant. Use the user's language and code context. "
    "Return only the relevant code suggestion or completed code, without markdown fences "
    "or unrelated explanation. Preserve existing behavior unless asked to change it."
)


@lru_cache(maxsize=1)
def load_model(model_name: str = MODEL_NAME):
    """Load the tokenizer and model once; the first call downloads model files."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.to("cpu")
    model.eval()
    return tokenizer, model


def build_messages(
    request: str,
    code_context: str = "",
    language: str = "Python",
) -> List[Dict[str, str]]:
    """Build model messages from a request and optional incomplete code."""
    if language not in CODE_LANGUAGES:
        raise ValueError(f"Unsupported programming language: {language}")
    if not request.strip() and not code_context.strip():
        raise ValueError("Describe the code you need or provide incomplete code.")

    sections = [f"Programming language: {language}"]
    if request.strip():
        sections.append(f"Task:\n{request.strip()}")
    if code_context.strip():
        sections.append(f"Existing or incomplete code:\n{code_context.rstrip()}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def generate_completion(
    request: str,
    code_context: str = "",
    language: str = "Python",
    max_new_tokens: int = 256,
) -> str:
    """Generate a code suggestion using the locally cached language model."""
    if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"max_new_tokens must be between 1 and {MAX_NEW_TOKENS}.")

    messages = build_messages(request, code_context, language)
    import torch

    tokenizer, model = load_model()
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    input_length = inputs["input_ids"].shape[-1]
    suggestion = tokenizer.decode(
        output[0][input_length:],
        skip_special_tokens=True,
    ).strip()
    if not suggestion:
        raise RuntimeError("The model returned an empty suggestion. Please try again.")
    return suggestion
