"""Response generation: Claude (API key), a local open-source LLM, or a grounded template."""
import os
import re
from functools import lru_cache

from bank_ai.config import LLM_MODEL_NAME, LOCAL_LLM_NAME

FAQ_MATCH_THRESHOLD = 0.60  # cosine similarity above which an FAQ answer is reused verbatim

SYSTEM_PROMPT = """You are a customer-support assistant for an Indian retail bank.
Write a chat reply directly to the customer, addressing them as "you", with no letter greeting,
signature or placeholders such as [Name] or [link].
Answer using ONLY facts stated in the bank policies and FAQ answers provided in <context>;
never invent numbers, scores, dates or reasons that are not in it. Past cases belong to OTHER
customers: use them only to see how such issues are resolved, never repeat their personal details
(scores, amounts, dates, reference numbers) as if they were this customer's.
Cite the policy section you rely on (for example "Fraud Handling Policy §3").
If the context does not cover the question, say so and offer to connect the customer to an agent.
Never ask the customer for their OTP, PIN, CVV or password. Keep the reply under 120 words,
empathetic and in plain English, and end with the concrete next steps."""

EMPATHY_OPENERS = {
    "Angry": "I'm sorry for the trouble this has caused, and I understand your frustration.",
    "Frustrated": "I'm sorry this is still unresolved - let me help you close it out.",
    "Urgent": "I understand this is urgent, so let's act on it right away.",
    "Anxious": "I understand this is worrying - your account's safety is our priority.",
    "Confused": "Happy to clarify this for you.",
    "Neutral": "Thank you for reaching out.",
}


def format_context(context: dict) -> str:
    """Render retrieved documents as tagged context blocks for the LLM."""
    blocks = []
    for kind in ("policies", "faqs", "tickets"):
        for doc in context[kind]:
            blocks.append(f'<doc type="{doc["source"]}" title="{doc["title"]}">\n'
                          f'{doc["text"]}\n</doc>')
    return "\n".join(blocks)


def build_user_message(query: str, context: dict, analysis: dict, actions: list[str]) -> str:
    """Prompt body shared by both LLM back-ends."""
    return (f"<context>\n{format_context(context)}\n</context>\n\n"
            f"Detected intent: {analysis['intent']} | Risk: {analysis['risk_level']} | "
            f"Customer mood: {analysis['sentiment']['label']}\n"
            f"Actions the bank will take: {', '.join(actions)}\n\n"
            f"Customer query: {query}")


LETTER_LINE = re.compile(r"^\s*(dear\b.*|(best|kind|warm) regards,?|sincerely,?|\[[^\]]*\]"
                         r"|customer (support|service) team)\s*$", re.IGNORECASE | re.MULTILINE)
PLACEHOLDER = re.compile(r"\s*(?:at|here:?)?\s*\[[^\]\n]{1,30}\]")


def clean_llm_text(text: str) -> str:
    """Small local models write letters; strip greeting/sign-off lines and [placeholders]."""
    text = PLACEHOLDER.sub("", LETTER_LINE.sub("", text))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


@lru_cache(maxsize=1)
def get_local_llm():
    """Load the local chat model once (GPU if available, otherwise CPU)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        LOCAL_LLM_NAME, dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
    return tokenizer, model.eval()


def generate_with_local_llm(query: str, context: dict, analysis: dict,
                            actions: list[str]) -> str:
    """Grounded answer from a local open-source LLM; no API key or internet needed after download."""
    import torch

    tokenizer, model = get_local_llm()
    # A small model follows instructions best with a short context: keep only the top hits.
    short_context = {"policies": context["policies"][:2], "faqs": context["faqs"][:1],
                     "tickets": context["tickets"][:1]}
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(query, short_context, analysis,
                                                               actions)}]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=300, do_sample=False,
                                repetition_penalty=1.1)
    text = clean_llm_text(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                                           skip_special_tokens=True))
    if not text:
        raise RuntimeError("Local LLM returned an empty answer.")
    return text


def llm_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def generate_with_llm(query: str, context: dict, analysis: dict, actions: list[str]) -> str:
    """Grounded answer from Claude; raises RuntimeError on any API problem."""
    import anthropic

    user_message = build_user_message(query, context, analysis, actions)
    try:
        client = anthropic.Anthropic()
        response = client.beta.messages.create(
            model=LLM_MODEL_NAME,
            max_tokens=1024,
            output_config={"effort": "low"},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.APIConnectionError as exc:
        raise RuntimeError(f"Could not reach the Claude API: {exc}") from exc
    except anthropic.RateLimitError as exc:
        raise RuntimeError("Claude API rate limit hit - try again shortly.") from exc
    except anthropic.APIStatusError as exc:
        raise RuntimeError(f"Claude API error {exc.status_code}: {exc.message}") from exc

    if response.stop_reason == "refusal":
        raise RuntimeError("The model declined to answer this query.")
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    if not text:
        raise RuntimeError("The model returned an empty answer.")
    return text


def generate_with_template(context: dict, analysis: dict, actions: list[str]) -> str:
    """Extractive answer assembled from the best retrieved FAQ / past resolution / policy."""
    parts = [EMPATHY_OPENERS.get(analysis["sentiment"]["label"], EMPATHY_OPENERS["Neutral"])]

    best_faq = context["faqs"][0] if context["faqs"] else None
    best_ticket = context["tickets"][0] if context["tickets"] else None
    if best_faq and best_faq["score"] >= FAQ_MATCH_THRESHOLD:
        parts.append(best_faq["answer"])
    elif best_ticket:
        # Past resolutions carry old reference numbers; drop them before reuse.
        parts.append(re.sub(r"\s*\(Ref #\w+\)", "", best_ticket["resolution"]))

    if context["policies"]:
        parts.append(f"(Reference: {context['policies'][0]['title']}.)")
    parts.append("Next steps: " + "; ".join(actions) + ".")
    parts.append("For your safety, never share your OTP, PIN, CVV or password with anyone.")
    return " ".join(parts)


def generate_response(query: str, context: dict, analysis: dict, actions: list[str],
                      use_llm: bool = True) -> tuple[str, str]:
    """Return (response_text, generator_used)."""
    if use_llm and llm_available():
        try:
            return generate_with_llm(query, context, analysis, actions), f"Claude ({LLM_MODEL_NAME})"
        except RuntimeError as exc:
            print(f"[warn] Claude generation failed, trying local LLM: {exc}")
    if use_llm:
        try:
            return (generate_with_local_llm(query, context, analysis, actions),
                    f"Local LLM ({LOCAL_LLM_NAME})")
        except (OSError, RuntimeError, ImportError) as exc:
            print(f"[warn] local LLM failed, using template: {exc}")
    return generate_with_template(context, analysis, actions), "Retrieval template"
