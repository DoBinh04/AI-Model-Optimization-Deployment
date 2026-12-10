"""Workload cho benchmark.

- "chat"         : câu hỏi mở đa dạng (sinh văn bản tự do).
- "code_edit"    : sửa / viết lại code có sẵn trong prompt -> output lặp lại nhiều đoạn của input,
                   là trường hợp speculative decoding (đặc biệt n-gram / prompt lookup) phát huy tốt nhất.
- "shared_prefix": mọi request dùng chung một system prompt dài -> đo tác dụng của prefix caching (KV cache reuse).
"""

CHAT = [
    "Explain how a transformer language model generates text, step by step.",
    "Write a short story about a robot learning to paint.",
    "What are the main differences between TCP and UDP? Give examples of when to use each.",
    "Summarize the causes and consequences of the French Revolution.",
    "Explain the concept of gradient descent to a high school student.",
    "Give me a 7-day itinerary for a first trip to Japan.",
    "What is the CAP theorem? Discuss its implications for distributed databases.",
    "Write a persuasive essay on why cities should invest in public transportation.",
    "Explain how vaccines train the immune system.",
    "Describe the water cycle and how climate change affects it.",
    "Compare Python, Rust and Go for backend development.",
    "Explain what a hash table is and how collisions are handled.",
    "Write a product description for a smart water bottle.",
    "What are the pros and cons of remote work for software teams?",
    "Explain quantum entanglement in simple terms.",
    "Describe how to make a classic Italian carbonara and common mistakes to avoid.",
]

_CODE = '''
def process_orders(orders, discounts, tax_rate):
    results = []
    for order in orders:
        total = 0
        for item in order["items"]:
            price = item["price"] * item["quantity"]
            if item["sku"] in discounts:
                price = price * (1 - discounts[item["sku"]])
            total += price
        total = total * (1 + tax_rate)
        results.append({"order_id": order["id"], "customer": order["customer"], "total": round(total, 2)})
    return results


def summarize(results):
    by_customer = {}
    for r in results:
        by_customer.setdefault(r["customer"], 0)
        by_customer[r["customer"]] += r["total"]
    return sorted(by_customer.items(), key=lambda kv: kv[1], reverse=True)
'''

CODE_EDIT = [
    f"Add type hints and docstrings to the following Python code. Return the full code.\n```python{_CODE}```",
    f"Rename variables in the following code to be more descriptive and return the complete code.\n```python{_CODE}```",
    f"Add logging statements to every function in this code and return the full updated code.\n```python{_CODE}```",
    f"Convert the following Python code to use dataclasses for orders and items. Return all code.\n```python{_CODE}```",
    f"Rewrite this code to add input validation, keeping everything else the same. Return full code.\n```python{_CODE}```",
    f"Add unit-test friendly structure to this code (no behaviour change) and return the full code.\n```python{_CODE}```",
    f"Add comments explaining each line of the following code. Return the full code.\n```python{_CODE}```",
    f"Translate the following Python code to TypeScript, keeping the same structure.\n```python{_CODE}```",
]

SYSTEM_PROMPT = (
    "You are a meticulous senior support assistant for ACME Cloud. Follow the policies below.\n"
    + "\n".join(
        f"Policy {i}: When users ask about topic {i}, answer concisely, cite the relevant section, "
        f"never invent prices, and escalate billing disputes above $500 to a human agent."
        for i in range(1, 61)
    )
)

USER_QUESTIONS = [
    "How do I reset my API key?",
    "My invoice is wrong by $800, what should I do?",
    "Can I move my VM to another region?",
    "What is your uptime SLA?",
    "How do I enable two-factor authentication?",
    "Why is my storage bucket returning 403?",
    "Can I get a refund for unused credits?",
    "How do I export my logs?",
]


def build_workload(name: str, n: int):
    """Trả về list[(system, user)] dài n (lặp vòng nếu thiếu)."""
    if name == "chat":
        base = [(None, p) for p in CHAT]
    elif name == "code_edit":
        base = [(None, p) for p in CODE_EDIT]
    elif name == "shared_prefix":
        base = [(SYSTEM_PROMPT, q) for q in USER_QUESTIONS]
    elif name == "mixed":
        base = [(None, p) for p in CHAT] + [(None, p) for p in CODE_EDIT]
    else:
        raise ValueError(name)
    return [base[i % len(base)] for i in range(n)]


def to_chat_text(tokenizer, system, user):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
