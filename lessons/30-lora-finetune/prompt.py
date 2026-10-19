"""Lesson 30: the one prompt used for training and for every evaluation (base and fine-tuned see the same text)."""


def build_prompt(tok, labels: list[str], text: str) -> str:
    user = ("Classify this bank customer message into exactly one intent from the list. "
            "Answer with the intent name only, nothing else.\n\n"
            f"Intents: {', '.join(labels)}\n\nMessage: {text}")
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
