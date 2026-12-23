"""The one shared prompt template for every system row.

If this changes, every baseline reruns — that is what keeps rows comparable.
"""

MAX_BILL_CHARS = 12000  # bills are long; truncation is logged per example


def build_prompt(bill_text: str, examples: list[dict] | None = None) -> tuple[str, bool]:
    """Return (prompt, truncated). `examples` are retrieval few-shot pairs."""
    truncated = len(bill_text) > MAX_BILL_CHARS
    bill = bill_text[:MAX_BILL_CHARS]
    parts = [
        "Summarize the following US congressional bill in plain language. "
        "Cover what the bill does, who it affects, and any key dates or amounts. "
        "Do not add facts that are not in the bill."
    ]
    for ex in examples or []:
        parts.append(f"\nExample bill:\n{ex['text'][:MAX_BILL_CHARS]}\n\nExample summary:\n{ex['summary']}")
    parts.append(f"\nBill:\n{bill}\n\nSummary:")
    return "\n".join(parts), truncated
