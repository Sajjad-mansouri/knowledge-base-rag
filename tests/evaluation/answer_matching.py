import re


def match_required_facts(
    answer: str,
    facts: tuple[str, ...],
) -> tuple[bool, ...]:
    """Match required facts using normalized whole-word phrase matching."""

    normalized_answer = answer.casefold().strip()

    return tuple(
        re.search(
            rf"(?<!\w){re.escape(fact.casefold().strip())}(?!\w)",
            normalized_answer,
        )
        is not None
        for fact in facts
    )
