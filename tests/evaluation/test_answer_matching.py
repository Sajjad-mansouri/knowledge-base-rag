import pytest

from tests.evaluation.answer_matching import match_required_facts


@pytest.mark.parametrize(
    ("answer", "facts", "expected"),
    [
        (
            "Database transactions provide atomicity and consistency.",
            ("atomicity", "consistency"),
            (True, True),
        ),
        (
            "Database transactions provide atomicity.",
            ("atomicity", "consistency"),
            (True, False),
        ),
        (
            "ATOMICITY is guaranteed by database transactions.",
            ("atomicity",),
            (True,),
        ),
        (
            "The database provides atomic guarantees.",
            ("atomic",),
            (True,),
        ),
        (
            "",
            ("atomicity",),
            (False,),
        ),
        (
            "Any answer",
            (),
            (),
        ),
    ],
)
def test_match_required_facts(
    answer: str,
    facts: tuple[str, ...],
    expected: tuple[bool, ...],
) -> None:
    assert match_required_facts(answer, facts) == expected
