"""What a detector is asked for: its list, and the words a task adds."""

from canopy_perception.phrases import narrows, phrase_pairs


def test_an_entry_may_name_its_wording():
    assert phrase_pairs(["mug", "red_block=bright red plastic block", " ", "mug"]) == [
        ("mug", "mug"),
        ("red_block", "bright red plastic block"),
    ]


def test_a_word_the_list_does_not_have_is_added_once():
    assert phrase_pairs(["mug"], ["toy robot", "toy robot", ""]) == [
        ("mug", "mug"),
        ("toy robot", "toy robot"),
    ]


def test_a_word_that_only_narrows_an_entry_is_left_to_it():
    # Asked for as "red mug" too, one mug would come back under two names.
    pairs = phrase_pairs(["mug", "dining table"], ["red mug", "Mug", "table", "mug rack"])
    assert pairs == [
        ("mug", "mug"),
        ("dining table", "dining table"),
        ("table", "table"),
        ("mug rack", "mug rack"),
    ]


def test_narrowing_compares_whole_words():
    assert narrows("red mug", "mug")
    assert narrows("mug", "mug")
    assert not narrows("mug", "red mug")
    assert not narrows("beermug", "mug")
    assert not narrows("mug", "")


def test_no_list_still_takes_a_task_s_words():
    assert phrase_pairs([], ["toy robot=orange toy robot"]) == [("toy robot", "orange toy robot")]
