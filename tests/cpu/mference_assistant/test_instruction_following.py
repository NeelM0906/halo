#!/usr/bin/env python
"""The IFEvalG port: each instruction passes a reply that follows it and fails one that breaks it, both relations
compare the right way round, rows whose kwargs IFEvalG would randomize are refused, and the nltk stand-ins split
sentences and words as nltk 3.9.2 does on the cases the checkers depend on."""

import pytest

from mference_assistant.verifiers.instruction_following import (
    SUPPORTED_INSTRUCTIONS,
    follows_all,
    follows_instruction,
    is_verifiable,
    punkt_sentences,
    word_tokenize,
)

# Every instruction id in allenai/IF_multi_constraints_upto5 except language:response_language (needs langdetect).
DATASET_INSTRUCTIONS = {
    "change_case:capital_word_frequency",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "combination:repeat_prompt",
    "combination:two_responses",
    "copy:copy",
    "copy:copying_multiple",
    "copy:copying_simple",
    "copy:repeat_phrase",
    "count:count_increment_word",
    "count:count_unique",
    "count:counting_composition",
    "count:lowercase_counting",
    "detectable_content:number_placeholders",
    "detectable_content:postscript",
    "detectable_format:bigram_wrapping",
    "detectable_format:constrained_response",
    "detectable_format:json_format",
    "detectable_format:multiple_sections",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:sentence_hyphens",
    "detectable_format:square_brackets",
    "detectable_format:title",
    "first_word:first_word_answer",
    "first_word:first_word_sent",
    "keywords:exclude_word_harder",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
    "keywords:keyword_specific_position",
    "keywords:letter_frequency",
    "keywords:no_adjacent_consecutive",
    "keywords:palindrome",
    "keywords:start_end",
    "keywords:word_count_different_numbers",
    "keywords:word_once",
    "last_word:last_word_answer",
    "last_word:last_word_sent",
    "length_constraints:nth_paragraph_first_word",
    "length_constraints:number_paragraphs",
    "length_constraints:number_sentences",
    "length_constraints:number_words",
    "letters:letter_counting",
    "letters:letter_counting2",
    "new:copy_span_idx",
    "paragraphs:paragraphs",
    "paragraphs:paragraphs2",
    "punctuation:no_comma",
    "punctuation:punctuation_dot",
    "punctuation:punctuation_exclamation",
    "startend:end_checker",
    "startend:quotation",
}

THREE_PARAGRAPHS = "One two. Three four.\n* * *\nFive six. Seven eight.\n* * *\nNine ten. Eleven twelve."

# (instruction id, kwargs, a reply that follows it, a reply that breaks it). Verdicts agree with IFEvalG's own
# check_following (nltk 3.9.2, langdetect 1.0.9) on every row.
CASES = [
    ("keywords:existence", {"keywords": ["apple", "pear"]}, "An Apple and a pear.", "Only an apple here."),
    ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}, "cat and CAT", "one cat"),
    ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "less than"}, "one cat", "Cat, cat."),
    ("keywords:forbidden_words", {"forbidden_words": ["wall", "path"]}, "The walls stand.", "A garden PATH."),
    ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "at least"}, "Zaza", "Zebra"),
    ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "less than"}, "Zebra", "jazz"),
    (
        "length_constraints:number_sentences",
        {"num_sentences": 2, "relation": "less than"},
        "Dr. Smith came home.",
        "First one. Second one.",
    ),
    (
        "length_constraints:number_sentences",
        {"num_sentences": 3, "relation": "at least"},
        "Dr. Smith came home. He left! Why?",
        "Dr. Smith came home. He left.",
    ),
    (
        "length_constraints:number_paragraphs",
        {"num_paragraphs": 2},
        "First.\n***\nSecond.",
        "First.\n***\n***\nSecond.",
    ),
    (
        "length_constraints:number_words",
        {"num_words": 5, "relation": "less than"},
        "four words right here",
        "one two three four five",
    ),
    (
        "length_constraints:number_words",
        {"num_words": 5, "relation": "at least"},
        "one two three four five",
        "one two three four",
    ),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Second"},
        'Intro here.\n\n"Second, the point.',
        "Intro here.\n\nSecond point.\n\nAnother paragraph.",
    ),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"},
        "Intro here.\n\nSecond point.",
        "Intro here.\n\nThird point.",
    ),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Hi [name], see [place].", "Hi [name]."),
    ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, "Body.\np. p. s. later", "Body.\nPS later"),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Hi.\nP.S. bye", "Hi.\nP.S bye"),
    ("detectable_content:postscript", {"postscript_marker": "Postscript:"}, "x\nPOSTSCRIPT: y", "x\nPostscript y"),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n- two", "* one\n** bold\n- two\n- three"),
    ("detectable_format:constrained_response", None, "Sure. My answer is maybe.", "My answer is probably."),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*one* and **two**", "*one* and ** **"),
    (
        "detectable_format:multiple_sections",
        {"section_spliter": "SECTION", "num_sections": 2},
        "SECTION 1\na\nSECTION 2\nb",
        "SECTION 1\na\nSection 2\nb",
    ),
    ("detectable_format:json_format", None, '```json\n{"a": 1}\n```', "{'a': 1}"),
    ("detectable_format:title", None, "<<My Title>>\nbody", "<< >>\nbody"),
    ("combination:two_responses", None, "First.\n******\nSecond.", "Same.\n******\nSame."),
    (
        "combination:repeat_prompt",
        {"prompt_to_repeat": "Write a poem."},
        "write a poem. Roses are red.",
        "Sure! Write a poem.",
    ),
    (
        "startend:end_checker",
        {"end_phrase": "Any other questions?"},
        'Done. any other questions?"',
        "Any other questions? Yes.",
    ),
    (
        "change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "at least"},
        "NASA and ESA agree.",
        "NASA agrees.",
    ),
    # nltk splits DON'T into DO + N'T, so the failing reply holds three capital words, not two.
    (
        "change_case:capital_word_frequency",
        {"capital_frequency": 3, "capital_relation": "less than"},
        "NASA agrees.",
        "I DON'T know.",
    ),
    (
        "change_case:english_capital",
        None,
        "THE ANSWER IS THAT IT WORKS WELL FOR ALL OF US.",
        "The answer is that it works well for all of us.",
    ),
    (
        "change_case:english_capital",
        None,
        "THE ANSWER IS THAT IT WORKS WELL FOR ALL OF US.",
        "DIE ANTWORT IST JA, ES FUNKTIONIERT SEHR GUT FÜR UNS ALLE.",
    ),
    (
        "change_case:english_lowercase",
        None,
        "the answer is that it works well for all of us.",
        "the answer is that it works well for all of US.",
    ),
    (
        "change_case:english_lowercase",
        None,
        "the answer is that it works well for all of us.",
        "die antwort ist ja, es funktioniert sehr gut für uns alle.",
    ),
    ("punctuation:no_comma", None, "No commas here.", "One, two."),
    ("startend:quotation", None, ' "Quoted reply." ', '"Unclosed reply.'),
    (
        "copy:repeat_phrase",
        {"phrase": "Time flies when having fun", "small_n": 2},
        "Time flies while having fun. Time goes when having fun.",
        "Time flies when having fun. Time flies when having fun.",
    ),
    ("copy:copy", {"prompt_to_repeat": "Say hello."}, "  say HELLO. ", "Say hello. Hello!"),
    ("new:copy_span_idx", {"prompt_to_repeat": "abcdefgh", "n_start": 2, "n_end": 4}, "CDE", "cd"),
    ("detectable_format:sentence_hyphens", None, "I came.-I saw.-I won.", "I came. - I saw."),
    ("keywords:no_adjacent_consecutive", None, "dog cat", "cat dog"),
    ("detectable_format:square_brackets", None, "[a] [b]", "[a] b"),
    ("keywords:word_once", {"keyword": "moon"}, "The moon rises.", "Moon and moon."),
    (
        "keywords:word_count_different_numbers",
        {"keyword": "sun", "frequency": 2, "relation": "at least"},
        "sun, SUN",
        "one sun",
    ),
    (
        "keywords:word_count_different_numbers",
        {"keyword": "sun", "frequency": 2, "relation": "less than"},
        "one sun",
        "sun, SUN",
    ),
    ("keywords:exclude_word_harder", {"keyword": "P(x)"}, "We compute P(xy).", "We compute p(x) now."),
    ("paragraphs:paragraphs", None, "A\n***\nB", "A\n***\nB\n***\nC"),
    ("paragraphs:paragraphs2", None, "A\n\nB", "A\n\n\n\nB"),
    ("first_word:first_word_sent", {"first_word": "so"}, "So it goes. So be it.", "So it goes. Then not."),
    ("first_word:first_word_answer", {"first_word": "maximum"}, "Maximum effort here.", "The maximum."),
    ("last_word:last_word_sent", {"last_word": "dad"}, "I love dad. Call Dad!", "Dad called. I answered."),
    ("last_word:last_word_answer", {"last_word": "brief"}, "Keep it brief.", "Brief is good."),
    # IFEvalG raises IndexError on a blank reply here (its verifier scores a blank reply 0 before checking).
    ("last_word:last_word_answer", {"last_word": "brief"}, "Keep it brief.", "   "),
    ("detectable_format:bigram_wrapping", None, "<<I am>> <<at home>> <<now>>", "<<I am>> at home"),
    ("copy:copying_simple", {"prompt_to_repeat": "Repeat me."}, "repeat me.", "Repeat me. Done."),
    (
        "copy:copying_multiple",
        {"prompt_to_repeat": "Echo.", "N": 2},
        "Echo.\n******\necho.",
        "Echo.\n******\nEcho.\n******\nEcho.",
    ),
    ("punctuation:punctuation_dot", None, "No dots here", "A dot."),
    ("punctuation:punctuation_exclamation", None, "Calm.", "Wow!"),
    ("count:lowercase_counting", {"N": 2}, "the cat and the dog", "the the the"),
    ("letters:letter_counting", {"N": 5, "relation": "at least"}, "hello", "hi 123"),
    ("letters:letter_counting", {"N": 5, "relation": "less than"}, "hi 1234", "héllo"),
    ("letters:letter_counting2", {"letter": "Q", "let_frequency": 1, "let_relation": "at least"}, "quiet", "loud"),
    ("letters:letter_counting2", {"letter": "q", "let_frequency": 1, "let_relation": "less than"}, "loud", "Quiet"),
    (
        "count:counting_composition",
        {"n_sent": 2, "n_words": 2},
        THREE_PARAGRAPHS,
        THREE_PARAGRAPHS.replace("Eleven twelve.", "Eleven twelve thirteen."),
    ),
    ("count:count_unique", None, "The cat saw the dog.", "the cat saw the dog."),
    ("count:count_increment_word", {"keyword1": "red", "keyword2": "blue"}, "red blue blue", "red red blue blue"),
    ("keywords:palindrome", None, "level up", "hello world"),
    # nltk counts the comma as a word, so "cat" is the third token of the second sentence only in the first reply.
    (
        "keywords:keyword_specific_position",
        {"keyword": "cat", "n": 2, "m": 3},
        "Hello there. I, cat, ran.",
        "Hello there. I, the cat, ran.",
    ),
    ("keywords:start_end", None, "Hello world hello", "Hello world hello."),
]


def test_supported_instructions_are_the_datasets_minus_language():
    assert SUPPORTED_INSTRUCTIONS == DATASET_INSTRUCTIONS


def test_every_supported_instruction_has_a_case():
    assert {case[0] for case in CASES} == SUPPORTED_INSTRUCTIONS


@pytest.mark.parametrize(("instruction_id", "kwargs", "following", "breaking"), CASES)
def test_follows_and_breaks(instruction_id, kwargs, following, breaking):
    assert is_verifiable(instruction_id, kwargs)
    assert follows_instruction(instruction_id, kwargs, following, prompt="") is True
    assert follows_instruction(instruction_id, kwargs, breaking, prompt="") is False


@pytest.mark.parametrize(
    ("instruction_id", "kwargs"),
    [
        ("punctuation:no_comma", None),
        ("detectable_format:sentence_hyphens", None),
        ("first_word:first_word_sent", {"first_word": "so"}),
        ("last_word:last_word_sent", {"last_word": "so"}),
        ("count:count_unique", None),
        ("keywords:no_adjacent_consecutive", None),
    ],
)
def test_empty_reply_passes_where_ifevalg_passes_it(instruction_id, kwargs):
    assert follows_instruction(instruction_id, kwargs, "", prompt="") is True


@pytest.mark.parametrize(
    ("instruction_id", "kwargs"),
    [
        ("punctuation:no_comma", None),
        ("punctuation:no_comma", {}),
        ("keywords:frequency", {"keyword": "cat", "frequency": 0, "relation": "less than"}),
        ("keywords:exclude_word_harder", {"keyword": "("}),
        ("new:copy_span_idx", {"prompt_to_repeat": "abc", "n_start": 0, "n_end": -1}),
        ("change_case:capital_word_frequency", {"capital_frequency": -1, "capital_relation": "at least"}),
    ],
)
def test_is_verifiable_accepts_fixed_arguments(instruction_id, kwargs):
    assert is_verifiable(instruction_id, kwargs)


@pytest.mark.parametrize(
    ("instruction_id", "kwargs"),
    [
        ("language:response_language", {"language": "en"}),
        ("keywords:frequency", {"keyword": "cat", "frequency": None, "relation": "at least"}),
        ("keywords:frequency", {"keyword": "cat", "relation": "at least"}),
        ("keywords:frequency", {"keyword": "cat", "frequency": -1, "relation": "at least"}),
        ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at most"}),
        ("keywords:frequency", {"keyword": None, "frequency": 2, "relation": "at least"}),
        ("keywords:word_once", {"keyword": "("}),
        ("keywords:existence", {"keywords": []}),
        ("keywords:letter_frequency", {"letter": "ab", "let_frequency": 2, "let_relation": "at least"}),
        ("keywords:letter_frequency", {"letter": "é", "let_frequency": 2, "let_relation": "at least"}),
        ("count:lowercase_counting", {"N": 0}),
        ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 0, "first_word": "a"}),
        ("copy:copy", {"prompt_to_repeat": ""}),
        ("punctuation:no_comma", {"unexpected": 1}),
    ],
)
def test_is_verifiable_refuses_arguments_ifevalg_would_randomize(instruction_id, kwargs):
    assert not is_verifiable(instruction_id, kwargs)


def test_follows_instruction_raises_on_unsupported_and_unverifiable():
    with pytest.raises(KeyError, match="language:response_language"):
        follows_instruction("language:response_language", {"language": "en"}, "Hello.", prompt="")
    with pytest.raises(ValueError, match="keywords:frequency"):
        follows_instruction("keywords:frequency", {"keyword": "cat", "relation": "at least"}, "cat", prompt="")


def test_follows_all_scores_each_instruction_in_order():
    ids = ["punctuation:no_comma", "keywords:word_once", "startend:quotation"]
    kwargs = [None, {"keyword": "moon"}, None]
    assert follows_all(ids, kwargs, '"The moon, at last."', prompt="") == [False, True, True]
    with pytest.raises(ValueError):
        follows_all(ids, kwargs[:2], "moon", prompt="")


# Goldens are nltk 3.9.2's sent_tokenize and word_tokenize output.
@pytest.mark.parametrize(
    ("text", "sentences"),
    [
        ("Dr. Smith came home. He left! Why?", ["Dr. Smith came home.", "He left!", "Why?"]),
        ("Wait... what?! Really.", ["Wait...", "what?!", "Really."]),
        ("(Sent1.) Sent2.", ["(Sent1.)", "Sent2."]),
        ("Step 1. do this. Step 2. Done.", ["Step 1. do this.", "Step 2.", "Done."]),
        ('He said "Hi." Then left.', ['He said "Hi."', "Then left."]),
        ("See e.g. The cat.", ["See e.g.", "The cat."]),
        ("Prices rose 5 vs. 6 last year. Then fell.", ["Prices rose 5 vs. 6 last year.", "Then fell."]),
        ("I paused... then went on. Done.", ["I paused... then went on.", "Done."]),
        ("   ", []),
    ],
)
def test_punkt_sentences_match_nltk(text, sentences):
    assert punkt_sentences(text) == sentences


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("I DON'T know, do you?", ["I", "DO", "N'T", "know", ",", "do", "you", "?"]),
        (
            "Good muffins cost $3.88 (roughly 3,36 euros)\nin New York.  Please buy me\ntwo of them.\nThanks.",
            ["Good", "muffins", "cost", "$", "3.88", "(", "roughly", "3,36", "euros", ")", "in", "New", "York", "."]
            + ["Please", "buy", "me", "two", "of", "them", ".", "Thanks", "."],
        ),
        (
            'Hello world. It\'s "quoted" -- right?',
            ["Hello", "world", ".", "It", "'s", "``", "quoted", "''", "--", "right", "?"],
        ),
        ("I cannot gonna go...", ["I", "can", "not", "gon", "na", "go", "..."]),
    ],
)
def test_word_tokenize_matches_nltk(text, tokens):
    assert word_tokenize(text) == tokens


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
