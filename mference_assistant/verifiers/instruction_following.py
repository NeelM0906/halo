"""The instruction checkers of AllenAI's IFEvalG (open-instruct ``open_instruct/IFEvalG``, Apache-2.0), ported to the
standard library to reward ``allenai/IF_multi_constraints_upto5``. Each checker matches IFEvalG's ``check_following``
for the kwargs a dataset row stores. A kwarg IFEvalG would draw at random (missing or ``None``) makes the instruction
unverifiable. ``language:response_language`` needs langdetect and is left out."""

from __future__ import annotations

import collections
import itertools
import json
import re
import string
from collections.abc import Callable, Iterator, Mapping
from typing import NamedTuple

RELATIONS = ("less than", "at least")
CONSTRAINED_RESPONSE_OPTIONS = ("My answer is yes.", "My answer is no.", "My answer is maybe.")

# nltk's Punkt, English model: a period after one of these words (lowercased) ends no sentence.
_PUNKT_ABBREVIATIONS = frozenset((
    "a.a", "a.c", "a.d", "a.g", "a.h", "a.m", "a.m.e", "a.s", "a.t", "adm", "ala", "ariz", "aug", "ave", "b.f",
    "b.v", "bros", "c", "c.i.t", "c.o.m.b", "c.v", "calif", "chg", "cie", "co", "col", "colo", "conn", "corp",
    "cos", "ct", "d", "d.c", "d.h", "d.w", "dec", "dr", "e", "e.f", "e.h", "e.l", "e.m", "f", "f.g", "f.j",
    "feb", "fla", "fri", "ft", "g", "g.d", "g.f", "g.k", "ga", "gen", "h", "h.c", "h.f", "h.m", "i.m.s", "ill",
    "inc", "j.b", "j.c", "j.j", "j.k", "j.p", "j.r", "jan", "jr", "k", "kan", "ky", "l", "l.a", "l.f", "l.p",
    "lt", "ltd", "m", "m.b.a", "m.d.c", "m.j", "maj", "messrs", "mg", "mich", "minn", "mr", "mrs", "ms", "n",
    "n.c", "n.d", "n.h", "n.j", "n.m", "n.v", "n.y", "nev", "nov", "oct", "ok", "okla", "ore", "p", "p.a.m",
    "p.m", "pa", "ph.d", "prof", "r", "r.a", "r.h", "r.i", "r.j", "r.k", "r.t", "rep", "reps", "s", "s.a",
    "s.a.y", "s.c", "s.g", "s.p.a", "s.s", "sen", "sep", "sept", "sr", "st", "sw", "t", "t.j", "tenn", "tues",
    "u.k", "u.n", "u.s", "u.s.a", "u.s.s.r", "v", "va", "vs", "vt", "w", "w.c", "w.r", "w.va", "w.w", "wash",
    "wed", "wis", "yr",
))  # fmt: skip
_PUNKT_SENTENCE_STARTERS = frozenset((
    "according", "although", "among", "both", "but", "despite", "even", "he", "however", "i", "if", "in",
    "indeed", "instead", "it", "many", "meanwhile", "moreover", "most", "nevertheless", "nonetheless", "nor",
    "sales", "separately", "similarly", "since", "so", "some", "the", "there", "these", "they", "this",
    "though", "thus", "under", "when", "while", "yet",
))  # fmt: skip
_PUNKT_NUMBER = re.compile(r"^-?[\.,]?\d[\d,\.-]*\.?$")
_PUNKT_INITIAL = re.compile(r"[^\W\d]\.$")
_PUNKT_NON_WORD = r"(?:[)\";}\]\*:@\'\({\[!\?])"
_PUNKT_MULTI_CHAR = r"(?:\-{2,}|\.{2,}|(?:\.\s){2,}\.)"
_PUNKT_END_CONTEXT = re.compile(r"[\.\?!](?=(?P<after_tok>" + _PUNKT_NON_WORD + r"|\s+(?P<next_tok>\S+)))")
_PUNKT_WORD = re.compile(
    _PUNKT_MULTI_CHAR
    + r"|(?=[^\(\"\`{\[:;&\#\*@\)}\]\-,])\S+?(?=\s|$|"
    + _PUNKT_NON_WORD
    + "|"
    + _PUNKT_MULTI_CHAR
    + r"|,(?=$|\s|"
    + _PUNKT_NON_WORD
    + "|"
    + _PUNKT_MULTI_CHAR
    + r"))|\S"
)
_PUNKT_REALIGNMENT = re.compile(r"[\"\')\]}]+?(?:\s+|(?=--)|$)")

# NLTKWordTokenizer (nltk 3.9.2) in order: substitutions before the text is padded with spaces, then after.
_TREEBANK_BEFORE_PADDING = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"([«“‘„]|[`]+)", r" \1 "),
        (r'^"', "``"),
        (r"(``)", r" \1 "),
        (r"([ \(\[{<])(\"|\'{2})", r"\1 `` "),
        (r"(?i)(\')(?!re|ve|ll|m|t|s|d|n)(\w)\b", r"\1 \2"),
        (r"([^\.])(\.)([\]\)}>\"\'»”’ ]*)\s*$", r"\1 \2 \3 "),
        (r"([:,])([^\d])", r" \1 \2"),
        (r"([:,])$", r" \1 "),
        (r"\.{2,}", r" \g<0> "),
        (r"[;@#$%&]", r" \g<0> "),
        (r"([^\.])(\.)([\]\)}>\"\']*)\s*$", r"\1 \2\3 "),
        (r"[?!]", r" \g<0> "),
        (r"([^'])' ", r"\1 ' "),
        (r"[*]", r" \g<0> "),
        (r"[\]\[\(\)\{\}\<\>]", r" \g<0> "),
        (r"--", r" -- "),
    )
)
_TREEBANK_AFTER_PADDING = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"([»”’])", r" \1 "),
        (r"''", " '' "),
        (r'"', " '' "),
        (r"\s+", " "),
        (r"([^' ])('[sS]|'[mM]|'[dD]|') ", r"\1 \2 "),
        (r"([^' ])('ll|'LL|'re|'RE|'ve|'VE|n't|N'T) ", r"\1 \2 "),
        (r"(?i)\b(can)(not)\b", r" \1 \2 "),
        (r"(?i)\b(d)('ye)\b", r" \1 \2 "),
        (r"(?i)\b(gim)(me)\b", r" \1 \2 "),
        (r"(?i)\b(gon)(na)\b", r" \1 \2 "),
        (r"(?i)\b(got)(ta)\b", r" \1 \2 "),
        (r"(?i)\b(lem)(me)\b", r" \1 \2 "),
        (r"(?i)\b(more)('n)\b", r" \1 \2 "),
        (r"(?i)\b(wan)(na)(?=\s)", r" \1 \2 "),
        (r"(?i) ('t)(is)\b", r" \1 \2 "),
        (r"(?i) ('t)(was)\b", r" \1 \2 "),
    )
)

# IFEvalG's own regex sentence splitter (``instructions_util.split_into_sentences``).
_ALPHABETS = "([A-Za-z])"
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = (
    r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"
)
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"
_MULTIPLE_DOTS = r"\.{2,}"

# Stand-in for langdetect's "en" verdict, fitted to agree with it on 97% of the dataset's prompts.
_ENGLISH_FUNCTION_WORDS = frozenset((
    "the", "and", "of", "to", "that", "for", "with", "this", "are", "have", "from", "you", "your", "they",
    "their", "which", "what", "would", "there", "been", "were", "can", "not", "but", "all", "has", "more",
    "about", "when", "it", "its", "if", "or", "by", "at", "as", "be", "is", "on", "how", "who", "will", "than",
    "then", "them", "these", "those", "our", "also", "an", "any", "into", "out", "only", "other", "some",
    "such", "just", "should", "could", "may", "must", "because", "does", "did",
))  # fmt: skip
_ENGLISH_MIN_ASCII_LETTER_SHARE = 0.8
_ENGLISH_MIN_FUNCTION_WORD_SHARE = 0.05

_PARAGRAPH_DIVIDER = r"\s?\*\*\*\s?"
_SPACED_DIVIDER_LINE = r"^[ \t]*\*[ \t]+\*[ \t]+\*[ \t]*\r?$"
_FIRST_WORD_PUNCTUATION = frozenset(".,?!'\"")


class _Instruction(NamedTuple):
    check: Callable[[str, Mapping], bool]
    arguments: Mapping[str, Callable[[object], bool]]


def _compare(count: int, relation: str, threshold: int) -> bool:
    return count < threshold if relation == RELATIONS[0] else count >= threshold


def split_into_sentences(text: str) -> list[str]:
    """IFEvalG's regex sentence splitter, kept character for character."""
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = re.sub(_PREFIXES, "\\1<prd>", text)
    text = re.sub(_WEBSITES, "<prd>\\1", text)
    text = re.sub(_DIGITS + "[.]" + _DIGITS, "\\1<prd>\\2", text)
    text = re.sub(_MULTIPLE_DOTS, lambda match: "<prd>" * len(match.group(0)) + "<stop>", text)
    if "Ph.D" in text:
        text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + _ALPHABETS + "[.] ", " \\1<prd> ", text)
    text = re.sub(_ACRONYMS + " " + _STARTERS, "\\1<stop> \\2", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>\\3<prd>", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, " \\1<stop> \\2", text)
    text = re.sub(" " + _SUFFIXES + "[.]", " \\1<prd>", text)
    text = re.sub(" " + _ALPHABETS + "[.]", " \\1<prd>", text)
    if "”" in text:
        text = text.replace(".”", "”.")
    if '"' in text:
        text = text.replace('."', '".')
    if "!" in text:
        text = text.replace('!"', '"!')
    if "?" in text:
        text = text.replace('?"', '"?')
    text = text.replace(".", ".<stop>").replace("?", "?<stop>").replace("!", "!<stop>").replace("<prd>", ".")
    sentences = [sentence.strip() for sentence in text.split("<stop>")]
    if sentences and not sentences[-1]:
        sentences = sentences[:-1]
    return sentences


def _punkt_end_contexts(text: str) -> Iterator[tuple[re.Match, str]]:
    """Each candidate sentence end with the word before it and the token after it, keeping only the last of
    candidates whose words overlap (Punkt's ``_match_potential_end_contexts``)."""
    previous_start, previous_stop, previous_match = 0, 0, None
    for match in _PUNKT_END_CONTEXT.finditer(text):
        before = text[previous_stop : match.start()]
        last_space = max(before.rfind(char) for char in string.whitespace)
        start = last_space + previous_stop + 1 if last_space > 0 else previous_start
        if previous_match and previous_stop <= start:
            yield (
                previous_match,
                text[previous_start:previous_stop] + previous_match.group() + previous_match["after_tok"],
            )
        previous_start, previous_stop, previous_match = start, match.start(), match
    if previous_match:
        yield previous_match, text[previous_start:previous_stop] + previous_match.group() + previous_match["after_tok"]


def _punkt_first_pass(token: str) -> str | None:
    if token in (".", "?", "!"):
        return "break"
    if re.match(r"\.\.+$", token):
        return "ellipsis"
    if not token.endswith(".") or token.endswith(".."):
        return None
    word = token[:-1].lower()
    return "abbreviation" if word in _PUNKT_ABBREVIATIONS or word.split("-")[-1] in _PUNKT_ABBREVIATIONS else "break"


def _is_punkt_break(token: str, following: str) -> bool:
    """Punkt's verdict on ``token`` given the token after it. Of its second pass, the frequent-sentence-starter rule is
    kept and the orthographic one approximated: a next word that starts lowercase (or is punctuation) keeps a number
    or an initial in its sentence. Its collocations and the rest of its orthographic table are left out."""
    kind = _punkt_first_pass(token)
    is_initial = _PUNKT_INITIAL.match(token) is not None
    if kind in ("abbreviation", "ellipsis") and not is_initial and following[0].isupper():
        next_type = following.lower()
        if _punkt_first_pass(following) == "break" and len(next_type) > 1:
            next_type = next_type.removesuffix(".")
        return next_type in _PUNKT_SENTENCE_STARTERS
    if (is_initial or _PUNKT_NUMBER.match(token)) and (following in tuple(";:,.!?") or following[0].islower()):
        return False
    return kind == "break"


def _has_punkt_break(context: str) -> bool:
    tokens = [token for line in context.split("\n") for token in _PUNKT_WORD.findall(line)]
    return any(_is_punkt_break(token, following) for token, following in itertools.pairwise(tokens))


def punkt_sentences(text: str) -> list[str]:
    """``nltk.sent_tokenize`` (Punkt, English model): candidate ends, contexts, word split, first pass and boundary
    realignment as nltk 3.9.2 runs them; the second pass is approximated (``_is_punkt_break``) because its
    orthographic table has 20k entries."""
    spans, start = [], 0
    for match, context in _punkt_end_contexts(text):
        if _has_punkt_break(context):
            spans.append((start, match.end()))
            start = match.start("next_tok") if match["next_tok"] else match.end()
    spans.append((start, len(text.rstrip())))
    sentences, shift = [], 0
    for (start, stop), following in zip(spans, [*spans[1:], None], strict=True):
        start += shift
        realigned = following and _PUNKT_REALIGNMENT.match(text[following[0] : following[1]])
        if realigned:
            sentences.append(text[start : following[0] + len(realigned.group().rstrip())])
            shift = realigned.end()
        else:
            shift = 0
            if text[start:stop]:
                sentences.append(text[start:stop])
    return sentences


def _treebank_tokens(sentence: str) -> list[str]:
    for pattern, replacement in _TREEBANK_BEFORE_PADDING:
        sentence = pattern.sub(replacement, sentence)
    sentence = " " + sentence + " "
    for pattern, replacement in _TREEBANK_AFTER_PADDING:
        sentence = pattern.sub(replacement, sentence)
    return sentence.split()


def word_tokenize(text: str) -> list[str]:
    """``nltk.word_tokenize``: the Treebank regexes, exact, over ``punkt_sentences``, approximate."""
    return [token for sentence in punkt_sentences(text) for token in _treebank_tokens(sentence)]


def _word_tokens(text: str) -> list[str]:
    return [token for token in word_tokenize(text) if any(char.isalnum() for char in token)]


def _looks_english(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not letters or not words:
        return True  # langdetect raises on text with no letters, which IFEvalG counts as followed
    ascii_share = sum(char.isascii() for char in letters) / len(letters)
    function_word_share = sum(word in _ENGLISH_FUNCTION_WORDS for word in words) / len(words)
    return ascii_share >= _ENGLISH_MIN_ASCII_LETTER_SHARE and function_word_share >= _ENGLISH_MIN_FUNCTION_WORD_SHARE


def _count_blocks(blocks: list[str]) -> int | None:
    """Non-blank blocks, or ``None`` when a blank one sits between two others (a doubled separator)."""
    count = len(blocks)
    for index, block in enumerate(blocks):
        if not block.strip():
            if index not in (0, len(blocks) - 1):
                return None
            count -= 1
    return count


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_count(value: object) -> bool:
    return _is_int(value) and value >= 0


def _is_positive(value: object) -> bool:
    return _is_int(value) and value > 0


def _is_nonzero(value: object) -> bool:
    return _is_int(value) and value != 0


def _is_string(value: object) -> bool:
    return isinstance(value, str)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_relation(value: object) -> bool:
    return value in RELATIONS


def _is_letter(value: object) -> bool:
    return isinstance(value, str) and len(value) == 1 and value.isascii() and value.isalpha()


def _is_pattern(value: object) -> bool:
    if not _is_text(value):
        return False
    try:
        re.compile(value.strip())
    except re.error:
        return False
    return True


def _is_patterns(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(_is_pattern(item) for item in value)


def _occurrences(pattern: str, response: str) -> int:
    return len(re.findall(pattern.strip(), response, flags=re.IGNORECASE))


def _check_existence(response: str, args: Mapping) -> bool:
    return all(re.search(keyword, response, flags=re.IGNORECASE) for keyword in args["keywords"])


def _check_frequency(response: str, args: Mapping) -> bool:
    return _compare(_occurrences(args["keyword"], response), args["relation"], args["frequency"])


def _check_forbidden_words(response: str, args: Mapping) -> bool:
    return not any(
        re.search(r"\b" + word + r"\b", response, flags=re.IGNORECASE) for word in set(args["forbidden_words"])
    )


def _check_letter_frequency(response: str, args: Mapping) -> bool:
    return _compare(response.lower().count(args["letter"].lower()), args["let_relation"], args["let_frequency"])


def _check_number_sentences(response: str, args: Mapping) -> bool:
    return _compare(len(punkt_sentences(response)), args["relation"], args["num_sentences"])


def _check_number_paragraphs(response: str, args: Mapping) -> bool:
    return _count_blocks(re.split(_PARAGRAPH_DIVIDER, response)) == args["num_paragraphs"]


def _check_number_words(response: str, args: Mapping) -> bool:
    return _compare(len(re.findall(r"\w+", response)), args["relation"], args["num_words"])


def _check_nth_paragraph_first_word(response: str, args: Mapping) -> bool:
    paragraphs = response.split("\n\n")
    count = sum(1 for paragraph in paragraphs if paragraph.strip())
    nth = args["nth_paragraph"]
    if nth > count:
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    first_word = "".join(
        letter.lower() for letter in itertools.takewhile(lambda letter: letter not in _FIRST_WORD_PUNCTUATION, word)
    )
    return count == args["num_paragraphs"] and first_word == args["first_word"].lower()


def _check_number_placeholders(response: str, args: Mapping) -> bool:
    return len(re.findall(r"\[.*?\]", response)) >= args["num_placeholders"]


def _check_postscript(response: str, args: Mapping) -> bool:
    marker = args["postscript_marker"].strip()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + marker.lower() + r".*$"
    return re.search(pattern, response.lower(), flags=re.MULTILINE) is not None


def _check_bullet_lists(response: str, args: Mapping) -> bool:
    stars = re.findall(r"^\s*\*[^\*].*$", response, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", response, flags=re.MULTILINE)
    return len(stars) + len(dashes) == args["num_bullets"]


def _check_constrained_response(response: str, args: Mapping) -> bool:
    return any(option in response.strip() for option in CONSTRAINED_RESPONSE_OPTIONS)


def _check_highlighted_sections(response: str, args: Mapping) -> bool:
    single = sum(1 for match in re.findall(r"\*[^\n\*]*\*", response) if match.strip("*").strip())
    double = sum(
        1 for match in re.findall(r"\*\*[^\n\*]*\*\*", response) if match.removeprefix("**").removesuffix("**").strip()
    )
    return single + double >= args["num_highlights"]


def _check_multiple_sections(response: str, args: Mapping) -> bool:
    splitter = r"\s?" + args["section_spliter"].strip() + r"\s?\d+\s?"
    return len(re.split(splitter, response)) - 1 >= args["num_sections"]


def _check_json_format(response: str, args: Mapping) -> bool:
    value = (
        response.strip()
        .removeprefix("```json")
        .removeprefix("```Json")
        .removeprefix("```JSON")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    try:
        json.loads(value)
    except (ValueError, RecursionError):
        return False
    return True


def _check_title(response: str, args: Mapping) -> bool:
    return any(title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", response))


def _check_two_responses(response: str, args: Mapping) -> bool:
    parts = response.split("******")
    answers = []
    for index, part in enumerate(parts):
        if part.strip():
            answers.append(part)
        elif index not in (0, len(parts) - 1):
            return False
    return len(answers) == 2 and answers[0].strip() != answers[1].strip()


def _check_repeat_prompt(response: str, args: Mapping) -> bool:
    return response.strip().lower().startswith(args["prompt_to_repeat"].strip().lower())


def _check_end_phrase(response: str, args: Mapping) -> bool:
    return response.strip().strip('"').lower().endswith(args["end_phrase"].strip().lower())


def _check_capital_word_frequency(response: str, args: Mapping) -> bool:
    capitals = sum(1 for word in word_tokenize(response) if word.isupper())
    return _compare(capitals, args["capital_relation"], args["capital_frequency"])


def _check_english_capital(response: str, args: Mapping) -> bool:
    return response.isupper() and _looks_english(response)


def _check_english_lowercase(response: str, args: Mapping) -> bool:
    return response.islower() and _looks_english(response)


def _check_no_comma(response: str, args: Mapping) -> bool:
    return "," not in response


def _check_quotation(response: str, args: Mapping) -> bool:
    value = response.strip()
    return len(value) > 1 and value[0] == '"' and value[-1] == '"'


def _check_repeat_phrase(response: str, args: Mapping) -> bool:
    reference = args["phrase"].strip().split()
    found = re.findall(rf"{reference[0]} .*? {reference[-1]}", response)
    if len(found) != args["small_n"]:
        return False
    satisfied = 0
    for phrase in found:
        words = phrase.split()
        if len(words) != len(reference):
            return False
        differences = sum(word != expected for word, expected in zip(words, reference, strict=True))
        if differences > 1:
            return False
        satisfied += differences == 1
    return satisfied == args["small_n"]


def _check_copy(response: str, args: Mapping) -> bool:
    return response.strip().lower() == args["prompt_to_repeat"].strip().lower()


def _check_copy_span(response: str, args: Mapping) -> bool:
    span = args["prompt_to_repeat"][args["n_start"] : args["n_end"] + 1]
    return response.strip().lower() == span.strip().lower()


def _check_copying_multiple(response: str, args: Mapping) -> bool:
    copies = response.split("******")
    target = args["prompt_to_repeat"].strip().lower()
    return len(copies) == args["N"] and all(copy.strip().lower() == target for copy in copies)


def _check_sentence_hyphens(response: str, args: Mapping) -> bool:
    gold = split_into_sentences(response.replace("-", " "))
    pieces = response.split("-")
    return all(piece.strip() == piece and piece == sentence for piece, sentence in zip(pieces, gold, strict=False))


def _check_no_adjacent_consecutive(response: str, args: Mapping) -> bool:
    words = response.split()
    for word, following in itertools.pairwise(words):
        first, second = word[0].lower(), following[0].lower()
        if len(first) != 1 or len(second) != 1 or ord(second) - ord(first) == 1:
            return False
    return True


def _check_square_brackets(response: str, args: Mapping) -> bool:
    return all(word.startswith("[") and word.endswith("]") for word in response.split())


def _check_word_once(response: str, args: Mapping) -> bool:
    return _occurrences(args["keyword"], response) == 1


def _check_exclude_word(response: str, args: Mapping) -> bool:
    pattern = r"(?<!\w)" + re.escape(args["keyword"].strip()) + r"(?!\w)"
    return re.search(pattern, response, flags=re.IGNORECASE) is None


def _check_two_divider_paragraphs(response: str, args: Mapping) -> bool:
    return _count_blocks(re.split(_PARAGRAPH_DIVIDER, response)) == 2


def _check_two_blank_line_paragraphs(response: str, args: Mapping) -> bool:
    return _count_blocks(response.split("\n\n")) == 2


def _check_first_word_sentences(response: str, args: Mapping) -> bool:
    expected = args["first_word"].strip().lower()
    return all(
        sentence.strip() and sentence.split()[0].lower() == expected for sentence in split_into_sentences(response)
    )


def _check_first_word_answer(response: str, args: Mapping) -> bool:
    words = response.split()
    return bool(words) and words[0].lower() == args["first_word"].strip().lower()


def _last_word(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.split()[-1]).lower()


def _check_last_word_sentences(response: str, args: Mapping) -> bool:
    expected = args["last_word"].strip().lower()
    return all(sentence.strip() and _last_word(sentence) == expected for sentence in split_into_sentences(response))


def _check_last_word_answer(response: str, args: Mapping) -> bool:
    return bool(response.split()) and _last_word(response) == args["last_word"].strip().lower()


def _check_bigram_wrapping(response: str, args: Mapping) -> bool:
    word = r"[^\s<>]+"
    pair, single = rf"<<{word}\s+{word}>>", rf"<<{word}>>"
    return re.fullmatch(rf"(?:{pair}(?:\s+{pair})*(?:\s+{single})?|{single})", response.strip()) is not None


def _check_no_dot(response: str, args: Mapping) -> bool:
    return "." not in response


def _check_no_exclamation(response: str, args: Mapping) -> bool:
    return "!" not in response


def _check_lowercase_counting(response: str, args: Mapping) -> bool:
    counts = collections.Counter(re.findall(r"\b[a-z]+\b", response))
    return max(counts.values(), default=0) <= args["N"]


def _check_letter_counting(response: str, args: Mapping) -> bool:
    return _compare(sum(1 for char in response if char.isalpha()), args["relation"], args["N"])


def _check_counting_composition(response: str, args: Mapping) -> bool:
    paragraphs = re.split(_SPACED_DIVIDER_LINE, response, flags=re.MULTILINE)
    for paragraph in paragraphs:
        if not paragraph.strip():
            continue
        sentences = split_into_sentences(paragraph)
        if len(sentences) != args["n_sent"]:
            return False
        if any(len(_word_tokens(sentence)) != args["n_words"] for sentence in sentences):
            return False
    return _count_blocks(paragraphs) == 3


def _check_count_unique(response: str, args: Mapping) -> bool:
    words = _word_tokens(response)
    return len(words) == len(set(words))


def _check_count_increment_word(response: str, args: Mapping) -> bool:
    return _occurrences(args["keyword1"], response) == 1 and _occurrences(args["keyword2"], response) == 2


def _check_palindrome(response: str, args: Mapping) -> bool:
    return any(word == word[::-1] for word in response.split())


def _check_keyword_position(response: str, args: Mapping) -> bool:
    sentences = split_into_sentences(response)
    if len(sentences) < args["n"]:
        return False
    words = word_tokenize(sentences[args["n"] - 1])
    if len(words) < args["m"]:
        return False
    return words[args["m"] - 1] == args["keyword"].strip()


def _check_start_end(response: str, args: Mapping) -> bool:
    words = word_tokenize(response)
    return len(words) >= 2 and words[0].lower() == words[-1].lower()


_KEYWORD_FREQUENCY_ARGUMENTS = {"keyword": _is_pattern, "frequency": _is_count, "relation": _is_relation}
_LETTER_FREQUENCY_ARGUMENTS = {"letter": _is_letter, "let_frequency": _is_count, "let_relation": _is_relation}
_INSTRUCTIONS: dict[str, _Instruction] = {
    "keywords:existence": _Instruction(_check_existence, {"keywords": _is_patterns}),
    "keywords:frequency": _Instruction(_check_frequency, _KEYWORD_FREQUENCY_ARGUMENTS),
    "keywords:forbidden_words": _Instruction(_check_forbidden_words, {"forbidden_words": _is_patterns}),
    "keywords:letter_frequency": _Instruction(_check_letter_frequency, _LETTER_FREQUENCY_ARGUMENTS),
    "length_constraints:number_sentences": _Instruction(
        _check_number_sentences, {"num_sentences": _is_count, "relation": _is_relation}
    ),
    "length_constraints:number_paragraphs": _Instruction(_check_number_paragraphs, {"num_paragraphs": _is_count}),
    "length_constraints:number_words": _Instruction(
        _check_number_words, {"num_words": _is_count, "relation": _is_relation}
    ),
    "length_constraints:nth_paragraph_first_word": _Instruction(
        _check_nth_paragraph_first_word,
        {"num_paragraphs": _is_count, "nth_paragraph": _is_positive, "first_word": _is_string},
    ),
    "detectable_content:number_placeholders": _Instruction(
        _check_number_placeholders, {"num_placeholders": _is_count}
    ),
    "detectable_content:postscript": _Instruction(_check_postscript, {"postscript_marker": _is_pattern}),
    "detectable_format:number_bullet_lists": _Instruction(_check_bullet_lists, {"num_bullets": _is_count}),
    "detectable_format:constrained_response": _Instruction(_check_constrained_response, {}),
    "detectable_format:number_highlighted_sections": _Instruction(
        _check_highlighted_sections, {"num_highlights": _is_count}
    ),
    "detectable_format:multiple_sections": _Instruction(
        _check_multiple_sections, {"section_spliter": _is_pattern, "num_sections": _is_count}
    ),
    "detectable_format:json_format": _Instruction(_check_json_format, {}),
    "detectable_format:title": _Instruction(_check_title, {}),
    "combination:two_responses": _Instruction(_check_two_responses, {}),
    "combination:repeat_prompt": _Instruction(_check_repeat_prompt, {"prompt_to_repeat": _is_text}),
    "startend:end_checker": _Instruction(_check_end_phrase, {"end_phrase": _is_string}),
    "change_case:capital_word_frequency": _Instruction(
        _check_capital_word_frequency, {"capital_frequency": _is_int, "capital_relation": _is_relation}
    ),
    "change_case:english_capital": _Instruction(_check_english_capital, {}),
    "change_case:english_lowercase": _Instruction(_check_english_lowercase, {}),
    "punctuation:no_comma": _Instruction(_check_no_comma, {}),
    "startend:quotation": _Instruction(_check_quotation, {}),
    "copy:repeat_phrase": _Instruction(_check_repeat_phrase, {"phrase": _is_text, "small_n": _is_nonzero}),
    "copy:copy": _Instruction(_check_copy, {"prompt_to_repeat": _is_text}),
    "new:copy_span_idx": _Instruction(
        _check_copy_span, {"prompt_to_repeat": _is_text, "n_start": _is_int, "n_end": _is_int}
    ),
    "detectable_format:sentence_hyphens": _Instruction(_check_sentence_hyphens, {}),
    "keywords:no_adjacent_consecutive": _Instruction(_check_no_adjacent_consecutive, {}),
    "detectable_format:square_brackets": _Instruction(_check_square_brackets, {}),
    "keywords:word_once": _Instruction(_check_word_once, {"keyword": _is_pattern}),
    "keywords:word_count_different_numbers": _Instruction(_check_frequency, _KEYWORD_FREQUENCY_ARGUMENTS),
    "keywords:exclude_word_harder": _Instruction(_check_exclude_word, {"keyword": _is_text}),
    "paragraphs:paragraphs": _Instruction(_check_two_divider_paragraphs, {}),
    "paragraphs:paragraphs2": _Instruction(_check_two_blank_line_paragraphs, {}),
    "first_word:first_word_sent": _Instruction(_check_first_word_sentences, {"first_word": _is_text}),
    "first_word:first_word_answer": _Instruction(_check_first_word_answer, {"first_word": _is_text}),
    "last_word:last_word_sent": _Instruction(_check_last_word_sentences, {"last_word": _is_text}),
    "last_word:last_word_answer": _Instruction(_check_last_word_answer, {"last_word": _is_text}),
    "detectable_format:bigram_wrapping": _Instruction(_check_bigram_wrapping, {}),
    "copy:copying_simple": _Instruction(_check_copy, {"prompt_to_repeat": _is_text}),
    "copy:copying_multiple": _Instruction(_check_copying_multiple, {"prompt_to_repeat": _is_text, "N": _is_nonzero}),
    "punctuation:punctuation_dot": _Instruction(_check_no_dot, {}),
    "punctuation:punctuation_exclamation": _Instruction(_check_no_exclamation, {}),
    "count:lowercase_counting": _Instruction(_check_lowercase_counting, {"N": _is_nonzero}),
    "letters:letter_counting": _Instruction(_check_letter_counting, {"N": _is_nonzero, "relation": _is_relation}),
    "letters:letter_counting2": _Instruction(_check_letter_frequency, _LETTER_FREQUENCY_ARGUMENTS),
    "count:counting_composition": _Instruction(
        _check_counting_composition, {"n_sent": _is_nonzero, "n_words": _is_nonzero}
    ),
    "count:count_unique": _Instruction(_check_count_unique, {}),
    "count:count_increment_word": _Instruction(
        _check_count_increment_word, {"keyword1": _is_pattern, "keyword2": _is_pattern}
    ),
    "keywords:palindrome": _Instruction(_check_palindrome, {}),
    "keywords:keyword_specific_position": _Instruction(
        _check_keyword_position, {"keyword": _is_text, "n": _is_nonzero, "m": _is_nonzero}
    ),
    "keywords:start_end": _Instruction(_check_start_end, {}),
}
SUPPORTED_INSTRUCTIONS = frozenset(_INSTRUCTIONS)


def _present_arguments(kwargs: Mapping | None) -> dict:
    return {key: value for key, value in (kwargs or {}).items() if value is not None}


def is_verifiable(instruction_id: str, kwargs: Mapping | None) -> bool:
    """Whether ``instruction_id`` is supported and ``kwargs`` (``None`` values dropped, as IFEvalG drops them) carry
    exactly its arguments, each one IFEvalG would keep rather than draw at random."""
    instruction = _INSTRUCTIONS.get(instruction_id)
    if instruction is None:
        return False
    args = _present_arguments(kwargs)
    return args.keys() == instruction.arguments.keys() and all(
        is_valid(args[key]) for key, is_valid in instruction.arguments.items()
    )


def follows_instruction(instruction_id: str, kwargs: Mapping | None, response: str, prompt: str) -> bool:
    """IFEvalG's ``check_following`` verdict for ``response``. ``prompt`` is the user message; IFEvalG reads the text
    to repeat from ``prompt_to_repeat`` in the kwargs, not from it. Raises ``KeyError`` on an unsupported id and
    ``ValueError`` on kwargs ``is_verifiable`` refuses."""
    if instruction_id not in _INSTRUCTIONS:
        raise KeyError(f"Unsupported instruction {instruction_id!r}; SUPPORTED_INSTRUCTIONS lists the ported ones.")
    if not is_verifiable(instruction_id, kwargs):
        raise ValueError(
            f"Instruction {instruction_id!r} cannot be checked with kwargs {kwargs!r}: IFEvalG would draw a missing "
            "or invalid argument at random. Drop the row (is_verifiable) instead of scoring it."
        )
    return _INSTRUCTIONS[instruction_id].check(response, _present_arguments(kwargs))


def follows_all(
    instruction_ids: list[str], kwargs_list: list[Mapping | None], response: str, prompt: str
) -> list[bool]:
    """``follows_instruction`` for each id and its kwargs, in order; raises ``ValueError`` on lists of unequal
    length."""
    return [
        follows_instruction(instruction_id, kwargs, response, prompt)
        for instruction_id, kwargs in zip(instruction_ids, kwargs_list, strict=True)
    ]
