from typing import Any


BYTELEVEL_SPACE = "\u0120"
BYTELEVEL_NEWLINE = "\u010a"
BYTELEVEL_TAB = "\u0109"
BYTELEVEL_CARRIAGE_RETURN = "\u010d"


def repair_tokenizer_artifacts(text: Any) -> str:
    """Repair common byte-level tokenizer glyphs in decoded trace text.

    Some tokenizer setups can return token-string artifacts such as ``Ġ`` for
    spaces and ``Ċ`` for newlines. These replacements are one character to one
    character, so existing token character offsets remain valid.
    """
    value = "" if text is None else str(text)
    markers = (
        BYTELEVEL_SPACE,
        BYTELEVEL_NEWLINE,
        BYTELEVEL_TAB,
        BYTELEVEL_CARRIAGE_RETURN,
    )
    if not any(marker in value for marker in markers):
        return value
    return (
        value.replace(BYTELEVEL_SPACE, " ")
        .replace(BYTELEVEL_NEWLINE, "\n")
        .replace(BYTELEVEL_TAB, "\t")
        .replace(BYTELEVEL_CARRIAGE_RETURN, "\r")
    )
