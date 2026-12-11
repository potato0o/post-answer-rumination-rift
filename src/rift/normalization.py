import re
from functools import lru_cache
from fractions import Fraction
from typing import Any, Optional


try:
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
except Exception:  # pragma: no cover - exercised in environments without math_verify
    ExprExtractionConfig = None
    LatexExtractionConfig = None
    parse = None
    verify = None


def math_verify_available() -> bool:
    return parse is not None and verify is not None


def strip_boxed(text: Any) -> str:
    value = "" if text is None else str(text).strip()
    match = re.search(r"\\boxed\s*\{", value)
    if not match:
        return value
    start = match.end()
    depth = 1
    chars = []
    for char in value[start:]:
        if char == "{":
            depth += 1
            chars.append(char)
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(chars).strip()
            chars.append(char)
        else:
            chars.append(char)
    return value


def _fix_fracs(string: str) -> str:
    """Normalize \\frac without braces: \\frac12 -> \\frac{1}{2}."""
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if len(substr) > 0 and substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        new_str += "{" + a + "}{" + b + "}" + substr[2:]
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        new_str += "{" + a + "}" + b + substr[2:]
                    else:
                        new_str += "{" + a + "}" + b
    return new_str


def _fix_a_slash_b(string: str) -> str:
    """Convert simple a/b to \\frac{a}{b}."""
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        if "sqrt" not in a:
            a = int(a)
        if "sqrt" not in b:
            b = int(b)
        assert string == "{}/{}".format(a, b)
        return "\\frac{" + str(a) + "}{" + str(b) + "}"
    except Exception:
        return string


def _fix_sqrt(string: str) -> str:
    """Normalize \\sqrt without braces: \\sqrtX -> \\sqrt{X}."""
    return re.sub(r"\\sqrt(\w+)", r"\\sqrt{\1}", string)


def normalize_answer(text: Any) -> str:
    value = strip_boxed(text)
    value = "" if value is None else str(value).strip()

    # newlines
    value = value.replace("\n", "")

    # trailing period
    value = value.rstrip(".")

    # remove inverse space command
    value = value.replace("\\!", "")

    # matrix normalization: array -> pmatrix, bmatrix -> pmatrix
    value = re.sub(r"\\begin\{array\}\{.*?\}", r"\\begin{pmatrix}", value)
    value = re.sub(r"\\end\{array\}", r"\\end{pmatrix}", value)
    value = value.replace("bmatrix", "pmatrix")

    # frac variants -> frac
    value = value.replace("tfrac", "frac")
    value = value.replace("dfrac", "frac")

    # relational operator aliases
    value = (
        value.replace("\\neq", "\\ne")
        .replace("\\leq", "\\le")
        .replace("\\geq", "\\ge")
    )

    # remove \left, \right (including \right.)
    value = value.replace("\\left", "").replace("\\right.", "").replace("\\right", "")

    # escaped braces -> plain braces
    value = value.replace("\\{", "{").replace("\\}", "}")

    # remove \text{...} trailing content (units), keep inner text for mid-string
    _stripped = re.sub(r"\\text\{.*?\}$", "", value).strip()
    if _stripped:
        value = _stripped
    # remaining \text{...} -> inner content
    value = re.sub(r"\\text\{(.*?)\}", r"\1", value)

    # remove \mbox{...}
    value = re.sub(r"\\mbox\{.*?\}", "", value)

    # remove degree symbols
    value = value.replace("^{\\circ}", "")
    value = value.replace("^\\circ", "")

    # remove dollar signs and inline-math delimiters
    value = value.replace("\\$", "")
    value = value.replace("$", "")
    value = value.replace("\\(", "").replace("\\)", "")

    # remove percentage signs
    value = value.replace("\\%", "")
    value = value.replace("%", "")

    # remove \mathbf
    value = value.replace("\\mathbf", "")

    # commas between digits (thousands separator)
    value = re.sub(r"(\d),(\d)", r"\1\2", value)

    # leading-zero fix: " ." -> " 0." and "{." -> "{0."
    value = value.replace(" .", " 0.")
    value = value.replace("{.", "{0.")

    # infinity normalization
    value = value.replace("infinity", "\\infty")
    if "\\infty" not in value:
        value = value.replace("inf", "\\infty")

    # strip single-layer wrapping brackets/parens if alphanumeric inside
    if (
        (value.startswith("{") and value.endswith("}"))
        or (value.startswith("(") and value.endswith(")"))
        or (value.startswith("[") and value.endswith("]"))
    ):
        inner = value[1:-1]
        if inner.isalnum():
            value = inner

    # strip trailing .0 (e.g. 42.0 -> 42)
    value = re.sub(r"(\d+)\.0*([^\d])", r"\1\2", value)
    value = re.sub(r"(\d+)\.0*$", r"\1", value)

    # leading zero if string starts with "."
    if value and value[0] == ".":
        value = "0" + value

    # short variable-prefix stripping: "x = 42" -> "42"
    if len(value.split("=")) == 2:
        if len(value.split("=")[0]) <= 2:
            value = value.split("=")[1]

    # imaginary unit: j -> i (only if no i present)
    if "j" in value and "i" not in value:
        value = value.replace("j", "i")

    # fix \sqrt, \frac, a/b
    value = _fix_sqrt(value)
    value = _fix_fracs(value)
    value = _fix_a_slash_b(value)

    # collapse all whitespace
    value = value.replace(" ", "")

    return value.strip()


def _numeric_value(normalized_text: str) -> Optional[Fraction]:
    value = normalized_text.strip()
    if not value:
        return None

    frac_match = re.fullmatch(r"\\frac\{([-+]?\d+(?:\.\d+)?)\}\{([-+]?\d+(?:\.\d+)?)\}", value)
    if frac_match:
        denominator = Fraction(frac_match.group(2))
        if denominator == 0:
            return None
        return Fraction(frac_match.group(1)) / denominator

    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value):
        return Fraction(value)

    return None


@lru_cache(maxsize=4096)
def _math_verify_parse(value: str):
    if not math_verify_available():
        return None
    return parse(
        value,
        extraction_config=[
            LatexExtractionConfig(boxed_match_priority=0),
            ExprExtractionConfig(),
        ],
        raise_on_error=False,
    )


def _math_verify_answers_match(candidate: Any, ground_truth: Any) -> Optional[bool]:
    if not math_verify_available():
        return None
    try:
        gold = _math_verify_parse("" if ground_truth is None else str(ground_truth))
        pred = _math_verify_parse("" if candidate is None else str(candidate))
        if not gold or not pred:
            return None
        return bool(verify(gold, pred, raise_on_error=False))
    except Exception:
        return None


def numeric_answers_match(candidate: Any, ground_truth: Any) -> bool:
    candidate_norm = normalize_answer(candidate)
    ground_truth_norm = normalize_answer(ground_truth)
    if candidate_norm == ground_truth_norm:
        return True
    candidate_number = _numeric_value(candidate_norm)
    ground_truth_number = _numeric_value(ground_truth_norm)
    return candidate_number is not None and ground_truth_number is not None and candidate_number == ground_truth_number


def answers_match(candidate: Any, ground_truth: Any) -> bool:
    math_verify_result = _math_verify_answers_match(candidate, ground_truth)
    if math_verify_result is not None:
        return math_verify_result
    return numeric_answers_match(candidate, ground_truth)


def extract_boxed(text: str) -> Optional[str]:
    value = strip_boxed(text)
    return normalize_answer(value) if value != text else None
