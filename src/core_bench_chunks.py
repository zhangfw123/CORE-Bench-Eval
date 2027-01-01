"""Reconstruct CORE-Bench source chunks from a snapshot, without using relevance labels."""

import re
from functools import lru_cache
from itertools import groupby

# Files and sizes used for the original L2/L3 corpus. Lines are one-based.
LIMIT = 4096
MAX_BYTES = 1000 * 1024
SUFFIXES = frozenset(
    "py js jsx mjs ts tsx java go rs c cpp h hpp cc cs php rb kt swift sol html htm "
    "md markdown css scss less vue svelte yaml yml toml ini txt rst".split()
)


def eligible_path(path):
    # The corpus was built from unquoted, non-hidden paths in the Git index.
    if not path.isascii() or not path.isprintable() or '"' in path or "\\" in path:
        return False
    name = path.rsplit("/", 1)[-1]
    if name == "pnpm-lock.yaml" or any(part.startswith(".") for part in path.split("/")):
        return False
    return name == "Dockerfile" or ("." in name and name.rsplit(".", 1)[1].lower() in SUFFIXES)


def source_text(raw):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


@lru_cache(maxsize=1)
def _python_parser():
    from tree_sitter import Language, Parser
    import tree_sitter_python

    return Parser(Language(tree_sitter_python.language()))


def _pack(ranges):
    """Group adjacent statements, keeping a single oversized one intact for line splitting."""
    span = None
    for start, stop in ranges:
        if span and stop - span[0] > LIMIT:
            yield span
            span = None
        span = (span[0] if span else start, stop)
    if span:
        yield span


def _python_sections(text):
    # Tree-sitter reports UTF-8 byte columns. The size limit counts characters.
    raw = text.encode("utf-8")
    module = _python_parser().parse(raw).root_node
    if text.isascii():
        def bounds(node):
            return node.start_byte, node.end_byte
    else:
        offsets = [0] + [m.end() for m in re.finditer("\n", text)]

        def index(byte, point):
            return offsets[point.row] + len(raw[byte - point.column:byte].decode("utf-8"))

        def bounds(node):
            return index(node.start_byte, node.start_point), index(node.end_byte, node.end_point)

    definitions = {"function_definition", "class_definition", "async_function_definition"}

    def definition(node):
        start, end = bounds(node)
        body = node.child_by_field_name("body")
        if end - start <= LIMIT or not body or not body.named_child_count:
            yield start, end
            return

        children = body.named_children
        if node.type != "class_definition":
            yield start, bounds(children[0])[0]
            yield from _pack(map(bounds, children))
            return

        methods = [child for child in children if child.type in definitions]
        if not methods:
            yield start, end
            return
        cursor = bounds(body)[0]
        yield start, cursor
        for method in methods:
            left, right = bounds(method)
            yield cursor, left
            yield from definition(method)
            cursor = right
        yield cursor, end

    def group(node):
        if node.type in definitions:
            return "definition"
        if node.type in {"import_statement", "import_from_statement"}:
            return "imports"
        return "statements"

    cursor = 0
    for kind, nodes in groupby(module.named_children, group):
        block = list(nodes)
        if kind == "definition":
            for node in block:
                left, right = bounds(node)
                yield cursor, left
                yield from definition(node)
                cursor = right
        else:
            left, right = bounds(block[0])[0], bounds(block[-1])[1]
            yield cursor, left
            if kind == "imports":
                yield left, right
            else:
                yield from _pack(map(bounds, block))
            cursor = right
    yield cursor, len(text)


def _windows(section):
    if len(section) <= LIMIT:
        yield section
        return
    first = pos = 0
    for line in section.splitlines(keepends=True):
        if pos > first and pos + len(line) - first > LIMIT:
            yield section[first:pos]
            first = pos
        pos += len(line)
    yield section[first:]


# For line-based languages a declaration starts a new section. Keep indentation
# and comments verbatim. The rules also serve as the Python fallback.
_JS_FUNCTION = r"(?:(?:async\s+)?function|class)\s+\w"
_JS_ARROW = r"\s+\w+\s*=\s*(?:async\s*)?(?:\w+|\([^)]*\))\s*=>"
_TS_TYPE = r"interface\s+\w|type\s+\w+\s*="
_JAVA_TYPES = r"(?:class|interface|enum|record)\s+\w"
_ACCESS = r"public|private|protected|static"
_C_DECL = r"[\w\s*]+\s+\w+\s*\([^;]*\)"
_CPP_DECL = r"[\w\s*:<>~&]+\s+\w+\s*\([^;]*\)"
_METHOD = r"[\w<>,\[\] ?]+\s+\w+\s*\("
_RULES = {
    "py": r"(?:class|(?:async\s+)?def)\s+\w|@\w",
    "js": rf"(?:export\s+)?(?:{_JS_FUNCTION}|(?:let|const|var){_JS_ARROW})",
    "ts": rf"(?:export\s+)?(?:{_TS_TYPE}|{_JS_FUNCTION}|(?:let|const|var){_JS_ARROW})",
    "tsx": rf"(?:export\s+)?(?:{_TS_TYPE}|{_JS_FUNCTION}|const{_JS_ARROW})",
    "go": r"func\s+(?:\([^)]*\)\s*)?\w+\s*\(|type\s+\w+\s+(?:interface|struct)|(?:var|const)\s+\w",
    "rs": r"impl(?:<[^>]+>)?\s+|(?:pub\s+)?(?:(?:async\s+)?fn|struct|enum|trait)\s+\w",
    "rb": r"(?:module|def|class)\s+\w",
    "kt": r"(?:(?:(?:sealed|data|enum)\s+)?class|interface|object|(?:suspend\s+)?fun)\s+\w",
    "php": rf"(?:(?:abstract|final)\s+)?class\s+\w|(?:(?:{_ACCESS}|final)\s*)*function\s+\w",
    "c": rf"(?:static\s+)?(?:union|enum|struct)\s+\w|{_C_DECL}\s*\{{?\s*$",
    "cpp": (rf"(?:template\s*<[^>]+>\s*)?(?:namespace|class|enum|struct)\s+\w|"
            rf"{_CPP_DECL}\s*(?:const\s*)?(?:noexcept\s*)?\{{?\s*$"),
    "java": (rf"(?:{_ACCESS}|final|abstract|\s)+{_JAVA_TYPES}|"
             rf"(?:{_ACCESS}|final|synchronized|\s)+{_METHOD}[^;]*\)\s*(?:throws [^{{]+)?\{{?\s*$"),
    "cs": (rf"(?:{_ACCESS}|internal|partial|sealed|\s)+(?:{_JAVA_TYPES}|struct\s+\w)|"
           rf"(?:{_ACCESS}|internal|virtual|override|async|\s)+{_METHOD}"),
}
_ALIASES = {"jsx": "js", "mjs": "js", "h": "cpp", "hpp": "cpp", "cc": "cpp"}


def _line_sections(text, suffix):
    rule = _RULES.get(_ALIASES.get(suffix, suffix))
    first = 0
    if rule:
        boundary = re.compile(rule).match
        pos = 0
        for line in text.splitlines(keepends=True):
            # Indentation participates in some declaration patterns.
            if pos and (boundary(line) or (suffix not in ("java", "cs") and boundary(line.lstrip()))):
                yield first, pos
                first = pos
            pos += len(line)
    yield first, len(text)


def source_chunks(path, text, *, dataset):
    """Yield the chunk text and inclusive line endpoints in source order."""
    suffix = path.rpartition(".")[2].lower()
    # The multilingual release used declaration boundaries for Python too.
    if suffix == "py" and dataset != "SWE-bench_Multilingual":
        sections = _python_sections(text)
    else:
        sections = _line_sections(text, suffix)
    pos, line = 0, 1
    for start, end in sections:
        line += text.count("\n", pos, start)
        for piece in _windows(text[start:end]):
            last = line + piece.count("\n")
            if piece.strip():
                yield piece, line, last
            line = last
        pos = end
