"""Local parsers for course source files."""

import json
import os
import re
import stat
import unicodedata
from collections import Counter
from collections.abc import Generator, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from .contracts import (
    PdfSupportUnavailableError,
    SourceBundle,
    SourceDocument,
    SourceFormat,
    SourceLoadError,
    SourceSpan,
    UnsupportedSourceError,
)

_FORMATS: dict[str, SourceFormat] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".vtt": "vtt",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".pdf": "pdf",
}
_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+|$)(.*)$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_TIMESTAMP = r"(?:[0-9]{2,}:)?[0-5][0-9]:[0-5][0-9]\.[0-9]{3}"
_CUE = re.compile(rf"^({_TIMESTAMP})[ \t]+-->[ \t]+({_TIMESTAMP})(?:[ \t]|$)")
_CUE_TAG = re.compile(r"<(?:/?[a-zA-Z][^<>]*|[0-9][^<>]*)>")
_ENTITIES = {
    "amp": "&",
    "apos": "'",
    "lt": "<",
    "gt": ">",
    "quot": '"',
    "lrm": "\u200e",
    "rlm": "\u200f",
    "nbsp": "\xa0",
}
_ENTITY_REF = re.compile(r"&(?:#([0-9]+)|#x([0-9a-fA-F]+)|([a-zA-Z]+));")


def _decode_entity(match: re.Match[str]) -> str:
    if match[1] is not None:
        codepoint = int(match[1], 10)
        return chr(codepoint) if 0 <= codepoint <= 0x10FFFF else match[0]
    if match[2] is not None:
        codepoint = int(match[2], 16)
        return chr(codepoint) if 0 <= codepoint <= 0x10FFFF else match[0]
    return _ENTITIES.get(match[3], match[0])


_MAX_YAML_PARTS = 4096


@dataclass(frozen=True)
class _Part:
    locator: str
    start: int
    end: int
    text: str
    heading_path: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Lines:
    text: str
    lines: tuple[str, ...]
    offsets: tuple[int, ...]

    @classmethod
    def from_text(cls, text: str) -> "_Lines":
        lines = tuple(text.split("\n"))
        offsets = [0]
        for line in lines:
            offsets.append(min(len(text), offsets[-1] + len(line) + 1))
        return cls(text, lines, tuple(offsets))

    def part(
        self, first: int, stop: int, locator: str = "", heading_path: tuple[str, ...] = ()
    ) -> _Part:
        start = self.offsets[first]
        end = self.offsets[stop - 1] + len(self.lines[stop - 1])
        return _Part(
            locator or f"L{first + 1}-L{stop}", start, end, self.text[start:end], heading_path
        )


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def _blocks(lines: _Lines) -> Iterator[tuple[int, int]]:
    start = 0
    for index, line in enumerate((*lines.lines, "")):
        if not line.strip():
            if start < index:
                yield start, index
            start = index + 1


def _markdown_body_start(lines: _Lines) -> int:
    if lines.lines[0].rstrip() != "---":
        return 0
    return next(
        (
            index + 1
            for index, line in enumerate(lines.lines)
            if index and line.rstrip() in {"---", "..."}
        ),
        0,
    )


def _markdown_sections(lines: _Lines) -> Iterator[tuple[int, tuple[str, ...]]]:
    hierarchy: list[tuple[int, str]] = []
    fence = ""
    start = _markdown_body_start(lines)
    for index, line in enumerate(lines.lines[start:], start=start):
        marker = _FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker and (marker[1][0] == "~" or "`" not in marker[2]):
            fence = marker[1]
            continue
        heading = _HEADING.match(line)
        if heading:
            level = len(heading[1])
            title = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", heading[2]).strip()
            hierarchy = [(depth, name) for depth, name in hierarchy if depth < level]
            hierarchy.append((level, title or heading[1]))
            yield index, tuple(name for _, name in hierarchy)


def _markdown(lines: _Lines) -> Iterator[_Part]:
    start = 0
    hierarchy: tuple[str, ...] = ()
    sections = _markdown_sections(lines)
    while start < len(lines.lines) and not lines.lines[start].strip():
        start += 1
    for boundary, next_hierarchy in (*sections, (len(lines.lines), ())):
        stop = boundary
        while stop > start and not lines.lines[stop - 1].strip():
            stop -= 1
        if start < stop:
            locator = f"{' > '.join(hierarchy)} · L{start + 1}-L{stop}" if hierarchy else ""
            yield lines.part(start, stop, locator, hierarchy)
        start = boundary
        hierarchy = next_hierarchy


def _canonical_timestamp(stamp: str) -> str:
    if stamp.count(":") == 2:
        hours, rest = stamp.split(":", 1)
        return f"{hours.lstrip('0').zfill(2)}:{rest}"
    return f"00:{stamp}"


def _vtt(lines: _Lines) -> Iterator[_Part]:
    for start, stop in _blocks(lines):
        first = lines.lines[start].split(maxsplit=1)[0]
        if first in {"WEBVTT", "NOTE", "STYLE", "REGION"}:
            continue
        timing = start if "-->" in lines.lines[start] else start + 1
        if timing >= stop or "-->" not in lines.lines[timing]:
            continue
        match = _CUE.match(lines.lines[timing])
        if match is None:
            raise SourceLoadError(f"Invalid WebVTT cue timing at line {timing + 1}")
        if timing + 1 >= stop:
            continue
        locator = "-".join(_canonical_timestamp(stamp) for stamp in match.groups())
        part = lines.part(timing + 1, stop, locator)
        text = _CUE_TAG.sub("", part.text)
        text = _ENTITY_REF.sub(_decode_entity, text)
        yield _Part(part.locator, part.start, part.end, _normalize(text))


def _yaml_children(node: Node, path: str) -> Iterator[tuple[Node, str]]:
    if isinstance(node, MappingNode):
        for key, value in node.value:
            label = str(key.value) if isinstance(key, ScalarNode) else str(key.start_mark.index)
            if re.fullmatch(r"[\w-]+", label):
                child = f"{path}.{label}" if path else label
            else:
                child = f"{path}[{json.dumps(label, ensure_ascii=False)}]"
            yield value, child
    elif isinstance(node, SequenceNode):
        for index, value in enumerate(node.value):
            yield value, f"{path}[{index}]"


def _validate_yaml_nodes(node: Node, ancestors: frozenset[int], budget: Iterator[int]) -> None:
    if next(budget, None) is None:
        raise SourceLoadError("YAML document exceeds maximum span limit")
    if id(node) in ancestors:
        raise SourceLoadError("Recursive YAML values are unsupported")
    if isinstance(node, MappingNode):
        ancestors = ancestors | {id(node)}
        for key, value in node.value:
            _validate_yaml_nodes(key, ancestors, budget)
            _validate_yaml_nodes(value, ancestors, budget)
    elif isinstance(node, SequenceNode):
        ancestors = ancestors | {id(node)}
        for value in node.value:
            _validate_yaml_nodes(value, ancestors, budget)


def _yaml_leaves(text: str, node: Node, path: str) -> Iterator[_Part]:
    if isinstance(node, (MappingNode, SequenceNode)) and node.value:
        for child, child_path in _yaml_children(node, path):
            yield from _yaml_leaves(text, child, child_path)
        return
    start, end = node.start_mark.index, node.end_mark.index
    yield _Part(path or "$", start, end, text[start:end])


def _yaml_parts(text: str) -> Iterator[_Part]:
    root = yaml.compose(text, Loader=yaml.SafeLoader)
    if root is not None:
        # Bound alias traversal before construction can expand YAML merge keys.
        _validate_yaml_nodes(root, frozenset(), iter(range(_MAX_YAML_PARTS)))
        yaml.safe_load(text)
        yield from _yaml_leaves(text, root, "")


def _pdf(raw: bytes) -> Iterator[_Part]:
    try:
        import pypdf  # ty: ignore[import-not-found] (optional extra)
    except ImportError as exc:
        raise PdfSupportUnavailableError("Install the pdf extra to load PDF sources") from exc
    offset = 0
    try:
        for page_number, page in enumerate(pypdf.PdfReader(BytesIO(raw)).pages, start=1):
            text = _normalize(page.extract_text() or "")
            yield _Part(f"page:{page_number}", offset, offset + len(text), text)
            offset += len(text) + 1
    except Exception as exc:
        raise SourceLoadError("Could not extract PDF text") from exc


def _parts(raw: bytes, source_format: SourceFormat) -> Iterable[_Part]:
    if source_format == "pdf":
        return _pdf(raw)
    text = _normalize(raw.decode("utf-8-sig"))
    if source_format == "yaml":
        return _yaml_parts(text)
    lines = _Lines.from_text(text)
    if source_format == "markdown":
        return _markdown(lines)
    if source_format == "vtt":
        return _vtt(lines)
    return (lines.part(start, stop) for start, stop in _blocks(lines))


def _sha(raw: bytes) -> str:
    return sha256(raw).hexdigest()


@contextmanager
def _open_directory(
    path: str | Path, *, parent_fd: int | None = None, follow_symlinks: bool = False
) -> Generator[int]:
    flags = os.O_RDONLY | os.O_DIRECTORY
    if not follow_symlinks:
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, dir_fd=parent_fd)
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise SourceLoadError("Expected a source directory")
        yield fd
    finally:
        os.close(fd)


type _LoadedFile = tuple[SourceDocument, tuple[SourceSpan, ...]]


def _walk(directory_fd: int, prefix: Path) -> Iterator[_LoadedFile]:
    with os.scandir(directory_fd) as entries:
        for entry in entries:
            if entry.name.startswith("."):
                continue
            path = prefix / entry.name
            if entry.is_dir(follow_symlinks=False):
                with _open_directory(entry.name, parent_fd=directory_fd) as child_fd:
                    yield from _walk(child_fd, path)
            elif entry.is_symlink() or (
                path.suffix.lower() in _FORMATS and entry.is_file(follow_symlinks=False)
            ):
                yield _load_file(directory_fd, path)


def _load_file(directory_fd: int, path: Path) -> _LoadedFile:
    relative_path = path.as_posix()
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SourceLoadError(f"Expected a regular source file: {relative_path}")
            source_format = _FORMATS.get(path.suffix.lower())
            if source_format is None:
                raise UnsupportedSourceError(f"Unsupported source format: {relative_path}")
            with os.fdopen(fd, "rb", closefd=False) as file:
                raw = file.read()
        finally:
            os.close(fd)
    except OSError as exc:
        raise SourceLoadError(f"Could not read {relative_path}: {type(exc).__name__}") from exc
    doc_id = f"doc:{_sha(relative_path.encode('utf-8'))}"
    document = SourceDocument(
        doc_id=doc_id,
        relative_path=relative_path,
        format=source_format,
        content_sha256=_sha(raw),
        byte_size=len(raw),
    )
    if not raw.strip():
        return document, ()
    spans = []
    locator_counts: Counter[str] = Counter()
    occurrences: Counter[tuple[str, ...]] = Counter()
    try:
        parts = tuple(_parts(raw, source_format))
    except (UnicodeError, yaml.YAMLError, ValueError, RecursionError) as exc:
        raise SourceLoadError(f"Could not parse {relative_path}: {type(exc).__name__}") from exc
    for part in parts:
        if not part.text.strip():
            continue
        text_sha256 = _sha(part.text.encode("utf-8"))
        locator = _normalize(part.locator)
        locator_counts[locator] += 1
        if locator_counts[locator] > 1:
            locator = f"{locator}#{locator_counts[locator]}"
        if source_format in {"markdown", "text"}:
            identity = (*part.heading_path, text_sha256)
        else:
            identity = (locator, text_sha256)
        occurrence = occurrences[identity]
        occurrences[identity] += 1
        digest = _sha(json.dumps((*identity, occurrence), separators=(",", ":")).encode("utf-8"))
        spans.append(
            SourceSpan(
                span_id=f"{doc_id}:{digest}",
                doc_id=doc_id,
                relative_path=relative_path,
                format=source_format,
                locator=locator,
                start_offset=part.start,
                end_offset=part.end,
                text=part.text,
                text_sha256=text_sha256,
            )
        )
    return document, tuple(spans)


class LocalSourceLoader:
    """Read supported files. Directory loads skip hidden entries and unknown extensions."""

    def __init__(self, directory_root: Path | None = None) -> None:
        """Optionally anchor directory requests beneath a configured root."""
        self._directory_root = directory_root

    @contextmanager
    def _source_directory(self, path: Path) -> Generator[int]:
        root = self._directory_root if self._directory_root is not None else path
        parts = path.relative_to(root).parts
        if ".." in parts:
            raise SourceLoadError("Source paths cannot contain traversal")
        with ExitStack() as stack:
            fd = stack.enter_context(_open_directory(root))
            for part in parts:
                fd = stack.enter_context(_open_directory(part, parent_fd=fd))
            yield fd

    def validate_directory(self, path: Path) -> None:
        """Check that a requested directory can be opened beneath the root."""
        with self._source_directory(path):
            pass

    def load(self, root: Path) -> SourceBundle:
        """Load normalized spans, retaining supported empty files in the document digest."""
        try:
            if self._directory_root is None:
                if ".." in root.parts:
                    raise SourceLoadError("Source paths cannot contain traversal")
                if root.is_file():
                    with _open_directory(root.parent, follow_symlinks=True) as fd:
                        return self._bundle((_load_file(fd, Path(root.name)),))
            with self._source_directory(root) as fd:
                return self._bundle(_walk(fd, Path()))
        except (OSError, UnicodeError, yaml.YAMLError, ValueError, RecursionError) as exc:
            raise SourceLoadError(f"Could not load {root.name}: {type(exc).__name__}") from exc

    def _bundle(self, files: Iterable[_LoadedFile]) -> SourceBundle:
        documents: list[SourceDocument] = []
        spans: list[SourceSpan] = []
        for document, file_spans in sorted(files, key=lambda pair: pair[0].relative_path):
            documents.append(document)
            spans.extend(file_spans)
        pairs = [(doc.relative_path, doc.content_sha256) for doc in documents]
        digest = _sha(json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        return SourceBundle(root_sha256=digest, documents=tuple(documents), spans=tuple(spans))
