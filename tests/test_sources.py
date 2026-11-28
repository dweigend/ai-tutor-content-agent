import json
import os
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_tutor_content_agent.sources.contracts import (
    PdfSupportUnavailableError,
    SourceLoadError,
    UnsupportedSourceError,
)
from ai_tutor_content_agent.sources.loader import LocalSourceLoader


def test_markdown_tracks_heading_hierarchy_and_ignores_fenced_headings(tmp_path: Path) -> None:
    source = tmp_path / "lesson.markdown"
    content = (
        "Opening\n\n# Intro\nBackground\n\n## Gradients ##\n```python\n# comment\n```\n"
        "~~~~\n### still code\n~~~\n# still code\n~~~~\n\n## Practice\nExamples\n# Recap\nReview\n"
    )
    source.write_text(content, encoding="utf-8")
    spans = LocalSourceLoader().load(source).spans
    assert [span.locator for span in spans] == [
        "L1-L1",
        "Intro · L3-L4",
        "Intro > Gradients · L6-L14",
        "Intro > Practice · L16-L17",
        "Recap · L18-L19",
    ]
    assert "# comment" in spans[2].text
    assert "# still code" in spans[2].text
    for span in spans:
        assert content[span.start_offset : span.end_offset] == span.text


@pytest.mark.parametrize("closing", ["---", "..."])
def test_markdown_front_matter_comments_are_not_headings(tmp_path: Path, closing: str) -> None:
    source = tmp_path / "lesson.md"
    source.write_text(f"---\n# Metadata comment\ntitle: Lesson\n{closing}\n## Topic\nContent\n")

    spans = LocalSourceLoader().load(source).spans
    assert [span.locator for span in spans] == ["L1-L4", "Topic · L5-L6"]


@pytest.mark.parametrize(
    ("filename", "content", "locators"),
    [
        (
            "lesson.md",
            "# Intro\nOpening\n\n## Practice\nExamples\n",
            ("Intro · L2-L3", "Intro > Practice · L5-L6"),
        ),
        ("lesson.txt", "\nOpening\n\nExamples\n", ("L3-L3", "L5-L5")),
    ],
)
def test_text_span_ids_survive_line_shifts(
    tmp_path: Path, filename: str, content: str, locators: tuple[str, ...]
) -> None:
    source = tmp_path / filename
    source.write_text(content, encoding="utf-8")
    loader = LocalSourceLoader()
    original = loader.load(source).spans

    source.write_text(f"New opening\n{content}", encoding="utf-8")
    shifted = loader.load(source).spans[1:]
    assert tuple(span.locator for span in shifted) == locators
    assert [span.span_id for span in shifted] == [span.span_id for span in original]


def test_text_paragraphs_include_character_offsets(tmp_path: Path) -> None:
    source = tmp_path / "lesson.txt"
    source.write_bytes(b"\nLine two\r\nLine three\r \t\nLine five\n")
    spans = LocalSourceLoader().load(source).spans
    assert [(span.locator, span.text) for span in spans] == [
        ("L2-L3", "Line two\nLine three"),
        ("L5-L5", "Line five"),
    ]
    assert spans[0].start_offset == 1
    assert spans[0].end_offset == len("\nLine two\nLine three")


def test_vtt_cues_skip_metadata_and_normalize_tags_and_timestamps(tmp_path: Path) -> None:
    source = tmp_path / "captions.vtt"
    source.write_text(
        "WEBVTT\nKind: captions\n\n"
        "NOTE ignore this cue\n00:00:00.000 --> 00:00:01.000\ninvisible\n\n"
        "STYLE\n::cue { color: lime; }\n\n"
        "cue-number\n00:00:01.000 --> 00:00:05.500 align:start\n"
        "<v Narrator><b>One</b> &amp; <c.emphasis>two</c></v>\n<i>Three</i>\n\n"
        "00:10.000 --> 00:12.250\n<00:11.000>Next &lt;b&gt;\n",
        encoding="utf-8",
    )
    spans = LocalSourceLoader().load(source).spans
    assert [(span.locator, span.text) for span in spans] == [
        ("00:00:01.000-00:00:05.500", "One & two\nThree"),
        ("00:00:10.000-00:00:12.250", "Next <b>"),
    ]
    assert source.read_text(encoding="utf-8")[spans[0].start_offset :].startswith("<v Narrator>")


def test_vtt_normalizes_text_after_stripping_tags(tmp_path: Path) -> None:
    source = tmp_path / "captions.vtt"
    content = "WEBVTT\n\n00:01.000 --> 00:02.000\ne<c>\u0301</c>\n\n00:02.000 --> 00:03.000\né\n"
    source.write_text(content, encoding="utf-8")

    tagged, plain = LocalSourceLoader().load(source).spans
    assert tagged.text == plain.text == "é"
    assert tagged.text_sha256 == plain.text_sha256
    assert content[tagged.start_offset : tagged.end_offset] == "e<c>\u0301</c>"


def test_yaml_preserves_source_order_and_nested_key_paths(tmp_path: Path) -> None:
    source = tmp_path / "course.yaml"
    content = (
        'course:\n  title: Algebra\ngoals:\n  - Differentiate\n  - label: Apply rules\n"a.b": 42\n'
    )
    source.write_text(content, encoding="utf-8")
    spans = LocalSourceLoader().load(source).spans
    assert [(span.locator, span.text) for span in spans] == [
        ("course.title", "Algebra"),
        ("goals[0]", "Differentiate"),
        ("goals[1].label", "Apply rules"),
        ('["a.b"]', "42"),
    ]
    for span in spans:
        assert span.text == content[span.start_offset : span.end_offset]


@pytest.mark.parametrize("content", ["items: [1,\n", "items: &a [*a]", "value: !unsupported x"])
def test_yaml_errors_are_typed(tmp_path: Path, content: str) -> None:
    source = tmp_path / "course.yml"
    source.write_text(content, encoding="utf-8")
    with pytest.raises(SourceLoadError):
        LocalSourceLoader().load(source)


def test_yaml_bounds_alias_expansion(tmp_path: Path) -> None:
    source = tmp_path / "course.yaml"
    levels = [
        f"level{level}: &a{level} [{', '.join([f'*a{level - 1}'] * 8)}]\n" for level in range(1, 9)
    ]
    source.write_text("base: &a0 [value]\n" + "".join(levels), encoding="utf-8")
    with pytest.raises(SourceLoadError, match="YAML document exceeds maximum span limit"):
        LocalSourceLoader().load(source)


def test_pdf_requires_optional_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdf", None)
    source = tmp_path / "lesson.pdf"
    source.write_bytes(b"%PDF")
    with pytest.raises(PdfSupportUnavailableError, match="pdf extra"):
        LocalSourceLoader().load(source)


@pytest.mark.parametrize("fail_on_read", [True, False])
def test_pdf_maps_unexpected_extraction_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_on_read: bool
) -> None:
    def fail() -> str:
        raise KeyError("PDF object")

    def reader(raw: BytesIO) -> SimpleNamespace:
        assert raw.read() == b"%PDF"
        if fail_on_read:
            fail()
        return SimpleNamespace(pages=[SimpleNamespace(extract_text=fail)])

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=reader))
    source = tmp_path / "lesson.pdf"
    source.write_bytes(b"%PDF")
    with pytest.raises(SourceLoadError, match="Could not extract PDF text") as error:
        LocalSourceLoader().load(source)
    assert isinstance(error.value.__cause__, KeyError)


def test_pdf_extracts_normalized_nonempty_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = [
        SimpleNamespace(extract_text=lambda text=text: text)
        for text in ("Cafe\u0301\r\nA", "", "End")
    ]

    def reader(raw: BytesIO) -> SimpleNamespace:
        assert raw.read() == b"%PDF"
        return SimpleNamespace(pages=pages)

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=reader))
    source = tmp_path / "lesson.pdf"
    source.write_bytes(b"%PDF")
    spans = LocalSourceLoader().load(source).spans
    assert [(span.locator, span.text) for span in spans] == [
        ("page:1", "Café\nA"),
        ("page:3", "End"),
    ]
    assert spans[1].start_offset > spans[0].end_offset


def test_bundle_identity_sorting_and_file_filtering(tmp_path: Path) -> None:
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "entry.txt").write_text("Hidden", encoding="utf-8")
    (tmp_path / ".entry.txt").write_text("Hidden", encoding="utf-8")
    (tmp_path / "ignored.html").write_text("Unknown format", encoding="utf-8")
    (tmp_path / "z.txt").write_bytes(b" \r\n")
    (tmp_path / "a").mkdir()
    raw = "Cafe\u0301\r\nPays\rBas\n".encode()
    (tmp_path / "a" / "entry.TXT").write_bytes(raw)

    loader = LocalSourceLoader()
    bundle = loader.load(tmp_path)
    assert bundle == loader.load(tmp_path)
    assert [doc.relative_path for doc in bundle.documents] == ["a/entry.TXT", "z.txt"]
    assert bundle.documents[0].content_sha256 == sha256(raw).hexdigest()
    assert bundle.documents[0].byte_size == len(raw)
    pairs = [(doc.relative_path, doc.content_sha256) for doc in bundle.documents]
    assert (
        bundle.root_sha256 == sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    )
    (span,) = bundle.spans
    assert span.text == "Café\nPays\nBas"
    assert span.text_sha256 == sha256(span.text.encode()).hexdigest()

    (tmp_path / "a" / "entry.TXT").write_bytes(span.text.encode())
    updated = loader.load(tmp_path)
    assert updated.root_sha256 != bundle.root_sha256
    assert updated.spans == bundle.spans
    with pytest.raises(UnsupportedSourceError):
        loader.load(tmp_path / "ignored.html")


def test_rejects_traversal_and_symlink_paths(tmp_path: Path) -> None:
    source = tmp_path / "lesson.txt"
    source.write_text("A paragraph", encoding="utf-8")
    directory = tmp_path / "sources"
    directory.mkdir()
    (directory / "linked.txt").symlink_to(source)
    loader = LocalSourceLoader()
    for path in (directory, directory / "linked.txt", directory / ".." / "lesson.txt"):
        with pytest.raises(SourceLoadError):
            loader.load(path)
    link = tmp_path / "linked-dir"
    link.symlink_to(directory, target_is_directory=True)
    with pytest.raises(SourceLoadError):
        loader.load(link)


@pytest.mark.parametrize("directory", [False, True])
def test_rejects_symlink_replacement_at_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory: bool
) -> None:
    root = tmp_path / "course"
    root.mkdir()
    external = tmp_path / "outside"
    if directory:
        entry = root / "section"
        entry.mkdir()
        external.mkdir()
        (external / "lesson.txt").write_text("Outside the course", encoding="utf-8")
    else:
        entry = root / "lesson.txt"
        entry.write_text("Original course material", encoding="utf-8")
        external.write_text("Outside the course", encoding="utf-8")
    open_entry = os.open

    def replace_then_open(
        path: str | bytes | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if path == entry.name:
            assert dir_fd is not None and flags & os.O_NOFOLLOW
            entry.rename(root / ".original")
            entry.symlink_to(external, target_is_directory=directory)
        return open_entry(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", replace_then_open)
    with pytest.raises(SourceLoadError):
        LocalSourceLoader().load(root)
    assert entry.is_symlink()


def test_loading_does_not_reject_symlink_ancestors(tmp_path: Path) -> None:
    course = tmp_path / "actual" / "course"
    course.mkdir(parents=True)
    (course / "lesson.txt").write_text("A paragraph", encoding="utf-8")
    alias = tmp_path / "alias"
    alias.symlink_to(course.parent, target_is_directory=True)

    loader = LocalSourceLoader()
    for path in (alias / "course", alias / "course" / "lesson.txt"):
        assert loader.load(path).spans[0].text == "A paragraph"


@pytest.mark.parametrize("duplicate_text", ["Repeated", "Different"])
def test_vtt_span_ids_track_normalized_locators_and_duplicate_occurrences(
    tmp_path: Path, duplicate_text: str
) -> None:
    source = tmp_path / "captions.vtt"
    first_cue = "00:01.000 --> 00:02.000\nRepeated\n\n"
    second_cue = "00:03.000 --> 00:04.000\nRepeated\n\n"
    duplicate_cue = first_cue.replace("Repeated", duplicate_text)
    source.write_text("WEBVTT\n\n" + first_cue + second_cue + duplicate_cue, encoding="utf-8")
    loader = LocalSourceLoader()
    first, second, duplicate = loader.load(source).spans
    assert first.text == second.text == "Repeated"
    assert duplicate.text == duplicate_text
    assert len({first.locator, second.locator, duplicate.locator}) == 3
    assert duplicate.locator == f"{first.locator}#2"
    assert len({first.span_id, second.span_id, duplicate.span_id}) == 3
    assert loader.load(source).spans == (first, second, duplicate)

    source.write_text(
        "WEBVTT\n\n" + second_cue + first_cue.replace("00:", "00:00:") + duplicate_cue,
        encoding="utf-8",
    )
    assert [span.span_id for span in loader.load(source).spans] == [
        second.span_id,
        first.span_id,
        duplicate.span_id,
    ]
    source.write_text(
        "WEBVTT\n\n" + second_cue.replace("00:03.000", "00:02.500"),
        encoding="utf-8",
    )
    (retimed,) = loader.load(source).spans
    assert retimed.text == second.text
    assert retimed.span_id != second.span_id


def test_vtt_zero_padded_hours_preserve_locator_and_span_id(tmp_path: Path) -> None:
    source = tmp_path / "captions.vtt"
    loader = LocalSourceLoader()
    source.write_text("WEBVTT\n\n00:01.000 --> 01:02:03.000\nSame cue\n", encoding="utf-8")
    (original,) = loader.load(source).spans
    source.write_text("WEBVTT\n\n000:00:01.000 --> 0001:02:03.000\nSame cue\n", encoding="utf-8")
    (padded,) = loader.load(source).spans
    assert padded.locator == original.locator == "00:00:01.000-01:02:03.000"
    assert padded.span_id == original.span_id


def test_yaml_invalid_date_raises_source_load_error(tmp_path: Path) -> None:
    source = tmp_path / "dates.yaml"
    source.write_text("due: 2025-02-30\n", encoding="utf-8")
    with pytest.raises(SourceLoadError, match=r"dates\.yaml"):
        LocalSourceLoader().load(source)


def test_vtt_rejects_malformed_timing_and_decodes_entities(tmp_path: Path) -> None:
    bad = tmp_path / "bad.vtt"
    bad.write_text("WEBVTT\n\n00:00:01,000 --> 00:00:02,000\nSRT comma\n", encoding="utf-8")
    with pytest.raises(SourceLoadError, match="Invalid WebVTT cue timing"):
        LocalSourceLoader().load(bad)

    good = tmp_path / "good.vtt"
    good.write_text(
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nIt&#39;s &quot;x&quot;\n", encoding="utf-8"
    )
    (span,) = LocalSourceLoader().load(good).spans
    assert span.text == 'It\'s "x"'


def test_load_error_reports_relative_path_without_leaking_root(tmp_path: Path) -> None:
    nested = tmp_path / "notes"
    nested.mkdir()
    bad = nested / "broken.md"
    bad.write_bytes(b"\xff\xfe")
    with pytest.raises(SourceLoadError) as exc_info:
        LocalSourceLoader().load(tmp_path)
    message = str(exc_info.value)
    assert "notes/broken.md" in message
    assert str(tmp_path) not in message
