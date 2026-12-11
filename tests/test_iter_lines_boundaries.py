"""Boundary-independent line splitting through the public streaming API."""

import random
from io import BytesIO

import pytest
from requests import Response


class RawChunks:
    def __init__(self, chunks):
        self.chunks = chunks

    def stream(self, size, decode_content):
        assert decode_content
        yield from self.chunks


def stream_lines(chunks, delimiter=None, encoding=None, decode=None):
    response = Response()
    response.raw = RawChunks(chunks)
    response.encoding = encoding
    if decode is None:
        decode = encoding is not None
    return response.iter_lines(delimiter=delimiter, decode_unicode=decode)


def expected(body, delimiter, encoding):
    data = body if encoding is None else body.decode(encoding, errors="replace")
    if not data:
        return []
    return data.split(delimiter) if delimiter else data.splitlines()


def partitions(body):
    # All placements of cuts between adjacent bytes, including inside UTF-8.
    for mask in range(1 << max(0, len(body) - 1)):
        start = 0
        chunks = []
        for end in range(1, len(body)):
            if mask & (1 << (end - 1)):
                chunks.append(body[start:end])
                start = end
        chunks.append(body[start:])
        yield chunks


@pytest.mark.parametrize(
    "body, delimiter, encoding",
    [
        (b"", None, None),
        (b"", b"|", None),
        (b"a\r\nb\n\r", None, None),
        (b"\r\n\r\n", b"", None),
        (b"a\x0bb\x85", None, None),
        (b"\n\na\n", None, None),
        (b"|a||b|", b"|", None),
        (b"a\r\n\r\n", b"\r\n", None),
        (b"ababaabab", b"aba", None),
        (b"xxxxxxxy", b"xxx", None),
        (b"endEN", b"END", None),
        (b":a:", b"long delimiter", None),
        ("ї\r\nя".encode(), None, "utf-8"),
        ("a\u2028b".encode(), "", "utf-8"),
        ("aїїbї".encode(), "ї", "utf-8"),
        (b"a\xff||b||", "||", "utf-8"),
    ],
)
def test_every_partition(body, delimiter, encoding):
    want = expected(body, delimiter, encoding)
    for chunks in partitions(body):
        # Empty transport chunks should neither terminate a line nor reset CRLF.
        chunks = [part for chunk in chunks for part in (b"", chunk)] + [b""]
        assert list(stream_lines(chunks, delimiter, encoding)) == want, chunks


@pytest.mark.parametrize("delimiter", [None, "||", "\r\n", "аба", "aaab", ""])
def test_random_utf8_chunks(delimiter):
    rng = random.Random(8130)
    alphabet = [
        "a",
        "b",
        "а",
        "б",
        "ї",
        "|",
        "\r",
        "\n",
        "\v",
        "\f",
        "\x1c",
        "\x1d",
        "\x1e",
        "\x85",
        "\u2028",
        "\u2029",
        "🙂",
    ]
    for _ in range(100):
        text = "".join(rng.choices(alphabet + ([delimiter] if delimiter else []), k=80))
        chunks = []
        body = text.encode()
        pos = 0
        while pos < len(body):
            end = pos + rng.randint(1, 11)
            chunks.append(body[pos:end])
            pos = end
        assert list(stream_lines(chunks, delimiter, "utf-8")) == expected(
            body, delimiter, "utf-8"
        )


@pytest.mark.parametrize("delimiter", [None, b"|", b"aba", b"a" * 71 + b"b"])
def test_file_like_stream_one_byte_at_a_time(delimiter):
    sep = delimiter or b"\r\n"
    body = b"x" * 4097 + sep + sep + b"last"
    response = Response()
    response.raw = BytesIO(body)
    assert list(response.iter_lines(chunk_size=1, delimiter=delimiter)) == expected(
        body, delimiter, None
    )


def test_aligned_lf_chunks_interleaved_with_split_crlf():
    aligned = (b"x" * 63 + b"\n") * 8
    chunks = [aligned, b"left\r", b"\n" + b"a" * 511, b"b" * 512, b"c\r\n\nd", aligned]
    assert list(stream_lines(chunks)) == b"".join(chunks).splitlines()


@pytest.mark.parametrize(
    "chunks, delimiter",
    [
        ([b"x\n"], None),
        ([b"x\r"], None),
        ([b"x", b"\r"], None),
        ([b"x|"], b"|"),
        ([b"xA", b"B", b"C"], b"ABC"),
    ],
)
def test_complete_line_is_yielded_without_reading_ahead(chunks, delimiter):
    def guarded():
        yield from chunks
        raise AssertionError(
            "iter_lines fetched a new chunk before yielding a complete line"
        )

    it = stream_lines(guarded(), delimiter)
    assert next(it) == b"x"
    it.close()


def test_unterminated_line_then_stream_error():
    def broken():
        yield b"finished\nunfinished"
        raise OSError("stream interrupted")

    it = stream_lines(broken())
    assert next(it) == b"finished"
    with pytest.raises(OSError, match="interrupted"):
        next(it)


def test_types_and_empty_stream():
    assert list(stream_lines([], b"|")) == []
    assert list(stream_lines([b"a|", b"b"], b"|", decode=True)) == [b"a", b"b"]
    with pytest.raises(TypeError):
        list(stream_lines([b"text"], "|"))
    with pytest.raises(TypeError):
        list(stream_lines([b"text"], b"|", "utf-8"))
