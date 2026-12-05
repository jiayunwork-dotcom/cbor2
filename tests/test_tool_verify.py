"""Tests for the ``--verify-sha256`` authenticated sequence mode of cbor2.tool."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from io import BytesIO, TextIOWrapper
from pathlib import Path

import pytest

import cbor2.tool
from cbor2 import CBORTag, dumps
from cbor2._decoder import CBORDecoder as PureCBORDecoder

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    import _cbor2  # noqa: F401

    _HAS_C_EXTENSION = True
except ImportError:
    _HAS_C_EXTENSION = False


@pytest.fixture(autouse=True)
def force_pure_python_decoder(monkeypatch):
    # The feature is implemented in the pure-Python decoder; make the tool use
    # it even if an optimized _cbor2 extension happens to be importable.
    monkeypatch.setattr(cbor2.tool, "CBORDecoder", PureCBORDecoder)


def _digests(items: list[bytes]) -> list[str]:
    return [hashlib.sha256(item).hexdigest() for item in items]


def _write_manifest(path: Path, digests) -> Path:
    path.write_text(json.dumps(list(digests)), encoding="utf-8")
    return path


def _run_main(monkeypatch, argv):
    monkeypatch.setattr("sys.argv", ["cbor2-tool", *argv])
    cbor2.tool.main()


def test_verify_sha256_happy_sequence_file(monkeypatch, tmp_path):
    values = [1, [1, 2, 3], {"hello": "world"}, "café"]
    items = [dumps(value) for value in values]
    infile = tmp_path / "in.cbor"
    infile.write_bytes(b"".join(items))
    manifest = _write_manifest(tmp_path / "manifest.json", _digests(items))
    outfile = tmp_path / "out.json"

    _run_main(
        monkeypatch,
        [
            "--sequence",
            "--verify-sha256",
            str(manifest),
            str(infile),
            "-o",
            str(outfile),
        ],
    )

    assert outfile.read_text(encoding="utf-8") == ('1\n[1, 2, 3]\n{"hello": "world"}\n"café"\n')


def test_verify_sha256_stdin_dash(monkeypatch, tmp_path):
    items = [dumps(1), dumps([2, 3])]
    manifest = _write_manifest(tmp_path / "manifest.json", _digests(items))
    outfile = tmp_path / "out.json"

    inbuf = TextIOWrapper(BytesIO(b"".join(items)))
    monkeypatch.setattr("sys.stdin", inbuf)
    _run_main(
        monkeypatch,
        [
            "--sequence",
            "--verify-sha256",
            str(manifest),
            "-",
            "-o",
            str(outfile),
        ],
    )

    assert outfile.read_text() == "1\n[2, 3]\n"


def test_verify_sha256_pretty_sort_keys_and_tag_ignore(monkeypatch, tmp_path):
    tagged = dumps(CBORTag(6000, {"b": 2, "a": 1}))
    manifest = _write_manifest(tmp_path / "manifest.json", _digests([tagged]))
    infile = tmp_path / "tag.cbor"
    infile.write_bytes(tagged)
    outfile = tmp_path / "out.json"

    _run_main(
        monkeypatch,
        [
            "--sequence",
            "--verify-sha256",
            str(manifest),
            "-i",
            "6000",
            "-k",
            "-p",
            "-o",
            str(outfile),
            str(infile),
        ],
    )

    text = outfile.read_text()
    assert json.loads(text) == {"a": 1, "b": 2}
    assert '\n    "a": 1' in text


def test_verify_sha256_tag24_embedded_decoding(monkeypatch, tmp_path):
    embedded = dumps({"a": 1})
    outer = dumps(CBORTag(24, embedded))
    second = dumps({"b": 2})
    data = outer + second
    # Manifest entries correspond to the two top-level raw items.
    manifest = _write_manifest(tmp_path / "manifest.json", _digests([outer, second]))
    infile = tmp_path / "in.cbor"
    infile.write_bytes(data)
    outfile = tmp_path / "out.json"

    _run_main(
        monkeypatch,
        ["--sequence", "--verify-sha256", str(manifest), str(infile), "-o", str(outfile)],
    )

    assert outfile.read_text() == '{"a": 1}\n{"b": 2}\n'


def test_digest_mismatch_exits_1_and_keeps_previous_output(monkeypatch, tmp_path):
    items = [dumps(1), dumps([1, 2, 3]), dumps({"a": 2})]
    infile = tmp_path / "in.cbor"
    infile.write_bytes(b"".join(items))
    bad_digests = _digests(items)
    bad_digests[1] = "0" * 64
    manifest = _write_manifest(tmp_path / "manifest.json", bad_digests)
    outfile = tmp_path / "out.json"

    with pytest.raises(SystemExit) as exc_info:
        _run_main(
            monkeypatch,
            ["--sequence", "--verify-sha256", str(manifest), str(infile), "-o", str(outfile)],
        )

    assert exc_info.value.code == 1
    # The first item was authenticated and emitted before the mismatch.
    assert outfile.read_text() == "1\n"


def test_manifest_too_few_digests(monkeypatch, tmp_path):
    items = [dumps(1), dumps(2), dumps(3)]
    infile = tmp_path / "in.cbor"
    infile.write_bytes(b"".join(items))
    manifest = _write_manifest(tmp_path / "manifest.json", _digests(items[:2]))
    outfile = tmp_path / "out.json"

    with pytest.raises(SystemExit) as exc_info:
        _run_main(
            monkeypatch,
            ["--sequence", "--verify-sha256", str(manifest), str(infile), "-o", str(outfile)],
        )

    assert exc_info.value.code == 1
    assert outfile.read_text() == "1\n2\n"


def test_manifest_too_many_digests(monkeypatch, tmp_path, capsys):
    items = [dumps(1), dumps(2)]
    infile = tmp_path / "in.cbor"
    infile.write_bytes(b"".join(items))
    manifest = _write_manifest(tmp_path / "manifest.json", _digests(items) + ["a" * 64])
    outfile = tmp_path / "out.json"

    with pytest.raises(SystemExit) as exc_info:
        _run_main(
            monkeypatch,
            ["--sequence", "--verify-sha256", str(manifest), str(infile), "-o", str(outfile)],
        )

    assert exc_info.value.code == 1
    assert outfile.read_text() == "1\n2\n"
    assert "item count mismatch" in capsys.readouterr().err


def test_truncated_input_exits_1_and_keeps_previous_output(monkeypatch, tmp_path):
    items = [dumps(1), dumps([1, 2, 3]), dumps("café")]
    raw = b"".join(items)
    infile = tmp_path / "trunc.cbor"
    infile.write_bytes(raw[:-3])  # cut into the last item's bytes
    manifest = _write_manifest(tmp_path / "manifest.json", _digests(items))
    outfile = tmp_path / "out.json"

    with pytest.raises(SystemExit) as exc_info:
        _run_main(
            monkeypatch,
            ["--sequence", "--verify-sha256", str(manifest), str(infile), "-o", str(outfile)],
        )

    assert exc_info.value.code == 1
    assert outfile.read_text() == "1\n[1, 2, 3]\n"


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"not": "an array"}),
        json.dumps(["A" * 64]),  # uppercase hex
        json.dumps(["0" * 63]),  # too short
        json.dumps(["0" * 65]),  # too long
        json.dumps([123456]),  # non-string
        json.dumps(["g" + "0" * 63]),  # non-hex
        "{not json",
        "",
    ],
)
def test_malformed_manifest_exits_1(monkeypatch, tmp_path, content, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(content, encoding="utf-8")
    infile = tmp_path / "in.cbor"
    infile.write_bytes(dumps(1))

    with pytest.raises(SystemExit) as exc_info:
        _run_main(
            monkeypatch,
            ["--sequence", "--verify-sha256", str(manifest), str(infile)],
        )

    assert exc_info.value.code == 1
    assert "SHA-256 manifest" in capsys.readouterr().err or "manifest" in capsys.readouterr().err


def test_missing_manifest_file_exits_1(monkeypatch, tmp_path, capsys):
    infile = tmp_path / "in.cbor"
    infile.write_bytes(dumps(1))
    with pytest.raises(SystemExit) as exc_info:
        _run_main(
            monkeypatch,
            ["--sequence", "--verify-sha256", str(tmp_path / "nope.json"), str(infile)],
        )
    assert exc_info.value.code == 1
    assert "cannot open SHA-256 manifest" in capsys.readouterr().err


def test_empty_manifest_and_empty_input_succeeds(monkeypatch, tmp_path):
    manifest = _write_manifest(tmp_path / "manifest.json", [])
    infile = tmp_path / "empty.cbor"
    infile.write_bytes(b"")
    outfile = tmp_path / "out.json"

    _run_main(
        monkeypatch,
        ["--sequence", "--verify-sha256", str(manifest), str(infile), "-o", str(outfile)],
    )
    assert outfile.read_text() == ""


@pytest.mark.skipif(
    _HAS_C_EXTENSION,
    reason="the subprocess entry point would use the C extension, which does not implement verify_item",
)
def test_verify_sha256_subprocess_end_to_end(tmp_path):
    """Run the actual ``python -m cbor2.tool`` entry point."""
    items = [dumps(1), dumps({"ok": True})]
    infile = tmp_path / "in.cbor"
    infile.write_bytes(b"".join(items))
    manifest = _write_manifest(tmp_path / "manifest.json", _digests(items))

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cbor2.tool",
            "--sequence",
            "--verify-sha256",
            str(manifest),
            str(infile),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == '1\n{"ok": true}\n'

    # A bad digest yields exit code 1 through the real entry point.
    bad = _digests(items)
    bad[0] = "f" * 64
    bad_manifest = _write_manifest(tmp_path / "bad.json", bad)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cbor2.tool",
            "--sequence",
            "--verify-sha256",
            str(bad_manifest),
            str(infile),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 1
    assert proc.stdout == ""  # first item's digest was wrong, nothing emitted
    assert "verify_item callback returned False" in proc.stderr
