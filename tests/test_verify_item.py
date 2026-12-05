"""Tests for per-item raw-byte verification (``verify_item``).

These tests target the pure-Python decoder implementation in
``cbor2._decoder``, which is the implementation extended by this feature.
"""

from __future__ import annotations

import struct
from io import BytesIO

import pytest

from cbor2._decoder import CBORDecoder, loads
from cbor2._encoder import dumps
from cbor2._types import (
    CBORDecodeEOF,
    CBORDecodeError,
    CBORDecodeValueError,
    CBORTag,
)


class ShortReadStream:
    """Binary stream whose ``read()`` never returns more than ``chunk_size`` bytes."""

    def __init__(self, data: bytes, chunk_size: int = 1) -> None:
        self._data = data
        self._pos = 0
        self._chunk_size = chunk_size

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = len(self._data) - self._pos
        size = min(size, self._chunk_size, len(self._data) - self._pos)
        chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        return chunk


class TestParameterValidation:
    def test_defaults(self):
        decoder = CBORDecoder(BytesIO(b""))
        assert decoder.verify_item is None
        assert decoder.max_item_bytes == 1048576

    def test_explicit_none_keeps_legacy_behavior(self):
        decoder = CBORDecoder(BytesIO(b"\x01\x02"), verify_item=None)
        assert decoder.verify_item is None
        assert decoder.decode() == 1
        # The legacy decoder ignores trailing bytes on a reused stream? No:
        # decode() reads just the first item; the second stays in the stream.
        assert decoder.decode() == 2

    @pytest.mark.parametrize("bad_check", ["check", 123, object(), b"x"])
    def test_verify_item_must_be_callable(self, bad_check):
        with pytest.raises(ValueError, match="verify_item"):
            CBORDecoder(BytesIO(b""), verify_item=bad_check)
        with pytest.raises(ValueError, match="verify_item"):
            loads(b"\x01", verify_item=bad_check)

    @pytest.mark.parametrize(
        "bad_size",
        [0, -1, -1048576, True, False, 1.0, 1.5, "1048576", None, object()],
    )
    def test_max_item_bytes_must_be_positive_non_bool_int(self, bad_size):
        check = lambda raw: True  # noqa: E731
        with pytest.raises(ValueError, match="max_item_bytes"):
            CBORDecoder(BytesIO(b""), verify_item=check, max_item_bytes=bad_size)
        with pytest.raises(ValueError, match="max_item_bytes"):
            loads(b"\x01", verify_item=check, max_item_bytes=bad_size)

    @pytest.mark.parametrize("good_size", [1, 2, 1024, 1048576, 10**12])
    def test_valid_max_item_bytes(self, good_size):
        decoder = CBORDecoder(BytesIO(b""), verify_item=lambda raw: True, max_item_bytes=good_size)
        assert decoder.max_item_bytes == good_size


class TestVerifiedDecoding:
    def test_sequence_checks_each_raw_item_once(self):
        values = [1, [1, 2, 3], {"a": 1}, "héllo", b"\x00\x01"]
        items = [dumps(value) for value in values]
        stream = BytesIO(b"".join(items))

        checked: list[bytes] = []

        def check(raw):
            assert isinstance(raw, bytes)
            checked.append(raw)
            return True

        decoder = CBORDecoder(stream, verify_item=check)
        decoded = [decoder.decode() for _ in values]

        assert decoded == values
        assert checked == items
        assert len(checked) == len(values)

    def test_loads_verified(self):
        item = dumps({"key": [1, 2, 3]})
        checked = []
        result = loads(item, verify_item=lambda raw: checked.append(raw) or True)
        assert result == {"key": [1, 2, 3]}
        assert checked == [item]

    def test_loads_accepts_bytearray_and_memoryview(self):
        item = dumps(42)
        assert loads(bytearray(item), verify_item=lambda raw: True) == 42
        assert loads(memoryview(item), verify_item=lambda raw: True) == 42

    @pytest.mark.parametrize("verdict", [False, None, 0, 1, "yes", object()])
    def test_only_true_passes(self, verdict):
        calls = []

        def check(raw):
            calls.append(raw)
            return verdict

        decoder = CBORDecoder(BytesIO(b"\x01"), verify_item=check)
        with pytest.raises(CBORDecodeValueError, match="verify_item"):
            decoder.decode()
        assert len(calls) == 1

    def test_check_exception_propagates_unchanged(self):
        class CheckError(Exception):
            pass

        error = CheckError("signature boom")

        def check(raw):
            raise error

        decoder = CBORDecoder(BytesIO(b"\x01"), verify_item=check)
        with pytest.raises(CheckError) as exc_info:
            decoder.decode()
        assert exc_info.value is error

    def test_rejection_then_next_decode_starts_at_next_item(self):
        def check(raw):
            return raw == b"\x02"

        decoder = CBORDecoder(BytesIO(b"\x01\x02\x03"), verify_item=check)
        with pytest.raises(CBORDecodeValueError):
            decoder.decode()  # item 1 rejected
        assert decoder.decode() == 2  # item 2 accepted
        with pytest.raises(CBORDecodeValueError):
            decoder.decode()  # item 3 rejected

    def test_check_exception_then_next_decode_starts_at_next_item(self):
        def check(raw):
            if raw == b"\x01":
                raise RuntimeError("nope")
            return True

        decoder = CBORDecoder(BytesIO(b"\x01\x02"), verify_item=check)
        with pytest.raises(RuntimeError, match="nope"):
            decoder.decode()
        assert decoder.decode() == 2

    def test_short_read_stream(self):
        values = [{"a": [1, 2, 3]}, [1, "two", b"three"], "x" * 100]
        items = [dumps(value) for value in values]
        data = b"".join(items)

        for chunk_size in (1, 2, 7, 64):
            checked: list[bytes] = []
            stream = ShortReadStream(data, chunk_size=chunk_size)
            decoder = CBORDecoder(stream, verify_item=lambda raw: checked.append(raw) or True)
            decoded = [decoder.decode() for _ in values]
            assert decoded == values
            assert checked == items
            assert stream._pos == len(data)

    def test_exactly_max_item_bytes_allowed(self):
        item = b"\x44abcd"  # definite bytestring of length 4 -> 5 raw bytes
        checked = []
        decoder = CBORDecoder(
            BytesIO(item),
            verify_item=lambda raw: checked.append(raw) or True,
            max_item_bytes=len(item),
        )
        assert decoder.decode() == b"abcd"
        assert checked == [item]

    def test_item_over_limit_rejected_without_check(self):
        item = b"\x44abcd"
        calls = []
        decoder = CBORDecoder(
            BytesIO(item),
            verify_item=lambda raw: calls.append(raw) or True,
            max_item_bytes=len(item) - 1,
        )
        with pytest.raises(CBORDecodeError, match="maximum allowed size"):
            decoder.decode()
        assert calls == []


class TestFramingErrors:
    @pytest.mark.parametrize(
        "data",
        [
            pytest.param(b"\x43\x78\x79", id="truncated-bytestring"),
            pytest.param(b"\x63\x61", id="truncated-text"),
            pytest.param(b"\x1b\x00\x00", id="truncated-uint-length"),
            pytest.param(b"\x1a\x00\x00", id="truncated-uint-length4"),
            pytest.param(b"\x1c", id="reserved-subtype-28"),
            pytest.param(b"\x1d", id="reserved-subtype-29"),
            pytest.param(b"\x1e", id="reserved-subtype-30"),
            pytest.param(b"\xff", id="lone-break-marker"),
            pytest.param(b"\x82\x01\xff", id="break-in-definite-array"),
            pytest.param(b"\xa1\x01\xff", id="break-in-definite-map"),
            pytest.param(b"\x7f\x01\xff", id="int-chunk-in-indef-string"),
            pytest.param(b"\x5f\x61\x61\xff", id="string-chunk-in-indef-bytes"),
            pytest.param(b"\x9f\x01\x02", id="unterminated-indef-array"),
            pytest.param(b"\xbf\x61\x61", id="unterminated-indef-map"),
            pytest.param(b"\x7f\x61\x77", id="unterminated-indef-string"),
            pytest.param(b"\x5f\x41\x77", id="unterminated-indef-bytes"),
            pytest.param(b"\x9b" + struct.pack(">Q", 1 << 56), id="huge-array-declaration"),
        ],
    )
    def test_invalid_framing_raises_decode_error_and_skips_check(self, data):
        calls = []
        decoder = CBORDecoder(
            BytesIO(data),
            verify_item=lambda raw: calls.append(raw) or True,
            max_item_bytes=10_000_000,
        )
        with pytest.raises(CBORDecodeError):
            decoder.decode()
        assert calls == []

    def test_clean_eof_on_empty_stream_is_decode_eof(self):
        decoder = CBORDecoder(BytesIO(b""), verify_item=lambda raw: True)
        with pytest.raises(CBORDecodeEOF):
            decoder.decode()

    def test_loads_trailing_bytes_rejected_without_check(self):
        item = dumps(1)
        calls = []
        for trailing in (b"\x02", dumps(2), b"\xff"):
            calls.clear()
            with pytest.raises(CBORDecodeError, match="extra bytes"):
                loads(
                    item + trailing,
                    verify_item=lambda raw: calls.append(raw) or True,
                )
            assert calls == []

    def test_loads_without_verify_still_ignores_trailing_bytes(self):
        # Legacy behavior is unchanged when verification is not requested.
        assert loads(dumps(1) + dumps(2)) == 1
        assert loads(dumps(1), verify_item=None) == 1


class TestHooksAndSharing:
    def test_hooks_run_after_successful_verification(self):
        events = []

        def check(raw):
            events.append("check")
            return True

        def tag_hook(decoder, tag):
            events.append(f"tag:{tag.tag}")
            return tag

        def object_hook(decoder, data):
            events.append("object")
            return data

        payload = dumps({1: CBORTag(6000, "x"), "d": {"k": 1}})
        decoder = CBORDecoder(
            BytesIO(payload),
            tag_hook=tag_hook,
            object_hook=object_hook,
            verify_item=check,
        )
        decoder.decode()
        assert events[0] == "check"
        assert "tag:6000" in events
        assert "object" in events

    def test_hooks_not_called_when_check_rejects(self):
        def tag_hook(decoder, tag):
            raise AssertionError("tag_hook must not be called")

        def object_hook(decoder, data):
            raise AssertionError("object_hook must not be called")

        decoder = CBORDecoder(
            BytesIO(dumps({"a": 1})),
            tag_hook=tag_hook,
            object_hook=object_hook,
            verify_item=lambda raw: False,
        )
        with pytest.raises(CBORDecodeValueError):
            decoder.decode()

    def test_tag_hook_decode_from_bytes_uses_item_verification_context(self):
        embedded = dumps({"a": [1, 2]})

        def tag_hook(decoder, tag):
            if tag.tag == 24:
                return decoder.decode_from_bytes(tag.value)
            return tag

        payload = dumps(CBORTag(24, embedded))
        checked = []
        decoder = CBORDecoder(
            BytesIO(payload),
            tag_hook=tag_hook,
            verify_item=lambda raw: checked.append(raw) or True,
        )
        assert decoder.decode() == {"a": [1, 2]}
        assert checked == [payload]

    def test_shared_reference_does_not_cross_top_level_items(self):
        # Item 1 marks a shared array (tag 28); item 2 references share index 0.
        item1 = bytes.fromhex("d81c8101")
        item2 = bytes.fromhex("d81d00")
        decoder = CBORDecoder(BytesIO(item1 + item2), verify_item=lambda raw: True)
        assert decoder.decode() == [1]
        with pytest.raises(CBORDecodeValueError, match="shared reference 0 not found"):
            decoder.decode()

    def test_shared_reference_works_within_one_top_level_item(self):
        # Array of three elements: a tag-28 shared uint (value 1) followed by
        # two tag-29 references to share index 0.
        payload = bytes.fromhex("83d81c01d81d00d81d00")
        decoder = CBORDecoder(BytesIO(payload), verify_item=lambda raw: True)
        result = decoder.decode()
        assert result == [1, 1, 1]

        # A tag-28 marked array that references itself through tag 29 keeps
        # the shared object identity within the same top-level item.
        cyclic = bytes.fromhex("d81c82d81d00d81d00")
        decoder = CBORDecoder(BytesIO(cyclic), verify_item=lambda raw: True)
        cyclic_result = decoder.decode()
        assert cyclic_result[0] is cyclic_result
        assert cyclic_result[1] is cyclic_result

    def test_tag_hook_cyclic_sharing_still_works(self):
        class DummyType:
            def __init__(self):
                self.value = None

        def unmarshal_dummy(decoder, tag):
            instance = DummyType()
            decoder.set_shareable(instance)
            instance.value = decoder.decode_from_bytes(tag.value)
            return instance

        payload = bytes.fromhex("D81CD90BB849D81CD90BB843D81D00")
        decoder = CBORDecoder(
            BytesIO(payload), tag_hook=unmarshal_dummy, verify_item=lambda raw: True
        )
        decoded = decoder.decode()
        assert isinstance(decoded, DummyType)
        assert decoded.value.value is decoded
