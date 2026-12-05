"""Command-line tool for CBOR diagnostics and testing"""

from __future__ import annotations

import argparse
import base64
import decimal
import fractions
import hashlib
import hmac
import io
import ipaddress
import json
import re
import sys
import uuid
from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import ExitStack
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any, BinaryIO, TypeVar

from . import (
    CBORDecodeEOF,
    CBORDecodeError,
    CBORDecoder,
    CBORSimpleValue,
    CBORTag,
    FrozenDict,
    load,
    undefined,
)

if TYPE_CHECKING:
    from typing import Literal, TypeAlias

T = TypeVar("T")
JSONValue: TypeAlias = "str | float | bool | None | list[JSONValue] | dict[str, JSONValue]"

default_encoders: dict[type, Callable[[Any], Any]] = {
    bytes: lambda x: x.decode(encoding="utf-8", errors="backslashreplace"),
    decimal.Decimal: str,
    FrozenDict: lambda x: str(dict(x)),
    CBORSimpleValue: lambda x: f"cbor_simple:{x.value:d}",
    type(undefined): lambda x: "cbor:undef",
    datetime: lambda x: x.isoformat(),
    fractions.Fraction: str,
    uuid.UUID: lambda x: x.urn,
    CBORTag: lambda x: {f"CBORTag:{x.tag:d}": x.value},
    set: list,
    re.compile("").__class__: lambda x: x.pattern,
    ipaddress.IPv4Address: str,
    ipaddress.IPv6Address: str,
    ipaddress.IPv4Network: str,
    ipaddress.IPv6Network: str,
}


def tag_hook(decoder: CBORDecoder, tag: CBORTag, ignore_tags: Collection[int] = ()) -> object:
    if tag.tag in ignore_tags:
        return tag.value

    if tag.tag == 24:
        return decoder.decode_from_bytes(tag.value)
    elif decoder.immutable:
        return f"CBORtag:{tag.tag}:{tag.value}"

    return tag


class DefaultEncoder(json.JSONEncoder):
    def default(self, v: Any) -> Any:
        obj_type = v.__class__
        encoder = default_encoders.get(obj_type)
        if encoder:
            return encoder(v)

        return json.JSONEncoder.default(self, v)


def iterdecode(
    f: BinaryIO,
    tag_hook: Callable[[CBORDecoder, CBORTag], Any] | None = None,
    object_hook: Callable[[CBORDecoder, dict[Any, Any]], Any] | None = None,
    str_errors: Literal["strict", "error", "replace"] = "strict",
) -> Iterator[Any]:
    decoder = CBORDecoder(f, tag_hook=tag_hook, object_hook=object_hook, str_errors=str_errors)
    while True:
        try:
            yield decoder.decode()
        except EOFError:
            return


#: A SHA-256 digest in the manifest must be exactly 64 lowercase hexadecimal chars.
SHA256_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")


class Sha256ManifestVerifier:
    """
    ``verify_item`` callback that authenticates each item against an ordered
    list of SHA-256 digests from a trusted JSON manifest.

    The callback is invoked once per fully framed top-level item with its raw
    bytes.  It returns ``True`` only when the digest at the current position
    matches; extra items beyond the manifest length are rejected.
    """

    __slots__ = ("_digests", "item_count")

    def __init__(self, digests: Collection[str]) -> None:
        self._digests = list(digests)
        self.item_count = 0

    def __call__(self, raw: bytes) -> bool:
        index = self.item_count
        self.item_count += 1
        if index >= len(self._digests):
            return False

        actual = hashlib.sha256(raw).hexdigest()
        return hmac.compare_digest(actual, self._digests[index])


def read_sha256_manifest(path: str) -> list[str]:
    """
    Load and validate the trusted SHA-256 digest manifest.

    The manifest must be a UTF-8 JSON array whose elements are strings of 64
    lowercase hexadecimal characters.  Raises ``ValueError`` (with a message
    suitable for the command line) when the file cannot be read or the format
    is invalid.
    """
    try:
        with open(path, encoding="utf-8") as fp:
            manifest = json.load(fp)
    except OSError as exc:
        raise ValueError(f"cannot open SHA-256 manifest {path!r}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"SHA-256 manifest {path!r} is not valid UTF-8: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"SHA-256 manifest {path!r} is not valid JSON: {exc}") from exc

    if not isinstance(manifest, list) or not all(
        isinstance(digest, str) and SHA256_DIGEST_RE.fullmatch(digest) for digest in manifest
    ):
        raise ValueError(
            "SHA-256 manifest must be a UTF-8 JSON array of 64 lowercase "
            "hexadecimal SHA-256 digests"
        )

    return manifest


def verify_sha256_sequence(
    infile: BinaryIO,
    outfp: Any,
    manifest: Collection[str],
    tag_hook: Callable[[CBORDecoder, CBORTag], Any] | None = None,
    *,
    sort_keys: bool = False,
    pretty: bool = False,
) -> int:
    """
    Decode a concatenated CBOR sequence item by item, verifying each item's
    raw bytes against ``manifest`` before decoding and emitting its JSON.

    Returns the process exit code: ``0`` when every item matched a manifest
    digest and the item counts are equal, ``1`` otherwise.  JSON output for
    already verified items has already been written to ``outfp`` when a later
    item fails.
    """
    verifier = Sha256ManifestVerifier(manifest)
    decoder = CBORDecoder(infile, tag_hook=tag_hook, verify_item=verifier)

    try:
        while True:
            try:
                obj = decoder.decode()
            except CBORDecodeEOF:
                # Clean end of the input stream at an item boundary.
                break

            json.dump(
                key_to_str(obj),
                outfp,
                sort_keys=sort_keys,
                indent=(None, 4)[pretty],
                cls=DefaultEncoder,
                ensure_ascii=False,
            )
            outfp.write("\n")
    except CBORDecodeError as exc:
        # Truncation, invalid framing, oversized item or a rejected digest.
        print(f"cbor2-tool: {exc}", file=sys.stderr)
        return 1
    except (ValueError, TypeError) as exc:
        # Failure while converting a verified object to JSON.
        print(f"cbor2-tool: {exc}", file=sys.stderr)
        return 1

    if verifier.item_count != len(manifest):
        print(
            "cbor2-tool: item count mismatch: the SHA-256 manifest lists "
            f"{len(manifest)} digest(s) but the input contained "
            f"{verifier.item_count} verified CBOR item(s)",
            file=sys.stderr,
        )
        return 1

    return 0


def key_to_str(d: T, dict_ids: set[int] | None = None) -> str | list[Any] | dict[str, Any] | T:
    dict_ids = set(dict_ids or [])
    rval: dict[str, Any] = {}
    if not isinstance(d, dict):
        if isinstance(d, CBORSimpleValue):
            return f"cbor_simple:{d.value:d}"

        if isinstance(d, (tuple, list, set)):
            if id(d) in dict_ids:
                raise ValueError("Cannot convert self-referential data to JSON")
            else:
                dict_ids.add(id(d))

            v = [key_to_str(x, dict_ids) for x in d]
            dict_ids.remove(id(d))
            return v
        else:
            return d

    if id(d) in dict_ids:
        raise ValueError("Cannot convert self-referential data to JSON")
    else:
        dict_ids.add(id(d))

    for k, v in d.items():
        if isinstance(k, bytes):
            k = k.decode(encoding="utf-8", errors="backslashreplace")
        elif isinstance(k, CBORSimpleValue):
            k = f"cbor_simple:{k.value:d}"
        elif isinstance(k, (FrozenDict, frozenset, tuple)):
            k = str(k)

        if isinstance(v, dict):
            v = key_to_str(v, dict_ids)
        elif isinstance(v, (tuple, list, set)):
            v = [key_to_str(x, dict_ids) for x in v]

        rval[k] = v

    return rval


def main() -> None:
    prog = "python -m cbor2.tool"
    description = (
        "A simple command line interface for cbor2 module "
        "to validate and pretty-print CBOR objects."
    )
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("-o", "--outfile", type=str, help="output file", default="-")
    parser.add_argument(
        "infiles",
        nargs="*",
        default=["-"],
        help="Collection of CBOR files to process or - for stdin",
    )
    parser.add_argument(
        "-k",
        "--sort-keys",
        action="store_true",
        default=False,
        help="sort the output of dictionaries alphabetically by key",
    )
    parser.add_argument(
        "-p",
        "--pretty",
        action="store_true",
        default=False,
        help="indent the output to look good",
    )
    parser.add_argument(
        "-s",
        "--sequence",
        action="store_true",
        default=False,
        help="Parse a sequence of concatenated CBOR items",
    )
    parser.add_argument(
        "-d",
        "--decode",
        action="store_true",
        default=False,
        help="CBOR data is base64 encoded (handy for stdin)",
    )
    parser.add_argument(
        "-i",
        "--tag-ignore",
        type=str,
        default="",
        help="Comma separated list of tags to ignore and only return the value",
    )
    parser.add_argument(
        "--verify-sha256",
        type=str,
        default=None,
        metavar="MANIFEST",
        help=(
            "Authenticate a concatenated CBOR sequence against MANIFEST, a UTF-8 "
            "JSON array of ordered SHA-256 digests (64 lowercase hex chars) of "
            "the raw items; only matching items are printed as JSON"
        ),
    )
    options = parser.parse_args()

    if options.outfile == "-":
        outfile = 1
        closefd = False
    else:
        outfile = options.outfile
        closefd = True

    ignore_s = options.tag_ignore.split(",")
    droptags = {int(n) for n in ignore_s if (len(n) and n[0].isdigit())}
    my_hook = partial(tag_hook, ignore_tags=droptags)

    if options.verify_sha256 is not None:
        try:
            manifest = read_sha256_manifest(options.verify_sha256)
        except ValueError as exc:
            print(f"cbor2-tool: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc

        if len(options.infiles) != 1:
            parser.error(
                "--verify-sha256 requires exactly one raw CBOR input file, "
                "or '-' to read the sequence from standard input"
            )

        path = options.infiles[0]
        with open(
            outfile, mode="w", encoding="utf-8", errors="backslashreplace", closefd=closefd
        ) as outfp:
            with ExitStack() as stack:
                if path == "-":
                    verify_infile = sys.stdin.buffer
                else:
                    verify_infile = stack.enter_context(open(path, mode="rb"))

                exit_code = verify_sha256_sequence(
                    verify_infile,
                    outfp,
                    manifest,
                    tag_hook=my_hook,
                    sort_keys=options.sort_keys,
                    pretty=options.pretty,
                )

        if exit_code != 0:
            raise SystemExit(exit_code)

        return

    with open(
        outfile, mode="w", encoding="utf-8", errors="backslashreplace", closefd=closefd
    ) as outfp:
        for path in options.infiles:
            with ExitStack() as stack:
                if path == "-":
                    infile: BinaryIO = sys.stdin.buffer
                else:
                    infile = stack.enter_context(open(path, mode="rb"))

                if options.decode:
                    infile = io.BytesIO(base64.b64decode(infile.read()))

                try:
                    if options.sequence:
                        objs: Iterable[Any] = iterdecode(infile, tag_hook=my_hook)
                    else:
                        objs = (load(infile, tag_hook=my_hook),)

                    for obj in objs:
                        json.dump(
                            key_to_str(obj),
                            outfp,
                            sort_keys=options.sort_keys,
                            indent=(None, 4)[options.pretty],
                            cls=DefaultEncoder,
                            ensure_ascii=False,
                        )
                        outfp.write("\n")
                except (ValueError, EOFError) as e:  # pragma: no cover
                    raise SystemExit(e)


if __name__ == "__main__":  # pragma: no cover
    main()
