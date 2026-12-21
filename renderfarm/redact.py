"""C2C Farm: remove presigned-URL secrets from media files before they land in a served folder (L9.578 r2).

Why: core SaveImage writes the prompt it ran into every PNG ("prompt" / "workflow" text chunks). On a farm backend
that prompt is the one AFTER the courier ran, so it holds presigned URLs (X-Amz-Signature, SAS sig=, ...). The farm
copies backend outputs into input/c2c_farm_results/<job>/ and input/c2c_farm_shots/<shot>/frames/, which core /view
serves. The frames must stay there (loaders read them), so the secrets are taken out of the files instead; the rest of
the metadata (the workflow itself) is kept.

What is redacted: the VALUE of a signing query parameter. Long, unambiguous keys (X-Amz-Signature, X-Amz-Credential,
X-Amz-Security-Token, X-Goog-Signature, X-Goog-Credential, Key-Pair-Id; also %3D-encoded) are redacted wherever they
appear; short keys (sig, se, sv, sp, st, sr, token, policy, signature, expires, ...) only inside an http(s) URL query,
so a prompt text like "best=..." is never touched.

How, per container:
  * PNG: every ancillary chunk except IDAT is parsed (tEXt; zTXt and compressed iTXt are inflated, redacted and
    deflated again), rewritten and its CRC recomputed. A compressed text chunk that does not inflate is dropped (its
    content cannot be checked). Pixel data is never touched.
  * every other format (EXR header attributes, TIFF / JPEG EXIF + XMP + COM, WebP, MP4 / MOV udta, MKV tags, GIF
    comments, DPX): a length-preserving byte patch (the value becomes "REDACTEDXXX..." of the same length), so offsets
    and sizes stay valid. Short keys are only matched inside an "http(s)://" run, long keys anywhere: a random match
    in compressed pixel data would need >= 15 exact bytes.
Known limits: UTF-16 text (EXIF UserComment in UCS-2) and metadata inside compressed streams of non-PNG containers are
not decoded; MKV CRC-32 elements around a patched tag no longer match (decoders ignore them unless asked to check).
"""

from __future__ import annotations

import logging
import mmap
import os
import re
import shutil
import struct
import tempfile
import zlib

log = logging.getLogger("C2C.Farm.redact")

LONG_KEYS = ("x-amz-signature", "x-amz-credential", "x-amz-security-token", "x-goog-signature", "x-goog-credential",
             "key-pair-id")
URL_KEYS = LONG_KEYS + ("sig", "signature", "sv", "se", "sp", "st", "sr", "skoid", "sktid", "skt", "ske", "sks",
                        "skv", "policy", "token", "access_token", "expires", "googleaccessid", "awsaccesskeyid")

_KEYS_RE = "|".join(re.escape(k) for k in sorted(URL_KEYS, key=len, reverse=True))
_LONG_RE = "|".join(re.escape(k) for k in sorted(LONG_KEYS, key=len, reverse=True))
# a URL run: printable ASCII without space / quotes / angle brackets / backtick (no (?i) here: case folding would let
# Unicode look-alikes of i / k / s into a negated class). L9.578 r3: the scheme may be JSON-escaped (https:\/\/,
# also escaped twice) or percent-encoded (https%3A%2F%2F, also twice), and the run keeps backslashes, so a URL inside
# a JSON string (\/ and \u0026) stays one run.
_SCHEME = r"[hH][tT][tT][pP][sS]?(?::(?:\\{0,3}/){2}|%3[aA]%2[fF]%2[fF]|%253[aA]%252[fF]%252[fF])"
_URL_S = re.compile(_SCHEME + r"[\x21\x23-\x26\x28-\x3b\x3d\x3f-\x5f\x61-\x7e]{1,16384}")
# parameter separators / '=' in plain, percent-encoded (once or twice) and JSON-escaped (\u0026, \u003d) form; the value
# ends at the next separator in any of those forms (a nested URL's '%26' ends its value, not the outer one's '&')
_SEP = r"(?:[?&]|%3f|%26|%253f|%2526|\\{1,3}u0026|\\{1,3}u003f)"
_EQ = r"(?:=|%3d|%253d|\\{1,3}u003d)"
_VAL = r"((?:\\{1,3}/|(?!%26|%2526|%23|%2523|\\+u0026)[^&#\x00-\x20\"'<>\\])+)"
_PARAM_S = re.compile(r"(?i)(" + _SEP + r"(?:" + _KEYS_RE + r")" + _EQ + r")" + _VAL)
_LONG_S = re.compile(r"(?i)\b((?:" + _LONG_RE + r")" + _EQ + r")" + _VAL)
_URL_B = re.compile(_URL_S.pattern.encode())
_PARAM_B = re.compile(_PARAM_S.pattern.encode())
_LONG_B = re.compile(_LONG_S.pattern.encode())

PNG_SIG = b"\x89PNG\r\n\x1a\n"
_FILL = "REDACTED"


def _fill(n: int) -> str:
    return (_FILL + "X" * max(0, n - len(_FILL)))[:n]


def _is_fill(v: str) -> bool:
    return v == _fill(len(v))


def redact_text(s: str) -> tuple[str, int]:
    """(text without signing values, number of values redacted). Keeps everything else."""
    n = 0

    def val(m):
        nonlocal n
        if _is_fill(m.group(2)):
            return m.group(0)
        n += 1
        return m.group(1) + _fill(len(m.group(2)))

    s = _URL_S.sub(lambda u: _PARAM_S.sub(val, u.group(0)), s)
    s = _LONG_S.sub(val, s)
    return s, n


# where a URL scheme ends: plain "://", JSON-escaped ":\/" or ":\\\/" (both start ":\"), %-encoded "%2F%2F" (any
# case) and twice-encoded "%252F%252F"
_URL_HINTS = (b"://", b":\\", b"%2F%2F", b"%2f%2f", b"%2F%2f", b"%2f%2F", b"%252F%252F", b"%252f%252f")
_SCHEME_B = re.compile(_SCHEME.encode())
_LONG_HINTS = (b"mz-", b"MZ-", b"oog-", b"OOG-", b"air-", b"AIR-")   # x-AMZ-, x-GOOG-, key-PAIR-id in any case


def _finds(buf, needle):
    i = buf.find(needle)
    while i != -1:
        yield i
        i = buf.find(needle, i + 1)


def _patches(buf) -> list[tuple[int, bytes]]:
    """Length-preserving (offset, replacement) patches for a bytes-like buffer (bytes or mmap). Literal pre-filter
    (bytes.find is memchr-fast) so a 100 MB frame costs a scan, not a regex pass over every byte."""
    out: dict[int, bytes] = {}
    size = len(buf)

    def add(m, base=0):
        v = m.group(2)
        if not _is_fill(v.decode("latin-1")):
            out[base + m.start(2)] = _fill(len(v)).encode()

    starts = set()
    for hint in _URL_HINTS:
        for i in _finds(buf, hint):
            starts.add(i)
    done_to = -1
    for i in sorted(starts):
        if i < done_to:
            continue
        sch = _SCHEME_B.search(buf, max(0, done_to, i - 16), min(size, i + 16))   # a scheme ending at this hint
        if sch is None or sch.start() > i:
            continue
        u = _URL_B.match(buf, sch.start(), min(size, sch.start() + 16400))
        if u is None:
            continue
        done_to = u.end()
        for m in _PARAM_B.finditer(u.group(0)):
            add(m, u.start())
    for hint in _LONG_HINTS:
        for i in _finds(buf, hint):
            for m in _LONG_B.finditer(buf, max(0, i - 24), min(size, i + 20000)):
                add(m)
                break
    return sorted(out.items())


def redact_bytes(b: bytes) -> tuple[bytes, int]:
    """Length-preserving redaction of a byte string."""
    p = _patches(b)
    if not p:
        return b, 0
    ba = bytearray(b)
    for off, rep in p:
        ba[off:off + len(rep)] = rep
    return bytes(ba), len(p)


# ── PNG ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _redact_png_text(tag: bytes, data: bytes) -> tuple[bytes | None, int]:
    """(new chunk data or None = drop the chunk, redactions)."""
    if tag == b"zTXt":
        kw, _, rest = data.partition(b"\x00")
        try:
            txt = zlib.decompress(rest[1:])
        except zlib.error:
            return None, 1
        new, n = redact_bytes(txt)
        return (kw + b"\x00" + rest[:1] + zlib.compress(new), n) if n else (data, 0)
    if tag == b"iTXt":
        kw, _, rest = data.partition(b"\x00")
        flag, method, rest = rest[:1], rest[1:2], rest[2:]
        lang, _, rest = rest.partition(b"\x00")
        tkw, _, txt = rest.partition(b"\x00")
        if flag == b"\x01":
            try:
                txt = zlib.decompress(txt)
            except zlib.error:
                return None, 1
        new, n = redact_bytes(txt)
        if not n:
            return data, 0
        body = zlib.compress(new) if flag == b"\x01" else new
        return kw + b"\x00" + flag + method + lang + b"\x00" + tkw + b"\x00" + body, n
    new, n = redact_bytes(data)                       # tEXt, eXIf, iCCP name, any other ancillary chunk
    return new, n


def _redact_png(path: str) -> int:
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != PNG_SIG:
        raise ValueError("not a PNG")
    pos, out, total = 8, [PNG_SIG], 0
    while pos + 8 <= len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        if pos + 12 + n > len(data):
            raise ValueError("PNG chunk runs past the end")
        body = data[pos + 8:pos + 8 + n]
        if tag in (b"IDAT", b"IHDR", b"PLTE", b"IEND", b"fdAT"):
            out.append(data[pos:pos + 12 + n])
        else:
            new, k = _redact_png_text(tag, body)
            total += k
            if new is not None:
                out.append(_png_chunk(tag, new) if k else data[pos:pos + 12 + n])
        pos += 12 + n
        if tag == b"IEND":
            break
    tail, k = redact_bytes(data[pos:])                  # bytes after IEND (if any): byte patch
    out.append(tail)
    total += k
    if total:
        _atomic_replace(path, b"".join(out))
    return total


def _atomic_replace(path: str, data: bytes):
    tmp = f"{path}.redact.part"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _redact_raw(path: str) -> int:
    size = os.path.getsize(path)
    if size == 0:
        return 0
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        p = _patches(mm)
    if not p:
        return 0
    with open(path, "r+b") as fh:
        for off, rep in p:
            fh.seek(off)
            fh.write(rep)
        fh.flush()
        os.fsync(fh.fileno())
    return len(p)


def scrub_file(path: str) -> int:
    """Redact signing values inside one media file, in place. Returns the number of values redacted."""
    with open(path, "rb") as fh:
        head = fh.read(8)
    if head == PNG_SIG:
        try:
            return _redact_png(path)
        except (ValueError, struct.error) as exc:      # malformed PNG: fall back to the byte patch (no CRC fix)
            log.warning("C2C Farm: %s: PNG not parsed (%s); byte-level redaction instead", path, exc)
    return _redact_raw(path)


def scrub_files(paths) -> int:
    total = 0
    for p in paths or []:
        if isinstance(p, str) and os.path.isfile(p):
            try:
                total += scrub_file(p)
            except OSError as exc:
                log.error("C2C Farm: could not redact signed URLs in %s: %s", p, exc)
    return total


def _png_chunk_texts(data: bytes):
    """The payload of every PNG chunk except pixel data, inflated for zTXt / compressed iTXt."""
    pos = 8
    while pos + 8 <= len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        tag, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if tag in (b"IDAT", b"fdAT"):
            continue
        try:
            if tag == b"zTXt":
                yield zlib.decompress(body.partition(b"\x00")[2][1:])
            elif tag == b"iTXt" and body.partition(b"\x00")[2][:1] == b"\x01":
                rest = body.partition(b"\x00")[2][2:]
                yield zlib.decompress(rest.partition(b"\x00")[2].partition(b"\x00")[2])
            else:
                yield body
        except zlib.error:
            yield body


def contains_secret(data: bytes) -> bool:
    """True when the bytes (or any PNG text chunk, inflated) still hold an unredacted signing value."""
    if _patches(data):
        return True
    return data[:8] == PNG_SIG and any(_patches(t) for t in _png_chunk_texts(data))


# ── landing: download into a private folder, scrub, then move into the served folder ────────────────────────────
def private_tmp_dir() -> str:
    """user/__c2c_farm/incoming: a core System User folder no HTTP route serves (falls back to the OS temp dir)."""
    try:
        import folder_paths
        if hasattr(folder_paths, "get_system_user_directory"):
            base = folder_paths.get_system_user_directory("c2c_farm")
        else:
            base = os.path.join(folder_paths.get_user_directory(), "__c2c_farm")
        d = os.path.join(base, "incoming")
    except Exception:  # noqa: BLE001 - tests / tools
        d = os.path.join(tempfile.gettempdir(), "c2c_farm_incoming")
    os.makedirs(d, exist_ok=True)
    return d


def land(final_path: str, fetch) -> str:
    """fetch(tmp_path) writes the file; it is scrubbed there and only then moved to final_path (never served with
    secrets, not even for a moment). Returns final_path."""
    os.makedirs(os.path.dirname(os.path.abspath(final_path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=private_tmp_dir(), suffix=os.path.splitext(final_path)[1] or ".bin")
    os.close(fd)
    try:
        fetch(tmp)
        scrub_file(tmp)
        try:
            os.replace(tmp, final_path)
        except OSError:                                 # another volume
            shutil.move(tmp, final_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return final_path
