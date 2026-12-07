"""Bounded FP32 safetensors byte verification for staged checkpoint transport.

This is NOT a decoder, a model loader or an inference implementation.
The original F32 verifier remains narrow; weight inspection supports a separate
explicit dtype allowlist and rejects unknown formats.
The caller supplies the independently pinned file digest. No precision change.
The private directory remains an external custody prerequisite.
"""
from __future__ import annotations
import hashlib, json, math, os, stat, struct
from pathlib import Path
from .v818_engine import GuardError, valid_sha

MAX_HEADER = 4 * 1024**2
MAX_CHUNK = 8 * 1024**2
# Exact on-disk formats supported by the installed safetensors diagnostic ABI.
# Unsupported sub-byte and novel float formats fail closed.
DTYPE_BYTES = {'F64':8, 'F32':4, 'F16':2, 'BF16':2, 'F8_E4M3':1,
               'F8_E5M2':1, 'I64':8, 'U64':8, 'I32':4, 'U32':4,
               'I16':2, 'U16':2, 'I8':1, 'U8':1, 'BOOL':1}


def _valid_values(part, dtype, np):
    if dtype in ('F64','F32','F16'):
        return bool(np.isfinite(np.frombuffer(part, dtype={'F64':'<f8','F32':'<f4','F16':'<f2'}[dtype])).all())
    if dtype == 'BF16':
        return bool(((np.frombuffer(part,dtype='<u2') & 0x7f80) != 0x7f80).all())
    if dtype == 'F8_E4M3':  # e4m3fn: +/- 0x7f are NaN; exponent 15 alone is not.
        return bool(((np.frombuffer(part,dtype='u1') & 0x7f) != 0x7f).all())
    if dtype == 'F8_E5M2':  # exponent all ones: Inf or NaN.
        return bool(((np.frombuffer(part,dtype='u1') & 0x7c) != 0x7c).all())
    if dtype == 'BOOL':
        return bool((np.frombuffer(part,dtype='u1') <= 1).all())
    return True


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise GuardError('DUPLICATE_HEADER_KEY')
        out[key] = value
    return out


def _verify(path: Path, expected_sha: str, *, allowed, chunk_bytes: int, guard=None) -> dict:
    """Single-pass header + payload SHA-256, exact stored bytes, bounded allocations.

    Return only evidence; do not expose mutable tensor views. Uses one descriptor
    with O_NOFOLLOW and detects ordinary concurrent changes. Not a defense
    against a malicious host administrator or mutable parent directory.
    """
    if not valid_sha(expected_sha) or type(chunk_bytes) is not int or not 4 <= chunk_bytes <= MAX_CHUNK or chunk_bytes % max(DTYPE_BYTES[t] for t in allowed):
        raise GuardError('STREAM_CONTRACT')
    if guard is not None:
        guard()
    import numpy as np
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb', buffering=0) as f:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size < 8:
            raise GuardError('NOT_REGULAR_TENSOR')
        prefix = f.read(8)
        if len(prefix) != 8:
            raise GuardError('HEADER_TRUNCATED')
        n = struct.unpack('<Q', prefix)[0]
        if not 2 <= n <= MAX_HEADER or n > before.st_size - 8:
            raise GuardError('HEADER_LENGTH')
        raw = f.read(n)
        if len(raw) != n:
            raise GuardError('HEADER_TRUNCATED')
        try:
            h = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_pairs)
        except (UnicodeError, ValueError, RecursionError) as e:
            raise GuardError('HEADER_JSON') from e
        if type(h) is not dict or not h:
            raise GuardError('HEADER_SCHEMA')
        meta = h.pop('__metadata__', {})
        if type(meta) is not dict or any(type(k) is not str or type(v) is not str for k,v in meta.items()):
            raise GuardError('HEADER_METADATA')
        data_len = before.st_size - 8 - n
        items = []
        for name, info in h.items():
            if not name or type(info) is not dict or set(info) != {'dtype','shape','data_offsets'} or type(info['dtype']) is not str or info['dtype'] not in allowed:
                raise GuardError('UNSUPPORTED_TENSOR_SCHEMA')
            dtype = info['dtype']
            shape, offsets = info['shape'], info['data_offsets']
            if type(shape) is not list or len(shape) > 16 or any(type(x) is not int or x < 0 or x > 2**40 for x in shape):
                raise GuardError('TENSOR_SHAPE')
            if type(offsets) is not list or len(offsets) != 2 or any(type(x) is not int for x in offsets):
                raise GuardError('TENSOR_OFFSETS')
            a,b = offsets
            if not 0 <= a <= b <= data_len or b-a != DTYPE_BYTES[dtype]*math.prod(shape):
                raise GuardError('TENSOR_SIZE')
            items.append((a,b,name,shape,dtype))
        if not items:
            raise GuardError('NO_TENSORS')
        items.sort()
        cursor = 0
        for a,b,_,_,_ in items:
            if a != cursor:
                raise GuardError('TENSOR_GAP_OR_OVERLAP')
            cursor = b
        if cursor != data_len:
            raise GuardError('UNBOUND_TRAILING_BYTES')
        whole = hashlib.sha256(prefix+raw)
        buf = bytearray(chunk_bytes)
        view = memoryview(buf)
        tensors = {}
        for a,b,name,shape,dtype in items:
            digest = hashlib.sha256(); remaining = b-a; finite = True
            while remaining:
                if guard is not None:
                    guard()
                take = min(remaining, chunk_bytes)
                part = view[:take]
                # readinto may legitimately return short reads, so fill exactly.
                pos = 0
                while pos < take:
                    nr = f.readinto(part[pos:])
                    if not nr:
                        raise GuardError('TENSOR_TRUNCATED')
                    pos += nr
                whole.update(part); digest.update(part)
                finite = finite and _valid_values(part, dtype, np)
                remaining -= take
            tensors[name] = {'shape':shape,'dtype':dtype,'bytes':b-a,'sha256':digest.hexdigest(),'finite':finite}
        if f.read(1):
            raise GuardError('TENSOR_TRAILING_BYTES')
        after = os.fstat(f.fileno())
        identity = lambda s: (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if identity(before) != identity(after):
            raise GuardError('TENSOR_CHANGED')
        try:
            current = os.stat(path, follow_symlinks=False)
        except OSError as exc:
            raise GuardError('TENSOR_PATH_CHANGED') from exc
        if identity(current) != identity(after):
            raise GuardError('TENSOR_PATH_CHANGED')
        if whole.hexdigest() != expected_sha:
            raise GuardError('FILE_DIGEST_MISMATCH')
        if not all(t['finite'] for t in tensors.values()):
            raise GuardError('NONFINITE_TENSOR')
        return {'status':'CHECKPOINT_BYTES_VERIFIED','file_sha256':expected_sha,'file_bytes':before.st_size,'tensors':tensors,'chunk_bytes':chunk_bytes,'inference_performed':False,'scope':'lossless FP32 checkpoint scan only' if allowed == {'F32'} else 'lossless supported-dtype weight scan only'}



def verify_fp32(path: Path, expected_sha: str, *, chunk_bytes: int = 1024**2, guard=None) -> dict:
    """Original FP32-only checkpoint contract; never materializes a model."""
    return _verify(path, expected_sha, allowed={'F32'}, chunk_bytes=chunk_bytes, guard=guard)


def verify_weight_file(path: Path, expected_sha: str, *, chunk_bytes: int = 1024**2, guard=None) -> dict:
    """Verify actual bytes, shape/offsets and finite values for supported types.

    This is inspection, not proof that the tensors form the expected architecture.
    Caller must independently pin expected digest and establish immutable custody.
    """
    return _verify(path, expected_sha, allowed=set(DTYPE_BYTES), chunk_bytes=chunk_bytes, guard=guard)
