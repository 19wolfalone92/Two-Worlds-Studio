"""Private Wan transport candidate for the existing R16 streaming assembler.

This is data-plane code only: no CLI, authorization issuance, provider dispatch,
credential discovery or legacy gate override. The authoritative executor must
supply its own authenticated, revocable context before invoking this adapter.
A callback is a liveness hook, not proof of authorization.
"""
from contextlib import contextmanager
import http.client
from pathlib import Path
import re
import ssl
from types import MappingProxyType

from .wan_sequential_copy import _local_segment, assemble_stream
from .wan_stage_readiness import (
    _checked_read, reconcile, PIN_MAP, STAGE_MANIFEST_SHA, SOURCE_RECEIPT_SHA,
)

_HOST = 'www.googleapis.com'
_ID = re.compile(r'[A-Za-z0-9_-]{1,200}\Z')
_TOKEN = re.compile(r'[A-Za-z0-9._~+/-]+=*\Z')
_CHUNK = 1024**2


class _LiveReader:
    def __init__(self, source, check_live):
        self._source, self._check_live = source, check_live

    def read(self, n):
        if type(n) is not int or not 1 <= n <= _CHUNK:
            raise ValueError('WAN_TRANSPORT_READ_BOUND')
        self._check_live()
        data = self._source.read(n)
        self._check_live()
        if not isinstance(data, bytes) or len(data) > n:
            raise ValueError('WAN_TRANSPORT_READ_INVALID')
        return data

    def fileno(self):
        return self._source.fileno()


class WanDriveSource:
    """Use only the original, digest-pinned R16 manifests.

    ``local_root`` contains already-custodied Library originals by exact name;
    it is not populated by this module. Google OAuth access tokens must come
    from the existing authorized machine context, never a user-supplied URL.
    No cross-origin redirects, credential forwarding, content decoding or retry.
    Timeouts bound socket inactivity, not total job duration; the real executor
    remains responsible for enforced deadlines, fencing and physical STOP.
    """
    def __init__(self, stage_path, source_path, local_root, *, token_supplier,
                 check_live, timeout=30):
        if not callable(token_supplier) or not callable(check_live):
            raise TypeError('WAN_TRANSPORT_CONTEXT_REQUIRED')
        if type(timeout) is not int or not 1 <= timeout <= 60:
            raise ValueError('WAN_TRANSPORT_TIMEOUT')
        reconciled = reconcile(
            _checked_read(stage_path, STAGE_MANIFEST_SHA, 2*_CHUNK),
            _checked_read(source_path, SOURCE_RECEIPT_SHA, 2*_CHUNK), PIN_MAP)
        self._rows = MappingProxyType({k: tuple(MappingProxyType(dict(r)) for r in rows)
                                       for k,rows in reconciled.items()})
        self._by_name = MappingProxyType({r['name']: r for rows in self._rows.values() for r in rows})
        self._local_root = Path(local_root).absolute()
        if (not self._local_root.is_dir() or '..' in self._local_root.parts or
                any(p.is_symlink() for p in (self._local_root, *self._local_root.parents))):
            raise ValueError('WAN_TRANSPORT_LOCAL_ROOT')
        self._token_supplier, self._check_live, self._timeout = token_supplier, check_live, timeout
        self._tls = ssl.create_default_context()

    @contextmanager
    def open_segment(self, row):
        self._check_live()
        if type(row) is not dict or self._by_name.get(row.get('name')) != row:
            raise ValueError('WAN_TRANSPORT_UNKNOWN_ROW')
        source_id = row['source_id']
        if not _ID.fullmatch(source_id):
            raise ValueError('WAN_TRANSPORT_BAD_ID')
        if source_id.startswith('libfile_'):
            with _local_segment(lambda r: self._local_root/r['name'], row) as source:
                yield _LiveReader(source, self._check_live)
                self._check_live()
            return
        token = self._token_supplier()
        if type(token) is not str or len(token) > 16384 or not _TOKEN.fullmatch(token):
            raise ValueError('WAN_TRANSPORT_TOKEN_FORMAT')
        self._check_live()
        conn = http.client.HTTPSConnection(_HOST, timeout=self._timeout, context=self._tls)
        response = None
        try:
            conn.request('GET', f'/drive/v3/files/{source_id}?alt=media&supportsAllDrives=true',
                         headers={'Authorization': 'Bearer '+token, 'Accept-Encoding': 'identity'})
            response = conn.getresponse()
            if response.status != 200:
                raise OSError(f'WAN_TRANSPORT_HTTP_{response.status}')
            headers = response.getheaders()
            lengths = [v for k,v in headers if k.lower() == 'content-length']
            encodings = [v.lower().strip() for k,v in headers if k.lower() == 'content-encoding']
            transfers = [v.lower().strip() for k,v in headers if k.lower() == 'transfer-encoding']
            if (encodings not in ([], ['identity']) or len(lengths) > 1 or
                    (lengths and lengths[0] != str(row['bytes'])) or
                    transfers not in ([], ['chunked']) or (lengths and transfers)):
                raise ValueError('WAN_TRANSPORT_RESPONSE_HEADERS')
            self._check_live()
            yield _LiveReader(response, self._check_live)
            self._check_live()
        finally:
            try:
                if response is not None:
                    response.close()
            finally:
                conn.close()

    def assemble_model(self, model, target, *, reserve_bytes):
        """Existing R16 assembler; no authorization inferred from successful I/O."""
        self._check_live()
        if model not in self._rows:
            raise ValueError('WAN_TRANSPORT_UNKNOWN_MODEL')
        return assemble_stream([dict(r) for r in self._rows[model]], target, PIN_MAP[model].sha256,
                               self.open_segment, reserve_bytes=reserve_bytes)
