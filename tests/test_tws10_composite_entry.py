"""New tests at the existing Studio custody entry point. Synthetic payloads only."""
import hashlib
import io
import json
import multiprocessing
import os
import signal
import struct
import tempfile
import unittest
from pathlib import Path
from dataclasses import asdict
from unittest.mock import patch

from ops.uecc_resource_stage import resumable_multi_root as stage
from ops.uecc_resource_stage.segmented_cas import build_stream
from studio import model_acquisition as acquisition
from studio.model_install import accept_model_return
from studio.v823_weight_manifest import WeightPin


def H(data):
    return hashlib.sha256(data).hexdigest()


def fixture(base):
    """Two roots of one legal small safetensors original, no model construction."""
    base = Path(base)
    cache, cas = base / 'cache', base / 'cas'
    cache.mkdir(mode=0o700)
    cas.mkdir(mode=0o700)
    header = json.dumps({'sample': {'dtype': 'F32', 'shape': [1024],
                                    'data_offsets': [0, 4096]}}).encode()
    header += b' ' * (-len(header) % 8)
    data = struct.pack('<Q', len(header)) + header + struct.pack('<1024f', *range(1024))
    pin = WeightPin('fixture/repo', 'a'*40, 'diagnostic.safetensors', len(data), H(data))
    roots, rows = [], []
    offset = 0
    for part in (data[:1024], data[1024:]):
        raw, key, _ = build_stream(io.BytesIO(part), cas, len(part), H(part))
        roots.append((offset, raw, key))
        rows.append(dict(start=offset, end=offset+len(part), sha256=H(part),
                         object_id=key, level='receiver', owner_ok=True, parent=None))
        offset += len(part)
    composite = {'index': {'publisher_pin': asdict(pin), 'full_bytes': len(data),
                           'intervals': rows}, 'parent': None, 'roots': roots}
    return cache, cas, pin, data, composite


def call(cache, cas, pin, composite, **kwargs):
    return accept_model_return(cache, pin.repo, pin.revision, pin.path, cas,
                               accept_license=kwargs.pop('accept_license', True),
                               cache_budget_bytes=kwargs.pop('cache_budget_bytes', 16*1024**2),
                               disk_reserve_bytes=kwargs.pop('disk_reserve_bytes', 0),
                               composite=composite, **kwargs)


def interrupted_call(cache, cas, pin, composite):
    original = stage.restore_composite
    def instrument(*args, **kwargs):
        return original(*args, **kwargs,
                        after_segment=lambda offset: os.kill(os.getpid(), signal.SIGKILL))
    with patch.object(stage, 'restore_composite', instrument):
        call(cache, cas, pin, composite)


class CompositeEntry(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cache, self.cas, self.pin, self.data, self.composite = fixture(self.temp.name)
        context = patch.dict(acquisition.PINS, {(self.pin.repo, self.pin.revision, self.pin.path): self.pin})
        context.start(); self.addCleanup(context.stop)

    def accept(self, composite=None, **kwargs):
        return call(self.cache, self.cas, self.pin,
                    self.composite if composite is None else composite, **kwargs)

    def test_complete_real_entry(self):
        result = self.accept()
        self.assertEqual(result['status'], 'CHECKPOINT_BYTES_VERIFIED')
        self.assertEqual(result['tensor_count'], 1)
        self.assertEqual(result['new_payload_bytes'], len(self.data))
        self.assertEqual(result['manifest_root_count'], 2)
        self.assertEqual(result['composite_stage']['copied_segments'], 2)
        self.assertTrue(result['receipt_issued'])
        self.assertFalse(result['dispatch_allowed'])
        self.assertFalse(result['model_loaded'])
        self.assertEqual((self.cache/self.pin.sha256).read_bytes(), self.data)
        print(json.dumps({'scenario': 'complete_fresh', 'receipt': result}), flush=True)

    def test_physical_restart_same_entry_and_budget(self):
        ctx = multiprocessing.get_context('fork')
        proc = ctx.Process(target=interrupted_call,
                           args=(self.cache, self.cas, self.pin, self.composite))
        proc.start(); proc.join(10)
        if proc.is_alive():
            proc.kill(); proc.join(); self.fail('child timeout')
        self.assertEqual(proc.exitcode, -signal.SIGKILL)
        partial, = self.cache.glob('*.partial')
        self.assertEqual(partial.read_bytes(), self.data[:1024])
        self.assertFalse((self.cache/self.pin.sha256).exists())
        # Exactly one final-copy logical budget: partial must not be double-charged.
        result = self.accept(cache_budget_bytes=len(self.data)+acquisition.META_RESERVE)
        self.assertEqual(result['composite_stage']['reused_segments'], 1)
        self.assertEqual(result['composite_stage']['copied_segments'], 1)
        self.assertEqual(result['new_payload_bytes'], len(self.data)-1024)
        self.assertEqual((self.cache/self.pin.sha256).read_bytes(), self.data)
        self.assertFalse(partial.exists())
        print(json.dumps({'scenario': 'restart_after_sigkill', 'restart_exit': proc.exitcode, 'retained_prefix_bytes': 1024,
                          'retained_prefix_sha256': H(self.data[:1024]), 'receipt': result}), flush=True)

    def test_already_published_no_second_payload(self):
        self.accept()
        p = self.cache/self.pin.sha256
        before = p.stat()
        r = self.accept()
        self.assertEqual(r['composite_stage']['status'], 'ALREADY_PUBLISHED')
        self.assertEqual(r['new_payload_bytes'], 0)
        self.assertTrue(r['reused']); self.assertEqual(before.st_ino, p.stat().st_ino)
        print(json.dumps({'scenario': 'already_published', 'same_inode': True, 'receipt': r}), flush=True)

    def test_incomplete_coverage_before_fs(self):
        x = self.composite
        x['index']['intervals'].pop()
        # Intentionally false ready summary cannot turn incomplete metadata into receipt.
        x['index']['resource_ready'] = True
        x['index']['durable_receipt_coverage'] = {'bytes': len(self.data), 'holes': []}
        with patch.object(acquisition, '_root', side_effect=AssertionError('filesystem entered')), \
             patch.object(stage, 'restore_composite', side_effect=AssertionError('stage entered')):
            with self.assertRaises(acquisition.IncompleteComposite) as err:
                self.accept()
        self.assertEqual(err.exception.diagnostic['first_missing_range'], [1024, len(self.data)])
        self.assertFalse(err.exception.diagnostic['receipt_issued'])
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_internal_gap_exact_and_historical_probe_not_durable(self):
        self.composite['index']['intervals'][0]['level'] = 'historical_probe'
        with self.assertRaises(acquisition.IncompleteComposite) as err:
            self.accept()
        self.assertEqual(err.exception.diagnostic['first_missing_range'], [0,1024])
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_root_gap_before_cache(self):
        self.composite['roots'].pop()
        with patch.object(acquisition, '_root', side_effect=AssertionError('filesystem entered')):
            with self.assertRaisesRegex(ValueError, 'ROOT_GAP'):
                self.accept()
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_transport_pin_mismatch(self):
        self.composite['index']['publisher_pin']['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'COMPOSITE_PIN'):
            self.accept()
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_sender_receipt_missing_owner_and_parent(self):
        self.composite['index']['intervals'][1]['level'] = 'sender_metadata'
        with self.assertRaisesRegex(ValueError, 'COMPOSITE_OWNER_PARENT'):
            self.accept()
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_ambiguous_source_and_license_denied(self):
        with self.assertRaisesRegex(ValueError, 'AMBIGUOUS_SOURCE'):
            self.accept(volumes=[])
        with self.assertRaises(PermissionError):
            self.accept(accept_license=False)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_budget_denied_before_partial(self):
        with self.assertRaisesRegex(OSError, 'STORAGE_BUDGET'):
            self.accept(cache_budget_bytes=len(self.data))
        self.assertFalse(list(self.cache.glob('*.partial')))
        self.assertFalse((self.cache/self.pin.sha256).exists())

    def test_root_wrong_bytes_refuse_receipt(self):
        r = json.loads(self.composite['roots'][1][1])
        p = self.cas / (r['segments'][0]['manifest_sha256']+'.bin')
        p.write_bytes(b'X'+p.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, 'CHUNK_DIGEST'):
            self.accept()
        self.assertFalse((self.cache/self.pin.sha256).exists())

    def test_incomplete_even_when_exact_output_exists(self):
        self.accept()
        output = self.cache/self.pin.sha256
        before = output.stat().st_ino
        self.composite['index']['intervals'].pop()
        with self.assertRaises(acquisition.IncompleteComposite):
            self.accept()
        self.assertEqual(output.stat().st_ino, before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
