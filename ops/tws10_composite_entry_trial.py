"""Receipt-only verification against the exact UECC V6 resource snapshot.
No connector calls, payload reads, file assembly, or model instantiation.
Invoke: python -m ops.tws10_composite_entry_trial <recipient-archive> <report-json>
"""
import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
import tempfile
from unittest.mock import patch
import zipfile

from ops.uecc_resource_stage import resumable_multi_root as stage
from studio import model_acquisition as acquisition
from studio.model_install import accept_model_return
from studio import v95_transport_index  # load before the no-I/O boundary

ARCHIVE_SHA = '9252131985e5a886a1f46346912185198dc0ba522b2dbbbb17f47ccb4298f766'
INDEX_SHA = 'b217f9cbcc04e101da4f6e8a9965de914b9850afe704182897304bfe6e4537e4'
RECIPIENT_SHA = 'de31515bb353cabfbcf13226f604b444b022d52c41bba7949ad36d0ae2869499'
EXPECTED = {
    'TI2V': ('19p6UfjxYYQ3qIc82c1TwIdxkhba3FAZl', [1845493760, 9999658848]),
    'UMT5': ('1hYg_g5bDU167-6zWCPoL4Q7X3MU0JYIO', [637599744, 6735906897]),
}


def H(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, code):
    if not ok:
        raise ValueError(code)


def load_snapshot(path):
    # This compact archive is evidence only; do not resolve any embedded payload locators.
    raw = Path(path).read_bytes()
    require(H(raw) == ARCHIVE_SHA, 'RECIPIENT_ARCHIVE_PIN')
    import io
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) == 60 and z.testzip() is None, 'ARCHIVE_CRC')
        rows = [line.split('  ',1) for line in z.read('SHA256SUMS').decode().splitlines()]
        require(len(rows) == 59 and {p for _,p in rows} == set(names)-{'SHA256SUMS'}, 'MANIFEST_SET')
        require(all(H(z.read(p)) == sha for sha,p in rows), 'MANIFEST_DIGEST')
        index_raw = z.read('recipient/STUDIO_UECC_V6_RESOURCE_INDEX.json')
        receipt_raw = z.read('recipient/TWS11_UECC_V6_RECIPIENT_RECEIPT.json')
        require(H(index_raw) == INDEX_SHA and H(receipt_raw) == RECIPIENT_SHA, 'PARENT_PIN')
        return json.loads(index_raw), {'archive_sha256': H(raw), 'crc_count': len(names),
            'manifest_count': len(rows), 'index_sha256': H(index_raw),
            'recipient_sha256': H(receipt_raw)}


def trial(snapshot, name, parent, expected_hole, base):
    record = snapshot['models'][name]
    pin = record['publisher_pin']
    cache, source = base / (name+'-cache'), base / (name+'-source')
    # Both paths deliberately absent. A valid metadata rejection must not create either.
    composite = {'index': record, 'parent': parent, 'roots': []}
    kwargs = dict(accept_license=True, cache_budget_bytes=pin['size']+acquisition.META_RESERVE,
                  disk_reserve_bytes=0, composite=composite)
    def run():
        try:
            accept_model_return(cache, pin['repo'], pin['revision'], pin['path'], source, **kwargs)
        except acquisition.IncompleteComposite as exc:
            return exc.diagnostic
        raise AssertionError('INCOMPLETE_RECEIPT_ISSUED')
    baseline = run()
    calls = {}
    def trip(key):
        def unexpected(*args, **kwargs):
            calls[key] += 1
            raise AssertionError('UNEXPECTED_'+key)
        calls[key] = 0
        return unexpected
    # Independent instrumented call: prove no storage, CAS, verification, or file entry.
    with ExitStack() as stack:
        for module, methods in ((acquisition, ('_root','_dir','_locked','_capacity','_verified')),
                                (stage, ('plan','restore_composite'))):
            for method in methods:
                key = module.__name__+'.'+method
                stack.enter_context(patch.object(module, method, side_effect=trip(key)))
        import builtins, io, os, shutil
        for module, methods in ((builtins, ('open',)), (io, ('open',)),
                                (os, ('open','stat','mkdir','link','truncate','ftruncate')),
                                (shutil, ('disk_usage',))):
            for method in methods:
                key = module.__name__+'.'+method
                stack.enter_context(patch.object(module, method, side_effect=trip(key)))
        guarded = run()
    require(baseline == guarded, 'DIAGNOSTIC_MISMATCH')
    require(guarded['first_missing_range'] == expected_hole, 'FIRST_MISSING_RANGE')
    require(not any(calls.values()) and not cache.exists() and not source.exists(), 'ALLOCATION_OR_IO')
    require(list(base.iterdir()) == [], 'SIDE_EFFECTS')
    require(guarded['receipt_issued'] is False, 'VALID_RECEIPT')
    return {'model': name, 'entrypoint': 'studio.model_install.accept_model_return',
            'interval_count': len(record['intervals']), 'diagnostic': guarded,
            'missing_bytes': sum(b-a for a,b in guarded['missing_ranges']),
            'unmocked_and_instrumented_match': True, 'forbidden_call_counts': calls,
            'cache_exists_after': cache.exists(), 'source_exists_after': source.exists(),
            'valid_receipt': None, 'new_original_payload_bytes': 0,
            'original_payload_bytes_read': 0, 'test': 'PASS'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('report', type=Path)
    a = p.parse_args()
    snapshot, proof = load_snapshot(a.archive)
    with tempfile.TemporaryDirectory() as d:
        results = [trial(snapshot, name, *expected, Path(d)) for name,expected in EXPECTED.items()]
    result = {'schema': 'tws10-composite-entry-real-manifests-v1', 'scope': 'receipt-only',
              'source': proof, 'results': results, 'protected_inference': False}
    a.report.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
