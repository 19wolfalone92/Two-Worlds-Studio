import hashlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from studio.quality_hub import decoded_frame_audit
from studio.model_acquisition import stage_capacity_plan, PINS, FLUX, WAN
from studio.release_gate import sha256


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
class DecodedFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.path = cls.root / 'clip.mkv'
        cls.frozen = cls.root / 'frozen.mkv'
        for p, values in [(cls.path, [0, 60, 120, 180]), (cls.frozen, [0, 60, 60, 180])]:
            raw = b''.join(bytes([v, 255-v, 30]) * (32*32) for v in values)
            subprocess.run(['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgb24',
                '-s','32x32','-r','24','-i','-','-c:v','ffv1','-pix_fmt','bgr0',str(p)],
                input=raw,check=True,timeout=30)
    def audit(self, p=None, **kw):
        p = p or self.path
        opts = dict(expected_sha256=sha256(p), width=32, height=32, frames=4)
        return decoded_frame_audit(p, **(opts | kw))
    def test_decoded_order_and_hash(self):
        r=self.audit(); self.assertEqual(r['unique_decoded_frames'],4)
        self.assertEqual(r['decoded_rgb_frame_sha256'][1],hashlib.sha256(bytes([60,195,30])*1024).hexdigest())
        self.assertEqual(r,self.audit()); self.assertFalse(r['native_provenance_verified'])
    def test_duplicate_diagnostic_and_strict_reject(self):
        r=self.audit(self.frozen); self.assertEqual(r['adjacent_duplicate_indices'],[2]); self.assertEqual(r['unique_decoded_frames'],3)
        with self.assertRaisesRegex(ValueError,'ADJACENT_DUPLICATE'): self.audit(self.frozen,reject_adjacent_duplicates=True)
    def test_wrong_digest_geometry_count_rate(self):
        for opts, error in [(dict(expected_sha256='0'*64),'DIGEST'),(dict(width=64),'GEOMETRY'),(dict(frames=3),'COUNT'),(dict(fps=25),'RATE')]:
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError,error): self.audit(**opts)
    def test_symlink_rejected(self):
        p=self.root/'link.mkv'; p.symlink_to(self.path)
        with self.assertRaisesRegex(ValueError,'CUSTODY'): self.audit(p)
    def test_bad_contract(self):
        for opts in [dict(frames=242),dict(fps=True),dict(reject_adjacent_duplicates=1)]:
            with self.subTest(opts=opts),self.assertRaisesRegex(ValueError,'CONTRACT'): self.audit(**opts)


class StagePlanTests(unittest.TestCase):
    def test_exact_families_no_false_authority(self):
        with tempfile.TemporaryDirectory() as d:
            with patch('studio.model_acquisition._capacity',return_value={'free_bytes':30_000_000_000,'cache_logical_bytes':FLUX[-1].size}), patch('studio.model_acquisition._verified',side_effect=lambda r,p: {'verified':True} if p==FLUX[-1] else None):
                r=stage_capacity_plan(d,cache_budget_bytes=30_000_000_000,disk_reserve_bytes=2_000_000_000,work_reserve_bytes=1_000_000_000)
            stages={s['stage']:s for s in r['stages']}
            self.assertEqual(stages['FLUX_FULL']['missing_model_bytes'],sum(p.size for p in FLUX[:-1])); self.assertEqual(stages['WAN_FULL']['missing_model_bytes'],sum(p.size for p in WAN)); self.assertTrue(stages['FLUX_VAE']['models_available'])
            self.assertTrue(all(not s['runtime_fit_verified'] and not s['dispatch_allowed'] for s in stages.values())); self.assertFalse(r['eviction_authorized'])
    def test_workspace_reservation_counts(self):
        with tempfile.TemporaryDirectory() as d:
            with patch('studio.model_acquisition._capacity',return_value={'free_bytes':2_000_000_000,'cache_logical_bytes':0}), patch('studio.model_acquisition._verified',return_value=None):
                r=stage_capacity_plan(d,cache_budget_bytes=2_000_000_000,disk_reserve_bytes=100_000_000,work_reserve_bytes=1_000_000_000)
            self.assertFalse(next(s for s in r['stages'] if s['stage']=='WAN_VAE_C1_C2')['fits_retained_cache'])
    def test_negative_reservation_rejected(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ValueError,'BUDGET'):
            stage_capacity_plan(d,cache_budget_bytes=10,disk_reserve_bytes=0,work_reserve_bytes=-1)
