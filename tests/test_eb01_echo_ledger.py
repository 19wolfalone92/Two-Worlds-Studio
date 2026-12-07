import tempfile,unittest
from pathlib import Path
from studio.eb01_echo_ledger import EchoLedger,QueueBlocked
class EchoLedgerTests(unittest.TestCase):
 def test_two_durable_queues_hold_disjoint_fifteen_jobs_and_no_generation(self):
  with tempfile.TemporaryDirectory() as t:
   allids=[]
   for alias in ('owner','collaborator'):
    q=EchoLedger(Path(t)/(alias+'.sqlite'),alias)
    self.assertEqual(q.summary()['counts'],{'PENDING':15})
    allids.extend(q.jobs);self.assertFalse(q.summary()['automatic_dispatch']);q.close()
   self.assertEqual(len(set(allids)),30)
 def test_missing_quality_cannot_reserve_gpu_work(self):
  with tempfile.TemporaryDirectory() as t:
   q=EchoLedger(Path(t)/'owner.sqlite','owner')
   with self.assertRaises(QueueBlocked):q.reserve(next(iter(q.jobs)),'example-nonce-0001')
   self.assertEqual(q.summary()['counts'],{'PENDING':15});q.close()
 def test_uncertain_execution_survives_restart_and_never_expires_into_retry(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'owner.sqlite';q=EchoLedger(p,'owner');job=next(iter(q.jobs))
   kwargs=dict(quality_confirmed=True,source_reverified=True,fresh_quota_seconds=36000,
       estimated_gpu_seconds=300,conditioning_png_sha256='a'*64)
   q.reserve(job,'example-nonce-0001',**kwargs);q.mark_submission(job,'example-nonce-0001',None);q.close()
   q=EchoLedger(p,'owner')
   self.assertEqual(q.summary()['counts'],{'PENDING':14,'UNCERTAIN':1})
   with self.assertRaises(QueueBlocked):q.reserve(job,'example-nonce-0002',**kwargs)
   backup=Path(t)/'backup.sqlite';self.assertEqual(len(q.snapshot(backup)),64);q.close()
 def test_account_identity_cannot_be_swapped_on_an_existing_queue(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'owner.sqlite';EchoLedger(p,'owner').close()
   with self.assertRaises(QueueBlocked):EchoLedger(p,'collaborator')
 def test_two_card_reservations_cannot_double_spend_the_same_remaining_quota(self):
  from studio.eb01_echo_production_manifest import plan
  from studio.eb01_echo_parallel_profile import PROFILE
  with tempfile.TemporaryDirectory() as t:
   doc=plan(profile=PROFILE,verified_parallel_processes=2)
   q=EchoLedger(Path(t)/'owner.sqlite','owner',doc)
   roots=[j['job_id'] for j in q.jobs.values() if j['predecessor_job_id'] is None]
   kwargs=dict(quality_confirmed=True,source_reverified=True,fresh_quota_seconds=1000,
       estimated_gpu_seconds=600,conditioning_png_sha256='a'*64)
   q.reserve(roots[0],'example-nonce-0001',physical_gpu_index=0,**kwargs)
   # Either job fits alone, but the two reservations cannot reuse one quota.
   with self.assertRaises(QueueBlocked):q.reserve(roots[1],'example-nonce-0002',physical_gpu_index=1,**kwargs)
   self.assertEqual(q.summary()['counts'],{'PENDING':14,'RESERVED':1});q.close()

 def test_parallel_open_of_legacy_schema_and_snapshot_no_overwrite(self):
  from concurrent.futures import ThreadPoolExecutor
  from sqlite3 import connect
  from contextlib import closing
  from threading import Barrier
  with tempfile.TemporaryDirectory() as t:
   root=Path(t); db=root/'ledger.sqlite'
   EchoLedger(db,'owner').close()
   with closing(connect(db)) as connection, connection:
    connection.execute('ALTER TABLE jobs DROP COLUMN estimated_gpu_seconds')
   barrier=Barrier(2)
   def compete():
    barrier.wait()
    q=EchoLedger(db,'owner')
    try:
     return q.snapshot(root/'snapshot.sqlite')
    except FileExistsError:
     return None
    finally:
     q.close()
   with ThreadPoolExecutor(2) as pool:
    results=list(pool.map(lambda _:compete(), range(2)))
   self.assertEqual(sum(x is not None for x in results),1)
   q=EchoLedger(root/'snapshot.sqlite','owner')
   self.assertEqual(q.summary()['counts'],{'PENDING':15});q.close()
