"""Build V95 receipt-only index from exact V92/V93/V94 native receiver receipts."""
from pathlib import Path
import argparse,hashlib,json
from studio.v95_transport_index import Interval,index_ranges,advance_index,checkpoint
from studio.v823_weight_manifest import WAN
EXPECTED=('8e1005cba62d5b593d6321c8d695892231e374e12d6804c4868c654ec168820a','8cc257c43b4ce7b5175de30e0270810ba7b63f66968306bdaeebe25cd55b243a','841b4b9825c704a78185950c3ebb571cc98bfdd151b464f712d2c8626d5efafc')
PARENT_TI='19p6UfjxYYQ3qIc82c1TwIdxkhba3FAZl';PARENT_UM='1hYg_g5bDU167-6zWCPoL4Q7X3MU0JYIO'
def require(c,what):
 if not c:raise ValueError(what)
def read(p,sha):
 b=Path(p).read_bytes();require(hashlib.sha256(b).hexdigest()==sha,'RECEIPT_SHA');return json.loads(b)
def build(paths):
 a,b,c=[read(p,s) for p,s in zip(paths,EXPECTED,strict=True)];ti,um=WAN[1:]
 require(a['status']=='PASS_PHYSICAL_PREFIX_ONLY' and b['status']=='PASS_PHYSICAL_NEW_RANGES_ONLY' and c['status']=='PASS_METADATA_AND_BOUNDED_PHYSICAL_READBACK','RECEIPT_STATUS')
 for r in (a,b):
  x=r['publisher_pin'];require((x['repo'],x['revision'],x['path'],x['full_bytes_metadata'],x['full_sha256_metadata'])==(ti.repo,ti.revision,ti.path,ti.size,ti.sha256),'PIN')
 require(b['prior_receiver']['receipt_sha256']==EXPECTED[0] and b['prior_receiver']['prefix_bytes']==a['receiver_contiguous_prefix_bytes'],'PARENT_RECEIPT')
 old=[]
 for x in a['chunks']:
  require(x['status']=='MATCH' and x['current_receiver_physical_readback'] is True and x['bytes']==x['end_exclusive']-x['start'],'V92_PHYSICAL')
  old.append(Interval(x['start'],x['end_exclusive'],x['sha256'],x['library_id'],'receiver',None,None))
 oldrep=index_ranges(old,full_bytes=ti.size,parent=PARENT_TI);require(oldrep['observed']['contiguous_prefix']==134217728,'V92_CURSOR')
 for x in b['chunks']:
  m=x['live_drive_metadata'];require(x['physical_receiver_readback']=='MATCH' and m['shared'] is False and m['permissions']==[{'type':'user','role':'owner'}] and m['sha256']==x['sha256'] and x['bytes']==m['bytes']==x['end_exclusive']-x['start'],'V93_PHYSICAL')
  old.append(Interval(x['start'],x['end_exclusive'],x['sha256'],x['drive_id'],'receiver',True,m['parent_id']))
 rep=index_ranges(old,full_bytes=ti.size,parent=PARENT_TI);require(rep['observed']['contiguous_prefix']==268435456,'V93_CURSOR')
 out={}
 for model,pin,parent in [('TI2V',ti,PARENT_TI),('UMT5',um,PARENT_UM)]:
  d=c['models'][model];require((d['publisher_revision'],d['publisher_expected_full_bytes'],d['publisher_expected_full_sha256'],d['drive_parent'])==(pin.revision,pin.size,pin.sha256,parent),'V94_PIN_PARENT')
  require(d['live_folder_owner_only'] is True and d['live_metadata_match_count']==len(d['ranges']),'FOLDER_METADATA')
  new=[]
  for x in d['ranges']:
   require(x['expected_bytes']==x['end_exclusive']-x['start'] and x['live_shared'] is False and x['live_permissions']==[['user','owner']] and x['sender_readback_reported'] is True and x['upstream_206_pin_log_match'] is True and x['live_metadata_comparison']=='MATCH_OBSERVED_IN_CONNECTOR_RESULTS','V94_METADATA')
   physical=x['physical_readback']=='PASS'
   if physical:require(x['actual_bytes']==x['expected_bytes'] and x['actual_sha256']==x['expected_sha256'],'V94_PHYSICAL')
   new.append(Interval(x['start'],x['end_exclusive'],x['expected_sha256'],x['drive_id'],'receiver' if physical else 'sender_metadata',True,x['expected_parent']))
  require(sum(i.end-i.start for i in new)==d['new_bytes'],'NEW_BYTES')
  if model=='TI2V':r=advance_index(new,prior=old,full_bytes=pin.size,parent=parent)
  else:
   # These earlier sparse observations are not claimed as permanent provider objects.
   probes=[Interval(a,b,None,f'historical-probe-{a}-{b}','historical_probe',None,None) for a,b in d['prior_intervals_not_read']]
   r=index_ranges(probes+new,full_bytes=pin.size,parent=parent);r['new_bytes']=d['new_bytes']
  require(r['observed']['contiguous_prefix']==d['coverage_checkpoint_by_metadata_and_prior_receipts'],'CURSOR')
  r['publisher_pin']=vars(pin);out[model]=r
 return {'scope':'V92/V93/V94 exact receipt composition; not a current provider re-read; zero payload reads','source_receipt_sha256':list(EXPECTED),'models':out,'exact_free_drive_quota':None,'historical_ui_value_not_budget':'~88.79 GB historical; 18 GiB not current quota','protected_compute_admission':False}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('receipts',nargs=3);p.add_argument('--output',required=True);p.add_argument('--publish',action='store_true');a=p.parse_args();d=build(a.receipts);print(json.dumps(checkpoint(d,a.output,dry_run=not a.publish),sort_keys=True))
