"""Receipt-only inventory plus local presence observations. No payload reads or admission."""
import hashlib,json,shutil,sys,datetime
from pathlib import Path
ROOT=Path('/mnt/data')
PIN='de31515bb353cabfbcf13226f604b444b022d52c41bba7949ad36d0ae2869499'
ARCHIVE_PIN='9252131985e5a886a1f46346912185198dc0ba522b2dbbbb17f47ccb4298f766'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=ROOT/'uecc_v6_tws/evidence/TWS11_UECC_V6_RECIPIENT_RECEIPT.json'
    assert sha(p)==PIN
    assert sha(ROOT/'Two_Worlds_Studio_UECC_V6_Recipient_Evidence.zip')==ARCHIVE_PIN
    prior=json.loads(p.read_bytes());rows=[]
    for r in prior['inventory']:
        out={k:r[k] for k in ('family','repo','revision','path','sha256','size','durable_coverage_bytes','receiver_physical_coverage_bytes','remaining_transport_bytes')}
        local=Path(r['local_path']) if r.get('local_path') else None
        out['local_path_observed']=str(local) if local else None
        out['local_size_observed']=local.stat().st_size if local and local.is_file() else None
        out['current_full_sha_computed']=False
        out['historical_full_sha_verified']=r['current_full_bytes_verified']==r['size']
        out['ready_for_inference']=False
        rows.append(out)
    cg=Path('/sys/fs/cgroup');maxmem=int((cg/'memory.max').read_text());curmem=int((cg/'memory.current').read_text())
    cap=shutil.disk_usage(ROOT).free
    report={'schema':'tws-resource-presence-v1','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'parent_sha256':PIN,'parent_archive_sha256':ARCHIVE_PIN,'models':rows,'total_bytes':sum(r['size'] for r in rows),'durable_coverage_bytes':sum(r['durable_coverage_bytes'] for r in rows),'remaining_transport_bytes':sum(r['remaining_transport_bytes'] for r in rows),'historical_verified_originals':sum(r['historical_full_sha_verified'] for r in rows),'present_full_size_only':sum(r['local_size_observed']==r['size'] for r in rows),'current_full_model_hashes':0,'venv_configs':[str(x) for x in ROOT.rglob('pyvenv.cfg')],'wan_part_files_present':len(list(ROOT.glob('Wan22-VAE-original-96MiB.part*.bin'))),'environment':{'memory_limit':maxmem,'memory_current':curmem,'memory_headroom':maxmem-curmem,'cpu_max':(cg/'cpu.max').read_text().strip(),'disk_free':cap,'wan_ram_min':12*1024**3,'wan_working_min':20*1024**3,'wan_capture_min':6*1024**3,'cgroup_mount_observation':[x for x in Path('/proc/self/mountinfo').read_text().splitlines() if ' /sys/fs/cgroup ' in x],'python':sys.version},'quota_verified':False,'admission':False,'scope':'historical receipt composition and local file presence, not fresh full payload verification'}
    print(json.dumps(report,indent=2,sort_keys=True))
if __name__=='__main__':main()
