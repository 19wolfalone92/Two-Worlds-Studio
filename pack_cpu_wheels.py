import hashlib, json, os, shutil, tarfile, urllib.request, urllib.parse
from pathlib import Path
p=Path("missing-cpu.json")
doc=json.loads(p.read_text())
assert len(doc["packages"])==41 and doc["bytes"]==836882807
assert shutil.disk_usage(".").free > 3*doc["bytes"]+1024**3
root=Path("wheel-input");root.mkdir()
for row in doc["packages"]:
    assert urllib.parse.urlsplit(row["url"]).hostname=="files.pythonhosted.org"
    path=root/row["filename"]
    assert path.parent==root and path.suffix==".whl"
    with urllib.request.urlopen(row["url"],timeout=90) as f, path.open("xb") as out:
        assert urllib.parse.urlsplit(f.geturl()).hostname=="files.pythonhosted.org"
        shutil.copyfileobj(f,out,1024*1024)
    assert path.stat().st_size==row["bytes"]
    with path.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==row["sha256"]
    print("PINNED_WHEEL_TRANSFER "+row["filename"],flush=True)
with tarfile.open("cpu-missing.tar","w",format=tarfile.USTAR_FORMAT) as t:
    for row in doc["packages"]:
        t.add(root/row["filename"],arcname=row["filename"],recursive=False)
out=Path("transport");out.mkdir()
parts=[];limit=60*1024**2
with open("cpu-missing.tar","rb") as f:
    i=1
    while True:
        b=f.read(limit)
        if not b: break
        name=f"cpu-missing.part{i:02d}"
        (out/name).write_bytes(b)
        row=dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
        parts.append(row)
        print("TRANSFER_PART "+json.dumps(row,sort_keys=True),flush=True)
        i+=1
with open("cpu-missing.tar","rb") as f: whole=hashlib.file_digest(f,"sha256").hexdigest()
receipt=dict(parts=parts,tar_bytes=Path("cpu-missing.tar").stat().st_size,tar_sha256=whole,package_count=41)
assert len(parts)==14
print("TRANSFER_RECEIPT "+json.dumps(receipt,sort_keys=True),flush=True)
