import hashlib,json,os,shutil,subprocess,tarfile,urllib.request,urllib.parse
from pathlib import Path
pins=json.loads(Path("cuda-delta-pins.json").read_text())
assert len(pins)==21 and sum(r["bytes"] for r in pins)==3950362820
assert shutil.disk_usage(".").free >= sum(r["bytes"] for r in pins)+2*1024**3
cert=Path("recipient-public.crt").resolve()
assert subprocess.check_output(["openssl","x509","-in",str(cert),"-noout","-fingerprint","-sha256"],text=True).strip().endswith("57:42:8C:B0:48:85:34:AB:4A:45:5B:7E:14:27:E2:DE:D1:4C:4F:8B:10:4C:F3:22:A5:61:D1:F1:F4:2D:9C:13")
root=Path("delta-transport");root.mkdir()
limit=90*1024**2
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
class Parts:
    def __init__(self):
        self.rows=[];self.h=hashlib.sha256();self.n=0;self.part=bytearray()
    def write(self,b):
        accepted=len(b);self.h.update(b);self.n+=accepted
        while b:
            k=min(len(b),limit-len(self.part));self.part.extend(b[:k]);b=b[k:]
            if len(self.part)==limit:self.flush_part()
        return accepted
    def flush_part(self):
        if not self.part:return
        i=len(self.rows)+1
        raw=root/f"cuda-delta.part{i:02d}"
        raw.write_bytes(self.part)
        encrypted=root/(raw.name+".der")
        subprocess.run(["openssl","cms","-encrypt","-binary","-aes-256-gcm","-in",str(raw),"-outform","DER","-out",str(encrypted),str(cert)],check=True)
        row=dict(name=raw.name,bytes=len(self.part),sha256=hashlib.sha256(self.part).hexdigest(),encrypted_name=encrypted.name,encrypted_bytes=encrypted.stat().st_size,encrypted_sha256=digest(encrypted))
        self.rows.append(row);print("CUDA_TRANSFER_PART "+json.dumps(row,sort_keys=True),flush=True)
        raw.unlink();self.part.clear()
sink=Parts()
with tarfile.open(fileobj=sink,mode="w|",format=tarfile.USTAR_FORMAT) as t:
    for row in pins:
        u=urllib.parse.urlsplit(row["url"])
        assert u.hostname in ("files.pythonhosted.org","download.pytorch.org","download-r2.pytorch.org")
        p=Path(row["filename"]);assert p.name==row["filename"] and p.suffix==".whl"
        with urllib.request.urlopen(row["url"],timeout=120) as src,p.open("xb") as dst:
            assert urllib.parse.urlsplit(src.geturl()).hostname in ("files.pythonhosted.org","download.pytorch.org","download-r2.pytorch.org")
            shutil.copyfileobj(src,dst,1024**2)
        assert p.stat().st_size==row["bytes"] and digest(p)==row["sha256"]
        t.add(p,arcname=p.name,recursive=False);p.unlink()
        print("CUDA_TRANSFER_WHEEL "+row["name"],flush=True)
sink.flush_part()
assert len(sink.rows)==42
print("CUDA_TRANSFER_RECEIPT "+json.dumps(dict(parts=sink.rows,tar_bytes=sink.n,tar_sha256=sink.h.hexdigest(),package_count=len(pins)),sort_keys=True),flush=True)
