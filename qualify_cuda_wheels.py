import json, hashlib, re, urllib.parse, urllib.request, shutil, subprocess, sys
from pathlib import Path
from html.parser import HTMLParser
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.version import Version

assert sys.version_info[:3] == (3,12,16)
base = json.loads(Path("cpu-pins.json").read_text())
assert len(base["packages"]) == 72
original = {r["name"]:r for r in base["packages"]}
keep = {n:r for n,r in original.items() if n not in ("torch","torchvision")}
with Path("cuda.in").open("w") as f:
    for n,r in sorted(keep.items()):
        f.write(n+"=="+r["version"]+"\n")
    f.write("torch==2.11.0+cu128\ntorchvision==0.26.0+cu128\n")
subprocess.run([sys.executable,"-m","pip","install","--dry-run","--ignore-installed","--only-binary=:all:","--no-cache-dir","--report","cuda-resolve.json","--index-url","https://pypi.org/simple","--find-links","https://download.pytorch.org/whl/cu128/torch/","--find-links","https://download.pytorch.org/whl/cu128/torchvision/","-r","cuda.in"],check=True)
class Links(HTMLParser):
    def __init__(self): super().__init__(); self.hrefs=[]
    def handle_starttag(self,tag,attrs):
        if tag=="a":
            href=dict(attrs).get("href")
            if href: self.hrefs.append(href)
def get(url):
    with urllib.request.urlopen(url,timeout=45) as f:
        return f.read(12*1024**2)
rows=[]; seen=set(); tagset=set(sys_tags())
for item in json.loads(Path("cuda-resolve.json").read_text())["install"]:
    m=item["metadata"]; n=canonicalize_name(m["name"]); v=m["version"]; d=item["download_info"]; url=d["url"]; h=d["archive_info"]["hashes"]["sha256"]
    u=urllib.parse.urlsplit(url); fn=urllib.parse.unquote(u.path.rsplit("/",1)[1])
    assert n not in seen and re.fullmatch("[a-f0-9]{64}",h) and not item.get("is_yanked")
    assert u.scheme=="https" and not u.username and not u.password and u.port in (None,443)
    wn,wv,_,wt=parse_wheel_filename(fn); assert wn==n and wv==Version(v) and tagset & wt
    if n in keep:
        r=keep[n]; assert (v,fn,h,url)==(r["version"],r["filename"],r["sha256"],r["url"]), n
        size=r["bytes"]; origin="CPU_LOCK_UNCHANGED"
    elif n in ("torch","torchvision"):
        assert v==({"torch":"2.11.0","torchvision":"0.26.0"}[n]+"+cu128")
        assert u.hostname in ("download.pytorch.org","download-r2.pytorch.org")
        index="https://download.pytorch.org/whl/cu128/"+n+"/"
        parser=Links(); parser.feed(get(index).decode())
        matches=[]
        for href in parser.hrefs:
            link=urllib.parse.urlsplit(urllib.parse.urljoin(index,href))
            if urllib.parse.unquote(link.path.rsplit("/",1)[1])==fn:
                matches.append(link)
        assert len(matches)==1 and matches[0].fragment=="sha256="+h
        with urllib.request.urlopen(urllib.request.Request(url,method="HEAD"),timeout=45) as f:
            assert urllib.parse.urlsplit(f.geturl()).hostname in ("download.pytorch.org","download-r2.pytorch.org")
            size=int(f.headers["Content-Length"])
        origin="PYTORCH_CUDA_INDEX"
    else:
        assert u.hostname=="files.pythonhosted.org"
        with urllib.request.urlopen("https://pypi.org/pypi/"+n+"/"+v+"/json",timeout=45) as f:
            assert urllib.parse.urlsplit(f.geturl()).hostname=="pypi.org"
            release=json.load(f)
        found=[x for x in release["urls"] if x["filename"]==fn and not x["yanked"]]
        assert len(found)==1 and found[0]["digests"]["sha256"]==h and found[0]["url"]==url
        size=found[0]["size"]; origin="PYPI_CUDA_TRANSITIVE"
    assert type(size) is int and size>0
    seen.add(n); rows.append(dict(name=n,version=v,filename=fn,bytes=size,sha256=h,url=url,origin=origin))
assert set(keep)<=seen and {"torch","torchvision"}<=seen
delta=sorted((r for r in rows if r["origin"]!="CPU_LOCK_UNCHANGED"),key=lambda r:r["name"])
for r in delta: print("CUDA_DELTA_PIN "+json.dumps(r,sort_keys=True),flush=True)
total=sum(r["bytes"] for r in delta)
print("CUDA_RESOLUTION "+json.dumps({"resolved":len(rows),"unchanged_cpu_pins":len(keep),"new_cuda_pins":len(delta),"delta_bytes":total,"all_bytes":sum(r["bytes"] for r in rows),"gpu_used":False}),flush=True)
assert total<=7*1024**3 and shutil.disk_usage(".").free>=total+2*1024**3
Path("cuda-delta.lock").write_text("".join(r["url"]+" --hash=sha256:"+r["sha256"]+"\n" for r in delta))
Path("cuda-wheels").mkdir()
subprocess.run([sys.executable,"-m","pip","download","--only-binary=:all:","--no-deps","--require-hashes","--no-index","--no-cache-dir","-r","cuda-delta.lock","-d","cuda-wheels"],check=True)
assert {p.name for p in Path("cuda-wheels").iterdir()}=={r["filename"] for r in delta}
for r in delta:
    p=Path("cuda-wheels")/r["filename"]
    assert p.stat().st_size==r["bytes"]
    with p.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==r["sha256"]
print("CUDA_DELTA_WHEEL_BYTES_VERIFIED="+str(len(delta)),flush=True)
print("CUDA_OPERATOR_EXECUTION_NOT_RUN_NO_GPU",flush=True)
