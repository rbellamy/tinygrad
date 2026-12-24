"""Seal all runs without displaying findings. Use from the repository root with a new output path."""
import hashlib, json, os, platform, subprocess, sys, tempfile
from pathlib import Path

MODULE = "extra.uop_spec_lab.investigate"
ENV = dict(PARALLEL="0",CCACHE="0",SCACHE="0",CACHELEVEL="0",SPEC="1",CHECK_OOB="0",BEAM="0",
           OMP_NUM_THREADS="1",PYTHONHASHSEED="0",UPAT_COMPILE="1",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1")


def capture(folder: Path) -> None:
    folder.mkdir()
    runs = {}
    def invoke(name: str, dev: str, args: list[str], directory: Path | None = None) -> None:
        cmd = [sys.executable,"-m",*args]+(["--save",str(directory)] if directory else [])
        p = subprocess.run(cmd,env={**os.environ,**ENV,"DEV":dev,"PYTHONPATH":str(Path.cwd())},text=True,capture_output=True)
        record = runs[name] = dict(args=args,dev=dev,exit=p.returncode,stderr=p.stderr)
        if directory is None and not p.returncode: record["report"] = json.loads(p.stdout)
        elif directory and (directory/"report.json").exists():
            record["report"] = json.loads((directory/"report.json").read_text())
            record["graphs"] = {f.name:f.read_text() for f in sorted(directory.glob("*.uir"))}
        else: record["stdout"] = p.stdout

    for op in ("CMPLT","CMPEQ","CMPNE","WHERE"): invoke(op,"CPU:LLVM",[MODULE,op,"--json"])
    with tempfile.TemporaryDirectory() as tmp:
        for dev in ("CPU:LLVM","PYTHON"):
            for seed in (23,71):
                invoke(f"{dev}/{seed}",dev,[MODULE+".comparisons","--seed",str(seed),"--rounds","3"],Path(tmp)/f"{dev.split(':')[0]}-{seed}")
    report = folder/"runs.json"
    report.write_text("{\n"+",\n".join(json.dumps(k)+":"+json.dumps(v,separators=(",",":"),allow_nan=False) for k,v in runs.items())+"\n}\n")
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    (folder/"manifest.json").write_text(json.dumps(dict(python=platform.python_version(),settings=ENV,sha256=digest),indent=2)+"\n")
    print(len(runs),"runs sealed",digest)


if __name__=="__main__": capture(Path(sys.argv[1]))
