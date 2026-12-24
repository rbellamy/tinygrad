"""Capture without printing any findings. Run from the repository root in a fresh output directory."""
import hashlib, json, os, platform, subprocess, sys
from pathlib import Path

TARGETS = ("REDUCE","ALLREDUCE")
WORKLOADS = ("map","window","softmax","matmul","symbolic","conv")
ENV = dict(DEV="CPU:LLVM", PARALLEL="0", CCACHE="0", SCACHE="0", CACHELEVEL="0", SPEC="1", CHECK_OOB="0", BEAM="0",
           OMP_NUM_THREADS="1", PYTHONHASHSEED="0", UPAT_COMPILE="1", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
MODULE = "extra.uop_spec_lab.investigate"


def capture(folder: Path) -> None:
    folder.mkdir(exist_ok=False)
    outputs = {}
    for op in TARGETS:
        for case in ("default",*WORKLOADS):
            args = [op,"--json"] + (["--workload",case] if case != "default" else [])
            proc = subprocess.run([sys.executable,"-m",MODULE,*args],text=True,capture_output=True,
                                  env={**os.environ,**ENV,"PYTHONPATH":str(Path.cwd())})
            outputs[op+"/"+case] = dict(args=args, exit=proc.returncode, stderr=proc.stderr,
                                         result=json.loads(proc.stdout) if proc.returncode == 0 else proc.stdout)
    report = folder/"tool.json"
    with report.open("w") as log:
        for key,value in outputs.items():
            log.write(("{\n" if key == next(iter(outputs)) else ",\n") + json.dumps(key)+": "+json.dumps(value,separators=(",",":")))
        log.write("\n}\n")
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    (folder/"manifest.json").write_text(json.dumps(dict(python=platform.python_version(), environment=ENV, sha256=digest),indent=2)+"\n")
    print(len(outputs), "runs sealed", digest)


if __name__ == "__main__": capture(Path(sys.argv[1]))
