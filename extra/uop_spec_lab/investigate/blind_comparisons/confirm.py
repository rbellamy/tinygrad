"""Post-disclosure check using only NumPy, stock tinygrad and the sealed inputs."""
import hashlib, json
from pathlib import Path
import numpy as np
from tinygrad import Device, Tensor

HERE = Path(__file__).resolve().parent


def main() -> None:
    raw = (HERE/"frozen/runs.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=json.loads((HERE/"frozen/manifest.json").read_text())["sha256"]:
        raise ValueError("Changed sealed inputs")
    data = json.loads(raw)
    total = discrepancies = ordered_errors = witnesses = 0
    for seed in (23,71):
        # Both backends received identical inputs. Use the same vectors on the currently selected device.
        report = data[f"CPU:LLVM/{seed}"]["report"]
        for row in report["cases"]+report["witnesses"]:
            op = row["op"]
            if op not in ("le","ge") or not row["source"].startswith("f32"): continue
            a,b = np.array(row["values"],dtype=np.float32).T
            if op=="ge": a,b = b,a
            x = Tensor(a.copy(),device=Device.DEFAULT).realize()
            y = x if row["source"].endswith("self") else Tensor(b.copy(),device=Device.DEFAULT).realize()
            reference = np.less_equal(a,b)
            original = (x<=y if op=="le" else y>=x).numpy()
            ordered = ((x<y) | (x==y)).numpy()
            np.testing.assert_array_equal(np.where(reference,7,-3),row["expected"])
            np.testing.assert_array_equal(np.where(original,7,-3),row["mask"])
            np.testing.assert_array_equal(ordered,reference)
            if "failures" in row:
                assert (original!=reference).any()
                witnesses += 1
            else:
                total += original.size
                discrepancies += int((original!=reference).sum())
                ordered_errors += int((ordered!=reference).sum())
    print(Device.DEFAULT,dict(lanes=total,original_errors=discrepancies,ordered_errors=ordered_errors,replayed_witnesses=witnesses))


if __name__=="__main__": main()
