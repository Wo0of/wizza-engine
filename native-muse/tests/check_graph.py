"""Compare the native CUDA graph output against Fast on four file-backed projections."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools"))
from wizza_autopack import WizzaGgufFile


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("harness",type=Path,help="Compiled dense_graph executable, in its own directory")
    ap.add_argument("gguf",type=Path)
    ap.add_argument("fast",type=Path,help="Reference runtime directory")
    ap.add_argument("dense",type=Path,help="Packed runtime directory")
    args=ap.parse_args()
    gguf=WizzaGgufFile(args.gguf)
    tensors=[]
    for kind in ("ffn_gate","ffn_down","attn_k","attn_q"):
        t=next(t for t in gguf.tensors if t.name==f"blk.6.{kind}.weight")
        assert t.type_name=="IQ2_XS"
        tensors.extend(map(str,(*t.dims[:2],t.name,gguf.data_start+t.offset)))
    with tempfile.TemporaryDirectory() as tmp:
        hashes=[]
        for worker,enabled in ((args.fast,False),(args.dense,True)):
            env=os.environ.copy()
            key="PATH" if os.name=="nt" else "LD_LIBRARY_PATH"
            env[key]=os.pathsep.join((str(worker.resolve()),str(ROOT/"bin"),env.get(key,"")))
            env["WIZZA_DENSE_PACK"]=str(int(enabled))
            out=Path(tmp)/"output.bin"
            result=subprocess.run([str(args.harness.resolve()),str(args.gguf.resolve()),str(out),*tensors],
                                  env=env,cwd=tmp,stdout=subprocess.PIPE,text=True,check=True)
            rows=[ln.split() for ln in result.stdout.splitlines() if ln.startswith("blk.")]
            if len(rows)!=60 or not all(r[2]==str(int(enabled)) for r in rows):
                raise RuntimeError("Unexpected graph or layout count")
            if out.stat().st_size!=13133824*4:
                raise RuntimeError("Incomplete output")
            hashes.append(hashlib.sha256(out.read_bytes()).hexdigest())
        if hashes[0]!=hashes[1]:
            raise RuntimeError("Numerical regression detected")
        print("PASS 60 graph checks, 13,133,824 identical FP32 outputs",hashes[0])


if __name__=="__main__":
    run()
