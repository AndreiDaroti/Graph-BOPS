"""One deliberately memorized pair to test the trained sampling/verification path."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graph_bops.engine import System, train, optimize
from graph_bops.quantum import Circuit, Gate, to_qasm, verify, verify_numeric
from graph_bops.experiment import write_csv, write_json


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    h1, h2 = Gate("h",(0,),1), Gate("h",(0,),8)
    filler = (Gate("s",(1,),3), Gate("t",(1,),6))
    src = Circuit(2,(h1,*filler,h2))
    tgt = Circuit(2,filler)
    assert verify(src,tgt)=="equivalent"
    (out/"source.qasm").write_text(to_qasm(src))
    (out/"target.qasm").write_text(to_qasm(tgt))
    cfg=dict(depth=16, batch_size=4,updates=600,lr=.003)
    rows=[]
    for mode in ("off","wire"):
        system=System.new(mode,16,8,91,256)
        logs=train(system,[SimpleNamespace(source=src,target=tgt)],cfg,91)
        write_csv(out/(mode+"-loss.csv"),logs)
        path=out/(mode+".npz")
        system.save(path)
        result=optimize(System.load(path),src,16,8,4,6701)
        (out/(mode+".qasm")).write_text(to_qasm(result.circuit))
        rows.append(dict(mode=mode,input=src.size,returned=result.circuit.size,
                         exact=verify(src,result.circuit),dense=verify_numeric(src,result.circuit),
                         attempts=result.attempts,**result.times))
    write_json(out/"result.json",dict(config=cfg,model_seed=91,eval_seed=6701,rows=rows))
    print([(r['mode'],r['input'],r['returned'],r['exact']) for r in rows])

if __name__=="__main__":
    main(Path(sys.argv[1]))
