import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from graph_bops.engine import System, classify, optimize, train
from graph_bops.quantum import Circuit, Gate, embed, tokens, verify
from graph_bops.data import make_dataset


class IntegrationTests(unittest.TestCase):
    def test_fail_closed_and_gate_order(self):
        source = Circuit(2,(Gate("h",(0,),0),Gate("h",(0,),1)))
        candidate = np.zeros((2,2),dtype=int)
        self.assertEqual(classify(source,candidate)[0],"improved")
        with patch("graph_bops.engine.verify",return_value="unknown"):
            self.assertEqual(classify(source,candidate)[0],"unknown")
        candidate[0,0] = -6
        self.assertEqual(classify(source,candidate)[0],"invalid")
        candidate[0,0] = 4
        self.assertEqual(classify(source,candidate)[0],"inequivalent")
        self.assertEqual(classify(source,tokens(source,2))[0],"non_improving")

    def test_update_checkpoint_sample_and_reject_unknown(self):
        pairs = make_dataset("train",8,932,3,16)
        source = pairs[0].source
        for mode in ("off","wire"):
            system=System.new(mode,8,4,3)
            cfg={"depth":16,"batch_size":4,"lr":.003,"updates":3}
            h=train(system,pairs,cfg,7)
            if mode=="wire":
                self.assertEqual(h[0]["graph_grad_norm"],0)
                self.assertGreater(h[1]["graph_grad_norm"],0)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/"model.npz"
                system.save(path)
                restored=System.load(path)
            a=optimize(system,source,16,3,2,81)
            b=optimize(restored,source,16,3,2,81)
            self.assertEqual([r["grid_zlib_b64"] for r in a.attempts],
                             [r["grid_zlib_b64"] for r in b.attempts])
            self.assertEqual(a.circuit,b.circuit)
            self.assertEqual(verify(source,b.circuit),"equivalent")
            with patch("graph_bops.engine.verify",return_value="unknown"):
                self.assertEqual(optimize(system,source,16,3,2,81).circuit,source)

    def test_graph_noop_across_bridge_trajectory(self):
        source=Circuit(8,(Gate("cx",(6,1),4),Gate("h",(7,),29)))
        off=System.new("off",8,6,54)
        on=System.new("wire",8,6,54)
        x1=embed(tokens(source,64))[None]
        ctx=on.encoder.forward([source],64)
        def trajectory(system,ctx):
            def predict(xt,t,sd):
                return system.model.forward(xt,x1,t,sd,ctx)
            return system.bridge.sample(x1,predict,4,np.random.default_rng(247))
        np.testing.assert_array_equal(trajectory(off,None),trajectory(on,ctx))
