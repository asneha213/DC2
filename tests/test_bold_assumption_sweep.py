import numpy as np
from four_module_network._support import _bold as bold
from four_module_network._support.bold_assumption_sweep import prepare
from four_module_network._support.bold_assumption_sweep import innovations


def test_reference_and_matched_noise():
    rng=np.random.default_rng(18)
    data={s:(rng.normal(size=(6,160,5)),rng.normal(size=(6,160,8))) for s in ['train','test']}
    noise={s:innovations(6,bold.stream_seed(18,11 if s=='train' else 12)) for s in data}
    reference,_=bold.prepare(data,network_seed=18)
    z=prepare(data,.25,.5,noise)
    for s in data:
        for a,b in zip(z[s],reference[s]):np.testing.assert_allclose(a,b,atol=1e-12)
    for dt,n in [(.1,16),(.25,40),(.5,80)]:
        a,b,c=[prepare(data,dt,sd,noise) for sd in [0,.5,1]]
        for s in data:
            assert a[s][1].shape==(6,n,8)
            np.testing.assert_allclose(c[s][1]-a[s][1],2*(b[s][1]-a[s][1]),atol=1e-12)
