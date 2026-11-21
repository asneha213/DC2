"""Check EC masking and timing against the independent tracking evaluator."""
import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits
from two_module_network._support._evaluation import rollout_matched
from two_module_network._support._evaluation import rollout
from two_module_network._support.factorial.figure2c_e import restore
from two_module_network._support.factorial.figure2c_e import replay
from two_module_network._paths import ROOT

TRAINING = ROOT / "artifacts/two_module_factorial/training"


@pytest.mark.requires_files("artifacts/two_module_factorial/training", "results_decorrelated_three_training")
@pytest.mark.parametrize('condition',['prediction_ec','prediction_no_ec','reconstruction_ec','reconstruction_no_ec','raw'])
def test_activity_sampler_matches_tracking_evaluation(condition):
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        a,b,c,_=restore(condition,1,TRAINING)
        anchors=np.arange(40,48)
        data,metrics=rollout_matched(a,b,c,91000001,8,anchors)
        env=replay(a,b,c,condition,91000001,8)
        np.testing.assert_allclose(metrics['true_mae'],np.abs(env.x[:,1:]-env.target[:,1:]).mean(),rtol=0,atol=1e-12)
        rows=np.arange(8)
        for column,expected in [(0,env.x[rows,anchors]),(1,env.issued[rows,anchors]),(5,env.nominal[rows,anchors]),(8,env.x[rows,anchors-3]),(9,env.x[rows,anchors-5])]:
            np.testing.assert_array_equal(data['observed'][:,column],expected)
        if condition in ('prediction_ec','raw'):
            original,oldmetrics=rollout(a,b,c,91000001,8,anchors)
            assert metrics==oldmetrics
            for key in data: np.testing.assert_array_equal(data[key],original[key])
