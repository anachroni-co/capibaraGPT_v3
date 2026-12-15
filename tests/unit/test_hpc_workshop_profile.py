from dataclasses import replace
from unittest.mock import Mock
import pytest
from training.hpc.cluster_config import ClusterConfig
from training.hpc.providers.marenostrum5 import MareNostrumProvider,Allocation
from training.hpc.experiment_config import ExperimentConfig

def test_optional_reservation():
    p=ClusterConfig("project","acc","acc_training","/repo","/env/bin/python","/runs",1,5,80,480,20)
    cfg=ExperimentConfig(dataset_dir="/data",checkpoint_dir="/runs/exp/checkpoints")
    for reservation in (None,"WORKSHOP"):
        provider=MareNostrumProvider(replace(p,reservation=reservation),Mock(),Mock(),Mock())
        provider.slurm=Mock()
        provider._stage_and_submit("exp","/runs/exp",cfg,Allocation(1,5))
        args=provider.slurm.submit.call_args.args[0]
        if reservation:
            assert args[args.index("--reservation")+1]==reservation
        else:
            assert "--reservation" not in args
    with pytest.raises(ValueError):
        replace(p,reservation="invalid reservation")
