"""Two-process CPU smoke test; launch with torchrun --nproc_per_node=2."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
for p in [ROOT,ROOT/'thirdparty/openpi/src']:
    sys.path.insert(0,str(p))

import numpy as np
import torch
from openpi.training import data_loader as data
from training.epoch_sampling import EpochShardedSampler


def main():
    torch.distributed.init_process_group('gloo')
    rank=torch.distributed.get_rank();world=torch.distributed.get_world_size()
    assert world==2
    sampler=EpochShardedSampler(range(103),rank=rank,world_size=world,seed=42)
    loader=data.TorchDataLoader(np.arange(103),local_batch_size=8,sampler=sampler,
                               shuffle=False,num_batches=12,num_workers=0,seed=42,framework='pytorch')
    local=[int(x) for batch in loader for x in batch]
    gathered=[None]*world
    torch.distributed.all_gather_object(gathered,local)
    if rank==0:
        global_stream=[i for row in zip(*gathered) for i in row]
        first,second=global_stream[:96],global_stream[96:]
        for epoch,actual in enumerate([first,second]):
            expected=torch.randperm(103,generator=torch.Generator().manual_seed(42+epoch)).tolist()[:96]
            assert actual==expected and len(set(actual))==96
        assert first!=second
        result=dict(status='passed',backend='gloo',world_size=world,size=103,
                    global_batch=16,passes=2,samples_per_pass=96,
                    no_cross_rank_overlap=True,new_permutation_each_pass=True)
        output=ROOT/'outputs/epoch_sampling_1111/ddp_smoke.json'
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
    torch.distributed.destroy_process_group()


if __name__=='__main__':main()
