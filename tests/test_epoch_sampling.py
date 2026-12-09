import unittest
from unittest import mock

import numpy as np
import torch

from training.epoch_sampling import EpochShardedSampler, install_epoch_sampling


def stream(size, global_batch, world_size, passes=2, seed=42):
    samplers = [EpochShardedSampler(range(size), rank=r, world_size=world_size, seed=seed)
                for r in range(world_size)]
    local_batch = global_batch // world_size
    results = []
    for _ in range(passes):
        ranks = [list(s) for s in samplers]
        count = len(ranks[0]) // local_batch * local_batch
        results.append([i for row in zip(*(r[:count] for r in ranks)) for i in row])
    return results


class EpochSamplingTest(unittest.TestCase):
    def test_each_pass_changes_and_replays(self):
        a = stream(103, 16, 2)
        self.assertNotEqual(a[0], a[1])
        self.assertEqual(a, stream(103, 16, 2))
        self.assertNotEqual(a, stream(103, 16, 2, seed=43))

    def test_world_sizes_share_global_order_and_drop_only_tail(self):
        expected = stream(103, 16, 1)
        for world in [2, 4, 8]:
            self.assertEqual(expected, stream(103, 16, world))
        for epoch, indices in enumerate(expected):
            self.assertEqual(len(indices), 96)
            self.assertEqual(len(set(indices)), 96)
            permutation = torch.randperm(103, generator=torch.Generator().manual_seed(42+epoch)).tolist()
            self.assertEqual(indices, permutation[:96])

    def test_manual_epoch_reset(self):
        sampler = EpochShardedSampler(range(100), seed=4)
        first = list(sampler)
        self.assertNotEqual(first, list(sampler))
        sampler.set_epoch(0)
        self.assertEqual(first, list(sampler))
        with self.assertRaises(ValueError):
            sampler.set_epoch(-1)

    def test_real_openpi_infinite_repeat_updates_each_rank(self):
        from openpi.training import data_loader as data
        # Actual OpenPI infinite iterator, CPU only. No model/data/video fixture.
        rank_streams = []
        for rank in range(2):
            sampler = EpochShardedSampler(range(103), rank=rank, world_size=2, seed=42)
            loader = data.TorchDataLoader(np.arange(103), local_batch_size=8,
                                          sampler=sampler, shuffle=False, num_batches=12,
                                          num_workers=0, seed=42, framework='pytorch')
            batches = list(loader)
            self.assertEqual(len(batches), 12)
            rank_streams.append([int(x) for batch in batches for x in batch])
        global_indices = [i for pair in zip(*rank_streams) for i in pair]
        self.assertEqual(global_indices[:96], stream(103,16,1)[0])
        self.assertEqual(global_indices[96:], stream(103,16,1)[1])

    def test_factory_delegation_seed_and_ratio_separation(self):
        from openpi.training import data_loader as data
        original = mock.Mock(return_value='delegated')
        original._tate_epoch_sampling = False
        original._tate_domain_sampling = False
        with mock.patch.object(data, 'create_torch_data_loader', original):
            install_epoch_sampling(seed=7)
            factory = data.create_torch_data_loader
            for kwargs in [dict(framework='jax',shuffle=True),
                           dict(framework='pytorch',shuffle=False),
                           dict(framework='pytorch',shuffle=True,skip_norm_stats=True)]:
                self.assertEqual(factory(None,None,50,16,**kwargs), 'delegated')
            with mock.patch.object(data,'create_torch_dataset',return_value=np.arange(103)), \
                 mock.patch.object(data,'transform_dataset',side_effect=lambda x,*a,**k:x), \
                 mock.patch.object(torch.distributed,'is_initialized',return_value=False):
                wrapper = factory(None,None,50,16,framework='pytorch',shuffle=True,num_batches=12,seed=42)
                actual = [int(x) for batch in wrapper._data_loader for x in batch]
                self.assertEqual(actual, sum(stream(103,16,1), []))
                with self.assertRaises(ValueError):
                    factory(None,None,50,0,framework='pytorch',shuffle=True)
            with self.assertRaises(RuntimeError):
                install_epoch_sampling()
        domain_factory=mock.Mock();domain_factory._tate_domain_sampling=True
        domain_factory._tate_epoch_sampling=False
        with mock.patch.object(data,'create_torch_data_loader',domain_factory):
            with self.assertRaises(RuntimeError):install_epoch_sampling()


if __name__=='__main__':unittest.main()
