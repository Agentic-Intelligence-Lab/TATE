import unittest
import torch
from training.domain_sampling import DomainWeightedSampler


class DomainSamplingTest(unittest.TestCase):
    def test_ratio_and_repeat(self):
        domains = [0] * 90000 + [1] * 10000
        sampler = DomainWeightedSampler(domains, .5, batch_size=64, seed=7)
        first = list(sampler)
        self.assertAlmostEqual(sum(i >= 90000 for i in first) / len(first), .5, delta=.01)
        self.assertNotEqual(first, list(sampler))
        sampler.set_epoch(0)
        self.assertEqual(first, list(sampler))

    def test_ddp_is_sharded_global_stream(self):
        kwargs = dict(domains=[0] * 70 + [1] * 30, real_ratio=.7, batch_size=16, seed=9)
        single = list(DomainWeightedSampler(**kwargs))
        ranks = [list(DomainWeightedSampler(**kwargs, rank=r, world_size=4)) for r in range(4)]
        self.assertEqual(single, [v for batch in zip(*ranks) for v in batch])
        self.assertTrue(all(len(rank) == 24 for rank in ranks))

    def test_endpoints_and_invalid_inputs(self):
        for ratio in (0., 1.):
            sample = list(DomainWeightedSampler([0] * 50 + [1] * 50, ratio, batch_size=8))
            self.assertTrue(all((index >= 50) == bool(ratio) for index in sample))
        for domains, ratio, batch, world in [([0]*8, .5, 4, 1), ([2]*8, .5, 4, 1),
                                             ([0, 1], .5, 4, 1), ([0, 1]*4, .5, 3, 2),
                                             ([0, 1]*4, float('nan'), 4, 1)]:
            with self.assertRaises(ValueError):
                DomainWeightedSampler(domains, ratio, batch_size=batch, world_size=world)


if __name__ == '__main__':
    unittest.main()
