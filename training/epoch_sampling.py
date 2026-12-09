"""Seeded, non-replacement sampling for OpenPI's internally repeating loader."""
from __future__ import annotations

import functools
import logging

import torch


class EpochShardedSampler(torch.utils.data.distributed.DistributedSampler):
    """Advance on each DataLoader pass, including repeats inside OpenPI.

    Every rank must construct this sampler with the same seed and traverse it
    equally often. Evaluation must use its own sampler/loader.
    """

    def __init__(self, dataset, *, rank=0, world_size=1, seed=0):
        super().__init__(dataset, num_replicas=world_size, rank=rank,
                         shuffle=True, seed=seed, drop_last=True)
        self._next_epoch = 0

    def set_epoch(self, epoch):
        if epoch < 0:
            raise ValueError('epoch must be nonnegative')
        super().set_epoch(epoch)
        self._next_epoch = epoch

    def __iter__(self):
        super().set_epoch(self._next_epoch)
        self._next_epoch += 1
        logging.info('ARX frame shuffle: pass=%d seed=%d rank=%d/%d replacement=False',
                     self.epoch, self.seed, self.rank, self.num_replicas)
        return super().__iter__()


def install_epoch_sampling(*, seed=0):
    """Adapt only shuffled PyTorch loading; leave eval/JAX/stats unchanged."""
    from openpi.training import data_loader as data

    original = data.create_torch_data_loader
    if getattr(original, '_tate_epoch_sampling', False):
        raise RuntimeError('epoch sampling already installed')
    if getattr(original, '_tate_domain_sampling', False):
        raise RuntimeError('domain sampling already advances each pass; do not combine samplers')

    @functools.wraps(original)
    def create(data_config, model_config, action_horizon, batch_size, *, sharding=None,
               skip_norm_stats=False, shuffle=False, num_batches=None, num_workers=0,
               seed=seed, framework='jax'):
        if framework != 'pytorch' or skip_norm_stats or not shuffle:
            return original(data_config, model_config, action_horizon, batch_size,
                            sharding=sharding, skip_norm_stats=skip_norm_stats, shuffle=shuffle,
                            num_batches=num_batches, num_workers=num_workers, seed=seed, framework=framework)
        distributed = torch.distributed.is_initialized()
        world_size = torch.distributed.get_world_size() if distributed else 1
        rank = torch.distributed.get_rank() if distributed else 0
        if batch_size <= 0 or batch_size % world_size:
            raise ValueError('global batch size must be positive and divisible by world size')
        dataset = data.create_torch_dataset(data_config, action_horizon, model_config)
        if len(dataset) < batch_size:
            raise ValueError('dataset must contain at least one global batch')
        sampler = EpochShardedSampler(dataset, rank=rank, world_size=world_size, seed=seed)
        dataset = data.transform_dataset(dataset, data_config, skip_norm_stats=False)
        loader = data.TorchDataLoader(dataset, local_batch_size=batch_size // world_size,
                                     sharding=None, shuffle=False, sampler=sampler,
                                     num_batches=num_batches, num_workers=num_workers,
                                     seed=seed, framework=framework)
        return data.DataLoaderImpl(data_config, loader)

    create._tate_epoch_sampling = True
    data.create_torch_data_loader = create
