"""Frame-level domain sampling for the OpenPI PyTorch loader (including DDP)."""
from __future__ import annotations

import functools
import logging

import torch


class DomainWeightedSampler(torch.utils.data.Sampler):
    """Draw a shared replacement stream and shard its positions across ranks.

    Ratios hold in expectation, not exactly within each mini-batch. A fresh
    stream is generated on each loader pass, including OpenPI's internal repeats.
    """

    def __init__(self, domains, real_ratio, *, batch_size, rank=0, world_size=1, seed=0):
        domains = torch.as_tensor(domains).reshape(-1)
        if not 0 <= real_ratio <= 1:
            raise ValueError("real_ratio must be in [0, 1]")
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("invalid rank/world_size")
        if batch_size <= 0 or batch_size % world_size:
            raise ValueError("global batch size must be positive and divisible by world size")
        if not torch.all((domains == 0) | (domains == 1)):
            raise ValueError("policy.domain must contain only 0=ego and 1=real")
        counts = [(domains == domain).sum().item() for domain in (0, 1)]
        self.weights = torch.zeros(len(domains), dtype=torch.double)
        for domain, probability in enumerate((1 - real_ratio, real_ratio)):
            if probability and not counts[domain]:
                raise ValueError(f"requested sampling from absent domain {domain}")
            if counts[domain]:
                self.weights[domains == domain] = probability / counts[domain]
        self.total_size = len(domains) // batch_size * batch_size
        if not self.total_size:
            raise ValueError("dataset must contain at least one global batch")
        self.rank, self.world_size, self.seed = rank, world_size, seed
        self.epoch = 0
        logging.info(
            "Domain sampling: ego_frames=%d real_frames=%d natural_real=%.6f "
            "target_real=%.6f replacement=True seed=%d rank=%d/%d",
            *counts, counts[1] / len(domains), real_ratio, seed, rank, world_size,
        )

    def __len__(self):
        return self.total_size // self.world_size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        indices = torch.multinomial(self.weights, self.total_size, replacement=True, generator=generator)
        return iter(indices[self.rank::self.world_size].tolist())


def dataset_domains(dataset):
    """Read only the domain column, without decoding video or applying transforms."""
    while hasattr(dataset, "_dataset"):
        dataset = dataset._dataset
    if not hasattr(dataset, "hf_dataset"):
        raise ValueError("domain sampling requires a LeRobot dataset with hf_dataset")
    # Disable LeRobot's row transform so reading this column never decodes images.
    table = dataset.hf_dataset.with_format(None)
    domains = torch.as_tensor(table["policy.domain"]).reshape(-1)
    if len(domains) != len(dataset):
        raise ValueError("domain column does not match the training dataset indices")
    return domains


def install_domain_sampling(real_ratio: float, *, seed: int = 0):
    """Replace only the PyTorch factory; leave default/JAX/stats paths untouched."""
    from openpi.training import data_loader as data

    original = data.create_torch_data_loader
    if getattr(original, "_tate_domain_sampling", False):
        raise RuntimeError("domain sampling already installed")

    @functools.wraps(original)
    def create(data_config, model_config, action_horizon, batch_size, *, sharding=None,
               skip_norm_stats=False, shuffle=False, num_batches=None, num_workers=0,
               seed=seed, framework="jax"):
        if framework != "pytorch" or skip_norm_stats:
            return original(data_config, model_config, action_horizon, batch_size,
                            sharding=sharding, skip_norm_stats=skip_norm_stats, shuffle=shuffle,
                            num_batches=num_batches, num_workers=num_workers, seed=seed, framework=framework)
        dataset = data.create_torch_dataset(data_config, action_horizon, model_config)
        distributed = torch.distributed.is_initialized()
        world_size = torch.distributed.get_world_size() if distributed else 1
        rank = torch.distributed.get_rank() if distributed else 0
        sampler = DomainWeightedSampler(dataset_domains(dataset), real_ratio,
                                        batch_size=batch_size, rank=rank, world_size=world_size, seed=seed)
        dataset = data.transform_dataset(dataset, data_config, skip_norm_stats=False)
        loader = data.TorchDataLoader(dataset, local_batch_size=batch_size // world_size,
                                      sharding=None, shuffle=False, sampler=sampler,
                                      num_batches=num_batches, num_workers=num_workers,
                                      seed=seed, framework=framework)
        return data.DataLoaderImpl(data_config, loader)

    create._tate_domain_sampling = True
    data.create_torch_data_loader = create
