# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

from typing import Callable, Iterable, Optional

from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset


class TorchDataset:
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        num_workers: int,
        shuffle: bool,
        pin_memory: bool,
        drop_last: bool,
        collate_fn: Optional[Callable] = None,
        worker_init_fn: Optional[Callable] = None,
        enable_distributed_sampler=True,
        volume_aware_sampler=False,
        volume_max_slices=None,
        volume_allowed_axes=None,
        bg_ratio_limit=None,
        exclude_background=False,
        fg_forcing_ratio=None,
        enable_3axis_rule=True,
        rfs_enabled=False,
        rfs_mode="per_slice",
        rfs_t=0.01,
        rfs_use_modality_prefix=True,
        rfs_cache_path=None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.worker_init_fn = worker_init_fn
        assert not isinstance(self.dataset, IterableDataset), "Not supported yet"
        if volume_aware_sampler:
            from sam3.train.data.volume_sampler import VolumeAwareSampler
            self.sampler = VolumeAwareSampler(
                self.dataset,
                volume_max_slices=volume_max_slices,
                volume_allowed_axes=volume_allowed_axes,
                bg_ratio_limit=bg_ratio_limit,
                exclude_background=exclude_background,
                fg_forcing_ratio=fg_forcing_ratio,
                enable_3axis_rule=enable_3axis_rule,
                rfs_enabled=rfs_enabled,
                rfs_mode=rfs_mode,
                rfs_t=rfs_t,
                rfs_use_modality_prefix=rfs_use_modality_prefix,
                rfs_cache_path=rfs_cache_path,
                shuffle=self.shuffle,
            )
        elif enable_distributed_sampler:
            self.sampler = DistributedSampler(self.dataset, shuffle=self.shuffle)
        else:
            self.sampler = None

    def get_loader(self, epoch) -> Iterable:
        if self.sampler:
            self.sampler.set_epoch(epoch)
        if hasattr(self.dataset, "epoch"):
            self.dataset.epoch = epoch
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

        if self.sampler == None:
            loader = DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                drop_last=self.drop_last,
                collate_fn=self.collate_fn,
                worker_init_fn=self.worker_init_fn,
                shuffle=self.shuffle,
                persistent_workers=True if self.num_workers > 0 else False,
                prefetch_factor=2 if self.num_workers > 0 else None,
            )
        else:
            loader = DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                drop_last=self.drop_last,
                collate_fn=self.collate_fn,
                worker_init_fn=self.worker_init_fn,
                sampler=self.sampler,
                persistent_workers=True if self.num_workers > 0 else False,
                prefetch_factor=2 if self.num_workers > 0 else None,
            )
        return loader
