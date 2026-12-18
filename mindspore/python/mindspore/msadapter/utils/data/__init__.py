"""Public data loading and DataPipe interfaces.

The local DataLoader supports DataPipe inputs only with num_workers=0 and
world_size=1. Exporting these classes does not enable automatic sharding.
"""
from . import dataset
from .dataset import *
from .sampler import *
from .dataloader import *
from .dataloader import _DatasetKind
from .distributed import DistributedSampler
from .datapipes.datapipe import IterDataPipe, MapDataPipe

__all__ = ["IterDataPipe", "MapDataPipe"]
__all__.extend(dataset.__all__)
__all__.extend(sampler.__all__)
__all__.extend(dataloader.__all__)
