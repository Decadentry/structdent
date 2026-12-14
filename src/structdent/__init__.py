"""structdent: structural versus voxelwise uncertainty for dental CBCT segmentation ensembles.

Research and education use only. Not a medical device.
"""

from structdent.metrics import dice, hd95, volume_ml
from structdent.regions import reference_slabs, structure_masks
from structdent.uncertainty import ensemble_report, voxelwise_stats

__all__ = [
    "dice",
    "hd95",
    "volume_ml",
    "reference_slabs",
    "structure_masks",
    "ensemble_report",
    "voxelwise_stats",
]
__version__ = "1.0.0"
