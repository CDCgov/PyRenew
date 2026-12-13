"""Prepare dated observations and label predictions from builder-created models.

See ``prepare_model_data()`` for training-window rules. Use
``ModelData.for_output()`` to prepare output dates, labels, and predictive arguments.
"""

from pyrenew.modeldata.output import ModelOutputData
from pyrenew.modeldata.prepare import ModelData, prepare_model_data
from pyrenew.modeldata.read import (
    read_observations_from_file,
    read_observations_from_frame,
)
from pyrenew.modeldata.types import ObservationData, SubpopulationData

__all__ = [
    "ObservationData",
    "SubpopulationData",
    "ModelData",
    "ModelOutputData",
    "read_observations_from_file",
    "read_observations_from_frame",
    "prepare_model_data",
]
