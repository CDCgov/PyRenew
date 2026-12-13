"""Prepare dated observations and label predictions from builder-created models.

Carry the dates used during model execution into observation labels and prepared
latent coordinates, so users do not need to reconstruct dates from array positions.
Use the same calendar calculations for execution and labeling. Assign dates only
to outputs whose processes explicitly describe their time axes; custom temporal
outputs need those descriptions too.

``prepare_model_data()`` aligns observations to the fitting calendar and retains
coordinates for supported latent outputs. ``ModelData.for_output()`` prepares
output dates, labels, and predictive arguments while preserving the fitting
calendar. ``ModelOutputData.to_frame()`` labels supplied observation predictions.
The latent coordinate records are preparation data for future result conversion;
they do not change sampling or the current table output.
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
