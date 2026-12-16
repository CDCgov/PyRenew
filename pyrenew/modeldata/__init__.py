"""Prepare dated observations and inspect prediction targets.

Carry the dates used during model execution into observation labels and prepared
latent coordinates, so users do not need to reconstruct dates from array positions.
Use the same calendar calculations for execution and labeling. Assign dates only
to outputs whose processes explicitly describe their time axes; custom temporal
outputs need those descriptions too.

``prepare_model_data()`` aligns observations to the fitting calendar and retains
coordinates for supported latent outputs. Use ``model.to_datatree(data)`` to
examine a fit and ``model.predict(data, rng_key=key, ...)`` to generate labeled
predictions. Both methods can select exported sites without changing sampling.
``ModelData.prepare_prediction()`` returns a ``PredictionData`` object for
inspecting targets or using prepared arguments with lower-level sampling methods.
"""

from pyrenew.modeldata.predict import PredictionData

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
    "PredictionData",
    "read_observations_from_file",
    "read_observations_from_frame",
    "prepare_model_data",
]
