"""Prepare dated observations and label predictions from builder-created models.

prepare_model_data() uses all supplied observation periods to infer the training
window, including rows with missing values. Select training data before preparation
and use ModelData.for_prediction() to extend predictions beyond that window.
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
