"""
Shared test helper classes and functions.

This module provides reusable classes and functions that are not pytest fixtures.
For pytest fixtures, see conftest.py.
"""

from typing import Literal

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from pyrenew.deterministic import DeterministicPMF, DeterministicVariable
from pyrenew.latent import AR1, BaseLatentInfectionProcess, DifferencedAR1, RandomWalk
from pyrenew.metaclass import RandomVariable
from pyrenew.model import PyrenewBuilder
from pyrenew.observation import (
    MeasurementNoise,
    MeasurementObservation,
    PoissonNoise,
    PopulationCounts,
    SubpopulationCounts,
)
from pyrenew.time import MMWR_WEEK


def fixed_ar1(autoreg, innovation_sd):
    """
    Construct an AR1 process with fixed parameters.

    Parameters
    ----------
    autoreg
        Deterministic autoregressive coefficient.
    innovation_sd
        Deterministic innovation standard deviation.

    Returns
    -------
    AR1
        Temporal process with deterministic autoregression and innovation scale.
    """
    return AR1(
        autoreg_rv=DeterministicVariable("autoreg", autoreg),
        innovation_sd_rv=DeterministicVariable("innovation_sd", innovation_sd),
    )


def fixed_ar1_state(autoreg, innovation_sd):
    """
    Construct a state-centered AR1 process with fixed parameters.

    Parameters
    ----------
    autoreg
        Deterministic autoregressive coefficient.
    innovation_sd
        Deterministic innovation standard deviation.

    Returns
    -------
    AR1
        State-centered AR1 process with deterministic hyperparameters.
    """
    return AR1(
        autoreg_rv=DeterministicVariable("autoreg", autoreg),
        innovation_sd_rv=DeterministicVariable("innovation_sd", innovation_sd),
        parameterization="state",
    )


def fixed_random_walk(innovation_sd):
    """
    Construct a RandomWalk with a fixed innovation scale.

    Parameters
    ----------
    innovation_sd
        Deterministic innovation standard deviation.

    Returns
    -------
    RandomWalk
        Temporal process with deterministic innovation standard deviation.
    """
    return RandomWalk(
        innovation_sd_rv=DeterministicVariable("innovation_sd", innovation_sd)
    )


def fixed_differenced_ar1(autoreg, innovation_sd):
    """
    Construct a DifferencedAR1 process with fixed parameters.

    Parameters
    ----------
    autoreg
        Deterministic autoregressive coefficient.
    innovation_sd
        Deterministic innovation standard deviation.

    Returns
    -------
    DifferencedAR1
        Temporal process with deterministic autoregression and innovation scale.
    """
    return DifferencedAR1(
        autoreg_rv=DeterministicVariable("autoreg", autoreg),
        innovation_sd_rv=DeterministicVariable("innovation_sd", innovation_sd),
    )


def fixed_differenced_ar1_state(autoreg, innovation_sd):
    """
    Construct a state-centered DifferencedAR1 process with fixed parameters.

    Parameters
    ----------
    autoreg
        Deterministic autoregressive coefficient.
    innovation_sd
        Deterministic innovation standard deviation.

    Returns
    -------
    DifferencedAR1
        State-centered DifferencedAR1 process with deterministic hyperparameters.
    """
    return DifferencedAR1(
        autoreg_rv=DeterministicVariable("autoreg", autoreg),
        innovation_sd_rv=DeterministicVariable("innovation_sd", innovation_sd),
        parameterization="state",
    )


class ConcreteMeasurementObservation(MeasurementObservation):
    """Concrete implementation of MeasurementObservation for testing."""

    def __init__(
        self,
        name: str,
        temporal_pmf_rv: RandomVariable,
        noise: MeasurementNoise,
        log10_scale: float = 9.0,
    ) -> None:
        """Initialize the concrete measurements for testing.

        Parameters
        ----------
        name
            Name of the observation process.
        temporal_pmf_rv
            Temporal distribution applied to infections.
        noise
            Measurement noise model.
        log10_scale
            Base-10 logarithm of the measurement scale.
        """
        super().__init__(name=name, temporal_pmf_rv=temporal_pmf_rv, noise=noise)
        self.log10_scale = log10_scale

    def validate(self) -> None:
        """Validate the temporal distribution and measurement noise."""
        self.noise.validate()
        pmf = self.temporal_pmf_rv()
        self._validate_pmf(pmf, "temporal_pmf_rv")

    def _predicted_obs(self, infections: ArrayLike) -> ArrayLike:
        """
        Simple predicted signal: log(convolution * scale).

        Returns
        -------
        jnp.ndarray
            Log-transformed predicted signal.
        """
        pmf = self.temporal_pmf_rv()

        if infections.ndim == 1:
            infections = infections[:, jnp.newaxis]

        def convolve_col(col: ArrayLike) -> ArrayLike:  # numpydoc ignore=GL08
            return self._convolve_delay_with_alignment(col, pmf)[0]

        predicted = jax.vmap(convolve_col, in_axes=1, out_axes=1)(infections)

        log_predicted = jnp.log(predicted + 1e-10) + self.log10_scale * jnp.log(10)

        return log_predicted


class StubMeasurementObservation(MeasurementObservation):
    """Minimal concrete MeasurementObservation whose predicted values are its infections."""

    def validate(self) -> None:
        """
        Validate parameters.

        Raises
        ------
        ValueError
            If PMF is invalid.
        """
        pmf = self.temporal_pmf_rv()
        self._validate_pmf(pmf, "temporal_pmf_rv")

    def _predicted_obs(self, infections: ArrayLike) -> ArrayLike:
        """
        Return infections unchanged (identity transform).

        Parameters
        ----------
        infections : ArrayLike
            Input infections.

        Returns
        -------
        ArrayLike
            Same as input.
        """
        return infections


def create_mock_infections(
    n_days: int,
    peak_day: int = 10,
    peak_value: float = 1000.0,
    shape: str = "spike",
) -> jnp.ndarray:
    """
    Create mock infection time series for testing.

    Parameters
    ----------
    n_days : int
        Number of days
    peak_day : int
        Day of peak infections
    peak_value : float
        Peak infection value
    shape : str
        Shape of the curve: "spike", "constant", or "decay"

    Returns
    -------
    jnp.ndarray
        Array of infections of shape (n_days,)
    """
    if shape == "spike":
        infections = jnp.zeros(n_days)
        infections = infections.at[peak_day].set(peak_value)
    elif shape == "constant":
        infections = jnp.ones(n_days) * peak_value
    elif shape == "decay":
        infections = peak_value * jnp.exp(-jnp.arange(n_days) / 20.0)
    else:
        raise ValueError(f"Unknown shape: {shape}")

    return infections


def latent_builder(
    latent_class: type[BaseLatentInfectionProcess], **processes: object
) -> PyrenewBuilder:
    """Configure a latent model with three initialization days and fixed initial values.

    Returns
    -------
    PyrenewBuilder
        Builder ready for observation processes.
    """
    builder = PyrenewBuilder()
    builder.configure_latent(
        latent_class,
        gen_int_rv=DeterministicPMF("generation_interval", jnp.array([0.2, 0.5, 0.3])),
        I0_rv=DeterministicVariable("initial_infections", 0.001),
        log_rt_time_0_rv=DeterministicVariable("initial_log_rt", 0.0),
        **processes,
    )
    return builder


def count_process(
    name: str,
    rate: RandomVariable,
    *,
    subpop: bool = False,
    aggregation: Literal["daily", "weekly"],
    irregular: bool = False,
    reporting: list[float] | None = None,
) -> PopulationCounts | SubpopulationCounts:
    """Create Poisson counts with no observation delay and an optional reporting delay.

    Returns
    -------
    PopulationCounts | SubpopulationCounts
        Count process on the requested daily or Sunday-start weekly calendar.
    """
    return (SubpopulationCounts if subpop else PopulationCounts)(
        name=name,
        ascertainment_rate_rv=rate,
        delay_distribution_rv=DeterministicPMF(f"{name}_delay", jnp.array([1.0])),
        noise=PoissonNoise(),
        aggregation=aggregation,
        start_dow=MMWR_WEEK,
        reporting_schedule="irregular" if irregular else "regular",
        right_truncation_rv=None
        if reporting is None
        else DeterministicPMF(f"{name}_reporting_delay", jnp.array(reporting)),
    )
