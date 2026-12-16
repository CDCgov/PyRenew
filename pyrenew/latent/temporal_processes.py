# numpydoc ignore=GL08
"""
Temporal processes for latent infection models.

Provides time-series processes for modeling Rt dynamics and subpopulation
deviations in hierarchical infection models. All processes return 2D arrays
of shape (n_timepoints, n_processes) through a unified ``TemporalProcess``
protocol.

**Relationship to pyrenew.process:**

This module provides **high-level, domain-specific wrappers** around the
low-level building blocks in [pyrenew.process][]. The key differences:

| Aspect | ``pyrenew.process`` | ``pyrenew.latent.temporal_processes`` |
| --- | --- | --- |
| Abstraction level | Low-level composable primitives | High-level domain-specific API |
| Interface | Varied signatures per class | Unified ``TemporalProcess`` protocol |
| Target use | General time-series modeling | Rt dynamics, hierarchical infections |
| Vectorization | Caller manages array shapes | Automatic via ``n_processes`` parameter |
| Validation | Minimal constraints | Validates positive innovation_sd |

``AR1``, ``DifferencedAR1``, and ``RandomWalk`` expose a common public
interface for two equivalent parameterizations. The ``"innovation"``
parameterization is non-centered: it samples independent ``Normal(0, 1)``
variables for innovations and random starting values, then transforms them
using the process parameters to construct the trajectory. The ``"state"``
parameterization is centered: it samples each state conditionally on the
preceding state. Both parameterizations define the same statistical model
and support replaying fitted trajectories and extending them for forecasts.

All three processes use a supplied ``initial_value`` as their exact first
state. With ``initial_value=None``, ``AR1`` samples its first state from
``Normal(0, innovation_sd / sqrt(1 - autoreg**2))``; ``DifferencedAR1`` and
``RandomWalk`` start at zero. These choices apply to both parameterizations.

**When to use which:**

- Use ``pyrenew.process`` classes (``ARProcess``, ``DifferencedProcess``,
  ``RandomWalk``) when building novel statistical models or when you need
  fine-grained control over array shapes and numpyro sampling semantics.

- Use this module's classes (``AR1``, ``DifferencedAR1``, ``RandomWalk``)
  when modeling Rt trajectories in hierarchical infection models. These
  provide a consistent interface, automatic vectorization, and validation
  of statically known innovation scales.

**Temporal processes provided:**

- ``AR1``: Autoregressive process with reversion toward zero and finite
  long-run variance when ``abs(autoreg) < 1``. Wraps [pyrenew.process.ARProcess][].
- ``DifferencedAR1``: AR(1) on first differences. Allows persistent trends
  while stabilizing the growth rate. Wraps [pyrenew.process.DifferencedProcess][].
- ``RandomWalk``: No mean reversion. Rt can drift without bound.
  Wraps [pyrenew.process.RandomWalk][].
- ``StepwiseTemporalProcess``: Wrapper that parameterizes any inner
  ``TemporalProcess`` at a coarser model-index cadence and broadcasts to the
  per-timepoint scale by repetition.
- ``WeeklyTemporalProcess``: Wrapper that parameterizes any inner
  ``TemporalProcess`` at a calendar-week cadence and broadcasts to the
  per-timepoint scale by repetition.

All implementations satisfy the ``TemporalProcess`` protocol and can be
used interchangeably in hierarchical infection models.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from typing import Literal, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jax.typing import ArrayLike
from numpyro.contrib.control_flow import scan
from numpyro.distributions.transforms import ZeroSumTransform
from numpyro.infer.reparam import LocScaleReparam

from pyrenew.deterministic import DeterministicVariable
from pyrenew.metaclass import RandomVariable
from pyrenew.process import ARProcess, DifferencedProcess
from pyrenew.process.randomwalk import RandomWalk as ProcessRandomWalk
from pyrenew.randomvariable import DistributionalVariable
from pyrenew.time import (
    _temporal_period_calendar,
    _weekly_leading_days,
    validate_dow,
    weekly_to_daily,
)

Parameterization = Literal["innovation", "state"]
_VALID_PARAMETERIZATIONS: tuple[str, ...] = ("innovation", "state")


@dataclass(frozen=True)
class _TemporalOutput:
    """Time range and population dimension of an existing latent output.

    Attributes
    ----------
    site
        Recorded NumPyro site name, including any scope prefix.
    time_range
        Full infection history, initialization days, or Rt dates after initialization.
    population_dimension
        Trailing population dimension, or None for a one-dimensional trajectory.
    period_size
        Number of days per period, or None for daily values.
    leading_days
        Number of days in the first period before the selected time range starts.
    description
        Quantity, units, and centering of the recorded values.
    """

    site: str
    time_range: Literal["history", "initialization", "rt_dates"] | None
    population_dimension: Literal["single_process", "subpopulation"] | None
    period_size: int | None = None
    leading_days: int = 0
    description: str = ""


@runtime_checkable
class TemporalProcess(Protocol):
    """
    Protocol for temporal processes generating time-varying parameters.

    Used for jurisdiction-level Rt dynamics, subpopulation deviations, or
    allocation trajectories. All processes return 2D arrays of shape
    (n_timepoints, n_processes) for consistent handling.

    Attributes
    ----------
    step_size : int
        Number of consecutive timepoints that share the same sampled value.
        Defaults to ``1`` for the standard processes (one independent sample
        per timepoint). Wrapper processes like ``StepwiseTemporalProcess`` and
        ``WeeklyTemporalProcess`` expose a larger value so that model builders
        can inspect $\\mathcal{R}(t)$ parametrization cadence.
    """

    step_size: int

    def sample(
        self,
        n_timepoints: int,
        initial_value: float | ArrayLike | None = None,
        n_processes: int = 1,
        name_prefix: str = "temporal",
        *,
        first_day_dow: int | None = None,
    ) -> ArrayLike:
        """
        Sample temporal trajectory or trajectories.

        Parameters
        ----------
        n_timepoints
            Number of time points to generate
        initial_value
            Exact first state for each process when supplied.
            Scalar values are broadcast to all processes; arrays must have
            shape ``(n_processes,)``. Defaults to ``None``: ``AR1`` samples a
            zero-mean stationary initial state, while ``DifferencedAR1`` and
            ``RandomWalk`` start at zero.
        n_processes
            Number of parallel processes.
        name_prefix
            Prefix for numpyro sample site names to avoid collisions
        first_day_dow
            Day of week for element 0 of the requested trajectory
            (0=Monday, ..., 6=Sunday). Standard temporal processes ignore
            this value; calendar-aligned wrappers may use it.

        Returns
        -------
        ArrayLike
            Trajectories of shape (n_timepoints, n_processes)
        """
        ...


def _validate_deterministic_innovation_sd(innovation_sd_rv: RandomVariable) -> None:
    """
    Validate statically-known innovation scales.

    Stochastic RandomVariables should encode positivity through their prior
    support. DeterministicVariable values are known at construction time, so
    reject invalid scales before they reach NumPyro distributions.
    """
    if not isinstance(innovation_sd_rv, DeterministicVariable):
        return

    innovation_sd = jnp.asarray(innovation_sd_rv.value)
    if bool(jnp.any(innovation_sd <= 0)):
        raise ValueError(
            "innovation_sd_rv must return positive values; "
            f"got {innovation_sd_rv.value}"
        )


def _validate_parameterization(parameterization: str) -> None:
    """
    Reject unknown parameterization strings before reaching sample().

    Accepts only ``"innovation"`` (sample standardized increments and
    reconstruct the path) or ``"state"`` (sample the state path directly).
    """
    if parameterization not in _VALID_PARAMETERIZATIONS:
        raise ValueError(
            "parameterization must be one of "
            f"{_VALID_PARAMETERIZATIONS}; got {parameterization!r}"
        )


def _prepare_initial_value(
    initial_value: float | ArrayLike | None,
    n_processes: int,
) -> jax.Array:
    """
    Resolve a per-process initial value to a 1D array of length n_processes.

    Substitutes zeros for ``None`` and broadcasts all inputs to
    ``(n_processes,)``.

    Returns
    -------
    ArrayLike
        Per-process initial values of shape ``(n_processes,)``.
    """
    if initial_value is None:
        initial_value = 0.0
    return jnp.broadcast_to(jnp.asarray(initial_value), (n_processes,))


class AR1(TemporalProcess):
    """
    AR(1) process.

    Each value depends on the previous value plus noise, with reversion
    toward zero. When used for $\\log\\mathcal{R}(t)$, this corresponds to reversion toward
    $\\mathcal{R}(t) = 1$. For ``abs(autoreg) < 1``, the long-run variance is finite, but
    individual trajectories have no hard bounds. A supplied ``initial_value``
    is the exact first state. If omitted or ``None``, the first state is
    sampled from the zero-mean stationary distribution.

    The ``parameterization`` argument selects between a non-centered
    ``"innovation"`` parameterization, which samples independent standard
    normals for innovations and any sampled initial state, and a centered
    ``"state"`` parameterization, which samples
    each state conditionally on the preceding state. Both produce the same
    prior distribution over the state path but can have different posterior
    sampling geometry.

    With a supplied initial value, both parameterizations start at
    ``x[0] = initial_value`` without another initial draw. Otherwise, with
    ``stationary_sd = innovation_sd / sqrt(1 - autoreg**2)``, the innovation
    parameterization starts at ``x[0] = stationary_sd * z0``. It continues with
    ``x[t] = autoreg * x[t - 1] + innovation_sd * z[t]``. Each ``z`` is an
    independent ``Normal(0, 1)`` draw. ``innovation_sd`` scales the resulting
    innovations.

    Parameters
    ----------
    autoreg_rv
        RandomVariable that returns the autoregressive coefficient. For
        stationarity, |autoreg| < 1, but this is not enforced (use priors
        to constrain if needed).
    innovation_sd_rv
        RandomVariable that returns the standard deviation of noise at each
        time step. Larger values produce more volatile trajectories; smaller
        values produce smoother ones.
    parameterization
        Which latent object to sample: ``"innovation"`` (default) or
        ``"state"``.
    """

    step_size: int = 1

    def __init__(
        self,
        autoreg_rv: RandomVariable,
        innovation_sd_rv: RandomVariable,
        parameterization: Parameterization = "innovation",
    ) -> None:
        """
        Initialize AR(1) process.

        Parameters
        ----------
        autoreg_rv
            RandomVariable that returns the autoregressive coefficient. For
            stationarity, |autoreg| < 1, but this is not enforced (use priors
            to constrain if needed).
        innovation_sd_rv
            RandomVariable that returns the standard deviation of innovations.
        parameterization
            ``"innovation"`` (default) or ``"state"``. See class docstring.

        Raises
        ------
        TypeError
            If autoreg_rv or innovation_sd_rv are not RandomVariable instances
        ValueError
            If innovation_sd_rv is a DeterministicVariable with any value <= 0,
            or if parameterization is not a recognized string
        """
        if not isinstance(autoreg_rv, RandomVariable):
            raise TypeError("autoreg_rv must be a RandomVariable")
        if not isinstance(innovation_sd_rv, RandomVariable):
            raise TypeError("innovation_sd_rv must be a RandomVariable")
        _validate_deterministic_innovation_sd(innovation_sd_rv)
        _validate_parameterization(parameterization)
        self.autoreg_rv = autoreg_rv
        self.innovation_sd_rv = innovation_sd_rv
        self.parameterization = parameterization
        self.ar_process = ARProcess(name="ar1")

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"AR1(autoreg_rv={self.autoreg_rv}, "
            f"innovation_sd_rv={self.innovation_sd_rv}, "
            f"parameterization={self.parameterization!r})"
        )

    def sample(
        self,
        n_timepoints: int,
        initial_value: float | ArrayLike | None = None,
        n_processes: int = 1,
        name_prefix: str = "ar1",
        *,
        first_day_dow: int | None = None,
    ) -> ArrayLike:
        """
        Sample AR(1) trajectory or trajectories.

        Parameters
        ----------
        n_timepoints
            Number of time points to generate
        initial_value
            Exact first state, with no additional initial draw when supplied.
            Scalar values are broadcast to all processes; arrays must have
            shape ``(n_processes,)``. Defaults to ``None``, which samples the
            first state from
            ``Normal(0, innovation_sd / sqrt(1 - autoreg**2))`` and requires
            ``abs(autoreg) < 1``. Applies to both parameterizations.
        n_processes
            Number of parallel processes.
        name_prefix
            Prefix for numpyro sample sites
        first_day_dow
            Unused. See [pyrenew.latent.TemporalProcess][].

        Returns
        -------
        ArrayLike
            Trajectories of shape (n_timepoints, n_processes)
        """
        autoreg = jnp.asarray(self.autoreg_rv())
        innovation_sd = jnp.asarray(self.innovation_sd_rv())
        autoreg_broadcast = jnp.broadcast_to(autoreg, (n_processes,))

        if initial_value is None:
            stationary_sd = innovation_sd / jnp.sqrt(1 - autoreg**2)
            init_name = f"{name_prefix}_init"
            reparam_config = (
                {init_name: LocScaleReparam(0)}
                if self.parameterization == "innovation"
                else {}
            )
            with (
                numpyro.handlers.reparam(config=reparam_config),
                numpyro.plate(f"{name_prefix}_init_plate", n_processes),
            ):
                init_states = numpyro.sample(
                    init_name,
                    dist.Normal(0, stationary_sd),
                )
        else:
            init_states = _prepare_initial_value(initial_value, n_processes)
            init_states = init_states.astype(
                jnp.result_type(init_states, autoreg, innovation_sd, float)
            )

        if self.parameterization == "innovation":
            return self.ar_process(
                n=n_timepoints,
                init_vals=init_states[jnp.newaxis, :],
                autoreg=autoreg_broadcast[jnp.newaxis, :],
                noise_sd=innovation_sd,
                noise_name=f"{name_prefix}_noise",
            )

        if n_timepoints == 1:
            return init_states[jnp.newaxis, :]

        def transition(
            previous_state: jax.Array, unused: None
        ) -> tuple[jax.Array, jax.Array]:
            """
            Sample the next AR(1) state.

            Returns
            -------
            tuple[jax.Array, jax.Array]
                The next carry and recorded state.
            """
            transition_mean = autoreg_broadcast * previous_state
            next_state = numpyro.sample(
                f"{name_prefix}_state",
                dist.Normal(transition_mean, innovation_sd),
            )
            return next_state, next_state

        _, post_init = scan(
            transition,
            init_states,
            xs=None,
            length=n_timepoints - 1,
        )
        return jnp.concatenate([init_states[jnp.newaxis, :], post_init], axis=0)


class DifferencedAR1(TemporalProcess):
    """
    AR(1) process on first differences.

    Each *change* in value depends on the previous change plus noise, with
    the rate of change reverting toward zero. When used for $\\log(\\mathcal{R}(t))$, this
    allows persistent upward or downward trends in $\\mathcal{R}(t)$.

    The ``parameterization`` argument selects between a non-centered
    ``"innovation"`` parameterization, which samples independent standardized
    innovations and a standardized initial rate of change, and a centered
    ``"state"`` parameterization, which samples states conditionally on their
    predecessors. Both produce the same prior over the state path but can
    have different posterior sampling geometry.

    The first state is deterministic: ``x[0] = initial_value``. With
    ``stationary_sd = innovation_sd / sqrt(1 - autoreg**2)``, the innovation
    parameterization draws ``rate = stationary_sd * z0`` and sets
    ``x[1] = x[0] + rate``. Each subsequent step updates
    ``rate = autoreg * rate + innovation_sd * z[t]`` and
    ``x[t] = x[t - 1] + rate``. Each ``z`` is an independent ``Normal(0, 1)``
    draw; ``innovation_sd`` scales shocks to the rate of change.

    In the state parameterization ``x[1]`` is drawn from a Normal distribution with mean ``x[0]`` and s.d. ``stationary_sd``. Later states `x[t]`, `t>1` are drawn from a Normal distribution with mean ``x[t - 1] + autoreg * (x[t - 1] - x[t - 2])`` and s.d. ``innovation_sd``.

    Parameters
    ----------
    autoreg_rv
        RandomVariable that returns the autoregressive coefficient for
        differences. For stationary differences, |autoreg| < 1, but this is not
        enforced (use priors to constrain if needed).
    innovation_sd_rv
        RandomVariable that returns the standard deviation of noise added to
        changes. Larger values produce more erratic growth rates; smaller
        values produce smoother trends.
    parameterization
        Which latent object to sample: ``"innovation"`` (default) or
        ``"state"``.
    """

    step_size: int = 1

    def __init__(
        self,
        autoreg_rv: RandomVariable,
        innovation_sd_rv: RandomVariable,
        parameterization: Parameterization = "innovation",
    ) -> None:
        """
        Initialize differenced AR(1) process.

        Parameters
        ----------
        autoreg_rv
            RandomVariable that returns the autoregressive coefficient for
            differences. For stationary differences, |autoreg| < 1, but this is not
            enforced (use priors to constrain if needed).
        innovation_sd_rv
            RandomVariable that returns the standard deviation of innovations.
        parameterization
            ``"innovation"`` (default) or ``"state"``. See class docstring.

        Raises
        ------
        TypeError
            If autoreg_rv or innovation_sd_rv are not RandomVariable instances
        ValueError
            If innovation_sd_rv is a DeterministicVariable with any value <= 0,
            or if parameterization is not a recognized string
        """
        if not isinstance(autoreg_rv, RandomVariable):
            raise TypeError("autoreg_rv must be a RandomVariable")
        if not isinstance(innovation_sd_rv, RandomVariable):
            raise TypeError("innovation_sd_rv must be a RandomVariable")
        _validate_deterministic_innovation_sd(innovation_sd_rv)
        _validate_parameterization(parameterization)
        self.autoreg_rv = autoreg_rv
        self.innovation_sd_rv = innovation_sd_rv
        self.parameterization = parameterization
        self.process = DifferencedProcess(
            name="diff_ar1",
            fundamental_process=ARProcess(name="diff_ar1_fundamental"),
            differencing_order=1,
        )

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"DifferencedAR1(autoreg_rv={self.autoreg_rv}, "
            f"innovation_sd_rv={self.innovation_sd_rv}, "
            f"parameterization={self.parameterization!r})"
        )

    def sample(
        self,
        n_timepoints: int,
        initial_value: float | ArrayLike | None = None,
        n_processes: int = 1,
        name_prefix: str = "diff_ar1",
        *,
        first_day_dow: int | None = None,
    ) -> ArrayLike:
        """
        Sample differenced AR(1) trajectory or trajectories.

        Parameters
        ----------
        n_timepoints
            Number of time points to generate
        initial_value
            Deterministic first state of the trajectory. Scalar values are
            broadcast to all processes; arrays must have shape
            ``(n_processes,)``. Defaults to 0.0.
        n_processes
            Number of parallel processes.
        name_prefix
            Prefix for numpyro sample sites
        first_day_dow
            Unused. See [pyrenew.latent.TemporalProcess][].

        Returns
        -------
        ArrayLike
            Trajectories of shape (n_timepoints, n_processes)
        """
        initial_value = _prepare_initial_value(initial_value, n_processes)

        autoreg = jnp.asarray(self.autoreg_rv())
        innovation_sd = jnp.asarray(self.innovation_sd_rv())
        autoreg_broadcast = jnp.broadcast_to(autoreg, (n_processes,))

        stationary_sd = innovation_sd / jnp.sqrt(1 - autoreg**2)
        init_name = f"{name_prefix}_init_rate"
        reparam_config = (
            {init_name: LocScaleReparam(0)}
            if self.parameterization == "innovation"
            else {}
        )
        with (
            numpyro.handlers.reparam(config=reparam_config),
            numpyro.plate(f"{name_prefix}_init_rate_plate", n_processes),
        ):
            init_rates = numpyro.sample(
                init_name,
                dist.Normal(0, stationary_sd),
            )

        if n_timepoints == 1:
            return initial_value[jnp.newaxis, :]

        x1 = initial_value + init_rates

        if n_timepoints == 2:
            return jnp.stack([initial_value, x1], axis=0)

        if self.parameterization == "innovation":
            return self.process(
                n=n_timepoints,
                init_vals=initial_value[jnp.newaxis, :],
                autoreg=autoreg_broadcast[jnp.newaxis, :],
                noise_sd=innovation_sd,
                fundamental_process_init_vals=init_rates[jnp.newaxis, :],
                noise_name=f"{name_prefix}_noise",
            )

        def transition(
            carry: tuple[jax.Array, jax.Array], unused: None
        ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            """
            Sample the next differenced AR(1) state.

            Returns
            -------
            tuple[tuple[jax.Array, jax.Array], jax.Array]
                The updated two-state carry and recorded state.
            """
            state_before_previous, previous_state = carry
            previous_difference = previous_state - state_before_previous
            transition_mean = previous_state + autoreg_broadcast * previous_difference
            next_state = numpyro.sample(
                f"{name_prefix}_state",
                dist.Normal(transition_mean, innovation_sd),
            )
            return (previous_state, next_state), next_state

        _, post_init = scan(
            transition,
            (initial_value, x1),
            xs=None,
            length=n_timepoints - 2,
        )
        return jnp.concatenate(
            [initial_value[jnp.newaxis, :], x1[jnp.newaxis, :], post_init],
            axis=0,
        )


class RandomWalk(TemporalProcess):
    """
    Random walk process for log(Rt).

    Each value equals the previous value plus noise, with no reversion
    toward a mean. Allows Rt to drift without bound — suitable when you
    have no prior expectation that Rt will return to a baseline.

    The ``parameterization`` argument selects between a non-centered
    ``"innovation"`` parameterization, which samples independent standardized
    innovations, and a centered ``"state"`` parameterization, which samples
    each state conditionally on the preceding state. The initial state
    ``x[0] = initial_value`` is deterministic. Both parameterizations produce
    the same prior over the state path but can have different posterior
    sampling geometry.

    The innovation parameterization draws independent ``z[t] ~ Normal(0, 1)``
    and constructs ``x[t] = x[t - 1] + innovation_sd * z[t]`` for ``t >= 1``.
    Thus ``innovation_sd`` is the standard deviation of the steps, while the
    sampled standardized values `z[t]` always have standard deviation one.

    Parameters
    ----------
    innovation_sd_rv
        RandomVariable that returns the standard deviation of noise at each
        time step. Larger values produce faster drift; smaller values produce
        more gradual changes.
    parameterization
        Which latent object to sample: ``"innovation"`` (default) or
        ``"state"``.

    Notes
    -----
    Unlike AR(1), variance grows over time — the process can wander arbitrarily
    far from its starting point. For long time horizons, consider AR(1) if you
    want finite long-run variance on the log scale.
    """

    step_size: int = 1

    def __init__(
        self,
        innovation_sd_rv: RandomVariable,
        parameterization: Parameterization = "innovation",
    ) -> None:
        """
        Initialize random walk process.

        Parameters
        ----------
        innovation_sd_rv
            RandomVariable that returns the standard deviation of innovations.
        parameterization
            ``"innovation"`` (default) or ``"state"``. See class docstring.

        Raises
        ------
        TypeError
            If innovation_sd_rv is not a RandomVariable instance
        ValueError
            If innovation_sd_rv is a DeterministicVariable with any value <= 0,
            or if parameterization is not a recognized string
        """
        if not isinstance(innovation_sd_rv, RandomVariable):
            raise TypeError("innovation_sd_rv must be a RandomVariable")
        _validate_deterministic_innovation_sd(innovation_sd_rv)
        _validate_parameterization(parameterization)
        self.innovation_sd_rv = innovation_sd_rv
        self.parameterization = parameterization

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"RandomWalk(innovation_sd_rv={self.innovation_sd_rv}, "
            f"parameterization={self.parameterization!r})"
        )

    def sample(
        self,
        n_timepoints: int,
        initial_value: float | ArrayLike | None = None,
        n_processes: int = 1,
        name_prefix: str = "rw",
        *,
        first_day_dow: int | None = None,
    ) -> ArrayLike:
        """
        Sample random walk trajectory or trajectories.

        Parameters
        ----------
        n_timepoints
            Number of time points to generate
        initial_value
            Deterministic first state of the trajectory. Scalar values are
            broadcast to all processes; arrays must have shape
            ``(n_processes,)``. Defaults to 0.0.
        n_processes
            Number of parallel processes.
        name_prefix
            Prefix for numpyro sample sites
        first_day_dow
            Unused. See [pyrenew.latent.TemporalProcess][].

        Returns
        -------
        ArrayLike
            Trajectories of shape (n_timepoints, n_processes)
        """
        initial_value = _prepare_initial_value(initial_value, n_processes)

        innovation_sd = jnp.asarray(self.innovation_sd_rv())

        if n_timepoints == 1:
            return initial_value[jnp.newaxis, :]

        if self.parameterization == "innovation":
            rw = ProcessRandomWalk(
                name=f"{name_prefix}_random_walk",
                step_rv=DistributionalVariable(
                    name=f"{name_prefix}_step",
                    distribution=dist.Normal(
                        jnp.zeros(n_processes),
                        innovation_sd,
                    ),
                    reparam=LocScaleReparam(0),
                ),
            )

            return rw.sample(
                init_vals=initial_value[jnp.newaxis, :],
                n=n_timepoints,
            )

        def transition(
            previous_state: jax.Array, unused: None
        ) -> tuple[jax.Array, jax.Array]:
            """
            Sample the next random-walk state.

            Returns
            -------
            tuple[jax.Array, jax.Array]
                The next carry and recorded state.
            """
            next_state = numpyro.sample(
                f"{name_prefix}_state",
                dist.Normal(previous_state, innovation_sd),
            )
            return next_state, next_state

        _, post_init = scan(
            transition,
            initial_value,
            xs=None,
            length=n_timepoints - 1,
        )
        return jnp.concatenate([initial_value[jnp.newaxis, :], post_init], axis=0)


class StepwiseTemporalProcess(TemporalProcess):
    """
    Parameterize an inner temporal process at a coarser cadence and
    broadcast to the per-timepoint scale by model-index repetition.

    Each ``step_size`` consecutive output timepoints share a single sampled
    value from the inner process. Use when a parameter should be estimated at
    a coarser cadence while downstream model components still need one value
    per evaluation timepoint. Blocks always start at output index 0.

    Parameters
    ----------
    inner
        Inner ``TemporalProcess`` that generates the coarse-scale
        trajectory. Must satisfy the ``TemporalProcess`` protocol.
    step_size
        Number of per-timepoint units that share each inner sample.
        Must be a positive integer.

    Raises
    ------
    ValueError
        If ``step_size`` is not a positive integer.
    """

    def __init__(
        self,
        inner: TemporalProcess,
        step_size: int,
    ) -> None:
        """
        Initialize stepwise temporal process.

        Parameters
        ----------
        inner
            Inner ``TemporalProcess`` that generates the coarse trajectory.
        step_size
            Number of per-timepoint units that share each inner sample.

        Raises
        ------
        ValueError
            If ``step_size`` is not a positive integer.
        """
        if not isinstance(step_size, int) or step_size < 1:
            raise ValueError(f"step_size must be a positive integer, got {step_size!r}")
        self.inner = inner
        self.step_size = step_size

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"StepwiseTemporalProcess(inner={self.inner!r}, step_size={self.step_size})"
        )

    def _resolve_n_coarse(self, n_timepoints: int) -> int:
        """
        Return the number of inner-process samples needed.

        Returns
        -------
        int
            Number of coarse samples required to cover ``n_timepoints`` under
            model-index-aligned repetition.
        """
        return _temporal_period_calendar(n_timepoints, period_size=self.step_size)[1]

    def sample(
        self,
        n_timepoints: int,
        initial_value: float | ArrayLike | None = None,
        n_processes: int = 1,
        name_prefix: str = "stepwise",
        *,
        first_day_dow: int | None = None,
    ) -> ArrayLike:
        """
        Sample coarse trajectory from inner process and broadcast.

        Computes the number of coarse time steps needed for the requested
        length, samples the inner process at that cadence, then broadcasts each
        coarse value to the per-timepoint axis and trims to ``n_timepoints``.
        The returned value always has one row per evaluation timepoint,
        regardless of the inner parameter cadence. The coarse
        trajectory is recorded as a NumPyro deterministic site named
        ``"{name_prefix}_coarse"``.

        Parameters
        ----------
        n_timepoints
            Number of per-timepoint outputs to produce.
        initial_value
            Initial value(s) forwarded to the inner process. Defaults to
            ``None``, preserving the inner process's initialization behavior.
        n_processes
            Number of parallel processes.
        name_prefix
            Prefix for numpyro sample sites; forwarded to the inner process.
        first_day_dow
            Ignored. Accepted for compatibility with the
            ``TemporalProcess`` protocol.

        Returns
        -------
        ArrayLike
            Trajectories of shape ``(n_timepoints, n_processes)``, constant
            within each block of ``step_size`` consecutive rows.
        """
        n_steps = self._resolve_n_coarse(n_timepoints)
        coarse = self.inner.sample(
            n_timepoints=n_steps,
            initial_value=initial_value,
            n_processes=n_processes,
            name_prefix=name_prefix,
        )
        numpyro.deterministic(f"{name_prefix}_coarse", coarse)
        return jnp.repeat(coarse, repeats=self.step_size, axis=0)[:n_timepoints]


class WeeklyTemporalProcess(TemporalProcess):
    """
    Parameterize an inner temporal process at a calendar-week cadence.

    Each output timepoint in the same calendar week shares a single sampled
    value from the inner process. Use when a parameter should be estimated once
    per week while downstream model components still need one value per
    evaluation timepoint. For example, a weekly-parameterized $\\mathcal{R}(t)$ process can
    return daily $\\mathcal{R}(t)$ values for a daily deterministic renewal equation.

    Parameters
    ----------
    inner
        Inner ``TemporalProcess`` that generates the weekly trajectory.
        Must satisfy the ``TemporalProcess`` protocol.
    start_dow
        Day-of-week on which the calendar-week cycle begins
        (0=Monday, 6=Sunday, ISO convention). Use ``6`` for MMWR
        Sunday-Saturday epiweeks or ``0`` for ISO Monday-Sunday weeks.
    """

    step_size = 7
    requires_calendar_anchor = True

    def __init__(self, inner: TemporalProcess, start_dow: int) -> None:
        """
        Initialize weekly temporal process.

        Parameters
        ----------
        inner
            Inner ``TemporalProcess`` that generates the weekly trajectory.
        start_dow
            Day-of-week on which the calendar-week cycle begins
            (0=Monday, 6=Sunday, ISO convention).
        """
        validate_dow(start_dow, "start_dow")
        self.inner = inner
        self.start_dow = start_dow

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"WeeklyTemporalProcess(inner={self.inner!r}, start_dow={self.start_dow!r})"
        )

    def _resolve_n_weekly(self, n_timepoints: int, first_day_dow: int | None) -> int:
        """
        Return the number of weekly samples needed.

        Returns
        -------
        int
            Number of weekly samples required to cover ``n_timepoints`` under
            the configured calendar-week cycle.
        """
        if first_day_dow is None:
            raise ValueError(
                "first_day_dow is required at sample time for WeeklyTemporalProcess"
            )
        leading_days = _weekly_leading_days(first_day_dow, self.start_dow)
        return _temporal_period_calendar(
            n_timepoints, period_size=7, leading_days=leading_days
        )[1]

    def sample(
        self,
        n_timepoints: int,
        initial_value: float | ArrayLike | None = None,
        n_processes: int = 1,
        name_prefix: str = "weekly",
        *,
        first_day_dow: int | None = None,
    ) -> ArrayLike:
        """
        Sample weekly trajectory from inner process and broadcast.

        Computes the number of weekly time steps needed for the configured
        calendar-week cycle, samples the inner process at that cadence, then
        broadcasts each weekly value to the per-timepoint axis and trims to
        ``n_timepoints``. The returned value always has one row per evaluation
        timepoint, regardless of the inner parameter cadence. The weekly
        trajectory is recorded as a NumPyro deterministic site named
        ``"{name_prefix}_weekly"``.

        Parameters
        ----------
        n_timepoints
            Number of per-timepoint outputs to produce.
        initial_value
            Initial value(s) forwarded to the inner process. Defaults to
            ``None``, preserving the inner process's initialization behavior.
        n_processes
            Number of parallel processes.
        name_prefix
            Prefix for numpyro sample sites; forwarded to the inner process.
        first_day_dow
            Day of week for element 0 of the requested trajectory
            (0=Monday, ..., 6=Sunday). Required.

        Returns
        -------
        ArrayLike
            Trajectories of shape ``(n_timepoints, n_processes)``, constant
            within each calendar week.
        """
        n_steps = self._resolve_n_weekly(n_timepoints, first_day_dow)
        # first_day_dow intentionally not forwarded: inner operates on the
        # weekly axis; the outer's axis-origin day-of-week does not apply.
        weekly = self.inner.sample(
            n_timepoints=n_steps,
            initial_value=initial_value,
            n_processes=n_processes,
            name_prefix=name_prefix,
        )
        numpyro.deterministic(f"{name_prefix}_weekly", weekly)
        return weekly_to_daily(
            weekly,
            week_start_dow=self.start_dow,
            output_data_first_dow=first_day_dow,
        )[:n_timepoints]


class _ScalarParameter(RandomVariable):
    """Check a deviation parameter when its value is sampled."""

    def __init__(self, inner: RandomVariable, parameter: str) -> None:
        """Keep the original random variable and its parameter label."""
        super().__init__(inner.name)
        self.inner = inner
        self.parameter = parameter

    def sample(self, **kwargs: object) -> jax.Array:
        """Sample once and require a shared scalar value.

        Returns
        -------
        jax.Array
            The sampled scalar parameter.
        """
        value = jnp.asarray(self.inner(**kwargs))
        if value.ndim != 0:
            raise ValueError(
                "subpop_rt_deviation_process requires shared scalar parameters; "
                f"{self.parameter} returned shape {value.shape}."
            )
        return value


class _ZeroSumProcess(TemporalProcess):
    """Sample independent coordinates and return zero-sum regional deviations."""

    step_size = 1

    def __init__(self, inner: AR1 | DifferencedAR1 | RandomWalk) -> None:
        """Wrap parameter validation without changing the supplied process."""
        self.inner = copy(inner)
        self.inner.innovation_sd_rv = _ScalarParameter(
            inner.innovation_sd_rv, "innovation_sd_rv"
        )
        if isinstance(self.inner, (AR1, DifferencedAR1)):
            self.inner.autoreg_rv = _ScalarParameter(
                self.inner.autoreg_rv, "autoreg_rv"
            )

    def sample(
        self,
        n_timepoints: int,
        initial_value: float | ArrayLike | None = None,
        n_processes: int = 1,
        name_prefix: str = "subpop_deviations",
        *,
        first_day_dow: int | None = None,
    ) -> jax.Array:
        """Return K regional deviations from K - 1 coordinate trajectories.

        Returns
        -------
        jax.Array
            Zero-sum deviations with shape (n_timepoints, n_processes).
        """
        if n_processes == 1:
            return jnp.zeros((n_timepoints, 1))
        initial = jnp.broadcast_to(
            jnp.asarray(0.0 if initial_value is None else initial_value),
            (n_processes,),
        )
        transform = ZeroSumTransform()
        coordinates = self.inner.sample(
            n_timepoints=n_timepoints,
            initial_value=transform.inv(initial),
            n_processes=n_processes - 1,
            name_prefix=f"{name_prefix}_coordinates",
            first_day_dow=first_day_dow,
        )
        return transform(coordinates)


def _zero_sum_deviations(process: TemporalProcess) -> TemporalProcess:
    """Adapt a supported deviation process, preserving its outer time wrapper.

    Returns
    -------
    TemporalProcess
        A process returning regional zero-sum deviations.
    """
    if isinstance(process, WeeklyTemporalProcess):
        return WeeklyTemporalProcess(
            _zero_sum_deviations(process.inner), start_dow=process.start_dow
        )
    if isinstance(process, StepwiseTemporalProcess):
        return StepwiseTemporalProcess(
            _zero_sum_deviations(process.inner), step_size=process.step_size
        )
    if not isinstance(process, (AR1, DifferencedAR1, RandomWalk)):
        raise TypeError(
            "subpop_rt_deviation_process must be AR1, DifferencedAR1, or "
            "RandomWalk, optionally wrapped in WeeklyTemporalProcess or "
            f"StepwiseTemporalProcess; got {type(process).__name__}."
        )
    return _ZeroSumProcess(process)


def _period_outputs(
    process: TemporalProcess,
    *,
    name_prefix: str,
    population_dimension: Literal["single_process", "subpopulation"],
    first_day_dow: int | None,
    time_range: Literal["history", "rt_dates"] = "rt_dates",
    description: str = "Log reproduction number; dimensionless.",
) -> tuple[_TemporalOutput, ...]:
    """Describe existing weekly/coarse outputs of a temporal process.

    Parameters
    ----------
    process
        Temporal process whose recorded period outputs should receive dates.
        Processes without weekly or stepwise wrappers return no descriptions.
    name_prefix
        Prefix passed to sampling. Recorded period sites append ``_weekly`` or
        ``_coarse`` and retain their existing unscoped names.
    population_dimension
        Trailing dimension used by the process: ``single_process`` for baseline
        or single-population Rt, or ``subpopulation`` for deviations.
    first_day_dow
        Weekday of the first post-initialization Rt date, with Monday as zero.
        Required for an outer ``WeeklyTemporalProcess``.

    time_range
        Daily range used by the owning process: history or post-initialization Rt.
    description
        Quantity and units of the period values, including any centering.

    Returns
    -------
    tuple[_TemporalOutput, ...]
        Existing period outputs on the selected range, with period sizes and
        leading-day offsets expressed in days. This function does not sample.

    Notes
    -----
    An outer weekly process has period size 7 and leading days
    ``(first_day_dow - process.start_dow) % 7``. An outer stepwise process has
    period size ``process.step_size`` and zero leading days, so its first period
    starts on the first Rt date.

    Inner processes operate on their enclosing process's period index, rather
    than its daily calendar. Translate each inner description into the enclosing
    process's units using:

    ```python
    combined_size = outer_size * inner_size
    combined_leading_days = outer_leading_days + outer_size * inner_leading_days
    ```

    Recursive translation expresses every returned description in days. For
    ``WeeklyTemporalProcess(StepwiseTemporalProcess(..., step_size=2), ...)``,
    each inner step spans 14 days and begins at the enclosing week's boundary.
    The weekly and coarse descriptions both retain that boundary even when the
    first requested Rt date falls partway through the period.

    Pass ``first_day_dow=None`` to inner descriptions, matching sampling, which
    does not forward the outer weekday to an inner process. An inner weekly
    wrapper therefore raises the same missing-weekday error as sampling.
    """
    if isinstance(process, WeeklyTemporalProcess):
        if first_day_dow is None:
            raise ValueError(
                "first_day_dow is required at sample time for WeeklyTemporalProcess"
            )
        period_size = 7
        leading_days = _weekly_leading_days(first_day_dow, process.start_dow)
        suffix = "weekly"
    elif isinstance(process, StepwiseTemporalProcess):
        period_size = process.step_size
        leading_days = 0
        suffix = "coarse"
    else:
        return ()

    output = _TemporalOutput(
        site=f"{name_prefix}_{suffix}",
        time_range=time_range,
        population_dimension=population_dimension,
        period_size=period_size,
        leading_days=leading_days,
        description=description,
    )
    inner_outputs = _period_outputs(
        process.inner,
        name_prefix=name_prefix,
        population_dimension=population_dimension,
        first_day_dow=None,
        time_range=time_range,
        description=description,
    )
    translated = []
    for inner in inner_outputs:
        assert inner.period_size is not None
        translated.append(
            replace(
                inner,
                period_size=period_size * inner.period_size,
                leading_days=leading_days + period_size * inner.leading_days,
            )
        )
    return (output, *translated)
