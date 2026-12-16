"""
Multi-signal renewal model.

Combines a latent infection process with multiple observation processes.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.handlers
from jax.typing import ArrayLike

from pyrenew.ascertainment import AscertainmentModel
from pyrenew.ascertainment.context import ascertainment_context
from pyrenew.latent.base import BaseLatentInfectionProcess
from pyrenew.metaclass import Model
from pyrenew.observation.base import BaseObservationProcess
from pyrenew.time import _history_start, convert_date

if TYPE_CHECKING:
    from jax import Array
    from xarray import DataTree

    from pyrenew.modeldata.prepare import ModelData
    from pyrenew.modeldata.types import DateInput


class MultiSignalModel(Model):
    """
    Multi-signal renewal model.

    Combines a latent infection process (e.g., SubpopulationInfections)
    with multiple observation processes (e.g., CountObservation,
    WastewaterObservation).

    Built via PyrenewBuilder to ensure n_initialization_points is computed
    correctly from all components. Can also be constructed manually for
    advanced use cases. After fitting with dated ``ModelData``, examine the fit
    with ``to_datatree(data)`` or generate labeled predictions with
    ``predict(data, rng_key=key, ...)``. Both methods require retained samples
    and the preparation used for the current fit.

    Parameters
    ----------
    latent_process
        Latent infection process generating infections at jurisdiction and/or
        subpopulation levels
    observations
        Dictionary mapping names to observation process instances. Names are
        used when passing observation data to sample().
    ascertainment_models
        Optional dictionary mapping names to ascertainment model instances.
        Each ascertainment model is sampled once per model execution before
        observation processes run.

    Notes
    -----
    The model automatically routes latent infections to observations based on
    each observation's infection_resolution() method:

    - ``"aggregate"``: infection counts for the whole jurisdiction,
      shape ``(n_total,)``.
    - ``"subpop"``: infection counts in each subpopulation,
      shape ``(n_total, n_subpops)``.
    - ``"subpop_per_capita"``: infections per member of each
      subpopulation, shape ``(n_total, n_subpops)``.

    Subpopulation observations select their subpopulations via
    ``subpop_indices``.
    """

    def __init__(
        self,
        latent_process: BaseLatentInfectionProcess,
        observations: dict[str, BaseObservationProcess],
        ascertainment_models: dict[str, AscertainmentModel] | None = None,
    ) -> None:
        """
        Initialize multi-signal model.

        Parameters
        ----------
        latent_process
            Configured latent infection process
        observations
            Dictionary mapping observation names to observation process instances
        ascertainment_models
            Optional dictionary mapping names to ascertainment model instances

        Raises
        ------
        ValueError
            If validation fails (e.g., observation requires subpopulations
            but latent process doesn't support them)
        """
        self.latent = latent_process
        self.observations = observations
        if ascertainment_models is None:
            ascertainment_models = {}
        self.ascertainment_models = ascertainment_models
        self.validate()

    _SUPPORTED_RESOLUTIONS = {"aggregate", "subpop", "subpop_per_capita"}

    def to_datatree(
        self,
        data: ModelData,
        *,
        posterior_sites: Sequence[str] | None = None,
        include_initialization: bool = False,
    ) -> DataTree:
        """Return selected fitted samples, diagnostics, and original observations.

        Parameters
        ----------
        data
            The ``ModelData`` used for the current fit. Matching shapes are
            checked, but the identity of the fitting data is not verified.
        posterior_sites
            Exact NumPyro site names to export. None includes all available
            sites; an empty sequence retains only chain and draw coordinates
            in the posterior group. Diagnostics and observations remain included.
        include_initialization
            Include initialization history and initialization-only trajectories.
            False omits initialization-only sites even when explicitly requested.

        Returns
        -------
        xarray.DataTree
            ``posterior``, ``sample_stats``, and ``observed_data``, labeled with
            fitting dates and populations. No model execution is performed.

        Raises
        ------
        ValueError
            If no retained fit exists, a requested site is absent, or sample
            shapes or coordinates disagree with the preparation.
        TypeError
            If site selection is not a sequence of strings.

        Notes
        -----
        Changes to the model's statistical configuration require preparing
        matching data and fitting again. Selection avoids converting and labeling
        unwanted arrays; it does not change fitting or retained MCMC samples.
        Exported arrays may share memory with stored samples and may be read-only.
        Use ``results.copy(deep=True)`` before editing values independently.
        """
        from pyrenew.modeldata.arviz import _require_posterior, _to_datatree

        posterior, samples, sample_shape = _require_posterior(self.mcmc)
        return _to_datatree(
            data,
            posterior=posterior,
            retained_samples=(samples, sample_shape),
            posterior_sites=posterior_sites,
            include_initialization=include_initialization,
        )

    def predict(
        self,
        data: ModelData,
        *,
        rng_key: Array,
        end_date: DateInput | None = None,
        posterior_sites: Sequence[str] | None = None,
        prediction_sites: Sequence[str] | None = None,
        include_initialization: bool = False,
    ) -> DataTree:
        """Generate predictions and return selected results with dates and populations.

        Parameters
        ----------
        data
            The ``ModelData`` used for the current fit. Matching shapes are
            checked, but the identity of the fitting data is not verified.
        rng_key
            JAX random key for posterior predictive sampling.
        end_date
            Inclusive prediction endpoint, on or after the fitting endpoint.
            None uses the fitting endpoint. Predictions cover the fitting period
            and extend through this date on each observation's calendar.
        posterior_sites
            Exact fitted NumPyro site names to export. None includes all sites;
            an empty sequence retains only posterior chain and draw coordinates.
        prediction_sites
            Exact predictive NumPyro site names to export. None includes all
            generated sites; an empty sequence retains only prediction chain and
            draw coordinates. Sampling still runs with all prepared return sites.
        include_initialization
            Include initialization history and available initialization-only
            trajectories. Explicit site selections do not override False.

        Returns
        -------
        xarray.DataTree
            ``posterior``, ``sample_stats``, ``observed_data``, and ``predictions``.
            Fitted samples retain fitting dates; predictions have their own dates
            and a ``prediction_end`` attribute. Reporting adjustment is disabled
            for prediction. Original observations and diagnostics remain included.

        Raises
        ------
        ValueError
            If no retained fit exists, the endpoint precedes fitting, a requested
            site is absent, or selected sample shapes or coordinates disagree.
            Prediction-site availability is checked after sampling.
        TypeError
            If site selection is not a sequence of strings or the date has an
            unsupported type.

        Notes
        -----
        Changes to the model's statistical configuration require preparing
        matching data and fitting again. Site selections only affect conversion;
        they do not reduce fitting or predictive sampling work. Fitted samples
        remain intact, including when prediction or conversion fails.
        Exported arrays may share memory with stored samples and may be read-only.
        Use ``results.copy(deep=True)`` before editing values independently.
        Inspect targets before sampling with ``data.prepare_prediction()``.
        """
        from pyrenew.modeldata.arviz import (
            _require_posterior,
            _to_datatree,
            _validate_selection,
        )

        posterior, fitted_samples, sample_shape = _require_posterior(self.mcmc)
        posterior_sites = _validate_selection(
            posterior_sites, fitted_samples, "posterior"
        )
        prediction_sites = _validate_selection(prediction_sites, None, "prediction")
        prediction = data.prepare_prediction(end_date=end_date)
        samples = self.posterior_predictive(
            rng_key=rng_key,
            numpyro_predictive_args={"return_sites": prediction.return_sites},
            **prediction.model_kwargs,
        )
        return _to_datatree(
            data,
            posterior=posterior,
            retained_samples=(fitted_samples, sample_shape),
            prediction=prediction,
            predictions=samples,
            posterior_sites=posterior_sites,
            prediction_sites=prediction_sites,
            include_initialization=include_initialization,
        )

    def validate(self) -> None:
        """
        Validate that observation processes are compatible with latent process.

        Checks that each observation implements infection_resolution()
        and returns a supported resolution.

        Raises
        ------
        ValueError
            If an observation doesn't implement infection_resolution()
            or returns an unsupported resolution.
        """
        for name, obs in self.observations.items():
            if not hasattr(obs, "infection_resolution"):
                raise ValueError(
                    f"Observation '{name}' must implement infection_resolution()"
                )
            resolution = obs.infection_resolution()
            if resolution not in self._SUPPORTED_RESOLUTIONS:
                raise ValueError(
                    f"Observation '{name}' returned invalid infection_resolution "
                    f"'{resolution}'. Expected one of {self._SUPPORTED_RESOLUTIONS}."
                )
        for name, ascertainment_model in self.ascertainment_models.items():
            if not isinstance(ascertainment_model, AscertainmentModel):
                raise TypeError(
                    f"Ascertainment model '{name}' must be an AscertainmentModel, "
                    f"got {type(ascertainment_model).__name__}."
                )
            if ascertainment_model.name != name:
                raise ValueError(
                    f"Ascertainment model dictionary key {name!r} must match "
                    f"the model name {ascertainment_model.name!r}."
                )

    def _validate_run_args(
        self,
        n_days_post_init: int,
        population_size: float,
        *,
        subpop_fractions: ArrayLike | None = None,
        obs_start_date: dt.date | dt.datetime | np.datetime64 | None = None,
        **observation_data: dict[str, object],
    ) -> None:
        """Validate concrete model inputs before MCMC initialization."""
        self.validate_data(
            n_days_post_init=n_days_post_init,
            subpop_fractions=subpop_fractions,
            obs_start_date=obs_start_date,
            **observation_data,
        )

    def pad_observations(
        self,
        obs: jnp.ndarray,
        axis: int = 0,
    ) -> jnp.ndarray:
        """
        Pad observations with NaN for the initialization period.

        Observation data uses a shared time axis [0, n_total) where
        n_total = n_init + n_days. This method prepends n_init NaN values
        to align user data (starting at day 0 of observations) with the
        shared axis.

        Parameters
        ----------
        obs
            Observations in natural coordinates (index 0 = first observation day).
            Integer arrays are converted to float (required for NaN).
        axis
            Axis along which to pad (typically 0 for time axis).

        Returns
        -------
        jnp.ndarray
            Padded observations. First n_init values are NaN.
        """
        n_init = self.latent.n_initialization_points
        obs = jnp.asarray(obs, dtype=float)
        pad_shape = list(obs.shape)
        pad_shape[axis] = n_init
        padding = jnp.full(pad_shape, jnp.nan)
        return jnp.concatenate([padding, obs], axis=axis)

    def _resolve_first_day_dow(
        self,
        obs_start_date: dt.date | dt.datetime | np.datetime64 | None,
    ) -> int | None:
        """
        Derive the axis-origin day-of-week from ``obs_start_date``.

        The full infection history begins ``n_init`` days before
        ``obs_start_date``. Observations and ascertainment use this
        earlier weekday to align their daily trajectories.

        Parameters
        ----------
        obs_start_date
            Date of the first post-initialization day, or ``None``.

        Returns
        -------
        int or None
            Day-of-week index in ``{0, ..., 6}`` (0=Monday, ISO
            convention) of element 0 of the shared axis. ``None`` when
            ``obs_start_date`` is ``None``.
        """
        if obs_start_date is None:
            return None
        n_init = self.latent.n_initialization_points
        return _history_start(obs_start_date, n_init).weekday()

    def _check_obs_start_date(
        self,
        obs_start_date: dt.date | dt.datetime | np.datetime64 | None,
    ) -> None:
        """
        Check that ``obs_start_date`` is supplied whenever any component needs it.

        Observations with ``aggregation="weekly"`` or a
        ``day_of_week_rv`` require a calendar anchor, as do latent
        processes with a calendar-week-aligned temporal process.
        Rather than surface a downstream error, raise at the model
        entry naming the offending component.

        Parameters
        ----------
        obs_start_date
            Top-level calendar anchor passed by the caller.

        Raises
        ------
        ValueError
            If ``obs_start_date`` is ``None`` and any observation or
            the latent process requires a calendar anchor.
        """
        if obs_start_date is not None:
            return
        for name, obs in self.observations.items():
            if getattr(obs, "aggregation", "daily") == "weekly":
                raise ValueError(
                    f"obs_start_date is required when any observation uses "
                    f"aggregation='weekly'; observation '{name}' does."
                )
            if getattr(obs, "day_of_week_rv", None) is not None:
                raise ValueError(
                    f"obs_start_date is required when any observation uses "
                    f"a day-of-week effect; observation '{name}' does."
                )
        for name, ascertainment_model in self.ascertainment_models.items():
            if ascertainment_model.requires_calendar_anchor():
                raise ValueError(
                    "obs_start_date is required when a registered ascertainment "
                    f"model uses a calendar-aligned temporal process; "
                    f"ascertainment model {name!r} does."
                )
        if self.latent.requires_calendar_anchor():
            raise ValueError(
                "obs_start_date is required when the latent process uses a "
                "calendar-aligned temporal process."
            )

    def shift_times(self, times: jnp.ndarray) -> jnp.ndarray:
        """
        Shift time indices from natural coordinates to shared time axis.

        Observation data uses a shared time axis [0, n_total) where
        n_total = n_init + n_days. User-provided times in natural coordinates
        (0 = first observation day) must be shifted by n_init to align with
        the shared axis.

        Parameters
        ----------
        times
            Time indices in natural coordinates (0 = first observation day).

        Returns
        -------
        jnp.ndarray
            Time indices on the shared axis [n_init, n_total).
        """
        n_init = self.latent.n_initialization_points
        return jnp.asarray(times) + n_init

    def validate_data(
        self,
        n_days_post_init: int,
        *,
        subpop_fractions: ArrayLike | None = None,
        obs_start_date: dt.date | dt.datetime | np.datetime64 | None = None,
        **observation_data: dict[str, object],
    ) -> None:
        """
        Validate observation data before running MCMC.

        All observation data uses a shared time axis [0, n_total) where
        n_total = n_init + n_days_post_init. Dense observations must have
        length n_total with NaN padding for the initialization period.
        Sparse observations provide times indices on this shared axis.

        ``run()`` invokes this method automatically with concrete
        (non-traced) values before MCMC initialization. It can also be
        called directly to validate data without fitting. Validation using
        Python control flow (if/raise) cannot be done during JAX tracing.

        Parameters
        ----------
        n_days_post_init
            Number of days to simulate after initialization period.
        subpop_fractions
            Population fractions for all subpopulations. Shape: (n_subpops,).
        obs_start_date
            Date of the first post-initialization day, the common day 0
            for observation times. Required when any
            observation uses ``aggregation="weekly"`` or a day-of-week
            effect, or when a latent temporal process uses
            calendar-week alignment, including a registered ascertainment
            model. Observation validation uses the weekday ``n_init`` days
            earlier, at the start of the full infection history.
        **observation_data
            Data for each observation process, keyed by observation name.
            Each value should be a dict of kwargs for that observation's sample().

        Raises
        ------
        ValueError
            If an unknown top-level argument is provided, if times indices
            are out of bounds or negative, if dense obs length doesn't match
            n_total, if data shapes are inconsistent, or if
            ``obs_start_date`` is missing when an observation requires it.
        """
        unknown_names = [
            name for name in observation_data if name not in self.observations
        ]
        if unknown_names:
            raise ValueError(
                f"Unknown top-level model argument(s) {unknown_names}. "
                "Observation-specific arguments must be nested under a "
                "registered observation name. Registered observations: "
                f"{list(self.observations)}."
            )

        self._check_obs_start_date(obs_start_date)

        pop = self.latent._parse_and_validate_fractions(
            subpop_fractions=subpop_fractions,
        )

        n_init = self.latent.n_initialization_points
        n_total = n_init + n_days_post_init
        first_day_dow = self._resolve_first_day_dow(obs_start_date)

        for name, obs_data in observation_data.items():
            obs = self.observations[name]
            obs.validate_data(
                n_total=n_total,
                n_subpops=pop.n_subpops,
                first_day_dow=first_day_dow,
                **obs_data,
            )

    def sample(
        self,
        n_days_post_init: int,
        population_size: float,
        *,
        subpop_fractions: ArrayLike | None = None,
        obs_start_date: dt.date | dt.datetime | np.datetime64 | None = None,
        **observation_data: dict[str, object],
    ) -> None:
        """
        Sample from the joint generative model.

        This is the model function called by NumPyro during inference.

        Parameters
        ----------
        n_days_post_init
            Number of days to simulate after initialization period
        population_size
            Total population size. Aggregate infections are multiplied by
            ``population_size``; infections in subpopulation ``k`` are
            multiplied by ``population_size * subpop_fractions[k]``.
        subpop_fractions
            Population fractions for all subpopulations. Shape: (n_subpops,).
        obs_start_date
            Date of the first post-initialization day, the common day 0
            for observation times. Its weekday anchors the latent $\\mathcal{R}(t)$
            process. Observations and ascertainment use the weekday
            ``n_init`` days earlier, at the start of the full infection
            history. Individual signals may begin observing later.
            Required when any observation uses ``aggregation="weekly"`` or a
            day-of-week effect, or when a latent temporal process uses
            calendar-week alignment, including a registered ascertainment
            model.
        **observation_data
            Data for each observation process, keyed by observation name
            (the ``name`` attribute of each observation process).
            Each value should be a dict of kwargs for that observation's sample().

        Returns
        -------
        None
            All quantities are recorded as NumPyro deterministic sites
            (``latent_infections``, ``latent_infections_by_subpop``) and
            observation sites. Use ``numpyro.infer.Predictive`` for forward
            sampling.
        """
        self._check_obs_start_date(obs_start_date)
        renewal_first_day_dow = (
            None if obs_start_date is None else convert_date(obs_start_date).weekday()
        )
        history_first_day_dow = self._resolve_first_day_dow(obs_start_date)

        latent_sample = self.latent.sample(
            n_days_post_init=n_days_post_init,
            subpop_fractions=subpop_fractions,
            first_day_dow=renewal_first_day_dow,
        )
        pop = self.latent._parse_and_validate_fractions(
            subpop_fractions=subpop_fractions,
        )

        inf_aggregate = latent_sample.aggregate * population_size
        inf_subpop = (
            latent_sample.all_subpops * population_size * pop.fractions[jnp.newaxis, :]
        )

        numpyro.deterministic("latent_infections", inf_aggregate)
        numpyro.deterministic("latent_infections_by_subpop", inf_subpop)

        latent_map = {
            "aggregate": inf_aggregate,
            "subpop": inf_subpop,
            "subpop_per_capita": latent_sample.all_subpops,
        }

        n_timepoints = self.latent.n_initialization_points + n_days_post_init
        ascertainment_values = {
            name: ascertainment_model.sample(
                n_timepoints=n_timepoints,
                first_day_dow=history_first_day_dow,
            )
            for name, ascertainment_model in self.ascertainment_models.items()
        }

        with ascertainment_context(ascertainment_values):
            # Apply each observation process
            for name, obs_process in self.observations.items():
                # Get the appropriate latent infections based on observation type
                resolution = obs_process.infection_resolution()
                if resolution not in latent_map:
                    raise ValueError(
                        f"Observation '{name}' returned invalid infection_resolution "
                        f"'{resolution}'. Expected one of "
                        f"{self._SUPPORTED_RESOLUTIONS}."
                    )
                latent_infections = latent_map[resolution]

                # Get observation-specific data
                obs_data = observation_data.get(name, {})

                # Sample from observation process
                obs_process.sample(
                    infections=latent_infections,
                    first_day_dow=history_first_day_dow,
                    **obs_data,
                )

        return None
