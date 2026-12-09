"""Specify a hospital, ED, and wastewater renewal model for the tutorial."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.typing import ArrayLike

import pyrenew.transformation as transformation
from pyrenew.ascertainment import JointAscertainment
from pyrenew.datasets import load_modeldata_example_metadata
from pyrenew.deterministic import DeterministicPMF, DeterministicVariable
from pyrenew.latent import (
    AR1,
    GammaGroupSdPrior,
    HierarchicalNormalPrior,
    RandomWalk,
    SubpopulationInfections,
    WeeklyTemporalProcess,
)
from pyrenew.metaclass import RandomVariable
from pyrenew.model import MultiSignalModel, PyrenewBuilder
from pyrenew.observation import (
    HierarchicalNormalNoise,
    MeasurementNoise,
    MeasurementObservation,
    NegativeBinomialNoise,
    PopulationCounts,
)
from pyrenew.randomvariable import DistributionalVariable, TransformedVariable
from pyrenew.time import MMWR_WEEK


class Wastewater(MeasurementObservation):
    """Model natural-log wastewater concentrations from per-capita infections."""

    def __init__(
        self,
        name: str,
        shedding_kinetics_rv: RandomVariable,
        log10_genome_per_infection_rv: RandomVariable,
        ml_per_person_per_day: float,
        noise: MeasurementNoise,
    ) -> None:
        """Set shedding, concentration scaling, and measurement noise."""
        super().__init__(name=name, temporal_pmf_rv=shedding_kinetics_rv, noise=noise)
        self.log10_genome_per_infection_rv = log10_genome_per_infection_rv
        self.ml_per_person_per_day = ml_per_person_per_day

    def validate(self) -> None:
        """Check the shedding PMF and measurement-noise configuration."""
        self._validate_pmf(self.temporal_pmf_rv(), "shedding_kinetics_rv")
        self.noise.validate()

    def _predicted_obs(self, infections: ArrayLike) -> ArrayLike:
        """Convert infection fractions to natural-log concentrations.

        Returns
        -------
        ArrayLike
            Natural-log wastewater concentrations with the same shape as
            ``infections``, indexed by day and catchment.
        """
        shedding_pmf = self.temporal_pmf_rv()

        def convolve_site(site_infections: ArrayLike) -> ArrayLike:
            """Apply the shedding delay to one catchment's infections.

            Returns
            -------
            ArrayLike
                Shedding-weighted infection fractions with the same length
                and daily alignment as ``site_infections``. The first
                ``len(shedding_pmf) - 1`` values are NaN.
            """
            convolved, _ = self._convolve_delay_with_alignment(
                site_infections, shedding_pmf
            )
            return convolved

        shedding_signal = jax.vmap(convolve_site, in_axes=1, out_axes=1)(infections)
        genome_copies = 10 ** self.log10_genome_per_infection_rv()
        concentration = shedding_signal * genome_copies / self.ml_per_person_per_day
        return jnp.log(concentration)


def build_hospital_ed_wastewater_model() -> MultiSignalModel:
    """Build a three-signal model with weekly baseline Rt and infection feedback.

    Hospital and ED counts share a joint ascertainment prior and have separate
    weekly ascertainment processes. Wastewater measures natural-log concentration
    within each catchment. Population sizes and observation data are supplied
    separately when fitting or predicting.

    Hospital, ED, and reporting delays come from the synthetic-data metadata.
    The generation interval comes from the model-building tutorial. The remaining
    priors and wastewater assumptions retain the choices in ``model_hew.py``;
    they are not matched to the synthetic-data generating parameters.

    Returns
    -------
    MultiSignalModel
        A new model ready for observation-data preparation.
    """
    # 1. Fixed assumptions, priors, and hyperpriors

    metadata = load_modeldata_example_metadata()
    generation_interval_pmf = jnp.array([0.16, 0.32, 0.25, 0.14, 0.07, 0.04, 0.02])
    hospital_delay_pmf = jnp.asarray(metadata["hospital"]["infection_to_event_pmf"])
    ed_delay_pmf = jnp.asarray(metadata["ed"]["infection_to_event_pmf"])
    ed_reporting_delay_pmf = jnp.asarray(metadata["ed"]["reporting_delay_pmf"])
    shedding_pmf = jnp.asarray(metadata["wastewater"]["shedding_pmf"])
    ml_per_person_per_day = 1000.0

    generation_interval_rv = DeterministicPMF(
        "generation_interval", generation_interval_pmf
    )
    infection_feedback_pmf_rv = DeterministicPMF(
        "infection_feedback_pmf", generation_interval_pmf
    )
    hospital_delay_rv = DeterministicPMF("inf_to_hosp_admit", hospital_delay_pmf)
    ed_delay_rv = DeterministicPMF("inf_to_ed", ed_delay_pmf)
    ed_reporting_delay_rv = DeterministicPMF(
        "right_truncation_pmf", ed_reporting_delay_pmf
    )
    shedding_kinetics_rv = DeterministicPMF("shedding_kinetics", shedding_pmf)
    log10_genome_per_infection_rv = DeterministicVariable("log10_genome_per_inf", 4.1)

    initial_infections_rv = DistributionalVariable(
        "initial_infections", dist.LogNormal(jnp.log(0.005), 0.5)
    )
    initial_log_rt_rv = DistributionalVariable("initial_log_rt", dist.Normal(0.0, 0.25))
    infection_feedback_magnitude_rv = DistributionalVariable(
        "inf_feedback_raw", dist.LogNormal(jnp.log(50.0), jnp.log(1.5))
    )
    infection_feedback_strength_rv = TransformedVariable(
        "inf_feedback",
        infection_feedback_magnitude_rv,
        transforms=transformation.AffineTransform(loc=0, scale=-1),
    )

    baseline_innovation_sd_rv = DistributionalVariable(
        "eta_sd", dist.TruncatedNormal(0.15, 0.05, low=0)
    )
    subpopulation_autoreg_rv = DistributionalVariable(
        "deviation_autoreg", dist.Beta(8, 2)
    )
    subpopulation_innovation_sd_rv = DistributionalVariable(
        "deviation_innovation_sd", dist.LogNormal(jnp.log(0.05), 0.5)
    )

    he_signals = ("hospital", "ed")
    he_baseline_rates = jnp.array([0.0025, 0.005])
    ed_logit_variance = 0.3**2
    ratio_log_variance = jnp.log(jnp.sqrt(2.0)) ** 2
    he_baseline_covariance = jnp.array(
        [
            [ed_logit_variance + ratio_log_variance, ed_logit_variance],
            [ed_logit_variance, ed_logit_variance],
        ]
    )
    hospital_ascertainment_autoreg_rv = DistributionalVariable(
        "autoreg_p_hosp_admit", dist.Beta(1, 100)
    )
    hospital_ascertainment_innovation_sd_rv = DistributionalVariable(
        "p_hosp_admit_w_sd", dist.TruncatedNormal(0.0, 0.01, low=0)
    )
    ed_ascertainment_autoreg_rv = DistributionalVariable(
        "autoreg_p_ed_visit", dist.Beta(1, 100)
    )
    ed_ascertainment_innovation_sd_rv = DistributionalVariable(
        "p_ed_visit_w_sd", dist.TruncatedNormal(0.0, 0.01, low=0)
    )

    hospital_concentration_rv = DistributionalVariable(
        "hosp_admit_neg_bin_concentration", dist.LogNormal(4.0 + jnp.log(7.0), 1.5)
    )
    ed_concentration_rv = DistributionalVariable(
        "ed_visit_neg_bin_concentration", dist.LogNormal(4.0, 1.0)
    )
    ed_day_of_week_proportions_rv = DistributionalVariable(
        "ed_visit_wday_effect_raw", dist.Dirichlet(jnp.full(7, 5.0))
    )
    ed_day_of_week_rv = TransformedVariable(
        "ed_visit_wday_effect",
        ed_day_of_week_proportions_rv,
        transforms=transformation.AffineTransform(loc=0, scale=7),
    )

    wastewater_mode_sd_rv = DeterministicVariable("site_mode_sd", 0.5)
    wastewater_sd_mean_rv = DeterministicVariable("site_sd_mean", 0.3)
    wastewater_sd_concentration_rv = DeterministicVariable("site_sd_conc", 4.0)
    wastewater_mode_prior = HierarchicalNormalPrior(
        "ww_site_mode", sd_rv=wastewater_mode_sd_rv
    )
    wastewater_sd_prior = GammaGroupSdPrior(
        "ww_site_sd",
        sd_mean_rv=wastewater_sd_mean_rv,
        sd_concentration_rv=wastewater_sd_concentration_rv,
    )

    # 2. Temporal processes

    baseline_rt_process = WeeklyTemporalProcess(
        RandomWalk(
            innovation_sd_rv=baseline_innovation_sd_rv,
            parameterization="innovation",
        ),
        start_dow=MMWR_WEEK,
    )
    subpopulation_rt_process = WeeklyTemporalProcess(
        AR1(
            autoreg_rv=subpopulation_autoreg_rv,
            innovation_sd_rv=subpopulation_innovation_sd_rv,
            parameterization="state",
        ),
        start_dow=MMWR_WEEK,
    )
    hospital_ascertainment_process = WeeklyTemporalProcess(
        AR1(
            autoreg_rv=hospital_ascertainment_autoreg_rv,
            innovation_sd_rv=hospital_ascertainment_innovation_sd_rv,
            parameterization="innovation",
        ),
        start_dow=MMWR_WEEK,
    )
    ed_ascertainment_process = WeeklyTemporalProcess(
        AR1(
            autoreg_rv=ed_ascertainment_autoreg_rv,
            innovation_sd_rv=ed_ascertainment_innovation_sd_rv,
            parameterization="innovation",
        ),
        start_dow=MMWR_WEEK,
    )

    # 3. Joint hospital and ED ascertainment

    he_ascertainment = JointAscertainment(
        name="he_ascertainment",
        signals=he_signals,
        baseline_rates=he_baseline_rates,
        covariance_matrix=he_baseline_covariance,
        temporal_processes={
            "hospital": hospital_ascertainment_process,
            "ed": ed_ascertainment_process,
        },
    )

    # 4. Observation processes

    hospital_noise = NegativeBinomialNoise(hospital_concentration_rv)
    ed_noise = NegativeBinomialNoise(ed_concentration_rv)
    wastewater_noise = HierarchicalNormalNoise(
        wastewater_mode_prior, wastewater_sd_prior
    )

    hospital_observation = PopulationCounts(
        name="hospital",
        ascertainment_rate_rv=he_ascertainment.for_signal("hospital"),
        delay_distribution_rv=hospital_delay_rv,
        noise=hospital_noise,
        aggregation="weekly",
        reporting_schedule="regular",
        start_dow=MMWR_WEEK,
    )
    ed_observation = PopulationCounts(
        name="ed",
        ascertainment_rate_rv=he_ascertainment.for_signal("ed"),
        delay_distribution_rv=ed_delay_rv,
        noise=ed_noise,
        aggregation="daily",
        reporting_schedule="regular",
        right_truncation_rv=ed_reporting_delay_rv,
        day_of_week_rv=ed_day_of_week_rv,
    )
    wastewater_observation = Wastewater(
        name="wastewater",
        shedding_kinetics_rv=shedding_kinetics_rv,
        log10_genome_per_infection_rv=log10_genome_per_infection_rv,
        ml_per_person_per_day=ml_per_person_per_day,
        noise=wastewater_noise,
    )

    # 5. Assemble the latent infection and observation processes

    builder = PyrenewBuilder()
    builder.configure_latent(
        SubpopulationInfections,
        name="infections",
        gen_int_rv=generation_interval_rv,
        I0_rv=initial_infections_rv,
        log_rt_time_0_rv=initial_log_rt_rv,
        baseline_rt_process=baseline_rt_process,
        subpop_rt_deviation_process=subpopulation_rt_process,
        infection_feedback_strength_rv=infection_feedback_strength_rv,
        infection_feedback_pmf_rv=infection_feedback_pmf_rv,
    )
    builder.add_ascertainment(he_ascertainment)
    builder.add_observation(hospital_observation)
    builder.add_observation(ed_observation)
    builder.add_observation(wastewater_observation)

    return builder.build()
