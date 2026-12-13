# Model data

The `modeldata` submodule carries model execution dates into observation labels and prepared latent coordinates, so users do not need to reconstruct dates from array positions.

[prepare_model_data()](modeldata.md#pyrenew.modeldata.prepare_model_data) describes the fitting window, reporting availability, and treatment of missing or excluded observations.
[ModelData.for_output()](modeldata.md#pyrenew.modeldata.ModelData.for_output) prepares output dates and predictive arguments; its optional endpoint defaults to the fitting endpoint.
[ModelOutputData](modeldata.md#pyrenew.modeldata.ModelOutputData) describes how fitting and prediction dates are retained separately, and [to_frame()](modeldata.md#pyrenew.modeldata.ModelOutputData.to_frame) defines the `expected` and `posterior_predictive` quantities in observation tables.
For a complete fitting and forecasting example, see [Observation Dates and the Model Timeline](../tutorials/observation_data_dates.md).

## Interpreting calendar dates

Daily infection histories include initialization, while daily Rt trajectories begin at the observation start.
For example, if observations start January 8 with three initialization days, the infection history starts January 5 and Rt starts January 8.
Extending predictions through January 25 adds prediction dates without changing the fitting endpoint.
The latent coordinates are currently retained as private preparation records; they do not yet appear in the observation tables returned by `to_frame()`.

Weekly and coarse latent periods include partial boundary periods.
A Sunday-start weekly Rt process beginning Thursday, January 8, 2026, has its first period labeled January 4–10.
If its inner stepwise process changes every two weeks, the first coarse period is January 4–17.
These labels identify the nominal periods containing the sampled values; they do not imply that daily Rt values were generated before January 8.
A prediction endpoint of January 25 similarly falls in a weekly period labeled January 25–31.
Weekly count observations use complete reporting weeks, so a partial final week does not produce a weekly count total.

Dates alone do not identify a quantity's units or transformation.
`MultiSignalModel` infection counts and the latent process's per-capita infections share a calendar but have different units.
For the distinction between raw period deviations and centered daily deviations, see [BaseSubpopulationInfections](latent.md#pyrenew.latent.BaseSubpopulationInfections).

::: pyrenew.modeldata
