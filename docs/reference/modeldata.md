# Model data

The `modeldata` submodule carries model execution dates into observation labels and prepared latent coordinates, so users do not need to reconstruct dates from array positions.

Supply the finite, positive total population size once with `prepare_model_data(model, observations, population_size=population_size, ...)`.
Both fitting and prediction receive it through `model_kwargs`; extending the prediction period retains the same population size.
Sampler settings and random keys remain separate execution arguments.

`ObservationData` and `SubpopulationData` are immutable inputs.
Prepared `ModelData` and `ModelOutputData` metadata is also immutable: observation settings, dates, and labels retain their prepared values even if the configured model changes later.
Prepare new data before fitting or predicting with a changed model.
The `model_kwargs` and `sensor_labels` properties return fresh dictionaries, including fresh dictionaries for each observation's arguments.
The `aligned_observations` and `output_rows` properties return independently editable tables.
Editing these returned objects does not change the preparation; immutable arrays and column buffers are shared where possible to avoid copying their data.

[prepare_model_data()](modeldata.md#pyrenew.modeldata.prepare_model_data) describes the fitting window, reporting availability, and treatment of missing or excluded observations.
[ModelData.for_output()](modeldata.md#pyrenew.modeldata.ModelData.for_output) prepares output dates and predictive arguments; its optional endpoint defaults to the fitting endpoint.
[ModelOutputData](modeldata.md#pyrenew.modeldata.ModelOutputData) describes how fitting and prediction dates are retained separately, and [to_datatree()](modeldata.md#pyrenew.modeldata.ModelOutputData.to_datatree) exports fitted samples and supplied predictions as an ArviZ DataTree.
For a complete fitting and forecasting example, see [Observation Dates and the Model Timeline](../tutorials/observation_data_dates.md).

## Interpreting calendar dates

Daily infection histories include initialization, while daily Rt trajectories begin at the observation start.
For example, if observations start January 8 with three initialization days, the infection history starts January 5 and Rt starts January 8.
Extending predictions through January 25 adds prediction dates without changing the fitting endpoint.
By default, dated results begin at `training_start` on the `date` dimension.
Use `include_initialization=True` to retain full histories on `history_date` and initialization-only trajectories on `initialization_date`; daily Rt still uses `date`.
Underlying sampled parameters remain available for diagnostics in both cases.

Weekly and coarse latent periods include partial boundary periods.
A Sunday-start weekly Rt process beginning Thursday, January 8, 2026, has its first period labeled January 4–10.
If its inner stepwise process changes every two weeks, the first coarse period is January 4–17.
These labels identify the nominal periods containing the sampled values; they do not imply that daily Rt values were generated before January 8.
A prediction endpoint of January 25 similarly falls in a weekly period labeled January 25–31.
Weekly count observations use complete reporting weeks, so a partial final week does not produce a weekly count total.

Dates alone do not identify a quantity's units or transformation.
`MultiSignalModel` infection counts and the latent process's per-capita infections share a calendar but have different units.
For the distinction between raw period deviations and centered daily deviations, see [BaseSubpopulationInfections](latent.md#pyrenew.latent.BaseSubpopulationInfections).

## Exporting results

```python
output = data.for_output()
results = output.to_datatree(posterior=model.mcmc)
```

This exports `posterior`, `sample_stats`, and `observed_data` without generating predictions.
Conversion reads retained samples and diagnostics without executing the fitted model.
For forecasts, pass predictive arrays produced using the same request:

```python
output = data.for_output(end_date="2026-04-11")
samples = model.posterior_predictive(
    rng_key=key,
    numpyro_predictive_args={"return_sites": output.return_sites},
    **output.model_kwargs,
)
results = output.to_datatree(posterior=model.mcmc, predictions=samples)
infections = results["predictions"]["latent_infections"]
interval = infections.sel(date=slice("2026-03-31", "2026-04-11")).quantile(
    [0.05, 0.5, 0.95], dim=("chain", "draw")
)
```

Fitted samples retain their fitting dates, and prediction dates extend through the requested endpoint.
Each group keeps its own coordinates.
Both sample groups retain separate `chain` and `draw` dimensions, including when fitting uses thinning.
Unrecognized sample sites retain integer coordinates for diagnostics.
`return_sites` includes described latent, ascertainment, and observation outputs; conversion also accepts subsets and additional sites.

`observed_data` retains original supplied values, including missing values, actual zeros, and reporting-excluded observations.
Irregular observation rows retain their dates, population and sensor labels, and source-row indices, even when fitting omitted those rows.
Use `<site>__used_in_likelihood` to select fitting observations; it is also attached to expected signals and generated observations.
Use `<site>__valid` to exclude generated count placeholders where expectations were unavailable.
These flags have different meanings: a fully reported prediction can be valid even when its corresponding observation was excluded from fitting.

Observation predictions describe either an expected signal (`quantity="expected"`) or a generated observation (`quantity="posterior_predictive"`).
Fitted count expectations retain reporting adjustment; predictions are fully reported.
Summarize each variable separately before converting summaries to plotting tables, since daily, weekly, and irregular dimensions are independent.

## Result ownership and memory

The returned `DataTree` is editable and conversion does not modify its input samples.
Sample arrays may share memory with the supplied arrays; in-place edits to writable shared arrays affect both objects.
JAX arrays are converted to host NumPy arrays, which can require a device transfer, and their exported arrays may be read-only.
Preserved observations are shared as read-only arrays.
Date selection can return views that keep the full source buffer alive, including omitted initialization values.
Each export constructs new labels and validity masks; it does not cache a result tree.

For independent, writable arrays, make an explicit deep copy before editing:

```python
editable_results = results.copy(deep=True)
```

This copies the exported arrays and therefore requires additional memory.
For summaries and plots that do not modify array values, a deep copy is unnecessary.

::: pyrenew.modeldata
