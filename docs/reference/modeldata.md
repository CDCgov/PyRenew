# Model data

The `modeldata` submodule carries model execution dates into observation labels and prepared latent coordinates, so users do not need to reconstruct dates from array positions.

Supply the finite, positive total population size once with `prepare_model_data(model, observations, population_size=population_size, ...)`.
Both fitting and prediction receive it through `model_kwargs`; extending the prediction period retains the same population size.
Sampler settings and random keys remain separate execution arguments.

`ObservationData` and `SubpopulationData` are immutable inputs.
Prepared `ModelData` and `PredictionData` metadata is also immutable: observation settings, dates, and labels retain their prepared values even if the configured model changes later.
Changes to the model's statistical configuration require preparing matching data and fitting again.
The `model_kwargs` and `sensor_labels` properties return fresh dictionaries, including fresh dictionaries for each observation's arguments.
The `aligned_observations` and `output_rows` properties return independently editable tables.
Editing these returned objects does not change the preparation; immutable arrays and column buffers are shared where possible to avoid copying their data.

[prepare_model_data()](modeldata.md#pyrenew.modeldata.prepare_model_data) describes the fitting window, reporting availability, and treatment of missing or excluded observations.
[ModelData.prepare_prediction()](modeldata.md#pyrenew.modeldata.ModelData.prepare_prediction) prepares output dates and predictive arguments; its optional endpoint defaults to the fitting endpoint.
[PredictionData](modeldata.md#pyrenew.modeldata.PredictionData) holds prediction targets and arguments for inspection or lower-level sampling.
[MultiSignalModel.to_datatree()](model.md#pyrenew.model.MultiSignalModel.to_datatree) returns fitted results, and [MultiSignalModel.predict()](model.md#pyrenew.model.MultiSignalModel.predict) generates labeled predictions.
Neither preparation object contains samples or provides a conversion method.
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
results = model.to_datatree(data)
```

This exports `posterior`, `sample_stats`, and `observed_data` without generating predictions.
Conversion reads retained samples and diagnostics without executing the fitted model.
For forecasts, supply the endpoint and a random key:

```python
results = model.predict(data, rng_key=key, end_date="2026-04-11")
infections = results["predictions"]["latent_infections"]
interval = infections.sel(date=slice("2026-03-31", "2026-04-11")).quantile(
    [0.05, 0.5, 0.95], dim=("chain", "draw")
)
```

Fitted samples retain their fitting dates, and prediction dates extend through the requested endpoint.
Each group keeps its own coordinates.
Both sample groups retain separate `chain` and `draw` dimensions, including when fitting uses thinning.
Unrecognized sample sites retain integer coordinates for diagnostics.
Predictions cover the fitting period and extend through the inclusive endpoint; omitting `end_date` uses the fitting endpoint.
Both methods require retained fitted samples and raise `ValueError` for a missing, unrun, or empty fit.
Supply the `ModelData` used for the current fit.
Site names and shapes are checked, but the methods cannot verify that those data were used for fitting.

To inspect prediction targets before sampling:

```python
prediction = data.prepare_prediction(end_date="2026-04-11")
prediction.output_rows
```

`PredictionData.model_kwargs` and `return_sites` remain available for `model.posterior_predictive()`.
The main path to labeled results is `model.predict(data, ...)`.

## Selecting returned quantities

Both methods accept `posterior_sites`; `predict()` also accepts `prediction_sites`:

```python
results = model.predict(
    data,
    rng_key=key,
    end_date="2026-04-11",
    posterior_sites=["ed_prop_already_reported"],
    prediction_sites=["hospital_obs", "ed_obs", "wastewater_obs"],
)
```

Use exact NumPyro site names.
None includes all available sites, an explicit sequence includes those sites, and an empty sequence includes no sample variables in that group while retaining chain and draw coordinates.
Bare strings are rejected, and absent names raise `ValueError`.
Additional fitted sites without prepared labels remain selectable with integer event coordinates.
`include_initialization=False` still excludes initialization-only trajectories even when their names are explicitly requested.

Selection affects returned quantities after sampling.
It avoids converting and labeling unwanted arrays, but does not change MCMC collection or predictive sampling, reduce sampler memory, or promise faster sampling.
`predict()` always uses the complete prepared `return_sites`, even when `prediction_sites=[]`.
Use `to_datatree()` to examine the fit without predicting.
All original observations and available sampler diagnostics remain included.
Selected observations retain their validity flags even when the expected-value outputs used to calculate those flags are omitted.

## Observation values and flags

`observed_data` retains original supplied values, including missing values, actual zeros, and reporting-excluded observations.
Irregular observation rows retain their dates, population and sensor labels, and source-row indices, even when fitting omitted those rows.
Use `<site>__used_in_likelihood` to select fitting observations; it is also attached to expected signals and generated observations.
Use `<site>__valid` to exclude generated count placeholders where expectations were unavailable.
These flags have different meanings: a fully reported prediction can be valid even when its corresponding observation was excluded from fitting.

Within each group, xarray shares coordinates among variables with matching dimensions.
Retrieving one variable may therefore expose flags named for another variable; DataFrame exports can include those extra columns too.
Use the flags named for the variable being analyzed:

```python
counts = results["predictions"]["ed_obs"]
valid_counts = counts.where(counts.coords["ed_obs__valid"])
```

Selecting fewer output sites can remove other variables' flags from the coordinate list without changing the selected variable's values or its own flags.
Shared coordinate labels are checked before each group is assembled, and fitting and prediction calendars remain separate between groups.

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
