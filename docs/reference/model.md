# Model

After fitting a `MultiSignalModel` with prepared dated data, use [MultiSignalModel.to_datatree()](model.md#pyrenew.model.MultiSignalModel.to_datatree) to examine `posterior`, `sample_stats`, and original `observed_data` without executing the model.
Use [MultiSignalModel.predict()](model.md#pyrenew.model.MultiSignalModel.predict) to add labeled `predictions` through an optional inclusive endpoint.

```python
fit = model.to_datatree(data, posterior_sites=["latent_infections"])
results = model.predict(data, rng_key=key, end_date="2026-04-11")
```

Both methods require retained fitted samples and raise `ValueError` when no fit is available.
Supply the `ModelData` used for that fit; matching shapes are checked, but data identity is not verified.
Changes to the model's statistical configuration require preparing matching data and fitting again.

Site selections affect conversion only.
See [Model data](modeldata.md) for selection rules, prediction target inspection, calendars, observation flags, and array ownership.

::: pyrenew.model
