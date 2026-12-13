# Model data

The `modeldata` submodule carries model execution dates through to labeled fitting observations, latent trajectories, and predictions so that users do not need to reconstruct dates from array positions.
Custom temporal outputs must describe their time axis so modeldata can assign dates.

`prepare_model_data()` aligns each observation process to the shared model timeline.
For counts with reporting adjustment, supply a `reporting_cutoff_date` on the corresponding `ObservationData`.

Periods with no reporting available contribute no fitting likelihood.
With a fixed reporting PMF supplied as `DeterministicPMF` or `DeterministicVariable`, preparation calculates the reporting CDF on the shared daily timeline.
A day is unavailable when its reporting proportion is zero; a week is unavailable only when all seven days have proportion zero.
An interior zero in the PMF does not exclude a day whose cumulative reporting proportion is positive.

Unavailable values, including supplied zeros or positive counts, become NaN in regular fitting arrays and are omitted from irregular fitting arrays.
The original values and source rows remain in `aligned_observations`, marked `used_in_likelihood=False`.
Dates still determine the training bounds, and observed zeros with positive reporting proportions remain in the likelihood.
Each signal uses its own cutoff and PMF.

Other reporting random variables are not sampled during preprocessing.
For those processes, preparation excludes only periods entirely after the cutoff; it does not infer additional unavailable days from a sampled PMF.

`for_output()` retains supplied historical targets, including excluded fitting rows, and extends them through the requested forecast endpoint.
It returns `ModelOutputData`.
The optional `end_date` defaults to `training_end`; provide a later date to prepare a forecast.
Preparing outputs does not sample the model.
Reporting adjustment is disabled for these predictions of complete counts.

`ModelOutputData.output_rows` and `ModelOutputData.to_frame()` use two `quantity` labels:

- `expected`: conditional count means or underlying measurement signals before observation noise and sensor offsets, for each posterior draw.
- `posterior_predictive`: generated observations, including for dates within the fitted period.

`return_sites` retains the observation processes' NumPyro names, such as `hospital_predicted` and `hospital_obs`.

## Temporal output dates

Preparation also retains calendar coordinates for existing outputs of `PopulationInfections`, `SubpopulationInfections`, and `MobilitySubpopulationInfections`.
The coordinate records are private preparation data for labeled result conversion; they do not change sampling or the current observation table outputs.

  | Dimension             | Dates                                                               | Quantities                                                  |
  | --------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------- |
  | `date`                | From `training_start - timedelta(days=n_init)` through the endpoint | Infection histories and mobility susceptibility             |
  | `initialization_date` | The `n_init` days before `training_start`                           | Initialization infections                                   |
  | `rt_date`             | From `training_start` through the endpoint                          | Daily log Rt, Rt, adjusted Rt, and subpopulation deviations |
  | `<site>_period_end`   | Nominal ends of periods overlapping the Rt dates                    | Weekly and stepwise Rt process outputs                      |

Each period output also has a `<site>_period_start` coordinate.
Weekly periods follow the process's configured `start_dow`.
An outer `StepwiseTemporalProcess` starts its periods at `training_start`.
Inside a `WeeklyTemporalProcess`, stepwise periods start at the enclosing week's boundary, and each step spans `step_size` weeks.
Both include partial boundary periods, so their nominal starts and ends can lie outside the requested dates.
Weekly count observations continue to use only complete reporting weeks.

For example, a Sunday-start weekly Rt process beginning Thursday, January 8, 2026, has its first period labeled January 4–10.
If its inner process changes every two weeks, the first coarse period is January 4–17.
These labels describe the same values used to produce the daily trajectory.

Weekly/coarse subpopulation deviation outputs contain the raw process values.
The daily scoped `subpop_deviations` output is centered at each date using:

```python
deviations = deviations_raw - deviations_raw.mean(axis=1, keepdims=True)
```

This is the unweighted mean across subpopulations.
Infection counts recorded by `MultiSignalModel` are distinct from the latent class's per-capita infection outputs, even though they use the same history dates.

The trailing `single_process` dimension retains its one-element coordinate `(0,)`.
The `subpopulation` dimension follows the supplied population order; an unnamed single population uses `(0,)`, and a named one retains its name.
Internal states, innovations, reparameterized sites, and custom outputs are not assigned dates by these definitions.

Fitted records retain the dates of the original fitting window, including nominal period boundaries.
Each prediction request retains the fitted records and creates coordinates for its own endpoint, with matching dates on the overlap.
The `date` and `rt_date` coordinates extend through `end_date`; period coordinates retain the nominal boundaries of overlapping periods.
Preparing data records the temporal configuration once; prepare data again after changing the model configuration.

::: pyrenew.modeldata
