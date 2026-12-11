# Model data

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

`for_prediction()` retains supplied historical targets, including excluded fitting rows, and extends them through the requested forecast endpoint.
Reporting adjustment is disabled for these predictions of complete counts.

`PredictionData.output_rows` and `PredictionData.to_frame()` use two `quantity` labels:

- `expected`: conditional count means or underlying measurement signals before observation noise and sensor offsets, for each posterior draw.
- `posterior_predictive`: generated observations, including for dates within the fitted period.

`return_sites` retains the observation processes' NumPyro names, such as `hospital_predicted` and `hospital_obs`.

::: pyrenew.modeldata
