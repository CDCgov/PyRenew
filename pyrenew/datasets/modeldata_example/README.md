# Observation dates tutorial data

Fictional observations for a population of 1,000,000, viewed as of March 31, 2026.
These data illustrate how to prepare observations with different date coverage.
The fictional jurisdiction is `XX`, and the disease label is `covid`.
The observation columns resemble surveillance feeds, but are not exact copies of a CDC schema.

The display window is January 1–March 31.
The three observation tables have different coverage:

  | File                             | Rows | Dates                                      | Values                                                         |
  | -------------------------------- | ---: | ------------------------------------------ | -------------------------------------------------------------- |
  | `weekly_hospital_admissions.csv` |   13 | Weeks ending January 3–March 28            | Weekly counts, Sunday through Saturday                         |
  | `daily_ed_visits.csv`            |   89 | January 1–March 30                         | Daily counts reported by the March 30 reporting reference date |
  | `wastewater.csv`                 |   21 | Irregular sample dates, January 5–March 27 | Concentration in copies/mL                                     |

`daily_truth.csv` contains 94 days, December 28–March 31, including the four December days needed for the first hospital week.
It contains simulated infections, complete counts, reporting proportions, and expected values for illustrations.
**Do not supply this table as observations.** In particular, its March 31 `ed_reported=0` means no reports are available under the simulated cutoff; there is no March 31 row in the ED observation table.

`metadata.json` records the seed, snapshot and display dates, population, PMFs, rates, and noise parameters.
The as-of date and ED reporting reference date are separate metadata.
Each observation table also includes `as_of=2026-03-31`, identifying the snapshot rather than the observation date.
There is no reporting cutoff for hospitalizations or wastewater.
Hospital counts include the latest complete Sunday–Saturday week before the Tuesday, March 31 snapshot, ending March 28.
The example assumes those hospital counts are available; it does not simulate a publication schedule.
The wastewater endpoint is an illustrative availability choice.

## Load the tables

```python
from pyrenew import datasets

tables = datasets.load_modeldata_example()
metadata = datasets.load_modeldata_example_metadata()

hospital = tables["hospital"]
ed = tables["ed"]
wastewater = tables["wastewater"]
truth = tables["truth"]
```

The loader returns Polars tables with parsed dates.
Counts remain integers.
The columns are:

- Hospital: `weekendingdate`, `jurisdiction`, `hospital_admissions`, `as_of`.
- ED: `date`, `state_abb`, `disease`, `value`, `as_of`.
- Wastewater: `sample_collect_date`, `wwtp_name`, `lab_id`, `pcr_target_avg_conc`, `pcr_target_units`, `as_of`.
- Truth: `date`, `infections`, `expected_ed_complete`, `ed_complete`, `ed_reporting_proportion`, `expected_ed_reported`, `ed_reported`, `expected_hospital_daily`, `hospital_daily`, `expected_wastewater_log_concentration`.

For a configured model with observation names `hospital`, `ed`, and `wastewater`, create inputs as follows:

```python
from pyrenew.modeldata import ObservationData, SubpopulationData, prepare_model_data

observations = {
    "hospital": ObservationData(
        hospital["weekendingdate"], hospital["hospital_admissions"]
    ),
    "ed": ObservationData(
        ed["date"],
        ed["value"],
        reporting_cutoff_date=metadata["ed"]["reporting_cutoff_date"],
    ),
    "wastewater": ObservationData(
        wastewater["sample_collect_date"],
        wastewater["pcr_target_avg_conc"].log(),
        subpopulations=wastewater["wwtp_name"],
        sensors=wastewater["lab_id"],
    ),
}
populations = SubpopulationData(metadata["subpopulations"])
data = prepare_model_data(model, observations, subpopulations=populations)
```

The files contain one jurisdiction, disease, and snapshot, so no filtering is needed for this example.
When using a feed containing multiple jurisdictions or snapshots, select the desired rows first.
Use the event, week-ending, or sample date as the observation date; do not pass `as_of` as that date.
The ED `reporting_cutoff_date` comes from the separate metadata, not directly from the `as_of` column.
The wastewater units are `copies/mL`, and `.log()` converts those concentrations to the natural-log scale expected by this model.

Configure the model's hospital calendar as Sunday–Saturday and its ED `right_truncation_rv` with `metadata["ed"]["reporting_delay_pmf"]`.
The wastewater process receives infections per member of `example_catchment`, which covers the whole fictional population, and predicts natural-log concentrations.
Its sole sensor is `example_lab`.

These observations establish a training window of December 28–March 30, containing 93 days before initialization history is added.
The first hospital week establishes the earlier start.
The as-of date does not extend the training endpoint to March 31.

## How the data are generated

The generator prescribes a smooth infection curve: a constant baseline plus two Gaussian-shaped waves.
It is not a fitted or sampled renewal model.
The first wave peaks in February; the second begins rising in March.
Each signal is a delayed transformation of that same curve, with the parameters in the metadata.

![Prescribed synthetic infections: a baseline of 700 plus waves peaking on February 7 and April 16, with the March 31 snapshot marked.](infection_waves.svg)

The plot shows the prescribed infection trajectory used to generate the observations.
The total is the baseline of 700 infections per day plus both wave contributions.
The first wave has amplitude 2,200 and width 17 days; the second has amplitude 1,500 and width 18 days.
For each wave, the generator computes `amplitude * exp(-0.5 * ((day - center) / width)**2)`.
The second wave's rise overlaps the first wave's decline, producing the renewed rise near the snapshot date.
The shaded period extends the same formula through April 30 to show the second peak; it is an illustration of the synthetic input, not a fitted forecast.
The saved truth table still ends on March 31.

Hospital daily expected counts are delayed infections multiplied by an ascertainment rate.
Daily negative-binomial draws are summed over complete Sunday–Saturday weeks.
All complete weeks ending through March 28 are supplied as observations.
No reporting-completeness adjustment is applied.
The weekly sums are not separate negative-binomial draws with the daily concentration parameter.

ED daily expected counts include an infection-to-visit delay, ascertainment, and Monday–Sunday effects.
First draw complete negative-binomial counts.
Then draw the reports available from each complete count using a binomial distribution whose probability is the reporting-delay CDF at that event date's reporting age.
This makes the observed reports a subset of the complete simulated visits.

The reporting-delay PMF is `[0.4, 0.3, 0.2, 0.1]` for delays of zero through three days.
With a March 30 reporting reference date, reporting proportions are 100% through March 27, 90% on March 28, 70% on March 29, and 40% on March 30.
These are expected proportions, not exact fractions in every sampled count.

The Monday–Sunday ED multipliers are `[1.20, 1.05, 0.98, 0.94, 0.88, 0.80, 1.15]`.
They average to one and produce higher Sunday/Monday counts and a Saturday trough.
The count variability and weekday pattern were chosen after inspecting the California series in `cfa-stf-experiment-record/dashboard/public/truth/{covid,flu,rsv}.json`.
The pattern is more apparent in those flu and RSV examples than in COVID.
These synthetic parameters emphasize the pattern for illustration; they were not fitted to those files, and generation does not depend on them.

Wastewater concentrations are calculated by convolving per-person infections with a shedding PMF and multiplying by genome copies per infection divided by wastewater volume per person per day.
Add Normal noise on the natural-log scale at the 21 selected sample dates.
Exponentiate the resulting measurements to store the feed values in copies/mL.
Every supplied result is assumed available in the snapshot.
There is no interpolation, reporting adjustment, or censoring.

The generator includes enough earlier infections to compute every delayed value starting December 28.
Those earlier days are not observation rows and are not a prescription for the initialization length of a tutorial model.

## Regenerate

From the repository root, run:

```bash
python -m pyrenew.datasets.datagen_modeldata
```

The default seed is `20260331`.
This replaces the four CSV files and `metadata.json`, leaving this README intact.
To write a separate realization, call `generate_modeldata_example(output_dir=Path(...), seed=...)` from `pyrenew.datasets.datagen_modeldata`.

To regenerate the data and wave plot together, add `--plot` in the development environment:

```bash
python -m pyrenew.datasets.datagen_modeldata --plot
```

This also updates `infection_waves.svg` using the generator's constants and shared wave calculation.
Plotting requires Matplotlib; data generation alone does not import it.
To update only the plot, call `plot_infection_waves()` from the same module.
The command also accepts `--output-dir` and `--seed` to generate a separate realization.
