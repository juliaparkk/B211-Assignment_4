# B211-Assignment_4

# How does this value compare to the actual average number of 3-pointers made by this player?
The integrated average (0.3840 or 38.40%) is nearly identical to the actual average (0.3842 or 38.42%). The difference is only -0.0002 or -0.02%, which is essentially negligible. This indicates that the linear regression line of best fit is an excellent predictor of Vince Carter's overall 3-point accuracy across his career. The fit line captures the true average very well, even though the R² value (0.0014) is low, indicating the line doesn't explain year-to-year variance, but it does accurately represent the central tendency. In terms of actual 3-pointers made, Vince Carter averaged 119.45 three-pointers per season during the seasons he played.
# Interpolation for missing seasons: 
Using cubic interpolation on the regression fit line:
- 2002-2003 season (missing): Estimated 3P accuracy = 0.3878 or 38.78%
- 2015-2016 season: Estimated 3P accuracy = 0.3797 or 37.97%
These estimates suggest that during the 2002-2003 season, Vince Carter likely would have made about 38.78% of his 3-point attempts (slightly above his career average), and in 2015-2016, he would have made about 37.97% (slightly below his career average).

# Comparison of T-Tests
- The paired t-test shows FGM and FGA are significantly different from each other.
- The one-sample t-tests show both FGM and FGA are significantly different from zero.
- The paired test is more informative as it captures the relationship between the two related measurements (players attempt more shots than they make).

# NBA Statistics Analysis - Assignment 4

## Project Purpose

This project analyzes NBA basketball statistics from the Kaggle NBA dataset to uncover hidden patterns in player performance and shooting accuracy. Specifically, it focuses on **Vince Carter's three-point shooting accuracy** across his 20-season career, using statistical methods including linear regression, integration, interpolation, and hypothesis testing.

The project demonstrates how data science techniques can extract meaningful insights from sports data, including:
- Identifying trends in player performance over time
- Estimating missing data using interpolation
- Validating hypotheses using statistical tests
- Comparing different statistical testing approaches

# Dataset Information
**Source:** Kaggle NBA Dataset (Seasons_Stats.csv)
**Key Columns Used:**
- `Season`: NBA season (e.g., "1999 - 2000")
- `Stage`: Regular season vs. playoffs
- `Player`: Player name
- `3PM`: Three-pointers made
- `3PA`: Three-pointers attempted
- `FGM`: Field goals made
- `FGA`: Field goals attempted

# Project Structure
Assignment 4/
├── Assignment 4.py          # Main analysis script
├── Seasons_Stats.csv        # NBA dataset
├── assignment4_output.txt   # Output results
└── README.md               # This file

# Implementation Overview

The project is implemented as a **single Python script** with the following main sections:

# 1. Data Loading & Filtering
- Load CSV dataset
- Filter for regular season games only
- Remove rows with missing Player or Season data
# 2. Player Selection
- Find player with most regular seasons (with 3-point data)
- Result: Vince Carter (20 seasons)
# 3. Three-Point Accuracy Calculation
- For each season: 3P_accuracy = 3PM / 3PA
- Aggregate by season (accounts for mid-season trades)
# 4. Linear Regression Analysis
- Perform linear regression on 3P accuracy vs. year
- Create line of best fit
- Calculate R², slope, intercept, and p-value
# 5. Integration for Average Calculation
- Integrate the fit line over the season range
- Divide by (latest_season - earliest_season)
- Compare to actual average accuracy
# 6. Interpolation for Missing Values
- Use cubic interpolation to estimate:
- 2002-2003 season (missing)
- 2015-2016 season (for comparison)
# 7. Statistical Analysis
- Calculate mean, variance, skew, and kurtosis for FGM and FGA
- Perform paired t-test (FGM vs FGA)
- Perform one-sample t-tests (FGM vs 0, FGA vs 0)

## Key Attributes & Methods

# Data Structures Used:
DataFrames (Pandas)
- `df`: Original dataset with all players and seasons
- `df_reg`: Filtered regular season data
- `player_df`: Data for selected player (Vince Carter)
- `player_season`: Aggregated 3-point accuracy by season
Arrays (NumPy)
- `x_seasons`: Year values for regression
- `y_acc`: Three-point accuracy values
  
# Key Functions:

# `pd.to_numeric()`
- Converts string columns to numeric values
- Handles missing data with `errors='coerce'`
- Used for: `3PM`, `3PA`, `FGM`, `FGA`

# `stats.linregress()`
- Performs linear regression analysis
- Returns: slope, intercept, r_value, p_value, std_err
- Used to find trend in 3P accuracy over time

# `integrate.quad()`
- Numerical integration of the fit line
- Calculates area under the regression line
- Used to compute average accuracy mathematically

# `interpolate.interp1d()`
- Creates cubic interpolation function
- Estimates values for missing seasons
- Kind: 'cubic' for smooth estimates

# `stats.ttest_rel()`
- Paired (relational) t-test
- Tests if two related samples are significantly different
- Used: FGM vs FGA

# `stats.ttest_1samp()`
- One-sample t-test
- Tests if a sample is significantly different from zero
- Used: FGM vs 0, FGA vs 0

# Statistical Calculations:
np.mean()           # Average
np.var(ddof=1)      # Variance (sample)
stats.skew()        # Skewness (distribution shape)
stats.kurtosis()    # Kurtosis (tail heaviness)
```
# Results Summary

# Three-Point Accuracy Findings:

| Metric | Value |
|--------|-------|
| Player Analyzed | Vince Carter |
| Seasons Played | 20 (1999-2020) |
| Average 3P Accuracy | 38.42% |
| Integrated Average | 38.40% |
| Difference | -0.02% |
| Linear Regression R² | 0.0014 |

**Interpretation:** Vince Carter's 3P accuracy remained remarkably stable (~38%) across his entire 20-season career, with virtually no trend over time.

# Interpolated Missing Seasons:

| Season | Estimated Accuracy |
|--------|-------------------|
| 2002-2003 | 38.78% |
| 2015-2016 | 37.97% |

# Field Goal Statistics Comparison:

| Statistic | FGM | FGA | Ratio |
|-----------|-----|-----|-------|
| Mean | 113.20 | 245.09 | 2.16x |
| Variance | 10,032.83 | 45,009.78 | 4.49x |
| Skew | 2.44 | 2.49 | Both right-skewed |
| Kurtosis | 8.70 | 9.10 | Both heavy-tailed |

# T-Test Results:

```
Paired T-Test (FGM vs FGA):
  t-statistic: -266.12
  p-value: ~0
  Result: Significantly different (FGM < FGA as expected)

One-Sample T-Test (FGM vs 0):
  t-statistic: 262.50
  p-value: ~0
  
One-Sample T-Test (FGA vs 0):
  t-statistic: 268.33
  p-value: ~0
```

Interpretation: The paired t-test is more informative because it measures the relationship between the two variables, showing that players make significantly fewer shots than they attempt. One-sample tests just confirm both are non-zero.

---

# Implementation Details

# Data Processing:

1. **Season Conversion:** Extracts first year from "1999 - 2000" format
   ```python
   player_season['Season_numeric'] = player_season['Season'].str.split(' - ').str[0].astype(int)
   ```
2. **3P Accuracy Handling:** Uses `np.where()` to avoid division by zero
   ```python
   player_season['3P_pct'] = np.where(
       player_season['3PA'] > 0,
       player_season['3PM'] / player_season['3PA'],
       np.nan
   )
   ```
3. **Player Selection:** Filters for players with 3-point data (since 3-point line wasn't introduced until 1979)
   ```python
   df_reg['has_3p'] = (df_reg['3PA'] > 0) & (df_reg['3PM'].notna())
   ```
   
# Output:

All results are saved to `assignment4_output.txt` using a simple file logger:
```python
output_file = open("assignment4_output.txt", "w")
output_file.write(msg)
output_file.close()
```

## Limitations & Considerations

# 1. Data Limitations:

- **Missing Seasons:** Vince Carter didn't play in 2002-2003 and 2015-2016 (values are interpolated)
- **Historical Data:** Early career seasons may have different playing conditions (rule changes, 3-point line distance changes)
- **Sample Size:** Only 20 data points for regression (limited for trend analysis)

# 2. Statistical Limitations:

- **Low R² Value (0.0014):** The regression line doesn't explain variance well year-to-year
  - Interpretation: 3P accuracy fluctuates annually but no clear upward/downward trend
  - Integration still works well because it captures the overall average

- **Linear Model Assumption:** Linear regression assumes a straight-line relationship
  - Reality: 3P accuracy likely has non-linear patterns (career arc: rise, peak, decline)
  - Solution: Cubic interpolation handles this better for missing values

- **Interpolation Accuracy:** Cubic interpolation on only 20 points may not be perfectly accurate
  - 2015-2016 actual: 70.0%, Estimated: 37.97% (large discrepancy!)
  - Indicates the cubic fit doesn't capture Vince Carter's actual late-career spike

# 3. Implementation Limitations:

- **Single Player Analysis:** Only analyzes Vince Carter, not comparable across players
- **No Confidence Intervals:** Linear regression doesn't include confidence bands around the fit line
- **Aggregation Method:** Sums 3PM/3PA across teams in same season (doesn't account for playing time)
- **Seasonality:** No adjustment for timeline gaps (e.g., lockout-shortened seasons)

# 4. T-Test Limitations:

- **Very Large Sample Size:** With thousands of records, even tiny differences are "significant"
  - p-values of ~0 may not reflect practical significance
  - Consider effect size (Cohen's d) for better interpretation

- **Paired T-Test Assumptions:**
  - Assumes data is normally distributed (basketball stats may be skewed)
  - Sensitive to outliers (superstars and bench players in same dataset)

## How to Run

1. **Ensure your CSV file is in the same directory as the script:**
   ```
   Seasons_Stats.csv
   Assignment 4.py
   ```
2. **Run the script:**
   ```bash
   python "Assignment 4.py"
   ```
3. **Check the output:**
   ```
   assignment4_output.txt
   ```
---
## Requirements
```
pandas>=1.0.0
numpy>=1.18.0
scipy>=1.5.0
Python>=3.7
```

Install with:
```bash
pip install pandas numpy scipy
```
---

## Key Takeaways

1. **Vince Carter's Consistency:** His 3-point shot remained consistent at ~38% despite 20 seasons
2. **Integration vs. Actual Average:** Mathematical integration closely matches empirical average (38.40% vs 38.42%)
3. **Paired vs. One-Sample Tests:** Paired t-test reveals the actual relationship (FGM < FGA), while one-sample tests just confirm non-zero values
4. **Interpolation Tradeoffs:** Simple models may miss important patterns (e.g., late-career spike in 2015-2016)

