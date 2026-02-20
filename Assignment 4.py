import os
import numpy as np
import pandas as pd
from scipy import stats, integrate, interpolate

# Open output file
output_file = open("assignment4_output.txt", "w")

# Load data
data_path = os.path.join(os.getcwd(), "Seasons_Stats.csv")
df = pd.read_csv(data_path)

print(df.columns)
output_file.write(str(df.columns) + "\n\n")

# Filter regular season
if 'Season_Type' in df.columns:
    df_reg = df[df['Season_Type'] == 'Regular Season'].copy()
else:
    df_reg = df.copy()

df_reg = df_reg.dropna(subset=['Player', 'Season'])

# Find player with most seasons
df_reg['3PM'] = pd.to_numeric(df_reg['3PM'], errors='coerce')
df_reg['3PA'] = pd.to_numeric(df_reg['3PA'], errors='coerce')
df_reg['has_3p'] = (df_reg['3PA'] > 0) & (df_reg['3PM'].notna())

seasons_per_player = df_reg[df_reg['has_3p']].groupby('Player')['Season'].nunique()
top_player = seasons_per_player.idxmax()

msg = f"Player with most regular seasons (with 3P data): {top_player}\n"
print(msg)
output_file.write(msg)

# Get player's 3P accuracy per season
player_df = df_reg[df_reg['Player'] == top_player].copy()

player_season = (
    player_df
    .groupby('Season', as_index=False)
    .agg({'3PM': 'sum', '3PA': 'sum'})
)

player_season['3P_pct'] = np.where(
    player_season['3PA'] > 0,
    player_season['3PM'] / player_season['3PA'],
    np.nan
)

player_season = player_season.dropna(subset=['3P_pct']).sort_values('Season')
player_season['Season_numeric'] = player_season['Season'].str.split(' - ').str[0].astype(int)

print(player_season[['Season', '3PM', '3PA', '3P_pct']])
output_file.write(str(player_season[['Season', '3PM', '3PA', '3P_pct']]) + "\n\n")

# Linear regression
x_seasons = player_season['Season_numeric'].values
y_acc = player_season['3P_pct'].values

reg = stats.linregress(x_seasons, y_acc)
slope = reg.slope
intercept = reg.intercept
r_value = reg.rvalue
p_value = reg.pvalue

msg = f"Slope: {slope}\nIntercept: {intercept}\nR^2: {r_value**2}\np-value: {p_value}\n"
print(msg)
output_file.write(msg + "\n")

# Integration
x_min = player_season['Season_numeric'].min()
x_max = player_season['Season_numeric'].max()

def fit_func(x):
    return slope * x + intercept

area, _ = integrate.quad(fit_func, x_min, x_max)
avg_fit_3P_pct = area / (x_max - x_min)
actual_avg_3P_pct = player_season['3P_pct'].mean()

msg = f"Average 3P accuracy from fit (integrated): {avg_fit_3P_pct}\nActual average 3P accuracy: {actual_avg_3P_pct}\nDifference: {avg_fit_3P_pct - actual_avg_3P_pct}\n"
print(msg)
output_file.write(msg + "\n")

# Interpolation
interp_func = interpolate.interp1d(x_seasons, y_acc, kind='cubic', fill_value='extrapolate')
missing_seasons = [2003, 2016]

for season in missing_seasons:
    msg = f"Estimated 3P accuracy for missing season {season}: {interp_func(season)}\n"
    print(msg)
    output_file.write(msg)

output_file.write("\n")

# Statistics
df_reg['FGM'] = pd.to_numeric(df_reg['FGM'], errors='coerce')
df_reg['FGA'] = pd.to_numeric(df_reg['FGA'], errors='coerce')

fgm = df_reg['FGM'].dropna()
fga = df_reg['FGA'].dropna()

msg = f"FGM -> mean: {np.mean(fgm)}, var: {np.var(fgm, ddof=1)}, skew: {stats.skew(fgm)}, kurtosis: {stats.kurtosis(fgm)}\n"
print(msg)
output_file.write(msg)

msg = f"FGA -> mean: {np.mean(fga)}, var: {np.var(fga, ddof=1)}, skew: {stats.skew(fga)}, kurtosis: {stats.kurtosis(fga)}\n"
print(msg)
output_file.write(msg + "\n")

# T-tests
common = df_reg[['FGM', 'FGA']].dropna().index
paired_t, paired_p = stats.ttest_rel(df_reg.loc[common, 'FGM'], df_reg.loc[common, 'FGA'])
fgm_t, fgm_p = stats.ttest_1samp(fgm, 0)
fga_t, fga_p = stats.ttest_1samp(fga, 0)

msg = f"Paired t-test (FGM vs FGA):\n  t-statistic: {paired_t}\n  p-value: {paired_p}\n"
print(msg)
output_file.write(msg + "\n")

msg = f"FGM one-sample t-test:\n  t-statistic: {fgm_t}\n  p-value: {fgm_p}\n"
print(msg)
output_file.write(msg + "\n")

msg = f"FGA one-sample t-test:\n  t-statistic: {fga_t}\n  p-value: {fga_p}\n"
print(msg)
output_file.write(msg + "\n")

# Close file
output_file.close()
print("\nOutput saved to assignment4_output.txt")

