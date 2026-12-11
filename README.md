# Machine_Learning_Project #

## Overview of project ##
We'll build our own dataset of daily data for the Global X Artificial Intelligence & Technology ETF (AIQ) from 2018 to now, using 13 features: AIQ's own price behavior, market indicators like the VIX and QQQ (Nasdaq), and an AI-sector signal (SMH). We'll then train logistic regression, an SVM, and a neural network to predict whether AIQ closes green or red the next trading day.

## Dataset ##

In order to actually retrieve the datasets, we are using yfinance, the API directly connecting to Yahoo Finance.

src/yahooFinance.py --> used to pull raw data for AIQ, QQQ, SMH, VIX
src/featureCreation.py --> creates features from csv datasets

### Features ###
**AIQ's own behavior**
1. 1-day return (today's move)
2. 5-day return (short-term momentum)
3. 20-day return (medium-term momentum)
4. 20-day volatility (std of daily returns)
5. Distance from the 50-day moving average
6. Signed up-day streak (+3 = three green days in a row, -2 = two red days in a row)
7. Overnight gap (today's open vs yesterday's close)
8. RSI (Relative Strength Index from last 14 trading days)
9. Relative volume (today's volume / 20-day average)

**Market context** 
10. QQQ 1-day return
11. VIX level
12. VIX 1-day change

**AI-sector signal** 
13. SMH 1-day return (semiconductors)

### Target ###
1 if AIQ's close on the next trading day is above today's close, else 0.

---

## A. Abstract ##

## B. Introduction ##

### The Dataset ###

**Source.** We built this dataset ourselves; it isn't a pre-packaged dataset from Kaggle or the UCI repository. All raw data comes from **Yahoo Finance**, which we access in Python through the open-source `yfinance` library (`src/yahooFinance.py`). We downloaded daily OHLCV (Open, High, Low, Close, Volume) price history for four tickers:

| Ticker | What it is | Why we use it |
|---|---|---|
| **AIQ** | Global X Artificial Intelligence & Technology ETF | The asset we're trying to predict |
| **QQQ** | Invesco QQQ Trust (tracks the Nasdaq-100) | Overall direction of the tech-heavy market |
| **^VIX** | CBOE Volatility Index | The market's level of fear and expected volatility |
| **SMH** | VanEck Semiconductor ETF | Signal from the AI hardware/chip sector that AI companies depend on |

Closing prices are auto-adjusted for splits and dividends, so returns calculated from them reflect real investor performance. The raw files are saved in `Datasets/` (`AIQ.csv`, `QQQ.csv`, `SMH.csv`, `VIX.csv`). `src/featureCreation.py` then turns them into the final modeling dataset, `Datasets/Model_Dataset.csv`.

**Size.** AIQ launched in May 2018, so its history begins on 2018-05-16 (2,132 trading days of raw data). We downloaded the other three tickers starting in January 2018 so they would be available for every AIQ date. Some features need a lookback window; the longest is the 50-day moving average. Because of that, the first ~50 rows of each feature are undefined and get dropped. We also drop the final row, because its "next day" hasn't happened yet and it has no target. The final dataset contains:

- **2,082 rows (samples)**, one per trading day, from **2018-07-26 to 2026-11-05**
- **13 numeric input features**
- **1 binary target column**
- No missing values

**Features.** Each row describes the market as it stood at the close of one trading day. The 13 features fall into three groups.

*AIQ's own price behavior (9 features):*
1. **`1D_Return`**: percent change in AIQ's close from yesterday to today. This is the most recent move.
2. **`5D_Return`**: percent change over the past 5 trading days (about one week). This captures short-term momentum.
3. **`20D_Return`**: percent change over the past 20 trading days (about one month). This captures medium-term momentum or trend.
4. **`20D_Volatility`**: standard deviation of daily returns over the past 20 days. It shows whether the market has recently been calm or turbulent.
5. **`Dist_50D_MA`**: how far today's close sits above or below its 50-day moving average, as a percentage. This measures whether the price is "stretched" relative to its recent trend.
6. **`Up_Day_Streak`**: a signed count of consecutive up or down days. For example, +3 means three green days in a row and −2 means two red days in a row. This tests whether streaks tend to continue or reverse.
7. **`Overnight_Gap`**: today's open compared with yesterday's close. It captures news or sentiment that arrived while the market was closed.
8. **`RSI`**: the 14-day Relative Strength Index, a 0–100 oscillator that compares average gains with average losses. Traders read values above 70 as "overbought" and below 30 as "oversold".
9. **`Rel_Volume`**: today's trading volume divided by its 20-day average. Unusually high volume can signal conviction behind a move.

*Broad market context (3 features):*

10. **`QQQ_1D_Return`**: the Nasdaq-100's daily return. AIQ holds many large tech stocks, so it tends to move with the broader tech market.
11. **`VIX_Level`**: the closing value of the VIX. It measures how much volatility the market expects over the next 30 days, often called the "fear index".
12. **`VIX_1D_Change`**: the daily percent change in the VIX. Sudden jumps in fear often accompany sell-offs.

*AI-sector signal (1 feature):*

13. **`SMH_1D_Return`**: the semiconductor ETF's daily return. Chipmakers such as NVIDIA supply the hardware behind AI, so their moves can lead or confirm moves in AI-focused stocks.

**Target.** `Target` is a binary label:

- **1 (green day)** if AIQ's closing price on the *next* trading day is higher than today's close
- **0 (red day)** otherwise

The classes are slightly imbalanced: **1,140 up days (54.8%)** and **942 down days (45.2%)**. Our models therefore need to beat a **54.8% accuracy baseline**, which is what you'd get by always guessing "up". We also report metrics beyond plain accuracy.

### The Machine-Learning Task ##

**What we are predicting.** This is a **supervised binary classification** problem. Using only information available at today's close, we predict whether AIQ will close **higher (1) or lower (0) on the next trading day**. We will train and compare three models of increasing flexibility:

- **Logistic regression**: a linear, interpretable baseline. Its coefficients show which features push the prediction toward "up" or "down".
- **Support Vector Machine (SVM)**: finds a maximum-margin decision boundary. With a kernel such as RBF, it can capture non-linear relationships between features.
- **Neural network**: a multi-layer model that can learn more complex interactions between features. For example, the effect of RSI might depend on the VIX level.

Stock data is ordered in time, so we will split it **chronologically**: we train on earlier years and test on later ones. A random shuffle would let the model "see the future" during training and make its results look better than they really are.

**Why it is interesting.**

1. **It's a hard, realistic problem.** The Efficient Market Hypothesis says that publicly available information is already reflected in prices, so next-day direction should be close to a coin flip. Daily returns are extremely noisy. A model that reliably beats the baseline, even by a few percentage points, would be meaningful. A model that can't would also tell us something about how efficient this market is.
2. **AI is one of the most important market themes of this decade.** AI-focused stocks have seen huge growth, hype cycles and sharp corrections since 2018. Studying an AI ETF lets us ask whether this sector behaves predictably and how strongly it is tied to the broader tech market (QQQ), to market fear (VIX) and to the chip supply chain (SMH).
3. **It compares different kinds of signals.** Our features combine the asset's own history (momentum, mean reversion and volume) with outside market context. That lets us test which kind of information actually carries predictive value, and whether non-linear models find patterns that a linear model misses.
4. **It spans very different market regimes.** The 2018–2026 window includes the 2018 sell-off, the COVID-19 crash and recovery in 2020, the 2022 bear market, and the AI boom that followed. A model has to generalize across all of these rather than memorize one environment.
5. **It has practical value.** Short-term direction forecasts feed into trading strategies, hedging decisions and risk management. Even a small, consistent edge, combined with careful evaluation, is what quantitative finance is built on.

## C. Exploratory & Unsupervised Analysis ##

### Figures ###
1. correlation_matrix.png
2. feature_distributions
3. features_by_target
4. up_rate_by_decile

#### Correlation Matrix Findings ####

**How to read the matrix**
Each cell is the Pearson correlation (r) between two variables, ranging from -1 to +1.

| r | Meaning |
|---|---|
| +1 | Perfect positive linear relationship --> if one goes up, the other goes up proportionally |
| 0 | No *linear* relationship (a nonlinear relationship could still exist) |
| -1 | Perfect negative linear relationship --> if one goes up, the other goes down proportionally |

- **Sign** = direction
- **size** = strength
- **Redundancy:** features with |r| > ~0.7 (positive *or* negative) carry mostly the same information --> aka multicollinearity
- **Noise threshold:** with n = 2,082 rows, any |r| < ~0.044 (2/sqrt(n)) is indistinguishable from 0
- The diagonal is always 1 (each variable vs itself, so perfect pos. lin. relationship), and the matrix is symmetric, so only the lower triangle is shown

**Feature vs feature: noticeable patterns**
1. **Same-day market move**
    - AIQ / QQQ / SMH 1-day returns: r = 0.87 to 0.93
    - All three are strongly negative with VIX 1-day change (r = -0.64 to -0.71) --> stocks up = fear down
    - Overnight gap also belongs here (r = 0.58 to 0.65), since the gap is part of the day's return
    - AIQ vs QQQ = 0.93 because their holdings overlap heavily (big tech)
2. **Medium-term trend**
    - 20-day return / Dist_50D_MA / RSI: r = 0.74 to 0.87
    - All three measure the same thing: "has the price been rising over the past few weeks?"
3. **Volatility / fear**
    - 20-day volatility vs VIX level: r = 0.68
    - Moderately negative with the trend group (r = -0.26 to -0.47) --> uptrends are calm while sell-offs are volatile

**Feature vs target (last row)**
- Every |r| <= 0.04, below the noise threshold
- No single feature has a linear relationship with next-day direction

**Decisions this led to**
- **Redundancy** --> L2 regularization in logistic regression (and/or replace AIQ's 1-day return with its excess return over QQQ, or use PCA)
- **No linear signal** --> expect results near 54.8% baseline (found in target balance) --> try nonlinear models (RBF SVM, neural net), since Pearson only detects straight-line relationships

#### Feature Distributions ####
**Bell-shaped vs skewed**
- Bell-shaped (symmetric) --> values cluster in the middle, thin out evenly on both sides, extremes are rare (minimal outliers)
- Skewed --> values pile up on one side with a long tail on the other
    - Right skew --> long tail to the right (a few very large values)
    - Left skew --> long tail to the left (a few very negative values)
- Rule of thumb: |skew| < 0.5 symmetric, 0.5 to 1 moderate, > 1 strong
- Note: x-axis is trimmed to the 0.5th to 99.5th percentile --> most extreme days are hidden (COVID crash / Fed meetings / tariff announcements); skew is computed on ALL data

  - **Roughly bell-shaped (|skew| < 0.5)** --> AIQ 1D / 5D / 20D return, Dist_50D_MA, RSI, QQQ 1D return, SMH 1D return
  - **Strongly right-skewed** --> Rel_Volume (4.60), VIX_Level (2.81), VIX_1D_Change (2.06), 20D_Volatility (1.81)
  - **Left-skewed by one outlier** --> Overnight_Gap (-2.00), from the -16.6% COVID gap (2020-03-16), hidden by the trimmed axis
  - **Discrete** --> Up_Day_Streak: counts, almost no 0s, each step outward ~half as common; range -8 to +14
  - **Target** --> 54.8% up / 45.2% down | baseline = 54.8%

**Why skew is a problem** --> extreme tail days dominate distances (SVM) and weights (LR, NN) --> most days get squeezed together

**Scale problem** --> std ranges from 0.0067 (20D_Volatility) to 16.3 (RSI), need to standardize data to have everything fit in same "space"

**Decisions this led to** (order: log --> clip --> standardize)
1. Log transform right-skewed features --> log(x): Rel_Volume, VIX_Level, 20D_Volatility; log1p(x): VIX_1D_Change (can be negative)
2. Clip all features at train-set 1st/99th percentiles (handles Overnight_Gap outlier without deleting the day) --> Up_Day_Streak instead clipped to +/-5
3. Standardize (z = (x - mean) / std) --> every feature mean 0, std 1; fit on train only
    --> IMPORTANT: standardizing changes scale, NOT shape, which is why steps 1-2 come first
4. No resampling --> no need to change how many examples each class has since data is relatively balanced (1140 up, 942 down), and creates the baseline for us, as well as each day being important

#### Features By Target ####
**How to read it**
- each panel splits days by what happened **next**: before an Up day (blue) vs before a Down day (orange); dashed = class mean
- If feature is predictive --> two curves would be separated
- t-test, p-value --> chance of seeing this big a gap between the Up and Down means from random noise alone --> p < 0.05 = significant

**Findings**
- Curves overlap almost completely in every panel --> class means are nearly identical
- All 13 p-values > 0.05 --> no feature's mean differs significantly before Up vs Down days
    - Closest: Overnight_Gap (p = 0.066) --> tells us (not confidently) that days opening with a bigger gap up were slightly more likely to be followed by a down day
- No nonlinear signal either --> unlike correlation, the full distributions would show differences in shape (not just mean) between Up and Down days, yet the curves match almost exactly. Confirms the correlation matrix's target row are all |r| <= 0.04

**Decisions this led to**
- No single feature separates the classes --> any signal must come from feature *combinations*, which opens the discussion to nonlinear models (RBF SVM, neural net) even more
- Keep all features (none stand out to keep or drop based on this figure) --> results will probabilty stay close to baseline of 54.8%

#### Up Rate By Decile ####
**How to read it**
1. Sort all 2,082 days by that feature's value, lowest to highest.
2. Split them into 10 equal groups called deciles, about 208 days each.
    - --> Decile 1 = the 10% of days with the lowest values.
    - --> Decile 10 = the 10% with the highest values.
3. For each group, the bar shows what % of those days were followed by an up day.

In summary, each bar is a representation of: when this feature was in a given 10% slice of its values, how often did AIQ close up the next day?

| Pattern across deciles 1 --> 10 | Meaning |
|---|---|
| **Staircase going up** | Higher values --> more Up days the next day (positive relationship) |
| **Staircase going down** | Higher values --> more Down days the next day (negative relationship) |
| **U-shape (high at both ends, low in the middle)** | Extreme values in *either* direction matter --> nonlinear, which correlation would miss |
| **Upside-down U** | Middle values matter, extremes don't --> also nonlinear |
| **Only one end differs** | Threshold effect, e.g. "only the most extreme 10% of days matter" |
| **Random bumps around the dashed line, no shape** | No relationship, just noise |

**Findings**
- Every bar stays close to the 54.8% base rate (between ~47% and ~61.5%)
- No panel shows a staircase, U-shape, or threshold effect --> bars jump up and down between neighboring deciles instead of following a pattern (makes sense since there are no real patterns in markets)
    - Faint hints (ex. RSI deciles 1 vs 10) are likely noise and can't be accounted for as solid evidence
- Confirms no single feature predicts next-day direction, linearly or nonlinearly

**Decisions this led to**
- Preprocessing unchanged --> deciles are rank-based, and log/clip/standardize preserve rank order (done in preprocessing)
  - IMPORTANT: preprocessing makes features usable but cannot create signal
- Any signal must come from feature combinations (as shown in other graphs as well) 

## D. Supervised Modeling ##

### Setup (applies to all three models) ###
 
#### Data splits #### 

**chronological, no shuffling, since stock data is ordered in time**
 
| Split | Dates | Rows | Always-up accuracy |
|---|---|---|---|
| Train | 2018-07-26 to 2023-12-29 | 1,367 | 54.57% |
| Validation | 2024-01-02 to 2024-12-31 | 252 | **54.76%** |
| Test | 2025-01-02 to 2026-11-05 | 463 | held back |
 
- **Fixed validation year vs k-fold** --> shuffled k-fold would've mixed future days into training becoming a sort of "seeing into the future", so we opted to use one later year as validation instead
- **Test set is never used for training or tuning** --> every model is trained on train and scored on train + validation only --> test set is used once on the final selection model only
- **baseline to beat** --> validation accuracy is **54.76%** (always guessing "up")

#### Metrics ####
**class 1 (next day up) as the positive class**
- accuracy  --> % of all days predicted correctly
- precision --> of all predicted up days, how many actually went up
- recall    --> of all up days, how many did the model catch
- F1        --> balance of precision and recall

#### Feature Transformations ####
**Same 3 transformations for each method + base models**

Note: Scaling counts as preprocessing, not as one of the 3 transformations

| Transformation | Features | Why (from EDA + baselines) |
|---|---|---|
| none | 13 | Base model: the preprocessed features as is |
| poly_2 | 104 (13 originals + 13 squares + 78 pairwise products) | EDA showed no single feature predicts the target --> any signal must come from **feature combinations** (e.g., a down day means something different when VIX is high) |
| poly_3 | 559 | Adds cubes and 3-way products --> more model complexity --> see how far complexity can go before variance takes over |
| pca | 9 | The correlation matrix showed redundant groups (r up to 0.93) --> PCA turns them into uncorrelated components |

- After `PolynomialFeatures` --> squares and products are no longer mean 0, std 1 --> **standardize again** | otherwise regularization would penalize them unevenly
- Each transformation is fit on train only (inside a scikit-learn pipeline), then applied to validation so no leakage occurs

**PCA details** --> kept **9 of 13 components** --> explains **96.0%** of the variance (we were looking for at least 95%)
    - PC1 (39.1%) --> same-day market move + short-term momentum: AIQ / QQQ / SMH 1-day returns, up-day streak, 5-day return (VIX change negative)
    - For more PCA details visit [PCA.md](PCA.md)

#### Regularization values (6 per transformation) #### 
 
| Model | Parameter | Values | Direction |
|---|---|---|---|
| Logistic regression | C = 1/λ (L2) | 0.001, 0.01, 0.1, 1, 10, 100 | smaller C = stronger regularization |
| SVM | C | 0.001, 0.01, 0.1, 1, 10, 100 | smaller C = stronger regularization |
| Neural network | alpha (L2) | 0.0001, 0.001, 0.01, 0.1, 1, 10 | larger alpha = stronger regularization |

- Values are spaced by factors of 10 so it covers weak levels of regularization and strong levels of regularization (and the inbetween)

**Total** --> 3 models x 4 feature sets x 6 regularization values = **72 models**

### Model 1: Logistic Regression ###

#### Base Model ####
| Split | Accuracy | Precision | Recall | F1 | Predicted up |
|---|---|---|---|---|---|
| Train | 56.18% | 56.46% | 86.06% | 68.19% | 83.2% |
| Validation | 55.56% | 57.39% | 73.19% | 64.33% | 69.8% |

- Train and validation accuracy are almost the same, and both are barely above the always-up rate --> **high bias (underfitting)** (or little to no linear signal)
- 1D_Return (−0.28): a big up day today makes up tomorrow slightly less likely (mean reversion)
- VIX_Level (+0.18): higher fear today makes up tomorrow slightly more likely
- 20D_Volatility (−0.18): recent turbulence makes up slightly less likely.

**Decisions this led to**
- High bias --> add model complexity with **polynomial features** (degree 2, then degree 3)
- Collinear features --> Coefficients aren't reliable alone --> 1D_Return, QQQ_1D_Return, SMH_1D_Return have high correlation (r=0.87-0.93) --> model can split weight between them arbitrarily --> try **PCA** as 3rd transformation to fit these into 1 feature
- Use `max_iter=5000` so every model converges (no convergence warnings in any of the 24 runs)

#### Results (24 models) ####
 
Val = 2024 validation year. Always-up accuracy on validation = **54.76%**.
| Transformation | C | Train Acc | Val Acc | Val Precision | Val Recall | Val Predicted Up |
|---|---|---|---|---|---|---|
| none | 0.001 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| none | 0.01 | 55.38% | 55.16% | 55.14% | 97.10% | 96.4% |
| none | 0.1 | 55.52% | 53.17% | 55.32% | 75.36% | 74.6% |
| none | 1 | 56.25% | 55.56% | 57.39% | 73.19% | 69.8% |
| none | 10 | 56.18% | 55.56% | 57.39% | 73.19% | 69.8% |
| none | 100 | 56.11% | 55.56% | 57.39% | 73.19% | 69.8% |
| poly_2 | 0.001 | 56.40% | 56.35% | 56.03% | 94.20% | 92.1% |
| poly_2 | 0.01 | 58.89% | 54.37% | 55.78% | 80.43% | 79.0% |
| poly_2 | 0.1 | 61.08% | 53.57% | 56.21% | 68.84% | 67.1% |
| poly_2 | 1 | 61.38% | 51.98% | 55.28% | 64.49% | 63.9% |
| poly_2 | 10 | 61.45% | 51.59% | 55.06% | 63.04% | 62.7% |
| poly_2 | 100 | 61.52% | 51.59% | 55.06% | 63.04% | 62.7% |
| poly_3 | 0.001 | 60.28% | 55.95% | 55.74% | 94.93% | 93.3% |
| poly_3 | 0.01 | 66.35% | 56.35% | 57.37% | 78.99% | 75.4% |
| poly_3 | 0.1 | 71.84% | 51.59% | 55.00% | 63.77% | 63.5% |
| poly_3 | 1 | 77.47% | 54.76% | 57.79% | 64.49% | 61.1% |
| poly_3 | 10 | 80.18% | 49.21% | 53.42% | 56.52% | 57.9% |
| poly_3 | 100 | 82.88% | 49.21% | 53.52% | 55.07% | 56.3% |
| pca | 0.001 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| pca | 0.01 | 54.50% | 55.16% | 55.10% | 97.83% | 97.2% |
| **pca** | **0.1** | **54.35%** | **57.14%** | **56.64%** | **92.75%** | **89.7%** |
| pca | 1 | 54.21% | 55.95% | 56.05% | 90.58% | 88.5% |
| pca | 10 | 54.13% | 55.95% | 56.05% | 90.58% | 88.5% |
| pca | 100 | 54.13% | 55.95% | 56.05% | 90.58% | 88.5% |

Full table (with train precision / recall / F1): `src/Results/logistic_regression_results.csv`
 
 **Logistic regression vs C (regularization hyperparameter)**
![Logistic regression accuracy vs C](src/Figures/logistic_regression_accuracy_vs_C.png)


#### Understanding the results ####
 
**Very strong regularization (C = 0.001)**
- None and pca predict "up" on **100%** of days --> accuracy equals the always-up rate exactly
- C that small shrinks every weight to almost 0, so only the intercept is left --> intercept just encodes "up is more common" so always chooses up
- Too much regularization --> maximum bias --> model ignores features entirely

**none/base model (13 features)**
- Train ~56% | validation ~55 to 56% | nearly flat once C >= 1
- Small gap between train and validation at every C --> not overfitting, but instead the model is limited by bias/lack of linear signal
- Regularization barely matters here because the model is already simple

**poly_2 (104 features)**
- As C grows --> train accuracy rises (56.4% --> 61.5%) | validation accuracy falls (56.4% --> 51.6%)
- overfitting --> extra interaction terms fit noise in the training years that don't repeat in 2024 (validation set)
- Only the most regularized version (C = 0.001) generalizes --> train and validation are equal at 56.4% --> slightly above the baseline

**poly_3 (559 features)**
- Obviously overfitting --> train accuracy climbs from 60.3% to 82.9% | validation drops to 49.2% (worse than the always-up baseline)
- C = 0.01 (strong regularization) --> validation is 56.4% (2nd best result)
- More complexity + strong regularization can still generalize
- More complexity + weak regularization memorizes training data (overfits)
- Supports EDA conclusion: adding feature combinations raises training accuracy but not validation accuracy --> fits noise not general structure

**pca (9 features)**
- Best validation result overall --> **57.14% at C = 0.1**
- Train accuracy (54.4%) is slightly below the training always-up rate (54.6%) and its own validation accuracy (57.1%) --> no sign of overfitting
- Removing redundant dimensions made the model simpler and more stable --> reduces extra noise

**Precision / recall**
- Recall and "% predicted up" move with C --> 
    - Strong regularization predicts up (almost) every day --> recall ~100% | precision ~base rate 
    - Weaker regularization + more features --> model predicts down more often (poly_3 at C = 100 predicts up only 56% of days) --> extra down calls are mostly wrong (precision does not improve (53.5%))
- Validation precision never goes far above ~57% --> model is never far off from the always-up baselin (no reliable model yet)

#### Takeaways ####
 
- **Best logistic regression model: PCA, C = 0.1 --> 57.14% validation accuracy** (vs 54.76% always-up)
- Standard error of accuracy near 55% on 252 days is ~3.1 points, so the increased 2.4 percentage points accuracy is within the noise
- Best PCA model predicts up on 89.7% of days --> close to always-up baseline (100% up) even with changes
- No logistic regression setup reliably beats the always-up baseline --> consistent with EDA (no feature had a significant relationship with next-day direction)
- Bias / variance summary:
  - none / pca --> low variance (train ≈ validation) --> limited by bias or lack of signal --> underfitting
  - poly_2 / poly_3 with weak regularization --> high variance (big train / validation gap) --> overfitting
  - Strong regularization fixes the variance but pushes the model back toward always guessing up
 
 ### Model 2: Support Vector Machine ###

#### Setup ####
- `SVC` uses an **RBF kernel** by default, but not only is that a transformation in itself, but we then wouldn't be able to tell which transformation caused a result (if stacked)
- **Linear kernel** --> our 3 transformations stay the only feature maps, it matches the SVM base model, and the comparison with logistic regression stays fair
- No `max_iter` cap (scikit-learn default = run until converged)
    - This made the weak regularization stop on slower models and not let them fully converge

#### Base Model ####
**Linear kernel, C = 1, no transformation**
 
| Split | Accuracy | Precision | Recall | F1 | Predicted up |
|---|---|---|---|---|---|
| Train | 54.57% | 54.57% | 100.00% | 70.61% | 100.0% |
| Validation | 54.76% | 54.76% | 100.00% | 70.77% | 100.0% |
 
- Predicts "up" on **100%** of days --> accuracy is exactly the always-up baseline on both train and validation
- We found that there is no clean boundary between up and down days (94% of training days are support vectors)
- Every coefficient is essentially 0 (largest |w| = 0.0003) and intercept at ~1 --> every day gets same score so everyday becomes up
- **High bias (underfitting)** --> train and validation accuracy are both low and around the same (~54.6%)

**Decisions this led to**
- High bias --> add model complexity with **polynomial features** (degree 2, then degree 3), same as logistic regression
- Correlated feature groups --> try **PCA** as the 3rd transformation
- Sweep C from 0.001 to 100 to see if any amount of regularization changes the "always up" behavior

#### Results (24 models) ####
 
Val = 2024 validation year. Always-up accuracy on validation = **54.76%**.
 
| Transformation | C | Train Acc | Val Acc | Val Precision | Val Recall | Val Predicted Up |
|---|---|---|---|---|---|---|
| none | 0.001 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| none | 0.01 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| none | 0.1 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| none | 1 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| none | 10 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| none | 100 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| poly_2 | 0.001 | 55.16% | 54.37% | 54.58% | 99.28% | 99.6% |
| poly_2 | 0.01 | 58.38% | 54.76% | 55.22% | 92.03% | 91.3% |
| poly_2 | 0.1 | 60.57% | 52.78% | 54.59% | 81.88% | 82.1% |
| poly_2 | 1 | 63.13% | 53.17% | 55.26% | 76.09% | 75.4% |
| poly_2 | 10 | 63.57% | 50.40% | 53.48% | 72.46% | 74.2% |
| poly_2 | 100 | 63.94% | 50.79% | 53.76% | 72.46% | 73.8% |
| **poly_3** | **0.001** | **58.52%** | **55.95%** | **55.47%** | **99.28%** | **98.0%** |
| poly_3 | 0.01 | 65.54% | 55.95% | 56.16% | 89.13% | 86.9% |
| poly_3 | 0.1 | 74.03% | 55.95% | 57.99% | 71.01% | 67.1% |
| poly_3 | 1 | 80.83% | 50.40% | 54.09% | 62.32% | 63.1% |
| poly_3 | 10 | 83.39% | 50.00% | 53.66% | 63.77% | 65.1% |
| poly_3 | 100 | 86.98% | 50.00% | 53.95% | 59.42% | 60.3% |
| pca | 0.001 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| pca | 0.01 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| pca | 0.1 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| pca | 1 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| pca | 10 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
| pca | 100 | 54.57% | 54.76% | 54.76% | 100.00% | 100.0% |
 
Full table (with train precision / recall / F1): `src/Results/svm_results.csv`
 
**SVM accuracy vs C (regularization hyperparameter)**
![SVM accuracy vs C](src/Figures/svm_accuracy_vs_C.png)

#### Takeaways ####
 
- **Best SVM model --> poly_3, C = 0.001 --> 55.95% validation accuracy** (vs 54.76% always-up)
- **Three settings tied at 55.95%** --> poly_3 at C = 0.001, 0.01, 0.1 --> chose **C = 0.001** since its the most regularized (simplest) model --> fits the training data the least (58.5% train vs 74.0% at C = 0.1) and is least likely to be overfitting
- The best model predicts "up" on 98.0% of days
- **SVM never beats logistic regression** 
- Bias / variance summary:
  - none / pca --> high bias: SVM collapses to always guessing up at every C
  - poly_2 / poly_3 with weak regularization --> high variance (big train / validation gap) --> overfitting
  - Strong regularization fixes variance but pushes model back towards always guessing up
