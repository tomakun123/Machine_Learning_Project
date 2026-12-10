**PCA breakdown**
 
How PCA works, in short:
1. Features that move together (like AIQ / QQQ / SMH returns) carry mostly the same information (as seen in section C of README)
2. PCA finds the direction in the data with the most spread, and turns it into a new feature called **PC1** (principal component 1) --> PC1 is a weighted mix of all 13 original features
3. Finds the next direction with the most spread that is **uncorrelated** with PC1 --> **PC2**, then PC3, and so on, up to the 13 components we have
4. The components are ranked by how much of the data's variation they explain. We keep the fewest components that together explain **at least 95%**, and drop the rest --> keep almost all information while dropping redundant directions and noise
5. The model is then trained on the kept components instead of the original 13 features (in this case 9 components)
 
Result: **9 of 13 components kept, explaining 96.0% of the variation** (8 would only reach 93.9%)

| Component | % of variation | Cumulative % | Built mostly from | What it measures | Matches Section C group |
|---|---|---|---|---|---|
| PC1 | 39.1% | 39.1% | AIQ / QQQ / SMH 1-day returns, up-day streak, 5-day return (VIX change in the opposite direction) | How big today's market move was | Same-day market move |
| PC2 | 21.8% | 60.9% | Dist_50D_MA, 20-day return, RSI (20-day volatility and VIX level in the opposite direction) | Calm uptrend vs volatile sell-off | Medium-term trend + volatility |
| PC3 | 9.7% | 70.6% | VIX level, 20-day volatility | How fearful / volatile the market is | Volatility / fear |
| PC4 to PC9 | 25.4% | 96.0% | Smaller mixes of what's left over | Kept | |
| PC10 to PC13 | 4.0% | 100% | Mostly noise | **Dropped** | |

- "Opposite direction" = negative weight in the mix (e.g., PC1 is high when stocks rally and VIX falls)
- The first 3 components line up with the 3 redundant feature groups from the correlation matrix, which confirms that redundancy is what PCA compressed
- PCA never looks at the target, so PC1 is the biggest pattern in the **features** (not necessarily the most useful one for predicting tomorrow)