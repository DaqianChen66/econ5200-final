# AI Methodology Appendix

Daqian Chen | ECON 5200

I used OpenAI Codex to develop and check my analysis of Chicago rideshare bills and recorded tips. The requests and answers below are English summaries of our conversations and follow-up analysis. The calculations appear in Parts 2 and 3 of Final_Analysis.ipynb.

## 1. Which trips were eligible for the fee?

Prep. I first considered rush hour as an instrument for the bill. Commuters may have different tipping habits, which could link rush hour directly to tipping.

Request. How should I code eligibility for Chicago's January 6, 2026 fee expansion?

AI Answer. Define NewArea as one if either endpoint of a ride is in a newly covered tract. Define Post as one on or after January 6, 2026. Within the eligible daytime sample, set Z = NewArea x Post. Trips in the new area before the expansion and comparison trips in either period have Z = 0. This gives a comparison of changes in bills across the two areas.

Iterate. I asked Codex to check the rule against both trip endpoints and the pickup date. I restricted the main sample to completed, nonshared rides starting from 7 a.m. to before 9 p.m.

Mechanism check. Of 16,395 rides, 7,623 touched the new area before the expansion and 6,903 did so afterward. The comparison group had 867 rides before and 1,002 afterward. Only the 6,903 newly eligible rides received Z = 1.

Evaluate. I used Z = NewArea x Post. The outcome equals one when the published tip is positive. Cash tips and small tips rounded to zero remain unobserved.

## 2. Where did the first stage come from?

Prep. Average bills rose by only $0.107 in the new area and fell by $1.009 in the comparison area. A classmate asked whether shorter trips explained the decline.

Request. Does the decline persist after accounting for trip mix? How much of the adjusted gap comes from fares and extra charges?

AI Answer. The decline persists after controlling for observed trip characteristics. The adjusted first stage is +$1.152, consisting of a +$1.313 change in extra charges and a -$0.161 change in fare, relative to comparison rides. The additional charges account for the positive first stage. Changes in demand, discounts or unobserved trip characteristics could still explain part of the fare decline.

Iterate. I asked Codex to compare bills per mile, adjust for trip characteristics and estimate each bill component using the same sample and fixed effects.

Mechanism check. In the comparison group, total bills divided by total miles fell from $9.915 to $9.287. The decline was still $1.139 per ride after adjusting for route, hour of week, distance and duration. Across groups, the adjusted increase in extra charges of $1.313 and the relative fare decline of $0.161 sum to the $1.152 first stage.

Evaluate. The conventional F statistic was 31.88 and the partial R-squared was 0.0020. Extra charges explain the positive relative shift. The cause of the comparison group's fare decline remains uncertain.

## 3. Could a visible fee change tipping directly?

Prep. A rider who sees a city fee might feel they have already paid extra and tip less, even if the total bill stays the same.

Request. Before the expansion, did fares and extra charges have the same association with the probability of a recorded tip?

AI Answer. Estimate a linear probability model with fare and extra charges as separate regressors, controlling for route, date and hour of week. Test whether the two coefficients are equal. The corrected results show a difference of -0.6110 percentage points per dollar, with extra charges having the lower slope (p = 0.0219). This provides a reason to examine fee presentation, although the observational comparison cannot establish a direct causal effect of fees.

Iterate. The first AI-generated regression produced a rank warning and a p-value near 1. Codex revised the calculation to remove route, date and hour-of-week effects from the outcome and both price components before estimating the two slopes together.

Mechanism check. Across 8,490 pre-policy rides, the slopes were +0.4485 percentage points per dollar for fares and -0.1625 for extra charges. Codex checked the difference using the covariance between the slopes and clustering by pickup date. Dividing -0.6110 by its standard error of 0.2564 gives t = -2.38 and a two-sided p-value of 0.0219.

Evaluate. I discarded the initial test. The revised result suggests different associations, but one instrument cannot identify two separate causal effects. If a visible fee discourages tipping directly, the positive first stage implies downward bias in the IV estimate.

## 4. Would a different time window change the recommendation?

Prep. I wanted to know whether the pricing recommendation depended on the number of weeks included around the expansion.

Request. How stable is the IV estimate across time windows, and would the recommendation still make sense at the lower confidence limit?

AI Answer. The estimated effect is positive in all three daytime windows, but its magnitude and statistical significance vary. The primary estimate of +3.47 percentage points per dollar has a 95% confidence interval of -0.65 to +7.59. At the lower limit, an increase in the bill could reduce recorded tipping. A small randomized pricing test is therefore a reasonable next step before applying a broad pricing change.

Iterate. I kept 42 days on each side as the primary window and asked Codex to compare 28 and 56 days. I also checked prices during untaxed hours.

Mechanism check. Dividing the adjusted tipping change of 3.9935 percentage points by the $1.1518 first stage gives 3.47 percentage points per dollar. The date-clustered 95% interval runs from -0.65 to +7.59. The 28-day estimate was 4.66 (p = 0.031), and the 56-day estimate was 2.76 (p = 0.159). At night, relative bills fell by $0.963 (p = 0.022).

Evaluate. I retained all three windows. The night result raises doubts about local price trends. At the lower confidence limit, a one-dollar increase could mean about seven fewer recorded tips per thousand rides. I recommend a small randomized discount trial that tracks both ride completion and tipping.
