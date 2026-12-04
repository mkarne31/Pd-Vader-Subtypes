# Statistical validity of the cluster-by-biomarker analysis: methods literature

According to PubMed, Crossref and OpenAlex records, every citation below was checked for title, journal, year and DOI. Verification level per finding: **[FT]** read in full text; **[ABS]** from the abstract; **[SNIP]** record verified, wording seen only in a search summary (approximate); **[REC]** record verified, content not re-read. "Inferences" are my own arithmetic on published formulas, not results from the papers. Research was stopped early; unverified items are listed under Gaps.

## 1. Hard cluster labels as predictor or outcome

### Takeaway
Treating assigned classes as known shrinks the class-to-external-variable association, more so with more classification error, and naive standard errors are too small; hard labels are tolerated only at entropy of about 0.8 or more.

### Cited Findings
- Three-step approaches "underestimate the relationships between covariates and class membership"; "the larger the amount of classification error ... the larger the downward bias" [FT of Vermunt; REC for Bolck] — [Bolck, Croon, Hagenaars 2004, Political Analysis 12:3-27](https://doi.org/10.1093/pan/mph001); [Vermunt 2010, Political Analysis 18:450-469](https://doi.org/10.1093/pan/mpq025)
- Simulation, true effect 2: hard-assignment estimates about 0.6, 1.1 and 1.7 at misclassification of 31%, 15% and 4% (entropy R-squared .36, .65, .90), unchanged from N = 500 to 10,000 [FT; table reconstructed from text extraction of the [author PDF](https://jeroenvermunt.nl/lca_three_step.pdf)] — [Vermunt 2010](https://doi.org/10.1093/pan/mpq025)
- Distal outcome with class means 0 and 0.7: uncorrected bias .10/.16/.22 at entropy 0.7/0.6/0.5, CI coverage .76/.50/.24 (N = 500). Corrected methods fail when the external variable has omitted direct effects on the indicators (bias 0.25-0.76) [FT] — [Asparouhov & Muthén, Mplus Web Note 15](https://www.statmodel.com/examples/webnotes/webnote15.pdf); [SEM 2014;21:329-341](https://doi.org/10.1080/10705511.2014.915181)
- Use hard labels "only if the entropy is 0.80 or greater"; standard errors are underestimated, so use "a more stringent criterion than the 5% level"; below 0.60 no method worked [FT] — [Clark & Muthén, unpublished](https://www.statmodel.com/download/relatinglca.pdf)

### Inferences
- With nondifferential label error the group difference is multiplied by PPV + NPV - 1: for a 35% fast class, 5/10/15/20% mislabelled gives 0.88/0.77/0.67/0.56. The null test stays valid; power and interval honesty are lost.

### Gaps
- Bakk et al. 2013 and Bakk & Kuha 2021 not read. No simulation exists for deep-clustering labels. The project's entropy or classification table is unknown.

**Verdict:** estimates are attenuated by an unknown factor (plausibly 0.6-0.9); positives are not manufactured, nulls are weakened.

## 2. Dichotomising a continuum

### Takeaway
A two-group split of a normal trait multiplies its correlations by h/√(pq), about 0.76-0.79 for 30/70 to 40/60 splits, equivalent to discarding about 40% of the sample.

### Cited Findings
- Factor is .798 at the mean (variance explained × .637); "effective loss of sample size resulting from a median split will be consistently close to 36%", "becoming greater when the point of dichotomization deviates from the mean" [FT] — [MacCallum et al. 2002, Psychol Methods 7:19-40](https://doi.org/10.1037/1082-989x.7.1.19)
- Median split "reduces power by the same amount as would discarding a third of the data" [SNIP] — [Altman & Royston 2006, BMJ 332:1080](https://doi.org/10.1136/bmj.332.7549.1080)
- "considerable loss of power and residual confounding"; "data-derived 'optimal' cutpoint leads to serious bias" [ABS] — [Royston, Altman, Sauerbrei 2006, Stat Med 25:127-141](https://doi.org/10.1002/sim.2331)
- Groups from dichotomisation "may bear little or no resemblance" to real latent classes; class claims need taxometric support [FT] — [MacCallum et al. 2002](https://doi.org/10.1037/1082-989x.7.1.19)

### Inferences
- Formula applied: 40/60 gives 0.789 (38% of sample lost); 35/65 gives 0.777 (40%); 30/70 gives 0.759 (42%, 1.74 times the sample needed). Combined with slope reliability of 0.5-0.8 (section 4), the effective sample is roughly 30-50% of nominal.
- The optimal-cutpoint bias does not apply, since the cut was not chosen on the biomarkers. Regressing biomarkers on the continuous progression score is the natural sensitivity analysis.

### Gaps
- Assumes normality and linearity; actual cluster proportions per analysis set unknown.

**Verdict:** a valid but inefficient test of association with progression speed; no evidence of discrete subtypes.

## 3. Post-clustering inference ("double dipping")

### Takeaway
Type I inflation arises when the tested variables also formed the clusters; biomarkers that were never inputs can be tested classically, subject to ordinary confounding.

### Cited Findings
- Clustering-defined groups give "an extremely inflated type I error rate" for classical tests [ABS] — [Gao, Bien, Witten, JASA 2024;119:332-342](https://doi.org/10.1080/01621459.2022.2116331)
- Inference is invalid "whenever the results statistics are not inherently independent of the selection criteria under the null hypothesis" [ABS] — [Kriegeskorte et al. 2009, Nat Neurosci 12:535-540](https://doi.org/10.1038/nn.2303)
- Valid fixes work by making test data independent of clustering data [ABS] — [Neufeld et al., Biostatistics 25:270-287](https://doi.org/10.1093/biostatistics/kxac047)
- If clustering does not force differences on the tested variable, the t-test controls type I error; external variables are not treated explicitly [FT of arXiv version] — [Hivert et al. 2024, CSDA 193:107916](https://doi.org/10.1016/j.csda.2023.107916)

### Inferences
- Under the null the label depends only on progression data, so the independence condition holds. Remaining threats: unadjusted shared causes (enrolment era, follow-up length, site, batch), label error tied to those, covariates inside the slope model, informative dropout, and choosing the clustering solution after viewing biomarkers.

### Gaps
- No paper states the external-variable case as a theorem. Whether labels were fixed before biomarkers were examined is a project fact.

**Verdict:** double dipping does not apply; the tests are valid tests of association with the label.

## 4. Slope-based labels with unequal follow-up

### Takeaway
Empirical-Bayes slopes shrink toward the mean, most for patients with little data, and slope reliability rises steeply with follow-up length, so labels of short-follow-up patients are much noisier.

### Cited Findings
- EB estimates "are biased toward zero"; shrinkage and reliability depend on residual variance, random-effect variance and "number of within-person observations"; they "produce biased regression coefficients when used as predictors" [ABS] — [Liu, Kuppens, Bringmann 2021, Assessment 28:845-857](https://doi.org/10.1177/1073191119885019)
- Growth-rate reliability = slope variance / (slope variance + error variance / SST); five waves over 4 years give SST 10, over 8 years 40; example reliability .06 at three years versus .42 at ten [FT] — [Rast & Hofer 2014, Psychol Methods 19:133-154](https://doi.org/10.1037/a0034524)
- Using EB effects as observed predictors gives "underestimation of regression coefficients" [ABS] — [Liu & Rhemtulla 2022, BJMSP 75:158-181](https://doi.org/10.1111/bmsp.12253)
- Regression to the mean grows "with increasing measurement error" [ABS] — [Barnett et al. 2005, Int J Epidemiol 34:215-220](https://doi.org/10.1093/ije/dyh299)

### Inferences
- With annual visits SST is 5 at 3 years and 60 at 8 years: slope error variance is 12 times larger. Reliability of 0.90 at 8 years implies about 0.43 at 3 years.
- Shrinkage toward the mean makes short-follow-up patients less likely to reach the fast tail, so label error is tied to enrolment era and assay version. Check fast proportion by follow-up length, and label stability after truncating long records to 3 years.

### Gaps
- No closed-form misclassification rate found; model variances not available.

**Verdict:** newer patients' labels are less reliable and biased toward "slow"; check dependence on follow-up before trusting expanded-cohort results.

## 5. Interactions versus main effects

### Takeaway
An interaction has twice the standard error of a main effect; non-significance at this sample size says little about sex differences.

### Cited Findings
- 80% power for the overall effect gives "only 29% power to detect an interaction effect of the same magnitude"; sample size "inflated fourfold" [ABS] — [Brookes et al. 2004, J Clin Epidemiol 57:229-236](https://doi.org/10.1016/j.jclinepi.2003.08.009)
- "Any apparent lack of differential effect should be regarded with caution unless the study was specifically powered with interactions in mind"; subgroup-specific tests misled in 7-66% of simulations [ABS] — [Brookes et al. 2001, HTA 5(33)](https://doi.org/10.3310/hta5330)
- "the variance of an interaction is fourfold that of the main effect" [ABS] — [Leon & Heo 2009, CSDA 53:603-608](https://doi.org/10.1016/j.csda.2008.06.010)
- Sixteen times the sample if the interaction is half the main effect [SNIP] — [Gelman 2018](https://statmodeling.stat.columbia.edu/2018/03/15/need16/)
- Compare subgroups by z = d/√(SE1² + SE2²), not by which is significant; estimates must be independent [SNIP] — [Altman & Bland 2003, BMJ 326:219](https://doi.org/10.1136/bmj.326.7382.219)
- Sex analyses "should be reported regardless of positive or negative outcome" [FT] — [Heidari et al. 2016, SAGER](https://doi.org/10.1186/s41073-016-0007-6)

### Inferences
- Half-size interaction: power about 11%. With 35-54 fast women the detectable interaction (80% power) is about 0.6 SD against 0.3 SD for the main effect (illustrative cells 45/95/100/160).
- With a fast:female term, the "fast" coefficient is the effect in men only; reported main effects should say so or come from a model without the product term.

### Gaps
- Gelman & Stern 2006, Altman & Bland 1995, Wang 2007 and Sun 2010 verified by record only. Actual interaction estimates not supplied.

**Verdict:** the null interaction is uninformative; report estimates with intervals, not "no sex difference".

## 6. Sparse-data bias in logistic regression

### Takeaway
ML odds ratios are biased away from the null with few events or near-empty cells; Firth estimation with profile-likelihood intervals is the remedy. EPV 5.6 (28/5) is marginal; EPV 14 (70/5) is adequate.

### Cited Findings
- EPV is the smaller outcome group over coefficients excluding the intercept; ML is biased "away from zero"; at EPV 6-10 average relative bias 8.4% (maximum 31.2%), Firth 0.4% with near-nominal profile-likelihood coverage; evidence for EPV rules "is weak" [FT as extracted] — [van Smeden et al. 2016, BMC Med Res Methodol 16:163](https://doi.org/10.1186/s12874-016-0267-3)
- Below EPV 10, bias, poor coverage and a conservative Wald statistic [ABS] — [Peduzzi et al. 1996, J Clin Epidemiol 49:1373-1379](https://doi.org/10.1016/s0895-4356(96)00236-3); the rule "can be relaxed" [ABS] — [Vittinghoff & McCulloch 2007, AJE 165:710-718](https://doi.org/10.1093/aje/kwk052)
- "profile penalized likelihood confidence intervals are often preferable" to Wald [ABS] — [Heinze & Schemper 2002, Stat Med 21:2409-2419](https://doi.org/10.1002/sim.1047); method [REC] — [Firth 1993, Biometrika 80:27-38](https://doi.org/10.1093/biomet/80.1.27)
- Separation and sparse-data bias share causes: "rare outcome, rare exposures" [ABS] — [Mansournia et al. 2018, AJE 187:864-870](https://doi.org/10.1093/aje/kwx299)
- Sparse-data bias paper recommending penalised estimation [SNIP only] — [Greenland, Mansournia, Altman 2016, BMJ 352:i1981](https://doi.org/10.1136/bmj.i1981)

### Inferences
- Bias-corrected odds ratio about 0.43 (worst case 0.50), small beside the 0.18-0.89 interval. A 2-event cell adds 0.5 to the variance of any contrast using it (SE at least 0.71, 16-fold interval), so the interaction and that sex's odds ratio are not estimable.
- Winner's curse at SE 0.41: true odds ratio 0.5 means 40% power and 1.6-fold exaggeration; 0.6 means 24% and 2.0-fold.

### Gaps
- Greenland 2016 full text not retrievable; no rule quoted from it. Full 2 × 2 × 2 table not supplied.

**Verdict:** first-cohort odds ratio is fragile and probably exaggerated; rest the claim on the 70-event analysis, re-fitted with Firth intervals.

## 7. Multiple testing and families

### Takeaway
Separate adjustment of pre-declared primary and exploratory families is accepted, but exploratory results stay hypothesis-generating whether adjusted or not.

### Cited Findings
- With main and secondary comparisons defined in advance, "it may be appropriate to perform separate multiplicity adjustments in each experiment"; exploratory significant results "should clearly be labeled as exploratory" and tested "in further confirmatory studies"; state "which error rate is controlled for" [FT] — [Bender & Lange 2001, J Clin Epidemiol 54:343-349](https://doi.org/10.1016/s0895-4356(00)00314-0)
- "findings for secondary outcomes are usually treated as exploratory results"; adjustment there is "less necessary" [FT] — [Li et al. 2017, Int J Epidemiol 46:746-755](https://doi.org/10.1093/ije/dyw320)
- Controlling error in each family separately does not control it over families selected after seeing data [SNIP] — [Benjamini & Bogomolov 2014, JRSS-B 76:297-318](https://doi.org/10.1111/rssb.12028)
- "alpha adjustment is only appropriate in the case of disjunction testing" [ABS] — [Rubin 2021, Synthese 199:10969-11000](https://doi.org/10.1007/s11229-021-03276-4)
- BH procedure [REC] — [Benjamini & Hochberg 1995, JRSS-B 57:289-300](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)

### Inferences
- q = 0.012 is 2 × 0.006, a Bonferroni-of-two; 0.054 is 9 × 0.006, so this is the smallest p of all nine. The assay's 0.18 is 7 × 0.025, the smallest primary p. Nothing in the primary family passes FDR in the first cohort.

### Gaps
- CONSORT, Efron 2008, Rothman 1990 and Gelman-Hill-Yajima 2012 not read beyond record or abstract. Pre-declaration date not verified.

**Verdict:** defensible if pre-declared; report q = 0.012 beside 0.054 and call it hypothesis-generating.

## 8. Replication on overlapping samples; winner's curse

### Takeaway
Replication requires studies that each obtained their own data; re-testing the same patients with re-estimated labels is a robustness check.

### Cited Findings
- Replicability: consistent results across studies "each of which has obtained its own data" [SNIP] — [National Academies 2019](https://doi.org/10.17226/25303)
- In underpowered discovery studies "the observed effects are expected to be inflated" [ABS] — [Ioannidis 2008, Epidemiology 19:640-648](https://doi.org/10.1097/EDE.0b013e31818131e7); low power also lowers the chance that a significant result is true [ABS] — [Button et al. 2013, Nat Rev Neurosci 14:365-376](https://doi.org/10.1038/nrn3475)
- Exaggeration ratio 1.12 at 80% power; problems start "when power is less than 0.5" [FT] — [Gelman & Carlin 2014, Perspect Psychol Sci 9:641-651](https://doi.org/10.1177/1745691614551642)
- Replication "may not eliminate spurious associations due to biases shared by many studies" [ABS] — [Kraft, Zeggini, Ioannidis 2009, Stat Sci 24:561-573](https://doi.org/10.1214/09-STS290)

### Inferences
- The exploratory marker's second test reuses identical outcome values, so it adds almost no independent evidence. If its true ratio were 1.07-1.10, the observed 1.14 overstates the log effect 1.4- to 1.8-fold.
- The assay's second cohort is replication only for patients outside the first 343; analyse them separately and then pool.

### Gaps
- Overlap between cohorts and label concordance unknown; Chanock et al. 2007 criteria not read in full.

**Verdict:** the exploratory marker is not replicated; the assay is replicated only in non-overlapping patients.

## 9. Values below the limit replaced by the limit

### Takeaway
Single substitution is tolerated only at about 5-10% censoring; Tobit regression or multiple imputation is preferred.

### Cited Findings
- Substitution "can be biased unless the percentage of measurements below detection limits is small (5-10%)"; Tobit and multiple imputation are unbiased alternatives [ABS] — [Lubin et al. 2004, Environ Health Perspect 112:1691-1696](https://doi.org/10.1289/ehp.7199)
- Substitution "should generally be considered unacceptable in scientific research" [ABS] — [Helsel 2006, Chemosphere 65:2434-2439](https://doi.org/10.1016/j.chemosphere.2006.04.051)
- "The single substitution method underestimated variances"; Tobit performed well below 30% nondetects [ABS] — [Uh et al. 2008, BMC Immunol 9:59](https://doi.org/10.1186/1471-2172-9-59)

### Inferences
- Under 10% is borderline acceptable. Substituting the limit itself compresses the lower tail, understating low-end differences and slightly shrinking standard errors.

### Gaps
- No source studied substitution at the limit itself; per-cell censoring rates unknown.

**Verdict:** acceptable with a Tobit sensitivity analysis and a table of below-limit proportions by cluster and sex.

## 10. Complete-case analysis

### Takeaway
Complete-case analysis is unbiased when being measured does not depend on the biomarker value given the model covariates.

### Cited Findings
- CCA is unbiased "when the chance of being a complete case does not depend on the outcome after taking the covariates into consideration" [ABS] — [Hughes et al. 2019, Int J Epidemiol 48:1294-1304](https://doi.org/10.1093/ije/dyz032)
- In that case "CC has negligible bias and MI is biased away from the null" [ABS] — [White & Carlin 2010, Stat Med 29:2920-2931](https://doi.org/10.1002/sim.3944)
- For missing outcomes, adjusted CCA "can and should be used as the analysis of choice more often" [ABS] — [Groenwold et al. 2012, AJE 175:210-217](https://doi.org/10.1093/aje/kwr302)
- Report missing counts and reasons per variable [FT] — [STROBE elaboration](https://doi.org/10.1371/journal.pmed.0040297)

### Inferences
- The missing variable is the outcome, so missingness related to cluster, sex or age is harmless. Bias needs an unmodelled driver of both sampling and biomarker level, such as baseline severity or site.

### Gaps
- Reasons for and rates of missing CSF by cluster and era unknown.

**Verdict:** appropriate default; add a completers-versus-non-completers table.

## 11. Assay version, batch and enrolment era

### Takeaway
Batch effects mislead when batch is correlated with the comparison; stratify by assay version and adjust or restrict for era.

### Cited Findings
- Batch effects are "a major problem when ... correlated with an outcome of interest" [ABS] — [Leek et al. 2010, Nat Rev Genet 11:733-739](https://doi.org/10.1038/nrg2825)
- "it is inappropriate to combine data sets without adjusting for batch effects" [ABS] — [Johnson et al. 2007, Biostatistics 8:118-127](https://doi.org/10.1093/biostatistics/kxj037)
- With groups unevenly spread across batches, adjustment can deflate or induce group differences [ABS] — [Nygaard et al. 2016, Biostatistics 17:29-39](https://doi.org/10.1093/biostatistics/kxv027)
- Pooled biomarkers need calibration, or a two-stage per-study analysis followed by meta-analysis [ABS] — [Sloan et al. 2021, Biostatistics 22:541-557](https://doi.org/10.1093/biostatistics/kxz051)

### Inferences
- Assay version, follow-up length, label reliability and the chance of a fast label all track enrolment era, so a pooled unadjusted analysis has a built-in association. Present version-stratified estimates.

### Gaps
- No methods paper found on qualitative assay-version changes within one cohort.

**Verdict:** show the second-cohort result stratified by assay version and adjusted for era before relying on its p-value.
