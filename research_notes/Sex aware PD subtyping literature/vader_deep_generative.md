# VaDER and deep generative / deep clustering models of longitudinal patient data

Scope: (a) VaDER and its applications; (b) other deep clustering and state models of longitudinal clinical trajectories, mainly PD/PPMI; (c) deep generative models that synthesise patient data and how their fidelity is checked; (d) conditional and invariant VAEs relevant to adding sex as an input.

All 11 papers below were checked with a tool result: PubMed metadata (PMID and DOI) for 9, and WebSearch hits on the proceedings or arXiv page for the 2 ML-venue papers. Numbers marked "full text" come from the PMC full text pulled through the PubMed tool. "Ours" means the unpublished project results in the brief, cited by finding number (F1–F6).

**Citation correction:** Hähnel et al. 2024 was published in **npj Parkinson's Disease** 10:95, not npj Digital Medicine (PubMed PMID 38698004, DOI 10.1038/s41531-024-00712-3). Please fix this wherever it is cited.

## Q1. What did VaDER-based studies find (number of clusters, cluster sizes, stability, predictability from baseline), and did any report results by sex?

### Takeaway
Every VaDER study found that patients split into a large mild group and a smaller progressive group: K = 2 in PD and Huntington's disease, and K = 3 in the original PPMI analysis. The share in the progressive group varied a lot: 5.5% in Huntington's disease, 18% in PPMI and 26–27% in two other PD cohorts. Within a cohort, predicting the subtype from baseline was moderate (ROC-AUC up to 0.68). Across cohorts it was close to chance (0.56–0.61) and rose to about 0.70–0.79 once one follow-up visit was added. Only two studies looked at sex. The original VaDER paper found men over-represented in the most severe PPMI cluster. Hähnel et al. reported similar sex distributions in the two subtypes.

### Paper records (verified)

**1. de Jong J et al., 2019.** "Deep learning for clustering of multivariate clinical patient trajectories with missing values." *GigaScience* 8(11):giz134. DOI [10.1093/gigascience/giz134](https://doi.org/10.1093/gigascience/giz134); PMID 31730697.
- Design: method paper. VaDER is a Gaussian-mixture variational autoencoder with LSTM encoder and decoder that handles missing values itself. It was validated on simulated and benchmark data and then applied to ADNI (689 patients who developed dementia; ADAS-13, CDR-SB, FAQ, MMSE) and to PPMI (362 de novo PD patients diagnosed less than 2 years before baseline with at least 48 months of follow-up). The PPMI analysis used 9 variables: UPDRS total, UPDRS 1–3, TD, PIGD, RBD, ESS and SCOPA-AUT. % women was not extracted. [Source](https://doi.org/10.1093/gigascience/giz134)
- K was chosen by prediction strength (Tibshirani & Walther), comparing each k against a permutation null in 2-fold CV over 20 repeats. K = 3 was chosen for both ADNI and PPMI. Hyperparameters came from a random grid search scored on reconstruction loss. VaDER's built-in handling of missing values held up better than pre-imputation as missingness increased. [Source (full text)](https://doi.org/10.1093/gigascience/giz134)
- Sex: in PPMI, sex was the only confounder significantly associated with cluster (P = 0.0017, χ²). "Men were over-represented in cluster 1 and showed the most severe disease progression." [Source (full text)](https://doi.org/10.1093/gigascience/giz134)
- Versus ours: **consistent with F1.** Their most progressive PPMI cluster was enriched for men, as our fast subtype is (men 72.1% of fast vs 63.5% of slow; women less often fast). They used K = 3 and a different variable set, so the cluster shares are not directly comparable.

**2. Hähnel T et al., 2024.** "Progression subtypes in Parkinson's disease identified by a data-driven multi cohort analysis." *npj Parkinson's Disease* 10(1):95. DOI [10.1038/s41531-024-00712-3](https://doi.org/10.1038/s41531-024-00712-3); PMID 38698004.
- Design: 1,124 people with PD in three cohorts: PPMI n = 409 (visits 2011–2020), ICEBERG n = 154 and LuxPARK n = 561. LTJMM latent-time alignment with age at diagnosis and sex as covariates, then VaDER on UPDRS I–IV, PIGD, MoCA and SCOPA-AUT. They sampled 360 hyperparameter sets for k = 2–5. K was picked as the smallest k whose prediction strength beat the random null, which was k = 2 in every cohort. % women: reported in Supplementary Table 1, not extracted. [Source (full text)](https://doi.org/10.1038/s41531-024-00712-3)
- Sizes: the fast subtype was 18% in PPMI and 27% in ICEBERG and LuxPARK (the results section gives 26% for LuxPARK). The fast subtype progressed faster on all symptoms except tremor and RBD, and in LuxPARK had a mortality HR of 3.4 (95% CI 1.9–6.2). [Source (full text)](https://doi.org/10.1038/s41531-024-00712-3)
- Predictability: within-cohort ROC-AUC from baseline was up to 0.68 (PPMI), 0.58 (ICEBERG) and 0.67 (LuxPARK). With one follow-up visit it rose to 0.79, 0.79 and 0.67. Cross-cohort baseline AUC was 0.56 (ICEBERG) and 0.61 (LuxPARK), "close to the chance level", rising to 0.71 and 0.70 with one follow-up visit. Simulated trial enrichment cut sample size by 43% (range 0–56%). [Source (full text)](https://doi.org/10.1038/s41531-024-00712-3)
- Sex: "Both progression subtypes showed similar sex distributions" (Supplementary Table 1). Downstream analyses were adjusted for age and sex. No results were reported separately for women and men. [Source (full text)](https://doi.org/10.1038/s41531-024-00712-3)
- Versus ours: **F1 is inconsistent on the fast share.** Our fast share was 29.9% in the expanded cohort and 39% in the original cohort, against their 18%. Our expanded-cohort share sits close to their ICEBERG/LuxPARK 26–27%. **F1 is also inconsistent on sex:** they saw similar sex distributions, while we found women less often fast (gap −0.08). Their PPMI n was 409, so a gap of this size may simply have been undetectable. **F2 is consistent:** our baseline AUCs of 0.60–0.65 are close to their 0.68, and our year-1 AUCs of 0.735–0.743 are close to their 0.79. **F3 is consistent and extends their result:** their near-chance cross-cohort baseline AUCs match our finding that the baseline subtype carries almost no prognostic signal (AUC 0.52).

**3. Raschka T et al., 2024.** "Unraveling progression subtypes in people with Huntington's disease." *EPMA Journal* 15(2):275–287. DOI [10.1007/s13167-024-00368-2](https://doi.org/10.1007/s13167-024-00368-2); PMID 38841617.
- Design: Enroll-HD, n = 7,533. Same pipeline as Hähnel: trajectories aligned on a common disease timescale, then VaDER, then an ML model predicting the subtype from the first visit, with or without follow-up visits. % women was not in the abstract. [Source](https://doi.org/10.1007/s13167-024-00368-2)
- Findings: two subtypes, one large and relatively stable (n = 7,122) and one small, much faster-progressing (n = 411, about 5.5%). The subtypes were linked to CAG repeat length and differed mainly in cognition. The subtype was "predict[able] from patients' first visit only" (the AUC is not in the abstract). Sex results were not reported in the abstract. [Source](https://doi.org/10.1007/s13167-024-00368-2)
- Versus ours: **context for F1.** The same LTJMM/VaDER-style pipeline again produced K = 2 with a small fast tail, here only 5.5%. Across VaDER papers the fast share ranges from 5.5% to 39% depending on disease, cohort and settings, which fits our point that where VaDER cuts the distribution depends on settings.

**4. Nagaoka D et al., 2024.** "Identify adolescents' help-seeking intention on suicide through self- and caregiver's assessments of psychobehavioral problems: deep clustering of the Tokyo TEEN Cohort study." *Lancet Regional Health – Western Pacific* 43:100979. DOI [10.1016/j.lanwpc.2023.100979](https://doi.org/10.1016/j.lanwpc.2023.100979); PMID 38456092.
- Design: population cohort of 3,171 adolescents, with 2,344 adolescent–caregiver pairs assessed at ages 10, 12, 14 and 16. VaDER clustering of multi-informant symptom trajectories; multinomial logistic regression for predictors. [Source](https://doi.org/10.1016/j.lanwpc.2023.100979)
- Findings: five clusters: unaffected 60.5%, internalizing 16.2%, discrepant 9.9%, externalizing 9.6% and severe 3.9%. [Source](https://doi.org/10.1016/j.lanwpc.2023.100979)
- Versus ours: **context for F1.** Outside neurology, VaDER again gives one dominant mild cluster plus smaller clusters ordered roughly by severity. This pattern is compatible with a severity continuum being cut into bins.

### Cited Findings
- VaDER picks K by prediction strength against a permutation null. Both PD applications reported significance already at small k (k = 3 in de Jong; k = 2 in all three Hähnel cohorts). — [de Jong 2019](https://doi.org/10.1093/gigascience/giz134); [Hähnel 2024](https://doi.org/10.1038/s41531-024-00712-3)
- Fast or progressive shares: PPMI 18%, ICEBERG 27%, LuxPARK 26–27% (Hähnel); Huntington's disease 5.5% (Raschka); in adolescents the "severe" cluster is 3.9% (Nagaoka). — [Hähnel 2024](https://doi.org/10.1038/s41531-024-00712-3); [Raschka 2024](https://doi.org/10.1007/s13167-024-00368-2); [Nagaoka 2024](https://doi.org/10.1016/j.lanwpc.2023.100979)
- Baseline-only subtype prediction: within-cohort AUC up to 0.68; across cohorts 0.56–0.61, about chance. One follow-up visit raises it to about 0.70–0.79. — [Hähnel 2024](https://doi.org/10.1038/s41531-024-00712-3)
- Sex: men were over-represented in the most severely progressing VaDER cluster in PPMI (P = 0.0017) — [de Jong 2019](https://doi.org/10.1093/gigascience/giz134). The two progression subtypes had similar sex distributions — [Hähnel 2024](https://doi.org/10.1038/s41531-024-00712-3).

### Inferences
- The two PPMI VaDER analyses disagree on sex: de Jong found more men in the severe cluster, Hähnel found similar distributions. Our larger cohort (358 women) sides with de Jong. Combined with our smaller-cohort result, this suggests that cohorts of about 400 cannot reliably detect a sex gap of about 8 percentage points in subtype membership.
- None of the VaDER papers reported subtype reliability (stability or predictability) separately for women and men. As far as these papers go, our sex-stratified reliability analysis (F2) appears to be new.

### Gaps
- I did not find VaDER applications to COVID-19 or multimorbidity in PubMed. Searches combining "variational deep embedding with recurrence" with COVID-19 returned nothing. If such papers exist they may be outside PubMed (e.g., medRxiv). Treat this as unverified.
- I did not extract % women for de Jong, Hähnel or Raschka; it is in their supplementary tables. Raschka's prediction AUC and any sex breakdown are not in the abstract.

## Q2. How stable and reproducible are deep-clustering subtypes across seeds, hyperparameters and cohorts? Is there evidence that deep clustering splits a continuum?

### Takeaway
Deep clustering of PPMI trajectories has given different answers by method: three subtypes with a 33.9% rapid group from an LSTM, three VaDER clusters in de Jong, two with 18% fast in Hähnel, and eight dynamic states from a personalised HMM. A probabilistic state model found overlapping, non-sequential trajectories and concluded that fixed subtype labels may not capture PD progression. In a 2026 ALS study, consensus clustering over many VAE runs beat single runs, which implies single-run deep clusters are unstable. Together these support our reading that VaDER cuts a continuum, with the cut point set by hyperparameters and cohort.

### Paper records (verified)

**5. Zhang X et al., 2019.** "Data-driven subtyping of Parkinson's disease using longitudinal clinical records: a cohort study." *Scientific Reports* 9(1):797. DOI [10.1038/s41598-018-37545-z](https://doi.org/10.1038/s41598-018-37545-z); PMID 30692568.
- Design: PPMI, 466 idiopathic PD patients. Used motor, non-motor, biospecimen and imaging data. An LSTM turned each patient's time series into a representation, which was then clustered. [Source](https://doi.org/10.1038/s41598-018-37545-z)
- Findings: three subtypes. I, mild baseline with moderate motor progression: 43.1%, mean age 58.8. II, moderate baseline with mild progression: 22.9%, age 61.9. III, severe baseline with rapid progression: 33.9%, age 65.3. Progression rate was not necessarily tied to baseline severity, and motor and non-motor progression rates were not necessarily correlated. [Source](https://doi.org/10.1038/s41598-018-37545-z)
- Versus ours: **context, partly consistent with F1.** In the same database a different deep method gave a rapid group of about 34%, much closer to our 30–39% than to Hähnel's 18%. The size of the "fast" group depends on the method and its inputs.

**6. Severson KA et al., 2021.** "Discovery of Parkinson's disease states and disease progression modelling: a longitudinal data study using machine learning." *Lancet Digital Health* 3(9):e555–e564. DOI [10.1016/S2589-7500(21)00101-1](https://doi.org/10.1016/S2589-7500(21)00101-1); PMID 34334334.
- Design: PPMI, 423 early PD patients plus 196 healthy controls, up to 7 years of follow-up. A contrastive latent variable model, then a personalised input-output hidden Markov model with medication as an input. Validated in 610 PDBP patients. [Source](https://doi.org/10.1016/S2589-7500(21)00101-1)
- Findings: eight disease states, separated mainly by functional impairment, tremor, bradykinesia and neuropsychiatric measures. Terminal state 8 held 18 of 19 recorded dementia cases. 1% of patients were in state 8 at baseline and 41% by year 5. The ranking of starting states did not match the ranking of reaching state 8. The authors found "non-sequential, overlapping disease progression trajectories" and wrote that "static subtype assignment might be ineffective at capturing the full spectrum of PD progression." [Source](https://doi.org/10.1016/S2589-7500(21)00101-1)
- Versus ours: **consistent with F1 and F3.** A continuum or state-based view of progression is the authors' explicit conclusion. It also fits our finding that the baseline subtype is a weak prognostic marker (AUC 0.52), with a much stronger signal once year-1 data are added.

**7. De Mori Bajolin F et al., 2026.** "Robust end-to-end stratification of amyotrophic lateral sclerosis patients via recurrent variational autoencoder and consensus clustering." *Journal of Biomedical Informatics* 180:105059. DOI [10.1016/j.jbi.2026.105059](https://doi.org/10.1016/j.jbi.2026.105059); PMID 42235808.
- Design: a recurrent VAE built on the VaDE architecture with peephole LSTMs, which is very close to VaDER. Hyperparameters were tuned by prediction strength in 2-fold CV. The authors added consensus clustering across runs plus silhouette, Davies-Bouldin and Calinski-Harabasz indices. Tested on simulations, then applied to 3,076 ALS patients in PRO-ACT using the first 6 months of ALSFRS-R and MiToS. [Source](https://doi.org/10.1016/j.jbi.2026.105059)
- Findings: in simulations, "consensus clustering consistently outperformed single-model predictions across all noise levels". On real data it found five subgroups with median survival from 12.8 to 27.5 months. [Source](https://doi.org/10.1016/j.jbi.2026.105059)
- Versus ours: **consistent with F1 and points to a remedy.** Single VaDER-type fits are noisy enough that a near-identical architecture needed consensus over runs to be robust. Our fast share moving from 18% to 39% to 30% across settings is what that study would predict, and consensus clustering is a concrete robustness check we could add.

### Cited Findings
- On PPMI, LSTM-based subtyping gave 3 subtypes with a rapid group of 33.9% — [Zhang 2019](https://doi.org/10.1038/s41598-018-37545-z). VaDER gave k = 3 — [de Jong 2019](https://doi.org/10.1093/gigascience/giz134). VaDER after LTJMM gave k = 2 with 18% fast — [Hähnel 2024](https://doi.org/10.1038/s41531-024-00712-3). A personalised IOHMM gave 8 states — [Severson 2021](https://doi.org/10.1016/S2589-7500(21)00101-1).
- The HMM study found overlapping, non-sequential trajectories and argued against fixed subtype labels — [Severson 2021](https://doi.org/10.1016/S2589-7500(21)00101-1).
- Consensus over many recurrent-VAE clustering runs beat single runs at every noise level — [De Mori Bajolin 2026](https://doi.org/10.1016/j.jbi.2026.105059).
- Hähnel reported cross-cohort replication of the two-subtype structure, but the fast share ranged from 18% to 27% across cohorts, and baseline classifiers transferred near chance (0.56–0.61) — [Hähnel 2024](https://doi.org/10.1038/s41531-024-00712-3).
- In de Jong's VaDER evaluation, "stability" meant prediction strength against a permutation null. That tests whether some structure exists better than random labels, not whether cluster boundaries stay put across seeds or hyperparameters — [de Jong 2019](https://doi.org/10.1093/gigascience/giz134).

### Inferences
- In the VaDER papers, prediction strength is the main stability evidence. It shows clusters beat random labelling but does not test whether the split point moves across seeds or hyperparameters, which is exactly what our 18%/39%/30% result shows moving.
- The two-subtype structure replicates across cohorts while its share varies (Hähnel 18–27%, ours 30–39%). Together with Severson's overlapping trajectories, this fits a single severity or progression-rate dimension that VaDER thresholds. It fits less well with discrete biological subtypes.

### Gaps
- I found no published study that reports VaDER cluster shares across random seeds or hyperparameter sets. No paper directly tests "continuum vs discrete" for VaDER output, for example with gap statistics or mixture-vs-continuous latent-variable comparisons.
- I did not search the ML literature on deep temporal clustering in general (e.g., DTC, AC-TPC) because of the time budget.

## Q3. How do papers evaluate whether generated trajectories are realistic, and do they check subgroups?

### Takeaway
Synthetic PD trajectories from PPMI have been checked on whole-cohort marginal distributions, correlation structure (Frobenius-norm relative error), utility (train on synthetic, test on real) and expected group differences such as PD vs healthy controls or drug vs placebo. In the two papers checked, neither ran a direct real-vs-synthetic discriminator, and neither checked fidelity within sex or progression-subtype subgroups. Correlations are the weak spot: VAMBN under-estimated them and MultiNODEs over-estimated them.

### Paper records (verified)

**8. Gootjes-Dreesbach L et al., 2020.** "Variational Autoencoder Modular Bayesian Networks for simulation of heterogeneous clinical study data." *Frontiers in Big Data* 3:16. DOI [10.3389/fdata.2020.00016](https://doi.org/10.3389/fdata.2020.00016); PMID 33693390.
- Design: VAMBN, which uses HI-VAE autoencoders per module of variables plus a Bayesian network over the module encodings, with nodes for missing visits and dropout. Applied to the SP513 RCT and to PPMI: 266 variables over 11 visits and 96 months. Differentially private training was also tested. [Source (full text)](https://doi.org/10.3389/fdata.2020.00016)
- Fidelity checks: (i) marginal summary statistics of each variable; (ii) distributions of Pearson correlations, plus Frobenius norm and relative error of the correlation matrices; (iii) whether expected group effects were kept (drug vs placebo ANOVA in SP513; PPMI PD vs healthy-control UPDRS3); (iv) sensitivity and specificity of the BN structure learned from virtual vs real patients; (v) train vs test log-likelihood to check overfitting or memorisation. Marginals were "sufficiently similar (but not identical)". The largest discrepancies came from the HI-VAE reconstruction step itself. [Source (full text)](https://doi.org/10.3389/fdata.2020.00016)
- Versus ours: **context, extended by F6.** VAMBN's checks are whole-cohort, plus expected treatment and PD-vs-control contrasts. Our real-vs-synthetic discriminator (AUC 0.55 overall) and our subtype- and sex-level checks go further than this. Our finding that VaDER does not reproduce correlations matches VAMBN's documented under-estimation of correlations (see MultiNODEs below).

**9. Wendland P et al., 2022.** "Generation of realistic synthetic data using Multimodal Neural Ordinary Differential Equations." *npj Digital Medicine* 5(1):122. DOI [10.1038/s41746-022-00666-x](https://doi.org/10.1038/s41746-022-00666-x); PMID 35986075.
- Design: MultiNODEs, a latent neural ODE with a VAE-style encoder that combines static and longitudinal variables and handles missing values implicitly. Applied to PPMI (354 de novo PD patients) and NACC (2,284 patients). Static variables such as biological sex inform both trajectory learning and generation. [Source (full text)](https://doi.org/10.1038/s41746-022-00666-x)
- Fidelity metrics and results:
  - Mean Jensen-Shannon divergence between real and synthetic marginals in PPMI was 0.018 ± 0.015 with prior sampling and 0.011 ± 0.009 with posterior sampling. Marginals did not differ significantly from VAMBN in PPMI.
  - Real correlation-matrix Frobenius norm was 45.3. VAMBN gave 25.66 (under-estimates). MultiNODEs gave 62.63 (prior) and 56.47 (posterior), so it over-estimates. Relative errors were 0.81 for VAMBN and 0.62 and 0.46 for MultiNODEs prior and posterior.
  - Utility: a random forest separating healthy controls from PD had AUC 0.97 with real patients and 0.96–0.97 with synthetic ones. Trained on synthetic and tested on real, AUC was 0.97–0.98 in PPMI. Feature importances were similar.
  - Extrapolation raised the correlation relative error to 0.64.
  [Source (full text)](https://doi.org/10.1038/s41746-022-00666-x)
- Versus ours: **context, extended by F6.** Their main realism test is "synthetic patients vs real healthy controls", not a direct real-vs-synthetic discriminator, and they report no sex- or subtype-stratified fidelity. Our finding that whole-cohort trajectories are reproduced (discriminator AUC 0.55) but subtype structure and correlations are not matches their observation that correlations are the hardest part to get right.

### Cited Findings
- Standard fidelity checks for synthetic longitudinal PD data are marginal distributions, correlation matrices (Frobenius norm and relative error), preservation of known effects, and BN-structure agreement — [Gootjes-Dreesbach 2020](https://doi.org/10.3389/fdata.2020.00016). Also JS-divergence and train-on-synthetic-test-on-real or utility classifiers — [Wendland 2022](https://doi.org/10.1038/s41746-022-00666-x).
- Correlation structure was poorly reproduced: relative error 0.81 for VAMBN and 0.46–0.62 for MultiNODEs, with VAMBN under-estimating and MultiNODEs over-estimating correlations — [Wendland 2022](https://doi.org/10.1038/s41746-022-00666-x).
- Synthetic patients separated from real controls as well as real patients did (AUC 0.96–0.97 vs 0.97) — [Wendland 2022](https://doi.org/10.1038/s41746-022-00666-x).
- VAMBN's subgroup checks were limited to expected contrasts (treatment vs placebo; PD vs healthy controls) — [Gootjes-Dreesbach 2020](https://doi.org/10.3389/fdata.2020.00016).

### Inferences
- In both papers, fidelity is judged on the whole cohort or on pre-specified clinical contrasts. Neither tests whether synthetic data keep within-cohort subgroup structure such as progression subtypes or sex. Our F6 check fills that gap.
- A real-vs-synthetic discriminator AUC near 0.5 for the whole cohort, as in ours, is compatible with poor correlation and subgroup fidelity. The literature's own correlation errors (0.46–0.81) show that marginal-level realism does not imply that the joint structure is reproduced.

### Gaps
- I did not verify GAN-based or EHR synthetic-data papers that use real-vs-synthetic discriminators (e.g., medGAN or Beaulieu-Jones et al. 2019, which VAMBN cites). That literature was not searched here.
- No PD synthetic-data paper I found reports fidelity by sex.

## Q4. Has conditioning a generative or clustering model on sex or other covariates been shown to change or improve subgroup results?

### Takeaway
The tools exist. The conditional VAE (Sohn et al. 2015) puts covariates into both encoder and decoder. The Variational Fair Autoencoder (Louizos et al. 2016) conditions on a sensitive attribute and adds an MMD penalty so the latent code is invariant to it. In PD progression modelling, covariates have entered as LTJMM fixed effects (Hähnel), as inputs to a state model (medication in Severson) and as static inputs to a generator (sex in MultiNODEs). I found no study that compares clustering or subtype results with and without sex-conditioning. Our F6 result (sex-conditioned VaDER gives ARI 0.98 against the unconditioned model) appears to have no direct precedent.

### Paper records (verified)

**10. Sohn K, Lee H, Yan X, 2015.** "Learning structured output representation using deep conditional generative models." *Advances in Neural Information Processing Systems 28* (NeurIPS 2015). No DOI; [NeurIPS poster page](https://neurips.cc/virtual/2015/poster/5763); [author PDF](https://web.eecs.umich.edu/~honglak/nips2015-condVAE.pdf).
- Design: the conditional VAE (CVAE). The output is modelled as a distribution conditioned on the input through Gaussian latent variables, trained with stochastic gradient variational Bayes. Experiments were image segmentation and labelling on Caltech-UCSD Birds and Labeled Faces in the Wild. No clinical data and no fairness or subgroup analysis. [Source](https://neurips.cc/virtual/2015/poster/5763)
- Versus ours: **foundation for F6.** Our sex-conditioned VaDER feeds sex to the encoder and decoder, which is the CVAE idea. CVAE theory says nothing about whether conditioning changes the clusters, so our ARI 0.98 is an empirical finding.

**11. Louizos C, Swersky K, Li Y, Welling M, Zemel R, 2016.** "The Variational Fair Autoencoder." *ICLR 2016*; arXiv:1511.00830. [arXiv](https://arxiv.org/abs/1511.00830); [ML Anthology entry](https://mlanthology.org/iclr/2016/louizos2016iclr-variational).
- Design: a VAE whose priors push the latent code to separate the sensitive factor from the other latent factors. A Maximum Mean Discrepancy penalty removes any remaining dependence between the latent code and the sensitive variable. [Source](https://ar5iv.labs.arxiv.org/html/1511.00830)
- Findings: the authors report removing unwanted variation (sensitive or nuisance factors) better than earlier methods while keeping informative representations. Experiments were non-clinical fairness and domain-adaptation benchmarks. [Source](https://ar5iv.labs.arxiv.org/html/1511.00830)
- Versus ours: **context and a possible extension to F6.** Conditioning alone, as in a CVAE, does not guarantee that the latent subtype is invariant to sex. A VFAE-style MMD penalty would enforce it. Since the conditioned and unconditioned VaDER agree almost exactly (ARI 0.98), sex is probably not driving the cluster boundary. A VFAE variant would be a stricter test of whether the sex gap in fast membership (F1) survives once the latent space carries no sex information.

### Cited Findings
- CVAE: a deep conditional generative model with Gaussian latents, conditioned on the input, trained by SGVB — [Sohn 2015](https://neurips.cc/virtual/2015/poster/5763).
- VFAE: a VAE plus an MMD penalty that makes latent representations invariant to a sensitive variable — [Louizos 2016](https://ar5iv.labs.arxiv.org/html/1511.00830).
- Hähnel's pipeline already conditions the trajectory alignment on sex: "We accounted for age and sex differences by including age at diagnosis and sex as covariates … into the model" (LTJMM). They did not report what happens without it — [Hähnel 2024](https://doi.org/10.1038/s41531-024-00712-3).
- MultiNODEs uses static variables such as biological sex in both learning and generating trajectories. No ablation by sex was reported — [Wendland 2022](https://doi.org/10.1038/s41746-022-00666-x).
- The personalised input-output HMM conditions state transitions and emissions on medication. The authors argue that earlier models "have not adequately accounted for complex medication effects" — [Severson 2021](https://doi.org/10.1016/S2589-7500(21)00101-1).

### Inferences
- Covariate conditioning appears in PD progression models as a nuisance adjustment (sex in LTJMM, medication in the IOHMM). None of the verified papers reports results with and without the covariate, so whether conditioning changes the subtypes has not been tested in this literature. Our F6 results (ARI 0.98 with sex-conditioning; by-sex verdicts unchanged after removing sex from LTJMM) are a direct empirical answer that appears to be new.
- Because the sex gap in fast membership (F1) persists after sex-conditioning, the gap is probably carried by the outcome trajectories rather than introduced by how the model handles sex.

### Gaps
- I did not find a clinical or longitudinal application of CVAE or VFAE that reports subgroup (sex) cluster results.
- The CVAE page numbers in the NeurIPS proceedings were not verified, so they are omitted.

### Subtopic synthesis
- **Consensus.** Every VaDER application finds a large mild group and a smaller progressive group, chosen by prediction strength at small K. Subtypes are only modestly predictable from baseline and become much more predictable with one follow-up visit ([Hähnel 2024](https://doi.org/10.1038/s41531-024-00712-3); [de Jong 2019](https://doi.org/10.1093/gigascience/giz134); [Raschka 2024](https://doi.org/10.1007/s13167-024-00368-2)). Synthetic-data papers agree that marginals are easy to reproduce and correlations are not ([Wendland 2022](https://doi.org/10.1038/s41746-022-00666-x); [Gootjes-Dreesbach 2020](https://doi.org/10.3389/fdata.2020.00016)).
- **Disagreements.**
  - The size of the "fast" group is not stable: 18–27% in Hähnel, about 34% with an LSTM ([Zhang 2019](https://doi.org/10.1038/s41598-018-37545-z)), and 5.5% in Huntington's disease.
  - Sex composition differs between the two PPMI VaDER papers: men were over-represented in the severe cluster in de Jong 2019 but not in Hähnel 2024.
  - State-based modelling argues that fixed subtypes may be the wrong abstraction ([Severson 2021](https://doi.org/10.1016/S2589-7500(21)00101-1)). Consensus clustering is needed to make VaDE-type clusters robust ([De Mori Bajolin 2026](https://doi.org/10.1016/j.jbi.2026.105059)).
- **Where our findings fit.**
  - F1 (fast share moving between 18%, 39% and 30%; women less often fast) agrees with de Jong on sex and with the continuum view of Severson and De Mori Bajolin. It disagrees with Hähnel's report of similar sex distributions, which may reflect their smaller sample.
  - F2 and F3 (baseline AUC about 0.6–0.65 and about 0.74 with year 1; baseline subtype prognostically weak) closely match Hähnel's within-cohort and cross-cohort numbers.
  - F6 extends the literature in two ways. It reports sex-stratified fidelity of synthetic trajectories, and it tests sex-conditioning (CVAE-style) against no conditioning. I found no published precedent for either. A VFAE-style invariance penalty and consensus clustering over seeds are the natural next robustness checks.
