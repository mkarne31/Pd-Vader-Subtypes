# Individual-level prediction of PD progression, and whether subtypes add prognostic value

Scope: predicting motor and overall progression in early PD from baseline (and early follow-up) data; reported discrimination; natural-history rates; prognostic value of clinical and data-driven subtypes; the methods case against dichotomising continuous risk; enrichment of trials. All 13 papers below were checked against PubMed metadata (title, journal, volume/pages, DOI, PMID) during this session. Percent women is given only where the PubMed abstract reports it; otherwise it says "not in abstract" and has to be taken from the full text.

Two corrections to the brief:
- **Velseboer et al. 2016 is not a systematic review.** The 2016 Velseboer paper found on PubMed is a prognostic model built and externally validated in two incident cohorts (Neurology 2016). I found no Velseboer systematic review of prognostic factors on PubMed. Searches for "Velseboer DC" with "systematic review", or in Mov Disord, returned only unrelated items.
- **The Dadu et al. 2022 npj Parkinson's Disease paper on progression is PMID 36526647** (doi:10.1038/s41531-022-00439-z). Another 2022 npj PD paper, Makarious et al. (PMID 35365675, doi:10.1038/s41531-022-00288-w), lists Dadu as an author but is about PD *diagnosis* (AUC 89.7%, PDBP validation 85.0%). Do not cite it for progression.

---

## Q1. What discrimination do published models reach for predicting PD progression from baseline, and with early follow-up? (ours: direct 0.584 baseline / 0.757 with year 1; subtype 0.519 / 0.675)

### Takeaway
Published discrimination depends heavily on the outcome and on how the model was validated. Models predicting hard or composite outcomes (postural instability, dementia, death, milestones) report AUCs of 0.82–0.85. Models predicting change in motor score do much worse when tested outside the development data. Latourelle's ensemble fell from cross-validated R² 41% in PPMI to 9% in LABS-PD, and a 2026 trial-cohort study found a clinical-only baseline model at AUC 0.53. Our baseline AUC of 0.58 for top-quartile MDS-UPDRS II+III slope is low but in line with the motor-change literature. I found no verified paper that directly measures how much one year of follow-up adds for this kind of outcome.

### Paper records

**1. Latourelle JC et al. (2017).** Large-scale identification of clinical and genetic predictors of motor progression in patients with newly diagnosed Parkinson's disease: a longitudinal cohort study and validation. *Lancet Neurol* 16(11):908–916. DOI [10.1016/S1474-4422(17)30328-9](https://doi.org/10.1016/S1474-4422(17)30328-9); PMID 28958801.
- Design and cohort: PPMI development set (312 PD, 117 healthy controls). External validation in LABS-PD (317 PD). % women not in abstract.
- Method: Bayesian multivariate ensemble of models predicting the annual rate of change in MDS-UPDRS II+III from baseline clinical, molecular (CSF) and genetic data. Five-fold cross-validated R², external replication, and 5,000 simulated placebo-controlled trials in the out-of-sample cohort.
- Findings:
  - R² was 41% (95% CI 35–47) with cross-validation in PPMI but only 9% (4–16) in LABS-PD.
  - Replicated predictors of faster motor progression: higher baseline motor score, male sex, older age, and a PD-specific epistatic interaction.
  - Genetic variation added 2.9% (1.5–4.3) explained variance; CSF biomarkers added 0.3% (0.1–0.5).
  - Adding predicted progression to trial models allowed about 20% smaller sample sizes — [Latourelle 2017](https://doi.org/10.1016/S1474-4422(17)30328-9).
- Comparison with ours (finding 3: **consistent**): this study uses our outcome scale (annualised MDS-UPDRS II+III) in PPMI. The fall from 41% to 9% shows how optimistic within-cohort estimates are. Our cross-fitted baseline AUC of 0.584 sits nearer the external figure than the internal one.

**2. Velseboer DC et al. (2016).** Development and external validation of a prognostic model in newly diagnosed Parkinson disease. *Neurology* 86(11):986–993. DOI [10.1212/WNL.0000000000002437](https://doi.org/10.1212/WNL.0000000000002437); PMID 26888991.
- Design and cohort: developed in CARPA (Netherlands) and externally validated in CamPaIGN (UK), both incident cohorts followed from diagnosis. N and % women not in abstract.
- Method: backward-selected model on baseline predictors. The outcome was an "unfavourable" 5-year composite: postural instability, dementia, or death.
- Findings:
  - Predictors: higher age, higher UPDRS motor *axial* score, and lower animal-fluency score.
  - External AUC 0.85 (95% CI 0.77–0.93); calibration slope 1.13; Hosmer–Lemeshow p = 0.39 — [Velseboer 2016](https://doi.org/10.1212/WNL.0000000000002437).
- Comparison with ours (finding 3: **context, apparent inconsistency explained by outcome**): the much higher AUC comes from a hard composite that age drives strongly (death, dementia). Our outcome is a motor *change rate*, which is noisier. This paper does show that a small set of continuous baseline predictors (age, axial severity, a cognitive test) can be externally validated and well calibrated.

**3. Chen S et al. (2024).** Disease progression subtypes of Parkinson's disease based on milestone events. *J Neurol* 271(10):6791–6800. DOI [10.1007/s00415-024-12645-1](https://doi.org/10.1007/s00415-024-12645-1); PMID 39187742.
- Design and cohort: 354 early PD patients in PPMI followed for 6 years. % women not in abstract.
- Method: latent class analysis on time to the first of six clinical milestones, then a baseline nomogram to predict the rapid class.
- Findings:
  - The rapid class was 17% of patients.
  - Five baseline variables formed the nomogram: age, SDMT, MDS-UPDRS I, MDS-UPDRS II+III, and RBD.
  - AUC 0.82, and 0.82 (95% CI 0.76–0.87) after bootstrap internal validation. There was no external validation — [Chen 2024](https://doi.org/10.1007/s00415-024-12645-1).
- Comparison with ours (finding 3: **context**): the outcome is milestone-based (closer to Velseboer's) rather than a motor slope, and validation was internal only. It is still an example of a direct continuous-predictor model for a progression class built from outcomes.

**4. Aubourg T et al. (2026).** Identifying and predicting fast versus slow Parkinson's disease motor progressors using clinical and digital data. *BMJ Neurol Open* 8(2):e001740. DOI [10.1136/bmjno-2026-001740](https://doi.org/10.1136/bmjno-2026-001740); PMID 42404082.
- Design and cohort: 96-week subgroup of the Exenatide-PD3 trial (n = 98, early-to-mid PD). % women not in abstract.
- Method: data-driven clustering of MDS-UPDRS III OFF trajectories, then baseline clinical and smartphone features to predict fast versus slow progression (AUC).
- Findings:
  - 26.5% of patients were fast progressors, with greater 96-week progression (+8.17 points).
  - The baseline clinical-only model reached AUC 0.53; smartphone plus clinical features reached a best AUC of 0.78; the deployment scenario gave AUC 0.80 (95% CI 0.79–0.82) — [Aubourg 2026](https://doi.org/10.1136/bmjno-2026-001740).
- Comparison with ours (finding 3: **consistent**): its baseline clinical-only AUC for motor progression (0.53) is close to our direct baseline 0.584 and subtype baseline 0.519. Its fast share (26.5%) is close to our 25% top-quartile definition.

**5. Dadu A et al. (2022).** Identification and prediction of Parkinson's disease subtypes and progression using machine learning in two cohorts. *NPJ Parkinsons Dis* 8(1):172. DOI [10.1038/s41531-022-00439-z](https://doi.org/10.1038/s41531-022-00439-z); PMID 36526647.
- Design and cohort: PPMI (n = 294) for development; PDBP (n = 263) for replication. % women not in abstract.
- Method: unsupervised clustering of longitudinal clinical data into progression subtypes, then supervised ML to predict them.
- Findings:
  - Three subtypes: slow (PDvec1), moderate, and fast (PDvec3).
  - Five-year projection AUCs were about 0.92 (slow), 0.87 ± 0.03 (moderate) and 0.95 ± 0.02 (fast). The abstract's CI for the slow group is garbled: "0.92 (95% CI: 0.95 ± 0.01)".
  - Serum neurofilament light indicated fast progression. Findings replicated in PDBP — [Dadu 2022](https://doi.org/10.1038/s41531-022-00439-z).
- Comparison with ours (finding 1 rather than finding 3: **context, not directly comparable**): the AUCs are for predicting *cluster membership*, where the clusters are built from the same clinical trajectories. That is the analogue of our "predict the subtype label" analysis (0.641 baseline / 0.743 with year 1), not of our held-out prognosis of an external outcome. The abstract does not say which visits were inputs; check the full text before saying it is "baseline-only".

**6. Holden SK et al. (2018).** Progression of MDS-UPDRS scores over five years in de novo Parkinson disease from the Parkinson's Progression Markers Initiative cohort. *Mov Disord Clin Pract* 5(1):47–53. DOI [10.1002/mdc3.12553](https://doi.org/10.1002/mdc3.12553); PMID 29662921.
- Design and cohort: 362 de novo PD patients in PPMI. % women not in abstract.
- Method: mixed-model regression of MDS-UPDRS total and part scores over 5 years.
- Findings: progression was linear over 5 years. Mean rates were about 4.0 points/year for the total score, 0.25 for Part I, 1.0 for Part II and 2.4 for Part III — [Holden 2018](https://doi.org/10.1002/mdc3.12553).
- Comparison with ours (finding 3 definition: **context**): mean Part II+III progression is about 3.4 points/year. Our "rapid" cut-off of 5.5 points/year (top quartile, 24–48 months) is about 1.6 times this population mean, which makes it a plausible natural-history threshold.

**7. Tabashum T et al. (2024).** Machine learning models for Parkinson disease: systematic review. *JMIR Med Inform* 12:e50117. DOI [10.2196/50117](https://doi.org/10.2196/50117); PMID 38771237.
- Design: PRISMA review of 113 ML studies (2020–2021) on PD diagnosis or progression.
- Findings: only 65.5% (74/113) used a hold-out test set. 38.9% did not report how, or whether, models were tuned, and another 27.4% tuned ad hoc. Only 15% compared against other models — [Tabashum 2024](https://doi.org/10.2196/50117).
- Comparison with ours (finding 3 methods: **context**): this supports the view that many high published AUCs are inflated. Our 5-fold cross-fitting, with the whole pipeline refit inside training folds, plus a head-to-head paired DeLong comparison, addresses exactly the flaws this review lists.

### Cited Findings
- Cross-validated R² for MDS-UPDRS II+III annual change was 41% in PPMI but 9% in external LABS-PD — [Latourelle 2017](https://doi.org/10.1016/S1474-4422(17)30328-9)
- External AUC 0.85 and calibration slope 1.13 for a 5-year composite outcome (postural instability, dementia or death) from age, axial UPDRS and animal fluency — [Velseboer 2016](https://doi.org/10.1212/WNL.0000000000002437)
- Baseline 5-variable nomogram AUC 0.82 (bootstrap 0.76–0.87) for a milestone-defined rapid class (17%) in PPMI — [Chen 2024](https://doi.org/10.1007/s00415-024-12645-1)
- Baseline clinical-only AUC 0.53 for fast motor progression (26.5% fast) in a trial cohort; 0.78 with smartphone features — [Aubourg 2026](https://doi.org/10.1136/bmjno-2026-001740)
- AUC 0.87–0.95 for predicting membership of ML-derived progression subtypes at 5 years — [Dadu 2022](https://doi.org/10.1038/s41531-022-00439-z)
- PPMI de novo MDS-UPDRS rates: Part II 1.0 and Part III 2.4 points/year; total 4.0 points/year; linear over 5 years — [Holden 2018](https://doi.org/10.1002/mdc3.12553)
- About a third of PD ML studies lacked a hold-out test set, and only 15% compared against other models — [Tabashum 2024](https://doi.org/10.2196/50117)

### Inferences
- The AUCs fall into three groups by outcome:
  - Change in motor score (Latourelle external, Aubourg clinical-only): weak, about 0.5–0.65.
  - Hard or composite outcomes driven by age and cognition (Velseboer, Chen): 0.82–0.85.
  - Predicting a cluster label built from the same data (Dadu): 0.87–0.95.
  Our baseline 0.584 belongs in the first group.
- My own rough conversion, not taken from any paper: assume a bivariate-normal predictor and outcome, with the outcome dichotomised at its top quartile. Then R² 41% corresponds to AUC ≈ 0.80, R² 9% to AUC ≈ 0.64, and our AUC 0.584 to an R² of only about 4–5%. Treat this as an approximation, not a cited result.
- Motor change scores are noisy: rater variability, medication start, and regression to the mean. That probably caps baseline discrimination for slope outcomes. A large gain once year-1 change is added (+0.16–0.17 AUC in ours) fits with early observed slope being the strongest single predictor of later slope, but I found no published PD paper that quantifies this.

### Gaps
- No verified published paper found that reports AUC/C-index for PD progression prediction with and without the first year of follow-up. Hähnel et al. 2024 (npj Digit Med; covered by another researcher) reports 0.68 vs 0.79 for subtype prediction. Searches for "early change predicts long-term progression" in PubMed returned nothing relevant.
- Not found and not verified in this session: Schrag et al. 2017 (Lancet Neurol, cognitive-impairment prediction in PPMI) and other prognostic-model papers for cognitive outcomes. They could add more discrimination benchmarks if another researcher has them.
- A 2026 Frontiers in Neuroscience PPMI trajectory paper (Zhou et al.; random-forest AUC 0.950 for motor-trajectory classes) appeared in a Consensus search but was **not verified on PubMed** and is not recorded here.

---

## Q2. Do subtype labels add little beyond continuous predictors or direct models, or the opposite? (Includes the dichotomisation methods case and trial enrichment)

### Takeaway
Several clinical and data-driven subtypes separate prognosis at group level:
- the diffuse-malignant subtype (HR 10.9 for milestones in autopsy-confirmed PD; faster global progression in PPMI);
- Lawton's clusters (UPDRS III 3.2 vs 0.6 points/year).
None of the verified papers tests subtypes head-to-head against a continuous model in held-out patients. De Pablo-Fernández found age at diagnosis carried independent prognostic signal beyond the subtype. The MDS task force (2024) calls for moving from subtypes to individual-level, purpose-driven prediction. The statistics literature argues that turning a continuous measure into groups throws away information. Together these support our finding that a direct continuous model beats the subtype label (0.757 vs 0.675 with year 1). That head-to-head comparison seems to be new.

### Paper records

**8. De Pablo-Fernández E et al. (2019).** Prognosis and neuropathologic correlation of clinical subtypes of Parkinson disease. *JAMA Neurol* 76(4):470–479. DOI [10.1001/jamaneurol.2018.4377](https://doi.org/10.1001/jamaneurol.2018.4377); PMID 30640364.
- Design and cohort: retrospective study of 111 autopsy-confirmed PD patients from the Queen Square Brain Bank (2009–2017); 67 men (60.4%), so 39.6% women; mean age at diagnosis 62.5 years.
- Method: classified at diagnosis into mild-motor-predominant, intermediate or diffuse-malignant (adapted Fereshtehnejad criteria). Cox models for time to milestones (recurrent falls, wheelchair, dementia, care home) and death.
- Findings:
  - Diffuse malignant: adjusted HR 10.90 (95% CI 5.51–21.58) for any milestone and 3.65 (1.98–6.75) for death.
  - Age at diagnosis was the only other significant variable (HR for death 1.14 per year, 1.11–1.17).
  - Lewy and Alzheimer pathology *stages* did not differ by subtype — [De Pablo-Fernández 2019](https://doi.org/10.1001/jamaneurol.2018.4377).
- Comparison with ours (finding 5: **consistent in direction**; finding 3: **context**): we see the VaDER-fast share rise from 21% to 31% to 43% across mild → intermediate → diffuse malignant, so the rule-based subtype carries prognostic information. The authors' note that age should be added to subtype classifications fits our conclusion that continuous predictors carry signal the label leaves out. Their outcomes are hard milestones over a whole disease course, not 2–4-year motor slope.

**9. Fereshtehnejad SM et al. (2017).** Clinical criteria for subtyping Parkinson's disease: biomarkers and longitudinal progression. *Brain* 140(7):1959–1976. DOI [10.1093/brain/awx118](https://doi.org/10.1093/brain/awx118); PMID 28549077.
- Design and cohort: 421 de novo PD patients in PPMI. % women not in abstract.
- Method: hierarchical clustering on baseline clinical data. The key classifiers were a motor summary score, cognitive impairment, RBD and dysautonomia. These were turned into percentile-cut-off criteria: 223 mild-motor-predominant, 146 intermediate, 52 diffuse malignant.
- Findings: diffuse-malignant patients had the lowest CSF Aβ and Aβ/t-tau, more atrophy in a PD brain network, and a more profound dopaminergic deficit. Over a mean of 2.7 years they progressed faster on the global composite outcome, with greater decline in cognition and in DAT imaging — [Fereshtehnejad 2017](https://doi.org/10.1093/brain/awx118).
- Comparison with ours (finding 5: **consistent**; finding 3: **context**): this is the rule-based scheme we compared against (ARI 0.02 with VaDER). Its criteria are 75th-percentile cut-offs on continuous scores, which is the kind of dichotomisation Royston/Altman criticise.

**10. Lawton M et al. (2018).** Developing and validating Parkinson's disease subtypes and their motor and cognitive progression. *J Neurol Neurosurg Psychiatry* 89(12):1279–1287. DOI [10.1136/jnnp-2018-318337](https://doi.org/10.1136/jnnp-2018-318337); PMID 30464029.
- Design and cohort: Tracking Parkinson's (n = 1,601) and Discovery (n = 944), both recently diagnosed (≤3.5 years). % women not in abstract.
- Method: factor analysis plus k-means on baseline motor, cognitive and non-motor data. Progression measured with random-slope/intercept models.
- Findings:
  - Four clusters, moderately to substantially stable across the two cohorts (kappa 0.58).
  - Cluster 1 (symmetrical motor disease, poor olfaction, cognition, postural hypotension) was fastest at 3.2 UPDRS III points/year (95% CI 2.8–3.6). Cluster 4 (tremor-dominant, unilateral) was slowest at 0.6 (0.1–1.1) — [Lawton 2018](https://doi.org/10.1136/jnnp-2018-318337).
- Comparison with ours (findings 1 and 3: **partly inconsistent**): baseline clusters here gave a fivefold difference in mean motor slope, whereas our baseline VaDER subtype gave almost none (AUC 0.519; 25.4% vs 24.8% rapid). The likely reason is that Lawton clusters on baseline *severity and phenotype*, while VaDER fast/slow are defined from trajectories. A clear group-mean difference in slope also does not guarantee good individual-level discrimination; the abstract reports no AUC.

**11. Marras C et al. (2024).** Transitioning from subtyping to precision medicine in Parkinson's disease: a purpose-driven approach. *Mov Disord* 39(3):462–471. DOI [10.1002/mds.29708](https://doi.org/10.1002/mds.29708); PMID 38243775.
- Design: MDS Task Force consensus review using formal consensus methodology. Authors include Fereshtehnejad, Lawton, Postuma and Simuni.
- Findings: the earlier task-force review concluded that subtyping must line up with precision medicine and that "novel approaches were needed to describe heterogeneity at the individual patient level". The key purposes of subtyping are (1) predicting progression, for trials and for counselling patients; (2) predicting treatment response; and (3) identifying therapeutic targets. Each purpose has its own desired product and research path — [Marras 2024](https://doi.org/10.1002/mds.29708).
- Comparison with ours (finding 3: **consistent**): if the purpose is predicting progression, the right yardstick is individual-level prognostic performance against a direct model. That is exactly the test our cross-fitted comparison runs, and the subtype loses.

**12. Royston P, Altman DG, Sauerbrei W (2006).** Dichotomizing continuous predictors in multiple regression: a bad idea. *Stat Med* 25(1):127–141. DOI [10.1002/sim.2331](https://doi.org/10.1002/sim.2331); PMID 16217841.
- Design: methods paper with a case study from a primary biliary cirrhosis RCT.
- Findings: dichotomising causes considerable loss of power and residual confounding. Data-derived "optimal" cut-points cause serious bias. Dichotomising "should not be applied to explanatory variables in regression models" — [Royston 2006](https://doi.org/10.1002/sim.2331).
- Comparison with ours (finding 3: **consistent, gives the rationale**): a two-class subtype label works like a dichotomised summary of continuous trajectory information. Its lower AUC than the continuous direct model (0.675 vs 0.757 with year 1; paired DeLong p = 3e-5) is what this argument predicts. Our outcome is also dichotomised (top quartile), but only for evaluation.

**13. Altman DG, Royston P (2006).** The cost of dichotomising continuous variables. *BMJ* 332(7549):1080. DOI [10.1136/bmj.332.7549.1080](https://doi.org/10.1136/bmj.332.7549.1080); PMID 16675816.
- Design: BMJ Statistics Notes piece, indexed as a Review. PubMed has **no abstract**, so only the title, journal and topic are verified here.
- Comparison with ours (finding 3: **consistent**): it is the standard short citation for the cost of dichotomising. Quote specific numbers from it only after reading the full text; for verified content, cite Royston 2006 above.

### Cited Findings
- The diffuse-malignant subtype at diagnosis predicted milestones (HR 10.90) and death (HR 3.65); age at diagnosis was independently significant (HR 1.14/year) — [De Pablo-Fernández 2019](https://doi.org/10.1001/jamaneurol.2018.4377)
- PPMI diffuse-malignant patients (52 of 421) progressed faster on a global composite over a mean of 2.7 years — [Fereshtehnejad 2017](https://doi.org/10.1093/brain/awx118)
- Four baseline clusters replicated with kappa 0.58; UPDRS III slopes ranged from 0.6 to 3.2 points/year — [Lawton 2018](https://doi.org/10.1136/jnnp-2018-318337)
- The MDS Task Force says subtyping should be purpose-driven, with predicting progression as purpose 1, and that individual-level approaches are needed — [Marras 2024](https://doi.org/10.1002/mds.29708)
- Dichotomising continuous predictors loses power and adds residual confounding; optimal cut-points cause bias — [Royston 2006](https://doi.org/10.1002/sim.2331); [Altman & Royston 2006](https://doi.org/10.1136/bmj.332.7549.1080) (title only verified)
- Enrichment and trial design: adding model-predicted progression to trial models allowed significant effects at sample sizes up to 20% smaller in 5,000 simulated trials — [Latourelle 2017](https://doi.org/10.1016/S1474-4422(17)30328-9). A baseline nomogram was proposed for "patient selection in PD clinical trials" — [Chen 2024](https://doi.org/10.1007/s00415-024-12645-1). Unrecognised motor-progression heterogeneity "may obscure treatment trial effects" — [Aubourg 2026](https://doi.org/10.1136/bmjno-2026-001740)

### Inferences
- Evidence that subtypes predict prognosis is mostly group-level (HRs, mean slopes, composite outcomes over long follow-up). That is a weaker standard than individual-level discrimination in held-out patients. Our study meets the stricter standard, and the subtype adds little (baseline AUC 0.519, RR 1.02).
- The subtypes with the strongest prognostic signal (diffuse malignant, Lawton cluster 1) are defined from *baseline* severity, cognition, RBD and dysautonomia, which are themselves continuous predictors. A direct model using those variables continuously should do at least as well (Royston 2006). Our finding 5 (VaDER-fast share rising across Fereshtehnejad groups) and finding 6 (a baseline GMM no better than VaDER) fit this picture.
- For trial enrichment, Latourelle's 20% sample-size saving came from a *continuous* predicted rate used as a covariate, not from a subtype label. With year 1, our subtype RR of 2.20 is real, but a continuous risk score should allow more efficient enrichment or adjustment.

### Gaps
- No verified paper directly compares the prognostic AUC of a subtype label against a direct continuous model in the same held-out patients. If the other researchers also find none, our finding 3 is a new contribution.
- None of the verified subtype papers (De Pablo-Fernández, Fereshtehnejad, Lawton) reports individual-level AUC/C-index for the subtype in their abstracts. Full texts may contain C-statistics.
- Prognostic enrichment (FDA-style enrichment for fast progressors) is not covered by a dedicated verified PD paper here. A PubMed search for "Parkinson clinical trial enrichment fast progressors prognostic" returned nothing.

---

## Q3. Which baseline features predict faster progression, and is male sex a predictor?

### Takeaway
Across the verified papers the predictors that keep recurring are older age, more severe baseline motor disease (especially axial or PIGD features), worse cognition, RBD, and dysautonomia or orthostatic hypotension. Lower DAT binding is reported in the fast or diffuse-malignant groups. Male sex predicted faster motor progression in PPMI and replicated in LABS-PD (Latourelle 2017). Genetics and CSF biomarkers added little explained variance.

### Cited Findings
- Higher baseline MDS-UPDRS motor score, **male sex**, and older age predicted faster MDS-UPDRS II+III progression and replicated in LABS-PD. Genetics added 2.9% and CSF 0.3% explained variance — [Latourelle 2017](https://doi.org/10.1016/S1474-4422(17)30328-9)
- Older age, higher UPDRS axial score and lower animal fluency predicted an unfavourable 5-year outcome — [Velseboer 2016](https://doi.org/10.1212/WNL.0000000000002437)
- Age, SDMT, MDS-UPDRS I, MDS-UPDRS II+III and RBD formed the baseline milestone-progression nomogram. The rapid class also had higher CSF p-tau and serum NfL and lower mean striatal DAT uptake — [Chen 2024](https://doi.org/10.1007/s00415-024-12645-1)
- Motor severity, cognitive impairment, RBD and dysautonomia define the diffuse-malignant subtype, which had a more profound dopaminergic deficit and faster progression — [Fereshtehnejad 2017](https://doi.org/10.1093/brain/awx118)
- The fastest cluster had symmetrical motor disease, poor olfaction, worse cognition and postural hypotension; the slowest was tremor-dominant and unilateral — [Lawton 2018](https://doi.org/10.1136/jnnp-2018-318337)
- Age at diagnosis independently predicted death (HR 1.14/year) beyond the subtype — [De Pablo-Fernández 2019](https://doi.org/10.1001/jamaneurol.2018.4377)
- Higher baseline OFF motor score marked fast progressors (+18.16 points) in a trial cohort — [Aubourg 2026](https://doi.org/10.1136/bmjno-2026-001740)

### Inferences
- Our direct model's predictors (baseline UPDRS I–III, PIGD, MoCA, SCOPA-AUT) cover most of the recurring domains: motor severity, axial/PIGD, cognition and autonomic function. It leaves out age, sex, RBD and DAT imaging. Adding age and RBD would be the cheapest likely improvement to baseline discrimination.
- Women in our cohort were less often in the fast subtype (24.6% vs 32.6%; finding 1). That agrees with Latourelle's replicated male-sex effect on motor progression.

### Gaps
- Sex differences in clinical progression as such are outside this scope (another researcher covers them). Here sex is only noted as a predictor.
- Effect sizes for sex in Latourelle (coefficient or explained variance) are not in the abstract; check the full text.

---

## Q4. Have prediction models been validated separately in women and men, and did performance differ?

### Takeaway
None of the 13 verified papers reports discrimination or calibration separately for women and men in its abstract, and my PubMed search on sex-stratified PD progression-model validation found nothing relevant. Our sex-stratified results (with year 1: AUC 0.795 in women vs 0.738 in men, all gaps inconclusive within ±0.06; baseline calibration slope 0.50 in women vs 0.83 in men) look new within this literature, pending what the fairness and sex-differences researchers find.

### Cited Findings
- Latourelle included sex as a predictor (male = faster) but the abstract reports no sex-stratified performance — [Latourelle 2017](https://doi.org/10.1016/S1474-4422(17)30328-9)
- Velseboer reports external calibration overall (slope 1.13) but not by sex in the abstract — [Velseboer 2016](https://doi.org/10.1212/WNL.0000000000002437)
- De Pablo-Fernández's cohort was 39.6% women; the abstract reports no sex-stratified subtype prognosis — [De Pablo-Fernández 2019](https://doi.org/10.1001/jamaneurol.2018.4377)
- A systematic review of 113 PD ML studies criticises validation practice (hold-out sets, tuning, comparisons) but does not report subgroup or sex evaluation as a criterion in its abstract — [Tabashum 2024](https://doi.org/10.2196/50117)

### Inferences
- PD cohorts are about 35–40% women (De Pablo-Fernández 39.6%; our cohort 34%), and male sex is itself a predictor. A model developed in pooled data could therefore be miscalibrated in women even when discrimination is similar. Our baseline calibration slope of 0.50 in women, meaning predictions are too extreme or overfitted there, is the kind of problem that pooled-only validation, as in all the papers above, would miss.

### Gaps
- No verified PD progression prediction paper with sex-stratified AUC or calibration was found. One PubMed search, "Parkinson progression prediction model performance women men validation" (2018+), returned only irrelevant hits (an MCI-to-dementia radiology model and a COVID-19 risk score).
- Full texts of Latourelle, Velseboer and Chen were not read, so supplementary sex-stratified results cannot be ruled out.

### Synthesis of subtopic
- **Consensus:**
  - Individual-level prediction of PD *motor progression rate* from baseline clinical data is modest once tested properly. Latourelle's R² fell from 41% to 9% externally, and a clinical-only baseline AUC was 0.53 (Aubourg).
  - Much higher AUCs (0.82–0.95) come from hard or composite outcomes that age and cognition drive strongly (Velseboer, Chen), from internal validation only, or from predicting cluster labels built from the same data (Dadu). The ML review (Tabashum) documents widespread validation shortcuts that inflate reported performance.
  - Recurring baseline predictors are age, motor and axial severity, cognition, RBD and dysautonomia, plus male sex for motor progression.
  - Rule-based and data-driven subtypes separate prognosis at group level (diffuse malignant; Lawton clusters).
- **Disagreement or tension:** the subtype literature presents subtypes as prognostic tools, but (a) age keeps adding independent signal (De Pablo-Fernández); (b) the MDS task force itself calls for individual-level, purpose-driven prediction (Marras 2024); and (c) the statistics literature (Royston 2006; Altman & Royston 2006) predicts that grouping continuous information loses power. None of the subtype papers tests the label against a direct model in held-out patients.
- **Where our findings fit:**
  - Our baseline AUCs (direct 0.584; subtype 0.519) sit at the realistic, low end for motor-slope outcomes, consistent with Latourelle's external R² and Aubourg's 0.53.
  - Our head-to-head, cross-fitted comparison showing the direct continuous model beats the subtype (0.757 vs 0.675 with year 1) appears to be the first explicit test of what Royston/Altman and Marras imply.
  - The large gain from year-1 data (+0.16–0.17) has no verified published benchmark in this subtopic beyond Hähnel's subtype-prediction gain (0.68 → 0.79).
  - Our sex-stratified discrimination and calibration analysis fills a gap: no verified paper reports PD progression-model performance separately in women and men.
  - Rule-based diffuse-malignant status enriching for VaDER-fast patients (finding 5) agrees with De Pablo-Fernández and Fereshtehnejad.
