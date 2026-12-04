# Sex-aware PD subtyping: what the literature says about our results

*Six parallel literature searches, PubMed-verified (two ML papers via proceedings/arXiv), 1 Dec 2026; 49 sources (48 papers, 1 abstract) [1–49].*

**Bottom line**

- Broadly consistent with the literature: a fast subtype worse on every outcome, fewer women fast, and weak baseline-subtype prognosis (runs 21,24) [1–5].
- New: no study reports subtype reliability or prognosis by sex, or tests sex conditioning (runs 21,24,25) [1,6–8].
- Weaker: low SAA positivity in the fast subtype likely reflects mimics or co-pathology; most by-sex gaps are inconclusive (runs 21,22,24) [9–11].

### 1. Fast subtype; size is method-dependent — Partly matches

- K=2, with the fast group worse on all 7 outcomes, matches Hähnel and other multi-domain fast profiles (run 21) [1,12,13].
- Our 29.9% fast share (39% in the original cohort; 15% only at less stable K=3) exceeds Hähnel's PPMI 18% but nears their 26–27% elsewhere and an LSTM's 33.9% (runs 4,5,21) [1,14].
- Spread is expected: 0 of 8 PD solutions replicated, motor-subtype prevalence varies 5–32% by algorithm, and progression may be a continuum [5,15–17].
- Legacy patients more often fast than PPMI 2.0 (35.6% vs 26.3%; flat by follow-up length): New — no precedent found (run 21) [18].

### 2. Fewer women fast — Partly matches

- Women less often fast (24.6% vs 32.6%) matches de Jong's PPMI VaDER but not Hähnel's similar sex distributions (n=409) (run 21) [1,2].
- Supporting: men worsen faster on MDS-UPDRS II/I and face more cognitive impairment, male sex predicts motor progression, women more often have slower tremor-onset disease, and Alzheimer's subtypes show less decline in women [3,4,6–8,19].
- Against: OFF-medication motor and cognitive-test slopes do not differ by sex, and reviews disagree on which sex progresses faster [3,20–23].

### 3. Reliability by sex — New — no precedent found

- No VaDER, PD or Alzheimer's subtyping study reported reliability by sex; our equal stability (+0.004) has no comparator (run 21) [1,2,7,8].
- By-sex subtype AUCs (0.60–0.65 baseline; 0.74 with year 1) track Hähnel's pooled 0.68 and 0.79 (run 21) [1].
- The original −0.15 gap (135 women) fell to −0.05 at baseline and −0.008 with year 1 (358 women), as small-sample theory predicts; our pre-set ±0.10 margin follows equivalence practice but is wide (runs 4,21) [11,24,25].
- A residual baseline gap is plausible given women's better baseline cognition, opposite-direction autonomic changes and more dyskinesia [22,26–28].

### 4. Baseline subtype and prognosis — Matches

- Baseline subtype AUC 0.519 and direct 0.584 resemble motor-change models (Latourelle R² 41%→9% externally; clinical-only AUC 0.53), not composite outcomes (0.85) (run 24) [6,29,30].
- Direct prediction beating the subtype (0.757 vs 0.675 with year 1, p=3e-5) is what dichotomisation theory and the MDS task force imply, though never tested head-to-head (run 24) [17,31,32].
- No verified PD model reports performance by sex; our gaps are inconclusive, and women's baseline calibration slope (0.50 vs 0.83) is least precise (run 24) [6,30,33].

### 5. Biomarkers — Partly matches

- Fewer SAA-positive fast patients (OR 0.31; fast women 74.1%) fit SAA-negative PD's excess of later diagnosis changes, normosmic or PIGD phenotypes and AD traits (run 22) [9,34,35].
- But SAA-negative sporadic PD did not progress faster in PPMI slope models, and SAA-negative counts are small, so mimics or co-pathology are likelier than causation (run 22) [10].
- Higher p-tau217 (+16%) and a lower-Aβ42 trend fit AD co-pathology; p-tau217 by subtype is unprecedented in PPMI (run 22) [36,37].
- Higher NfL in diffuse malignant fits NfL as a severity marker, though another PPMI study found no subtype difference; Fereshtehnejad's low Aβ42 did not reproduce (runs 22,23) [13,38,39].
- Null subtype × sex interactions match PPMI's null sex effect on CSF trajectories (run 22) [3].

### 6. Rule-based and sex-aware modelling — Partly matches / New

- Rule-based split 30/52/18% (published 53/35/12%) and ARI 0.02 with VaDER diverge, but VaDER-fast share rises 21→31→43% toward diffuse malignant, matching its prognostic validity (run 23) [13,16,40].
- Diffuse malignant in 16.5% of women vs 19.0% of men follows Fereshtehnejad et al. (AAN 2024 abstract, not peer reviewed; 9.7% vs 14.9%) (run 23) [41].
- Sex conditioning (ARI 0.98), LTJMM without sex (no verdict changed) and sex-balanced sampling (−0.05→−0.12) are New, fitting conditional-VAE design, sex-specific models adding little, and gaps not always caused by under-representation (runs 25,27–28) [28,42,43].
- Synthetic data reproduced trajectories (real-vs-synthetic AUC 0.55), not subtypes or correlations, like VAMBN and MultiNODEs, neither checked by sex (run 12d) [44,45].

### Gaps / checks the literature suggests

Add seed-consensus clustering and a sex-invariant (VFAE) model; exclude later diagnosis changes; check hyposmia and LRRK2/GBA in SAA-negative fast women [9,46–48]. Report sex-stratified threshold metrics and calibration CIs, test a ±0.05 margin, and follow SAGER [25,33,49].

## References

1. Hähnel T, et al. Progression subtypes in Parkinson's disease identified by a data-driven multi cohort analysis. npj Parkinsons Dis 2024;10:95. doi:10.1038/s41531-024-00712-3 (PMID 38698004)
2. de Jong J, et al. Deep learning for clustering of multivariate clinical patient trajectories with missing values. GigaScience 2019;8(11):giz134. doi:10.1093/gigascience/giz134 (PMID 31730697)
3. Picillo M, et al. Sex-related longitudinal change of motor, non-motor, and biological features in early Parkinson's disease. J Parkinsons Dis 2022;12(1):421–436. doi:10.3233/JPD-212892 (PMID 34744052)
4. Iwaki H, et al. Differences in the presentation and progression of Parkinson's disease by sex. Mov Disord 2021;36(1):106–117. doi:10.1002/mds.28312 (PMID 33002231)
5. Mestre TA, et al. Parkinson's disease subtypes: critical appraisal and recommendations. J Parkinsons Dis 2021;11(2):395–404. doi:10.3233/JPD-202472 (PMID 33682731)
6. Latourelle JC, et al. Large-scale identification of clinical and genetic predictors of motor progression in patients with newly diagnosed Parkinson's disease: a longitudinal cohort study and validation. Lancet Neurol 2017;16(11):908–916. doi:10.1016/S1474-4422(17)30328-9 (PMID 28958801)
7. Inguanzo A, et al. Atrophy trajectories in Alzheimer's disease: how sex matters. Alzheimers Res Ther 2025;17(1):79. doi:10.1186/s13195-025-01713-x (PMID 40217302)
8. Meng W, et al. Identifying sex-specific sub-phenotypes of Alzheimer's disease progression using longitudinal electronic health records. EBioMedicine 2026;130:106391. doi:10.1016/j.ebiom.2026.106391 (PMID 42462283)
9. Brooker SM, et al. Clinical and imaging characteristics of Parkinson's disease with negative alpha-synuclein seed amplification assay. Mov Disord 2026;41(5):1114–1127. doi:10.1002/mds.70197 (PMID 41603617)
10. Schumacher JG, et al. Baseline α-synuclein seeding activity and disease progression in sporadic and genetic Parkinson's disease in the PPMI cohort. EBioMedicine 2025;119:105866. doi:10.1016/j.ebiom.2025.105866 (PMID 40773926)
11. Riley RD, et al. Evaluation of clinical prediction models (part 3): calculating the sample size required for an external validation study. BMJ 2024;384:e074821. doi:10.1136/bmj-2023-074821 (PMID 38253388)
12. Lawton M, et al. Developing and validating Parkinson's disease subtypes and their motor and cognitive progression. J Neurol Neurosurg Psychiatry 2018;89(12):1279–1287. doi:10.1136/jnnp-2018-318337 (PMID 30464029)
13. Fereshtehnejad SM, et al. Clinical criteria for subtyping Parkinson's disease: biomarkers and longitudinal progression. Brain 2017;140(7):1959–1976. doi:10.1093/brain/awx118 (PMID 28549077)
14. Zhang X, et al. Data-driven subtyping of Parkinson's disease using longitudinal clinical records: a cohort study. Sci Rep 2019;9(1):797. doi:10.1038/s41598-018-37545-z (PMID 30692568)
15. Mestre TA, et al. Reproducibility of data-driven Parkinson's disease subtypes for clinical research. Parkinsonism Relat Disord 2018;56:102–106. doi:10.1016/j.parkreldis.2018.07.009 (PMID 30056038)
16. von Coelln R, et al. The inconsistency and instability of Parkinson's disease motor subtypes. Parkinsonism Relat Disord 2021;88:13–18. doi:10.1016/j.parkreldis.2021.05.016 (PMID 34091412)
17. Severson KA, et al. Discovery of Parkinson's disease states and disease progression modelling: a longitudinal data study using machine learning. Lancet Digit Health 2021;3(9):e555–e564. doi:10.1016/S2589-7500(21)00101-1 (PMID 34334334)
18. Marek K, et al. The Parkinson's Progression Markers Initiative (PPMI): establishing a PD biomarker cohort. Ann Clin Transl Neurol 2018;5(12):1460–1477. doi:10.1002/acn3.644 (PMID 30564614)
19. Haaxma CA, et al. Gender differences in Parkinson's disease. J Neurol Neurosurg Psychiatry 2007;78(8):819–824. doi:10.1136/jnnp.2006.103788 (PMID 17098842)
20. Bayram E, et al. Sex differences in cognitive changes in de novo Parkinson's disease. J Int Neuropsychol Soc 2020;26(2):241–249. doi:10.1017/S1355617719001085 (PMID 31822306)
21. Russillo MC, et al. Sex differences in Parkinson's disease: from bench to bedside. Brain Sci 2022;12(7):917. doi:10.3390/brainsci12070917 (PMID 35884724)
22. Picillo M, et al. The relevance of gender in Parkinson's disease: a review. J Neurol 2017;264(8):1583–1607. doi:10.1007/s00415-016-8384-9 (PMID 28054129)
23. Cerri S, et al. Parkinson's disease in women and men: what's the difference? J Parkinsons Dis 2019;9(3):501–515. doi:10.3233/JPD-191683 (PMID 31282427)
24. Larrazabal AJ, et al. Gender imbalance in medical imaging datasets produces biased classifiers for computer-aided diagnosis. Proc Natl Acad Sci U S A 2020;117(23):12592–12594. doi:10.1073/pnas.1919012117 (PMID 32457147)
25. Lakens D. Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. Soc Psychol Personal Sci 2017;8(4):355–362. doi:10.1177/1948550617697177 (PMID 28736600)
26. Augustine EF, et al. Sex differences in clinical features of early, treated Parkinson's disease. PLoS One 2015;10(7):e0133002. doi:10.1371/journal.pone.0133002 (PMID 26171861)
27. Kurlawala Z, et al. Progression of nonmotor symptoms in Parkinson's disease by sex and motor laterality. Parkinsons Dis 2021;2021:8898887. doi:10.1155/2021/8898887 (PMID 33868631)
28. Petersen E, et al. The path toward equal performance in medical machine learning. Patterns (N Y) 2023;4(7):100790. doi:10.1016/j.patter.2023.100790 (PMID 37521051)
29. Aubourg T, et al. Identifying and predicting fast versus slow Parkinson's disease motor progressors using clinical and digital data. BMJ Neurol Open 2026;8(2):e001740. doi:10.1136/bmjno-2026-001740 (PMID 42404082)
30. Velseboer DC, et al. Development and external validation of a prognostic model in newly diagnosed Parkinson disease. Neurology 2016;86(11):986–993. doi:10.1212/WNL.0000000000002437 (PMID 26888991)
31. Royston P, et al. Dichotomizing continuous predictors in multiple regression: a bad idea. Stat Med 2006;25(1):127–141. doi:10.1002/sim.2331 (PMID 16217841)
32. Marras C, et al. Transitioning from subtyping to precision medicine in Parkinson's disease: a purpose-driven approach. Mov Disord 2024;39(3):462–471. doi:10.1002/mds.29708 (PMID 38243775)
33. Whittle R, et al. Extended sample size calculations for evaluation of prediction models using a threshold for classification. BMC Med Res Methodol 2025;25(1):170. doi:10.1186/s12874-025-02592-4 (PMID 40596983)
34. Siderowf A, et al. Assessment of heterogeneity among participants in the Parkinson's Progression Markers Initiative cohort using α-synuclein seed amplification: a cross-sectional study. Lancet Neurol 2023;22(5):407–417. doi:10.1016/S1474-4422(23)00109-6 (PMID 37059509)
35. Fernandes Gomes B, et al. Alzheimer's disease traits in Parkinson's disease without α-synuclein seeding. Alzheimers Dement 2025;21(5):e70284. doi:10.1002/alz.70284 (PMID 40874677)
36. Tropea TF, et al. Association between plasma p-tau217 and Alzheimer's copathology and cognitive decline in Parkinson's disease. Ann Neurol 2026;99(6):1428–1437. doi:10.1002/ana.78201 (PMID 41848292)
37. Irwin DJ, et al. Evolution of Alzheimer's disease cerebrospinal fluid biomarkers in early Parkinson's disease. Ann Neurol 2020;88(3):574–587. doi:10.1002/ana.25811 (PMID 32542885)
38. Bäckström D, et al. NfL as a biomarker for neurodegeneration and survival in Parkinson disease. Neurology 2020;95(7):e827–e838. doi:10.1212/WNL.0000000000010084 (PMID 32680941)
39. Grillo P, et al. Faster reaction times of CSF alpha-synuclein seed amplification assay predict the diffuse malignant subtype of Parkinson's disease at 10-year follow-up. J Parkinsons Dis 2026;16(2):233–245. doi:10.1177/1877718X261417468 (PMID 41610263)
40. De Pablo-Fernández E, et al. Prognosis and neuropathologic correlation of clinical subtypes of Parkinson disease. JAMA Neurol 2019;76(4):470–479. doi:10.1001/jamaneurol.2018.4377 (PMID 30640364)
41. Fereshtehnejad SM, et al. Sexual dimorphism in clinical subtypes, biomarkers, and course of progression of Parkinson's disease. AAN 2024 Annual Meeting (AAN 2024 abstract, not peer reviewed). https://index.mirasmart.com/AAN2024/PDFfiles/AAN2024-007062.html (no DOI/PMID)
42. Sohn K, et al. Learning structured output representation using deep conditional generative models. Adv Neural Inf Process Syst 2015;28 (NeurIPS 2015). https://neurips.cc/virtual/2015/poster/5763 (no DOI/PMID)
43. Kwak S, et al. Machine learning reveals sex-specific associations between cardiovascular risk factors and incident atherosclerotic cardiovascular disease. Sci Rep 2023;13:9364. doi:10.1038/s41598-023-36450-4 (PMID 37291421)
44. Gootjes-Dreesbach L, et al. Variational autoencoder modular Bayesian networks for simulation of heterogeneous clinical study data. Front Big Data 2020;3:16. doi:10.3389/fdata.2020.00016 (PMID 33693390)
45. Wendland P, et al. Generation of realistic synthetic data using multimodal neural ordinary differential equations. npj Digit Med 2022;5(1):122. doi:10.1038/s41746-022-00666-x (PMID 35986075)
46. De Mori Bajolin F, et al. Robust end-to-end stratification of amyotrophic lateral sclerosis patients via recurrent variational autoencoder and consensus clustering. J Biomed Inform 2026;180:105059. doi:10.1016/j.jbi.2026.105059 (PMID 42235808)
47. Louizos C, et al. The variational fair autoencoder. International Conference on Learning Representations (ICLR) 2016. arXiv:1511.00830 (no DOI/PMID)
48. Chahine LM, et al. LRRK2-associated parkinsonism with and without in vivo evidence of alpha-synuclein aggregates: longitudinal clinical and biomarker characterization. Brain Commun 2025;7(2):fcaf103. doi:10.1093/braincomms/fcaf103 (PMID 40114783)
49. Heidari S, et al. Sex and gender equity in research: rationale for the SAGER guidelines and recommended use. Res Integr Peer Rev 2016;1:2. doi:10.1186/s41073-016-0007-6 (PMID 29451543)

---

## Appendix: annotated bibliography (not part of the one-page PDF)

† = already in the team's final-report bibliography.

1. † Hähnel 2024: LTJMM + VaDER on 1,124 patients in 3 cohorts; K = 2 everywhere, fast 18% (PPMI) and 26–27% (ICEBERG, LuxPARK); similar sex distributions; within-cohort subtype AUC ≤0.68 from baseline, 0.79 with one follow-up; cross-cohort 0.56–0.61. Vs ours: same pipeline and similar AUCs, but our fast share is larger and we find fewer women fast.
2. † de Jong 2019: introduces VaDER; K = 3 in PPMI (362 patients) chosen by prediction strength; men over-represented in the most severe cluster (P = 0.0017). Vs ours: agrees with our male excess in the fast subtype; different K and inputs.
3. † Picillo 2022: PPMI de novo (423, 34.5% women), 5 years; men worsen faster on MDS-UPDRS II and I and need more levodopa; no sex difference in OFF motor scores, milestones, CSF or DaT trajectories. Vs ours: matches fewer women fast and our null subtype × sex biomarker interactions.
4. Iwaki 2021: 5,946 patients in pooled cohorts plus 17,719 online; women slower ADL progression, lower cognitive-impairment risk, more early dyskinesia. Vs ours: supports fewer women fast and rapid; dyskinesia may blur MDS-UPDRS IV in women.
5. Mestre 2021: appraisal of 38 subtyping studies; stability and prognostic value largely unknown; PD may be individual and resistant to clustering. Vs ours: fits our view that VaDER cuts a continuum and that baseline subtypes add little prognosis.
6. Latourelle 2017: predicts annual MDS-UPDRS II+III change; R² 41% in PPMI cross-validation vs 9% in LABS-PD; male sex, age and baseline motor score replicate as predictors; no by-sex performance. Vs ours: same outcome scale; our modest baseline AUC is near their external figure.
7. Inguanzo 2025: sex-stratified atrophy-trajectory clustering in 320 amyloid-positive AD patients; women earlier hippocampal atrophy but less cognitive decline; no by-sex reliability check. Vs ours: parallels fewer women fast; we pool and test reliability instead of stratifying.
8. Meng 2026: temporal autoencoder + clustering in 1,665 AD patients (57.7% women); female-dominant sub-phenotypes with later onset and longer duration. Vs ours: closest deep-learning sex-aware analogue; no stability or predictability by sex.
9. Brooker 2026: PPMI sporadic PD, 80 SAA-negative vs 856 positive; less hyposmia, more nigral atrophy, diagnosis changed in 14.3% vs 0.9%. Vs ours: suggests our SAA-negative fast patients include mimics.
10. Schumacher 2025: PPMI, 564 PD over 7 years; no difference in motor, non-motor, cognitive or DAT progression by SAA status in sporadic PD (only ~17 SAA-negative). Vs ours: argues against SAA negativity causing fast progression.
11. Riley 2024: many validation studies are too small; tailor sample size to precision targets. Vs ours: matches our pre-study power simulation and explains the inconclusive by-sex gaps at 358 women.
12. Lawton 2018: 4 baseline clusters in 2 UK cohorts (kappa 0.58); fastest cluster 3.2 vs slowest 0.6 UPDRS III points/year. Vs ours: shares the fast multi-domain profile; their baseline clusters separate group slopes, ours barely predicts individual prognosis.
13. † Fereshtehnejad 2017: PPMI 421; rule-based split 53% mild motor, 35% intermediate, 12% diffuse malignant; diffuse malignant had lowest CSF Aβ42 and fastest progression. Vs ours: our split is 30/52/18%; we did not reproduce the Aβ42 difference in the rule-based groups.
14. Zhang 2019: LSTM trajectory clustering in 466 PPMI patients; 3 subtypes, rapid group 33.9%. Vs ours: a fast share close to our 30–39%.
15. Mestre 2018: none of 8 published data-driven subtype solutions reproduced in LABS-PD. Vs ours: fits our fast share moving between 18%, 39% and 30%.
16. von Coelln 2021: 3 motor-subtype algorithms on 1,185 patients gave TD prevalence of 5–32%; most TD patients changed within ~6 years. Vs ours: shows method-dependent prevalence and poor cross-system agreement, like our ARI 0.02.
17. Severson 2021: personalised HMM on PPMI found 8 overlapping, non-sequential states; static subtypes may miss progression. Vs ours: supports the continuum reading and the weak prognostic value of baseline subtypes.
18. † Marek 2018: describes the legacy PPMI cohort (423 untreated, DAT-deficit PD). Vs ours: defines the legacy arm; no published legacy-vs-PPMI 2.0 subtype comparison exists.
19. Haaxma 2007: 253 patients; women presented with tremor more often (67% vs 48%) and tremor meant 38% slower UPDRS-III decline; motor slopes equal by sex. Vs ours: a route to fewer women fast.
20. Bayram 2020: PPMI, 4 years; no sex × time interaction in cognitive tests. Vs ours: counterpoint; MoCA probably contributes little to the male excess in the fast subtype.
21. † Russillo 2022: systematic review of sex differences across motor, non-motor, treatment, genetic and biomarker domains; no pooled estimates. Vs ours: background for the sex-difference framing.
22. Picillo 2017: women start with a more benign phenotype but have more fluctuations and dyskinesia and less DBS access. Vs ours: fits fewer women fast; dyskinesia could weaken baseline subtype prediction in women.
23. Cerri 2019: narrative review stating that women have faster progression and higher mortality. Vs ours: disagrees with our result and with the de novo longitudinal data.
24. Larrazabal 2020: chest X-ray classifiers perform worse for the under-represented sex when a minimum balance is not met. Vs ours: fits the gap shrinking from 135 to 358 women; supervised imaging, not clustering.
25. Lakens 2017: pre-specify equivalence bounds and use TOST rather than reading non-significance as equality. Vs ours: our pre-set ±0.10 margin follows this; the margin itself still needs justification.
26. Augustine 2015: NET-PD LS-1 (1,741, 37.5% women); no motor differences, women better on cognitive tests. Vs ours: a reason baseline features may separate women's subtypes less well.
27. Kurlawala 2021: PPMI, 7 years; men worsen more in urinary, sexual, sleep and cognitive domains, women in thermoregulation, anxiety and early constipation. Vs ours: SCOPA-AUT total mixes opposite sex effects.
28. Petersen 2023: group gaps come from under-representation or from intrinsic task difficulty; more data does not always help. Vs ours: explains why sex-balanced sampling did not close the gap.
29. Aubourg 2026: Exenatide-PD3 subgroup (98); 26.5% fast; baseline clinical-only AUC 0.53, 0.78 with smartphone data. Vs ours: close to our baseline AUCs of 0.52–0.58.
30. Velseboer 2016: prognostic model (not a review); age, axial score and animal fluency predict a 5-year composite outcome, external AUC 0.85, calibration slope 1.13; no by-sex results. Vs ours: higher AUC reflects a hard, age-driven outcome, not a motor slope.
31. Royston 2006: dichotomising continuous predictors loses power and adds residual confounding. Vs ours: predicts that the direct continuous model beats the two-class subtype.
32. Marras 2024: MDS task force; subtyping should be purpose-driven, with individual-level progression prediction as a main aim. Vs ours: our head-to-head test is the comparison it calls for.
33. Whittle 2025: threshold-metric sample sizes; the calibration slope usually needs the largest sample. Vs ours: our women-only calibration slope (0.50) is the least precise estimate.
34. † Siderowf 2023: PPMI CSF SAA sensitivity 87.7%; positivity 78.3% in normosmic sporadic PD and 67.5% in LRRK2 PD; no sex-specific rates. Vs ours: our slow-subtype positivity (92–94%) is typical; fast women (74.1%) resemble low-positivity phenotypes.
35. Fernandes Gomes 2025: SAA-negative PD had more PIGD, worse memory, lower CSF Aβ42 and AD pathology at autopsy. Vs ours: links our low SAA positivity, higher p-tau217 and lower Aβ42 in the fast subtype.
36. Tropea 2026: plasma p-tau217 detects AD co-pathology (AUC 0.84) and predicts cognitive progression (HR 1.6). Vs ours: fits 16% higher p-tau217 in the fast subtype; no published PPMI comparison.
37. Irwin 2020: PPMI, 416 PD; low baseline CSF Aβ42 predicts small cognitive, autonomic and motor decline; tau not predictive. Vs ours: matches the lower-Aβ42 trend in the fast subtype.
38. Bäckström 2020 (Neurology): higher CSF NfL at diagnosis tracked motor severity, DAT loss and 5.8-fold mortality hazard. Vs ours: fits higher NfL in rule-based diffuse malignant and borderline NfL in VaDER fast.
39. Grillo 2026: PPMI 323; faster SAA kinetics predicted diffuse malignant at 10 years; Aβ, tau and NfL similar across subtypes. Vs ours: contradicts our NfL signal in diffuse malignant; suggests adding SAA kinetics.
40. De Pablo-Fernández 2019: 111 autopsy-confirmed PD (39.6% women); diffuse malignant predicted milestones (HR 10.9) and death (HR 3.65); age added signal. Vs ours: fits the rising VaDER-fast share across rule-based groups.
41. † Fereshtehnejad AAN 2024 abstract (not peer reviewed): PPMI 421 (34% women); diffuse malignant 14.9% of men vs 9.7% of women; men faster on UPDRS III and I. Vs ours: same direction as our 19.0% vs 16.5%, but our gap is smaller and inconclusive.
42. † Sohn 2015: introduces the conditional VAE (covariates feed encoder and decoder). Vs ours: basis of sex-conditioned VaDER; theory does not predict whether clusters change (ours: ARI 0.98).
43. Kwak 2023: sex-specific random forests in 258,279 adults; different risk-factor weights by sex but AUCs within 0.01 of standard equations. Vs ours: like our ARI 0.98, sex-specific modelling changed little; shows our ±0.10 margin is wide.
44. † Gootjes-Dreesbach 2020: VAMBN synthetic PPMI patients checked on marginals, correlations and known group contrasts; no sex or subtype fidelity. Vs ours: our real-vs-synthetic and by-sex checks go further.
45. Wendland 2022: MultiNODEs on PPMI; marginals close, correlation relative error 0.46–0.62 (VAMBN 0.81); sex used as input but no by-sex fidelity. Vs ours: correlations are the shared weak spot.
46. De Mori Bajolin 2026: VaDER-like recurrent VAE in 3,076 ALS patients; consensus over runs beat single runs at every noise level. Vs ours: a concrete robustness check for our shifting fast share.
47. Louizos 2016: VAE with an MMD penalty that removes a sensitive attribute from the latent code. Vs ours: a stricter test than sex conditioning of whether the sex gap survives.
48. Chahine 2025: PPMI LRRK2 PD; SAA-negative cases more often female (61% vs 42%), higher NfL, slower decline. Vs ours: only PD sex–SAA signal; but SAA-negative LRRK2 progressed more slowly, unlike our fast subtype.
49. Heidari 2016: SAGER guidelines for reporting sex and gender. Vs ours: our write-up should state that PPMI records sex, not gender, and report all by-sex results.

Not included because the notes do not verify them: DeLong 1988, Benjamini 1995 and Tibshirani 2005 (all in the team bibliography), and the items flagged as unverified (Raheel 2023, Erro 2019, Zhou 2026, the Weng and Olesen arXiv leads, Alves 2014). Tosserams 2018 (women under-represented in PD trials) is verified but its numbers could not be read, so it is not cited.
