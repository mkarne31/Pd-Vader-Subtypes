# Data-driven PD progression subtyping and its reproducibility (non-deep-learning)

Scope: clustering, rule-based, and disease-progression-model (LTJMM, SuStaIn) subtyping of Parkinson's disease (PD), plus how stable and reproducible the subtypes are, and how PPMI was built. VaDER and other deep-learning work, sex differences, biomarkers, fairness and prognosis models are left to other researchers. Every paper below was checked against its PubMed record (title, journal, volume/pages, DOI, PMID) during this session. Numbers come from the PubMed abstracts. Where an abstract does not report something (often % women, or subtype proportions), the notes say so.

Our numbers below (#1–#6) refer to the study summary in the brief.

---

## Q1. How many subtypes do data-driven studies find, what share is "fast/malignant", and how much does that share vary by method and cohort?

### Takeaway
Non-deep-learning studies usually find 2–4 subtypes. The share labelled "malignant/fast" varies widely with the method and the cut-offs: 12.4% diffuse-malignant with the Fereshtehnejad rules in legacy PPMI, and 5–32% tremor-dominant across three motor algorithms applied to the same patients. So our fast shares of 18% / 39% / 30% / 15% (K = 3) fall inside the method-dependent spread that the literature already documents.

### Cited Findings
- Lewis et al. 2005: cluster analysis of 120 early PD patients (Hoehn & Yahr I–III) gave **4 subgroups**: younger onset; tremor-dominant; non-tremor-dominant with cognitive impairment and mild depression; and **"rapid disease progression but no cognitive impairment"**. The abstract does not give subgroup sizes. — [Lewis 2005, JNNP](https://doi.org/10.1136/jnnp.2003.033530)
- van Rooden et al. 2010 (systematic review of 7 cluster-analysis studies): reporting was incomplete and methods were limited, which made comparison hard. Studies with comparable designs found similar subtypes. Two profiles recurred in most studies: **"old age-at-onset and rapid disease progression"** and **"young age-at-onset and slow disease progression"**. — [van Rooden 2010, Mov Disord](https://doi.org/10.1002/mds.23116)
- Fereshtehnejad et al. 2015 (Montreal, 113 PD, 76 reassessed after a mean of 4.5 years): **3 subtypes** (mainly motor/slow progression, intermediate, diffuse/malignant). The clustering used orthostatic hypotension, MCI, RBD, depression, anxiety and UPDRS II/III. Diffuse/malignant patients progressed faster in cognition (OR 8.7, 95% CI 4.0–18.7), other non-motor symptoms (OR 10.0, 4.3–23.2), motor signs (OR 4.1, 1.8–9.1), motor symptoms (OR 2.9, 1.3–6.2) and the global composite (OR 8.0, 3.7–17.7). The abstract does not give subtype proportions. — [Fereshtehnejad 2015, JAMA Neurol](https://doi.org/10.1001/jamaneurol.2015.0703)
- Fereshtehnejad et al. 2017 (421 de novo PPMI patients): hierarchical clustering, then rule-based criteria built on a motor summary score and three non-motor scores (cognition, RBD, dysautonomia) with 75th-percentile cut-offs. Result: **223 mild motor-predominant (53.0%), 146 intermediate (34.7%), 52 diffuse malignant (12.4%)** (percentages computed from the reported counts). Diffuse malignant patients progressed faster on the global composite outcome, cognition and DAT imaging over a mean of 2.7 years. — [Fereshtehnejad 2017, Brain](https://doi.org/10.1093/brain/awx118)
- Erro et al. 2016 (398 newly diagnosed, untreated PPMI patients; non-hierarchical clustering on motor plus non-motor data): **3 clusters**. Group 1 had the lowest motor and non-motor burden. Groups 2 and 3 had similar motor disability but differed in non-motor features, especially apathy and hallucinations. — [Erro 2016, Parkinsonism Relat Disord](https://doi.org/10.1016/j.parkreldis.2016.04.026)
- Lawton et al. 2018 (Tracking Parkinson's n = 1,601 and Discovery n = 944, recently diagnosed; factor analysis then k-means): **4 clusters**. Cluster 1 was "fast motor progression with symmetrical motor disease, poor olfaction, cognition and postural hypotension", at 3.2 (95% CI 2.8–3.6) UPDRS III points/year. Cluster 4 was "slow, tremor-dominant, unilateral", at 0.6 (0.1–1.1) points/year. The abstract does not give cluster sizes. — [Lawton 2018, JNNP](https://doi.org/10.1136/jnnp-2018-318337)
- Krishnagopal et al. 2020 (Trajectory Profile Clustering via bipartite networks, applied to longitudinal PD data; PubMed indexes the record under PPMI): **3 subtypes**, each with its own progression profile. — [Krishnagopal 2020, PLoS One](https://doi.org/10.1371/journal.pone.0233296)
- Zhou et al. 2023 (SuStaIn on clinical plus MRI features; 228 PD + 119 controls, validated in 153 PD + 67 controls): **2 subtypes**. In subtype 1, RBD, autonomic dysfunction and SN/LC degeneration came early; it had weaker levodopa response, more GBA mutations and a **poorer prognosis**. In subtype 2, hyposmia, cognitive and limbic changes came early. Similar subtypes appeared in the validation set. — [Zhou 2023, npj Parkinson's Dis](https://doi.org/10.1038/s41531-023-00556-3)
- Method dependence in the same patients: von Coelln et al. 2021 applied 3 published motor-subtype algorithms to 1,185 patients. Prevalence ranged **5–32% TD, 9–31% indeterminate/mixed, 59–75% PIGD/akinetic-rigid**, depending on the algorithm. — [von Coelln 2021, Parkinsonism Relat Disord](https://doi.org/10.1016/j.parkreldis.2021.05.016)
- In the original de novo PPMI cohort, Simuni et al. 2016 found 71% TD, 18% PIGD and 11% indeterminate at baseline (n = 320 with year-1 data). — [Simuni 2016, Parkinsonism Relat Disord](https://doi.org/10.1016/j.parkreldis.2016.04.027)
- Fereshtehnejad's criteria define "intermediate" as the remainder. "Mild motor" requires **all four** scores below the 75th percentile. "Diffuse malignant" requires the motor score plus at least one non-motor score above the 75th percentile, or all three non-motor scores above it. — [Fereshtehnejad 2017, Brain](https://doi.org/10.1093/brain/awx118)

### Inferences
- **Number of subtypes:** 2 (SuStaIn; Hähnel-style fast/slow), 3 (Fereshtehnejad, Erro, Krishnagopal) or 4 (Lewis, Lawton). Our K = 2 is at the low end but matches the fast/slow solutions. Our less stable K = 3 solution is within the usual range.
- **Fast/malignant share:** the only published PPMI figure for a rule-based "malignant" share is 12.4% (Fereshtehnejad 2017). Our rule-based diffuse-malignant share (18%) is higher, and our mild-motor share (30% vs 53%) is much lower (#5). Mild motor needs all four scores below percentile cut-offs, and the scales are discrete with many tied values, so how ties at the cut-off are handled (`>` vs `>=`) and which cohort the percentiles are computed in can move many patients from mild-motor to intermediate. This fits our note that ties drive part of the gap.
- Under fixed percentile rules, the malignant share is partly set by construction. A data-driven fast share (VaDER: 18% / 39% / 30%) has no such anchor, so variation by hyperparameters and cohort is expected. The 5–32% spread in TD prevalence across algorithms on one dataset (von Coelln) shows how far "subtype prevalence" can depend on the method even with simple rules.
- The fast profiles agree in content across methods. Lewis's rapid-progression group, Lawton's cluster 1 (symmetrical disease, poor olfaction and cognition, postural hypotension), Fereshtehnejad's diffuse malignant (RBD, MCI, orthostatic hypotension) and Zhou's SuStaIn subtype 1 (RBD and autonomic dysfunction early, poorer prognosis) all combine faster progression with broader non-motor burden. This agrees with our fast subtype being worse on all 7 outcomes (#1).

### Gaps
- Cluster sizes for Lewis 2005, Fereshtehnejad 2015, Lawton 2018, Erro 2016 and Krishnagopal 2020 are not in the PubMed abstracts. The full texts were not read, so the "fast" shares for those studies are unknown here.
- % women is not reported in most abstracts (Lewis, Fereshtehnejad 2015/2017, Erro, Lawton, Krishnagopal, Zhou), so cohort sex mix cannot be compared from this evidence.
- No published non-deep-learning study was found that reports a fast-progressor share for the post-2020 (PPMI 2.0) enrolment.

---

## Q2. How stable are subtypes over time, across seeds/methods and across cohorts? Does the literature argue that PD progression is a continuum?

### Takeaway
Stability is the field's weakest point. Rule-based motor subtypes change for 18–39% of de novo patients within one year. Eight published data-driven solutions could not be reproduced in an independent cohort. Cross-cohort agreement, where it is reported at all, is at best moderate (kappa 0.58). The MDS-affiliated critical appraisal concludes that PD may be "unique to the individual, rendering PD resistant to meaningful cluster solutions". This is close to a continuum argument and supports our reading that VaDER cuts a continuum of progression rates.

### Cited Findings
- **Over time (rule-based motor subtypes, PPMI):** at 12 months, **39% of PIGD and 18% of TD patients changed subtype** (29% PIGD→TD, 11% PIGD→indeterminate, 10% TD→PIGD, 8% TD→indeterminate). The change was not driven by dopaminergic therapy (p = 0.59). — [Simuni 2016, Parkinsonism Relat Disord](https://doi.org/10.1016/j.parkreldis.2016.04.027)
- **Over time (longer follow-up):** only **15–36% of baseline TD patients were still TD** after 6.2 ± 1.0 years, and 46–50% moved to PIGD/AR. This held across all 3 algorithms (n = 178 followed up). — [von Coelln 2021, Parkinsonism Relat Disord](https://doi.org/10.1016/j.parkreldis.2021.05.016)
- Also over time: in a de novo cohort followed for 4 years, about half of patients changed motor subtype in the first 2 years, and baseline subtype did not predict 4-year subtype. (Found via Consensus only; not checked on PubMed in this session, no DOI/PMID recorded.) — [Erro 2019, Eur J Neurol (Consensus record)](https://consensus.app/papers/details/w:16e34428-dcec-437a-9663-0426bdd0f921/?utm_source=claude_code)
- **Across cohorts (data-driven):** Lawton's four clusters were "moderately to substantially stable" between Tracking Parkinson's and Discovery (**kappa 0.58**). — [Lawton 2018, JNNP](https://doi.org/10.1136/jnnp-2018-318337)
- **Failure to replicate:** Mestre et al. 2018 re-ran the cluster analyses of **8 published data-driven PD subtyping studies** in LABS-PD. After two rounds of a modified Delphi process, **no study was judged reproducible**. The authors say this "raise[s] concerns about the utility of the widely-discussed concept of data-driven PD subtypes". — [Mestre 2018, Parkinsonism Relat Disord](https://doi.org/10.1016/j.parkreldis.2018.07.009)
- **Critical appraisal:** a systematic review of **38 subtyping studies** found that 68.4% were cross-sectional, 65.8% were data-driven and 13.1% used non-clinical biomarkers. Most did not reach top methodological-quality ratings. **Subtype stability over time and prognostic value were "largely unknown"**. Conclusion: "The clinical and biological signature of PD may be unique to the individual, rendering PD resistant to meaningful cluster solutions." The authors call for approaches that model individual-level heterogeneity. (Authors include Mestre, Fereshtehnejad, Erro, Simuni, Lawton, Marras, Postuma and others. The PubMed abstract does not itself name the MDS task force.) — [Mestre 2021, J Parkinsons Dis](https://doi.org/10.3233/JPD-202472)
- **Within-method stability over time in progression models (imaging SuStaIn, supplementary):** in 504 PD patients, 77.8% (2-year) and 84.0% (4-year) of follow-up patients were assigned to the same subtype as their cross-sectional estimate. — [Sakato 2024, Brain](https://doi.org/10.1093/brain/awae303)
- **Continuous modifiers of progression rate:** in 1,436 Swedish PD patients followed for up to ~7.5 years, higher age at onset was generally associated with **faster motor progression** but milder dyskinesia and fluctuation trajectories. — [Raket 2022, Sci Rep](https://doi.org/10.1038/s41598-021-04356-8)
- **Latent-time models treat progression as continuous:** the LTJMM places each person on a shared latent disease timeline (a subject-specific time shift) and jointly models several outcomes, so long-term dynamics can be estimated from short-term multicohort data. — [Li 2019 (epub 2017), Stat Methods Med Res](https://doi.org/10.1177/0962280217737566). Applied to PPMI, the latent time reproduced the diagnostic ordering even though diagnosis was not a model input. Striatal SBR and total UPDRS separated disease stages best, and an extension with heterogeneous latent-time variance fitted better. — [Iddi 2018, Neurodegener Dis](https://doi.org/10.1159/000488780)
- Trajectory-based subtypes can be predicted early with moderate accuracy: Trajectory Profile Clustering predicted subtype **4 years ahead with 72% accuracy** in a longitudinal test cohort. — [Krishnagopal 2020, PLoS One](https://doi.org/10.1371/journal.pone.0233296)

### Inferences
- Our pattern supports the continuum view (Mestre 2021). Assignment stability is equal by sex, but the fast share moves with cohort and hyperparameters (39% → 30%), and a Hähnel-sized 15% group appears only at K = 3. A partition that is "stable" under resampling can still have an arbitrary boundary if the underlying distribution of rates is unimodal.
- Rule-based motor subtypes are unstable because they are snapshots of a progressing disease: TD drifts to PIGD as gait scores rise (von Coelln). Trajectory-based subtypes such as VaDER's avoid this, but they label progression rate after the fact. That fits our result that the baseline subtype carries almost no prognostic signal (AUC 0.52), while adding year-1 data helps (0.675) (#3).
- Lawton's kappa of 0.58 is a realistic ceiling for cross-cohort agreement of non-deep-learning solutions. Mestre 2018 suggests most published solutions fall well below it. Our 39% vs 30% fast share across cohorts is in line with this.
- With LTJMM alignment, the "subtype" signal sits mainly in rate and shape relative to a shared disease time, which is continuous by construction. Clustering on top of that alignment imposes discreteness on a continuous rate dimension (inference).

### Gaps
- No PubMed-indexed, non-deep-learning paper was found that tests seed or hyperparameter stability of a PD trajectory clustering, as opposed to cross-cohort or over-time stability. Published evidence on seed stability seems limited to deep-learning papers (out of scope).
- No formal test of discreteness (for example gap statistics or mixture versus continuous latent-variable comparisons) for PD progression rates was found in this search. The "continuum" claim rests on the Mestre 2021 conclusion and on the replication failures, not on a direct test.
- A PubMed-indexed Raket latent-time PD paper was not found. The Raket 2022 Sci Rep abstract does not say which modelling framework it used.
- No PubMed-indexed Birkenbihl cross-cohort PD replication paper was found. The only Birkenbihl PD record (2023 Sci Rep) uses AI-based (VaDER-type) trajectory clustering in PPMI, which is out of scope here, and is not a replication study.

---

## Q3. How well do data-driven subtypes agree with rule-based ones (Fereshtehnejad), and with each other?

### Takeaway
Agreement between subtyping systems is generally poor to fair, even among simple motor algorithms. But the rule-based "diffuse malignant" subtype has independent prognostic validation, including in an autopsy-confirmed cohort. A weak overall agreement (our ARI 0.02) together with a monotonic gradient in fast share across rule-based subtypes (our 21% → 31% → 43%) is what you would expect if both systems capture one progression-severity axis but cut it at different places.

### Cited Findings
- Different motor-subtype algorithms applied to the same 1,185 patients gave very different prevalences (TD 5–32%; PIGD/AR 59–75%), and the authors call PD motor subtypes "inconsistent and unstable". — [von Coelln 2021, Parkinsonism Relat Disord](https://doi.org/10.1016/j.parkreldis.2021.05.016)
- Fereshtehnejad 2015 explicitly compared the prognostic ability of its subtypes with previously published clustering solutions. Its diffuse/malignant group showed the largest progression ORs (global composite OR 8.0). The abstract gives no agreement statistic with the other solutions. — [Fereshtehnejad 2015, JAMA Neurol](https://doi.org/10.1001/jamaneurol.2015.0703)
- **External validation of the Fereshtehnejad rules:** in 111 autopsy-confirmed PD patients (Queen Square Brain Bank; 67 men, 60.4%, so 39.6% women; mean age at diagnosis 62.5), diffuse malignant at diagnosis predicted any disease milestone (**adjusted HR 10.90, 95% CI 5.51–21.58**) and death (**HR 3.65, 1.98–6.75**). Age at diagnosis was the only other significant variable. Lewy and Alzheimer pathology stages did not differ between subtypes at death, although rates of progression differed. — [De Pablo-Fernández 2019, JAMA Neurol](https://doi.org/10.1001/jamaneurol.2018.4377)
- Within PPMI, a baseline k-means solution (Erro 2016: 3 clusters split by non-motor features such as apathy and hallucinations) and the Fereshtehnejad 2017 hierarchical/rule-based solution (driven by motor score, cognition, RBD and dysautonomia) came from essentially the same early-PPMI patients (398 vs 421) but used different features and produced differently characterised subtypes. Neither abstract reports cross-tabulation. — [Erro 2016](https://doi.org/10.1016/j.parkreldis.2016.04.026); [Fereshtehnejad 2017](https://doi.org/10.1093/brain/awx118)
- Re-implemented data-driven solutions did not reproduce in LABS-PD (0 of 8), so data-driven systems also fail to agree with themselves across datasets. — [Mestre 2018, Parkinsonism Relat Disord](https://doi.org/10.1016/j.parkreldis.2018.07.009)

### Inferences
- Our ARI of 0.02 between VaDER and the Fereshtehnejad subtypes is consistent with the literature's poor between-system agreement. The two systems use different inputs: baseline cross-sectional features with percentile rules versus 7-outcome trajectories after LTJMM alignment. The rising VaDER-fast share across mild-motor → intermediate → diffuse-malignant (21% → 31% → 43%, #5) is consistent with De Pablo-Fernández's and Fereshtehnejad's evidence that diffuse malignant marks faster progression.
- ARI penalises any label disagreement, including disagreement caused only by different cut-points on a shared continuum. A rank-based or ordinal association (for example a trend test across the three rule-based groups) would describe the relationship better than ARI alone (methodological inference).
- Diffuse-malignant shares: 12.4% in Fereshtehnejad's PPMI and 18% in ours (16.5% women vs 19.0% men, #5). Both are well below our VaDER fast shares (30–39%), so the two "malignant/fast" labels are not interchangeable.

### Gaps
- None of the abstracts reports an ARI or kappa between a data-driven solution and the Fereshtehnejad rule-based subtypes, so there is no published benchmark for our ARI of 0.02.
- Fereshtehnejad subtype proportions in other cohorts (for example De Pablo-Fernández's autopsy cohort) are not in the abstracts.

---

## Q4. Do subtype distributions differ by enrolment era or between legacy PPMI and newer cohorts?

### Takeaway
No published paper was found that compares subtype distributions between legacy PPMI and PPMI 2.0. What the literature does show is that solutions depend on the cohort (kappa 0.58 between two UK incident cohorts; 0 of 8 reproduced in LABS-PD), and that legacy PPMI was a specific, DAT-deficit-confirmed, untreated, early cohort of 423 patients. So our legacy-vs-2.0 difference (35.6% vs 26.3% fast, #1) is plausible, but nothing in the literature directly confirms or refutes it.

### Cited Findings
- **Legacy PPMI design:** 423 untreated PD, 196 healthy controls and 64 SWEDD were enrolled at 24 sites. PD patients could qualify with only asymmetric bradykinesia or tremor plus a DAT-binding deficit on SPECT. About 9% had a single PD sign at baseline. DAT imaging excluded 16% of potential PD participants as SWEDD. Mean total MDS-UPDRS was 32.4 in PD. Mean striatal and contralateral putamen SBR were reduced by 45% and 68%. — [Marek 2018, Ann Clin Transl Neurol](https://doi.org/10.1002/acn3.644)
- The main PPMI subtyping papers all used this legacy cohort: Fereshtehnejad 2017 (n = 421), Erro 2016 (n = 398), Simuni 2016 (n = 320 of 423). — [Fereshtehnejad 2017](https://doi.org/10.1093/brain/awx118); [Erro 2016](https://doi.org/10.1016/j.parkreldis.2016.04.026); [Simuni 2016](https://doi.org/10.1016/j.parkreldis.2016.04.027)
- **PPMI 2.0 (protocol documents, not peer-reviewed):** the PPMI 2.0 Clinical protocol (Amendment 1, 2020) is titled "Establishing a Deeply Phenotyped PD Cohort". According to the search-result summary of the protocol and a 2020 MDS abstract (pages not fetched, so treat the details as provisional), the plan was about 4,000 participants: existing PPMI participants, untreated PD, healthy controls, genetic PD and prodromal individuals. The expansion was to add about 1,000 early PD/healthy participants and about 2,000 prodromal participants, with a staged online-screening → DAT-imaging pathway. MJFF later announced lowering the screening age for risk assessment from 60 to 40. — [PPMI 2.0 AM-1 protocol (ppmi-info.org)](https://ppmi-info.org/sites/default/files/docs/archives/PPMI-2.0-AM-1-Protocol.pdf); [MJFF announcement](https://www.michaeljfox.org/publication/michael-j-fox-foundation-expands-landmark-parkinsons-research-study-toward-better)
- **Cohort dependence of subtype solutions:** kappa 0.58 between Tracking Parkinson's and Discovery for the same 4-cluster model ([Lawton 2018](https://doi.org/10.1136/jnnp-2018-318337)). Data-driven solutions failed to reproduce in LABS-PD, which was recruited for a disease-modification trial ([Mestre 2018](https://doi.org/10.1016/j.parkreldis.2018.07.009)).
- **Context (our reference study, deep learning, out of scope here):** Hähnel et al. 2024 found a fast- and a slow-progressing subtype in each of three cohorts after LTJMM alignment. Subtypes were predicted with ROC-AUC up to 0.79 from one year of observation. **Citation note: PubMed lists this paper in *npj Parkinson's Disease* 10:95 (2024), DOI 10.1038/s41531-024-00712-3, PMID 38698004, not in *npj Digital Medicine* as the brief states.** — [Hähnel 2024, npj Parkinson's Dis](https://doi.org/10.1038/s41531-024-00712-3)

### Inferences
- Several features of the PPMI 2.0 era could lower the fast share, all of them inferences to test rather than established facts:
  1. **Shorter follow-up** for patients enrolled from 2020 on means fewer visits for a trajectory model, so fewer patients may show a separable fast trajectory.
  2. **Different referral routes**, including online screening and wider recruitment, may enrol milder or earlier patients.
  3. **Period effects** (COVID-era visit gaps, remote assessments) could change outcome trajectories.
  A check stratified by follow-up length, comparing legacy patients truncated to PPMI 2.0-like follow-up, would separate (1) from real case-mix differences.
- The legacy cohort's small size (around 400 PD) also explains why earlier PPMI subtype papers, and the 402-patient Hähnel PPMI set, are sensitive to sampling. This matches our observation that the smaller-cohort sex gap of −0.15 shrank in the larger cohort (#2).
- Excluding genetic-cohort enrollees is the right choice for comparing with legacy PPMI, since PPMI 2.0 deliberately enrolled genetic PD and prodromal participants. It does not address possible changes in sporadic-PD case mix.

### Gaps
- No peer-reviewed PPMI 2.0 design paper (with enrolment criteria, sex mix and baseline severity compared with legacy PPMI) was found on PubMed in this search. PPMI 2.0 details above come from protocol documents and press material via a search summary.
- No published study compares subtype proportions by enrolment calendar period within PPMI or any other PD cohort.

---

## Paper catalogue (verified records; 10 core + 7 supplementary)

All entries were checked on PubMed in this session (metadata retrieved by PMID).

### Core

**C1. Lewis SJG, Foltynie T, Blackwell AD, Robbins TW, Owen AM, Barker RA. 2005.** Heterogeneity of Parkinson's disease in the early clinical stages using a data driven approach. *J Neurol Neurosurg Psychiatry* 76(3):343–8. DOI 10.1136/jnnp.2003.033530; PMID 15716523; https://doi.org/10.1136/jnnp.2003.033530
- Design: 120 consecutive early PD patients (H&Y I–III), Cambridge specialist clinic; % women not in abstract. Statistical cluster analysis of demographic, motor, mood and cognitive measures.
- Findings: 4 subgroups (younger onset; tremor-dominant; non-tremor-dominant with cognitive impairment and mild depression; rapid progression without cognitive impairment).
- Versus ours: context for #1. A "rapid progression" cluster appears in the founding data-driven paper, but as one of four groups, not as a binary fast/slow split.

**C2. Fereshtehnejad SM, Romenets SR, Anang JBM, Latreille V, Gagnon JF, Postuma RB. 2015.** New clinical subtypes of Parkinson disease and their longitudinal progression: a prospective cohort comparison with other phenotypes. *JAMA Neurol* 72(8):863–73. DOI 10.1001/jamaneurol.2015.0703; PMID 26076039; https://doi.org/10.1001/jamaneurol.2015.0703
- Design: prospective; 113 PD from 2 Montreal clinics (enrolled 2005–2013), 76 reassessed after a mean of 4.5 years; % women not in abstract. Clustering on orthostatic hypotension, MCI, RBD, depression, anxiety and UPDRS II/III.
- Findings: 3 subtypes. Diffuse/malignant progressed faster (cognition OR 8.7; non-motor OR 10.0; motor signs OR 4.1; motor symptoms OR 2.9; global composite OR 8.0).
- Versus ours: consistent with #1 and #5. The malignant group worsens across many domains, as our fast group does on all 7 outcomes.

**C3. Fereshtehnejad SM, Zeighami Y, Dagher A, Postuma RB. 2017.** Clinical criteria for subtyping Parkinson's disease: biomarkers and longitudinal progression. *Brain* 140(7):1959–1976. DOI 10.1093/brain/awx118; PMID 28549077; https://doi.org/10.1093/brain/awx118
- Design: 421 de novo PPMI patients; hierarchical clustering, then 75th-percentile rules on a motor composite plus cognition, RBD and dysautonomia; % women not in abstract.
- Findings: 223 mild motor-predominant (53.0%), 146 intermediate (34.7%), 52 diffuse malignant (12.4%). Diffuse malignant had the lowest CSF Aβ (329.0 ± 96.7 pg/ml), more network atrophy, and faster global, cognitive and DAT decline over 2.7 years.
- Versus ours: #5. Our split of 30/52/18% differs mainly because mild motor is much smaller. This is plausibly driven by ties at percentile cut-offs and the cohort in which percentiles are computed, since mild motor needs all four scores below the cut-off.

**C4. Erro R, Picillo M, Vitale C, Palladino R, Amboni M, Moccia M, Pellecchia MT, Barone P. 2016.** Clinical clusters and dopaminergic dysfunction in de-novo Parkinson disease. *Parkinsonism Relat Disord* 28:137–40. DOI 10.1016/j.parkreldis.2016.04.026; PMID 27158121; https://doi.org/10.1016/j.parkreldis.2016.04.026
- Design: 398 newly diagnosed, untreated PPMI patients; non-hierarchical cluster analysis of motor and non-motor data; % women not in abstract.
- Findings: 3 clusters (lowest burden; two with similar motor disability differing in apathy and hallucinations). DAT binding followed motor burden and explained little of the non-motor variability.
- Versus ours: context for #5 and #6. Baseline-only clustering in the same legacy cohort gives a different partition from Fereshtehnejad's, an example of method dependence like our baseline-GMM versus VaDER comparison.

**C5. Simuni T, Caspell-Garcia C, Coffey C, Lasch S, Tanner C, Marek K; PPMI Investigators. 2016.** How stable are Parkinson's disease subtypes in de novo patients: analysis of the PPMI cohort? *Parkinsonism Relat Disord* 28:62–7. DOI 10.1016/j.parkreldis.2016.04.027; PMID 27132498; https://doi.org/10.1016/j.parkreldis.2016.04.027
- Design: 320 of 423 PPMI de novo PD with year-1 subtype data; TD/PIGD formula; % women not in abstract.
- Findings: baseline 71% TD, 18% PIGD, 11% indeterminate. At 12 months, 39% of PIGD and 18% of TD had changed subtype. Treatment did not affect this (p = 0.59).
- Versus ours: context for #2. Snapshot subtypes in the same cohort are unstable within a year. Our assignment-stability metric measures something different (resampling stability of trajectory-based labels), and the paper motivates reporting both.

**C6. Lawton M, Ben-Shlomo Y, May MT, et al. (Hu MTM senior). 2018.** Developing and validating Parkinson's disease subtypes and their motor and cognitive progression. *J Neurol Neurosurg Psychiatry* 89(12):1279–1287. DOI 10.1136/jnnp-2018-318337; PMID 30464029; PMCID PMC6288789; https://doi.org/10.1136/jnnp-2018-318337
- Design: Tracking Parkinson's (n = 1,601) and Discovery (n = 944); recently diagnosed (within 3.5 years); 18-monthly follow-up; factor analysis then k-means; random-slope models for progression; % women not in abstract.
- Findings: 4 clusters; cross-cohort kappa 0.58. Fast cluster: 3.2 UPDRS III points/year; slow tremor-dominant cluster: 0.6/year. Levodopa response 36.3% (cluster 2) vs 28.8% (cluster 4).
- Versus ours: #1 and #4. This is the best non-deep-learning example of cross-cohort validation, and its agreement is only moderate to substantial. That is consistent with our fast share moving between cohorts (39% vs 30%).

**C7. Mestre TA, Eberly S, Tanner C, Grimes D, Lang AE, Oakes D, Marras C. 2018.** Reproducibility of data-driven Parkinson's disease subtypes for clinical research. *Parkinsonism Relat Disord* 56:102–106. DOI 10.1016/j.parkreldis.2018.07.009; PMID 30056038; https://doi.org/10.1016/j.parkreldis.2018.07.009
- Design: re-ran 8 published data-driven subtype analyses in LABS-PD; reproducibility judged by expert modified-Delphi consensus.
- Findings: none of the 8 was reproducible.
- Versus ours: consistent with #1. Our reproduction gave a 39% fast share, not Hähnel's 18%, which matches the field-wide difficulty of reproducing exact subtype solutions. (A related letter exchange exists: Reply, *Parkinsonism Relat Disord* 2019;66:245–246, DOI 10.1016/j.parkreldis.2018.12.028, PMID 30655161.)

**C8. Mestre TA, Fereshtehnejad SM, Berg D, et al. (Marras C senior). 2021.** Parkinson's disease subtypes: critical appraisal and recommendations. *J Parkinsons Dis* 11(2):395–404. DOI 10.3233/JPD-202472; PMID 33682731; PMCID PMC8150501; https://doi.org/10.3233/JPD-202472
- Design: systematic review and critical appraisal of 38 first-report subtyping studies, using standardised methodological-quality and clinical-applicability checklists.
- Findings: 68.4% cross-sectional, 65.8% data-driven, 13.1% used non-clinical biomarkers. Quality ratings mostly suboptimal; stability over time and prognostic value largely unknown. PD may be individual-specific and "resistant to meaningful cluster solutions".
- Versus ours: strongly consistent with #1 (VaDER cutting a continuum) and #3 (baseline subtype carries little prognostic signal; direct prediction of decline works better).

**C9. Li D, Iddi S, Thompson WK, Donohue MC; ADNI. 2019 (epub 23 Nov 2017).** Bayesian latent time joint mixed effect models for multicohort longitudinal data. *Stat Methods Med Res* 28(3):835–845. DOI 10.1177/0962280217737566; PMID 29168432; https://doi.org/10.1177/0962280217737566
- Design: method paper; LTJMM fitted by MCMC; simulations plus ADNI application.
- Findings: estimates long-term disease dynamics from short-term multicohort follow-up by giving each subject a latent time shift on a common disease timescale.
- Versus ours: methodological basis of our alignment step (#1, #6). The model is continuous by construction, which frames our view that discrete fast/slow subtypes are cut-points on progression rate.

**C10. Marek K, Chowdhury S, Siderowf A, et al.; PPMI. 2018.** The Parkinson's Progression Markers Initiative (PPMI): establishing a PD biomarker cohort. *Ann Clin Transl Neurol* 5(12):1460–1477. DOI 10.1002/acn3.644; PMID 30564614; PMCID PMC6292383; https://doi.org/10.1002/acn3.644
- Design: cohort description; 423 untreated PD, 196 healthy controls, 64 SWEDD at 24 sites; DAT-deficit required; % women not in abstract.
- Findings: about 9% single-sign PD at entry; 16% of candidates excluded as SWEDD; PD total MDS-UPDRS 32.4; striatal SBR −45%, contralateral putamen −68%.
- Versus ours: context for #4. This defines the legacy cohort that all earlier PPMI subtype papers (and the Hähnel PPMI set) used. Changes in PPMI 2.0 recruitment could plausibly shift subtype shares.

### Supplementary (verified)

**S1. van Rooden SM, Heiser WJ, Kok JN, Verbaan D, van Hilten JJ, Marinus J. 2010.** The identification of Parkinson's disease subtypes using cluster analysis: a systematic review. *Mov Disord* 25(8):969–78. DOI 10.1002/mds.23116; PMID 20535823; https://doi.org/10.1002/mds.23116. Seven studies. Recurrent profiles: old onset with rapid progression, and young onset with slow progression. Comparable designs gave similar subtypes. Versus ours: context for #1. Age is a candidate confounder of "fast" membership, so fast-vs-slow age differences should be checked.

**S2. De Pablo-Fernández E, Lees AJ, Holton JL, Warner TT. 2019.** Prognosis and neuropathologic correlation of clinical subtypes of Parkinson disease. *JAMA Neurol* 76(4):470–479. DOI 10.1001/jamaneurol.2018.4377; PMID 30640364; PMCID PMC6459129; https://doi.org/10.1001/jamaneurol.2018.4377. 111 autopsy-confirmed PD (39.6% women). Diffuse malignant: milestone HR 10.90, death HR 3.65. Pathology stage did not differ by subtype. Versus ours: supports the prognostic meaning of the rule-based subtypes in #5.

**S3. von Coelln R, Gruber-Baldini AL, Reich SG, Armstrong MJ, Savitt JM, Shulman LM. 2021.** The inconsistency and instability of Parkinson's disease motor subtypes. *Parkinsonism Relat Disord* 88:13–18. DOI 10.1016/j.parkreldis.2021.05.016; PMID 34091412; https://doi.org/10.1016/j.parkreldis.2021.05.016. 1,185 cross-sectional and 178 longitudinal patients. Prevalence varied by algorithm (TD 5–32%). Only 15–36% of TD patients stayed TD at about 6 years. Versus ours: analogue of the method dependence in #1.

**S4. Krishnagopal S, von Coelln R, Shulman LM, Girvan M. 2020.** Identifying and predicting Parkinson's disease subtypes through trajectory clustering via bipartite networks. *PLoS One* 15(6):e0233296. DOI 10.1371/journal.pone.0233296; PMID 32555729; PMCID PMC7299311; https://doi.org/10.1371/journal.pone.0233296. Non-deep-learning trajectory clustering. 3 subtypes; subtype predicted 4 years ahead with 72% accuracy. The abstract says "a PD clinical dataset", and the PubMed record matches the term PPMI. Versus ours: #2. Early prediction of trajectory subtypes at moderate accuracy, comparable to our baseline+year-1 AUC of about 0.74.

**S5. Iddi S, Li D, Aisen PS, Rafii MS, Litvan I, Thompson WK, Donohue MC. 2018.** Estimating the evolution of disease in the Parkinson's Progression Markers Initiative. *Neurodegener Dis* 18(4):173–190. DOI 10.1159/000488780; PMID 30089306; PMCID PMC6314496; https://doi.org/10.1159/000488780. LTJMM in PPMI. Latent time ordered participants consistently with diagnosis. Striatal SBR and total UPDRS separated stages best. A heterogeneous latent-time-variance extension improved fit. Versus ours: validates LTJMM on PPMI. The heterogeneous-variance extension is a way to test whether time-shift variance differs by subgroup (for example sex, relevant to #6).

**S6. Zhou C, Wang L, Cheng W, et al. (Zhang M senior). 2023.** Two distinct trajectories of clinical and neurodegeneration events in Parkinson's disease. *npj Parkinsons Dis* 9(1):111. DOI 10.1038/s41531-023-00556-3; PMID 37443179; PMCID PMC10344958; https://doi.org/10.1038/s41531-023-00556-3. SuStaIn; 228 PD plus a validation set of 153 PD. Two subtypes; the RBD/autonomic-first subtype had a poorer prognosis. Versus ours: another K = 2 solution, from an event-based progression model rather than clustering.

**S7. Raket LL, Oudin Åström D, Norlin JM, Kellerborg K, Martinez-Martin P, Odin P. 2022.** Impact of age at onset on symptom profiles, treatment characteristics and health-related quality of life in Parkinson's disease. *Sci Rep* 12(1):526. DOI 10.1038/s41598-021-04356-8; PMID 35017548; PMCID PMC8752787; https://doi.org/10.1038/s41598-021-04356-8. 1,436 PD, southern Sweden, up to about 7.5 years of follow-up. Older onset meant faster motor progression and milder dyskinesia/fluctuation trajectories. Versus ours: a continuous driver of progression rate. Note that the abstract does not say whether this is the "Raket latent-time model" the brief refers to.

Also verified but **out of scope** (deep learning), noted only for the coordinator:
- Hähnel T et al. 2024. *npj Parkinsons Dis* 10:95. DOI 10.1038/s41531-024-00712-3; PMID 38698004. **Journal differs from the brief ("npj Digital Medicine").**
- Birkenbihl C et al. 2023. Artificial intelligence-based clustering and characterization of Parkinson's disease trajectories. *Sci Rep* 13:2897. DOI 10.1038/s41598-023-30038-8; PMID 36801900. AI-based trajectory clustering in PPMI; not a cross-cohort replication paper.

---

## Synthesis

**Consensus.** (1) Data-driven PD subtyping reliably finds some heterogeneity in progression rate. Every method surveyed produced a fast/malignant-like group that is worse across motor and non-motor domains: Lewis's rapid-progression group, Lawton's cluster 1, Fereshtehnejad's diffuse malignant, Zhou's SuStaIn subtype 1. (2) The number and size of subtypes depend heavily on method, input features, cut-offs and cohort, with 2–4 subtypes and malignant or minority-subtype shares from about 5% to 30%+ depending on the algorithm. (3) Reproducibility is poor: 0 of 8 solutions reproduced in LABS-PD, cross-cohort kappa was 0.58 at best, and simple motor subtypes change within 1 year for 18–39% of patients. (4) The rule-based diffuse-malignant subtype has the strongest external prognostic validation (autopsy cohort HR 10.9 for milestones).

**Disagreements.** Fereshtehnejad, Lawton and SuStaIn authors present their subtypes as distinct entities with prognostic or biological meaning. Mestre et al. (2018, 2021), whose author group includes some of those same researchers, conclude that PD heterogeneity may be individual-level and resistant to meaningful clusters, and recommend individual-level models. Imaging SuStaIn papers report high within-model longitudinal consistency (78–84%), but that measures consistency of one model over time, not reproducibility across cohorts.

**Where our findings fit.**
- **#1 (fast share 18% → 39% → 30%, K = 3 gives 15%):** fits the documented method and cohort dependence (von Coelln; Mestre 2018) and the continuum interpretation (Mestre 2021). Our fast group being worse on all 7 outcomes matches every published fast/malignant profile.
- **#3 (baseline subtype has almost no prognostic value; year-1 data and direct prediction of decline do better):** consistent with the instability of snapshot subtypes (Simuni; von Coelln) and with Mestre 2021's finding that prognostic value is "largely unknown". It extends that literature with a held-out quantitative estimate.
- **#5 (ARI 0.02 with Fereshtehnejad, but a 21/31/43% gradient):** consistent with poor between-system agreement combined with a shared severity/progression axis. The rule-based split (30/52/18 vs 53/35/12) is plausibly a cut-off/tie artefact, given the all-four-below-75th-percentile definition of mild motor.
- **#4/era (legacy 35.6% vs PPMI 2.0 26.3% fast):** no published comparison exists. Cohort dependence is well documented (Lawton; Mestre 2018), but follow-up length, recruitment route and period effects should be ruled out before reading this as a true case-mix shift.
- **Citation note for the report:** Hähnel et al. 2024 appears on PubMed in *npj Parkinson's Disease* 10:95 (DOI 10.1038/s41531-024-00712-3), not *npj Digital Medicine*.
