# Why plasma p-tau217 is higher in fast-progressing early PD while CSF p-tau181 and total tau are flat

Extends `research_notes/Sex aware PD subtyping literature/biomarkers_subtype_sex.md` (Q2, Q3). Every paper was retrieved from PubMed in this session (title, journal, year, DOI). Full text was read for Tropea 2026 (Ann Neurol), Irwin 2020, Weinshel 2022, Mielke 2022, Woo 2025, Kouchache 2026, Zarhin 2026 and Pichet Binette 2023, and searched for Li 2026 (NPJ), Hibar 2026, Brooker 2026 and Fernandes Gomes 2025. All others are abstract only. The PPMI preprint was read through automated extracts, so its numbers need checking against the PDF. All arithmetic under "Inferences" is mine. No PPMI data were opened. Research was stopped early; unverified points are listed under Gaps.

Two alerts:
- The PPMI plasma p-tau217 assay is **Roche Elecsys** according to a preprint of 20 Nov 2026 (Q5). The earlier note's gap "no study measured plasma p-tau217 in PPMI" is out of date.
- Tropea 2026 gives HR 1.597 in the abstract and 1.489 (adjusted for age, sex, APOE ε4) in the full text. It used Lilly's assay in U/mL, not comparable with PPMI values.

## Q1. What plasma p-tau217 measures in PD/PDD/DLB, amyloid prevalence, and prediction of progression

### Takeaway
In Lewy body disease p-tau217 marks Alzheimer-type pathology and is about 2.5 times higher when it is present. Only 15-20% of early PD are amyloid-positive, the same as controls, and p-tau217 predicts later cognitive decline but shows little cross-sectionally.

### Cited Findings
- Autopsy (46 PD, 10 DLB): median 0.274 vs 0.110 U/mL with vs without Alzheimer co-pathology (2.5-fold), AUC 0.845. Co-pathology in 35% of PD and 60% of DLB. — [Tropea 2026, Ann Neurol](https://doi.org/10.1002/ana.78201)
- Amyloid-PET-positive vs negative iRBD/PD/DLB: 0.78 vs 0.31 pg/mL (2.5-fold), AUC 0.88, "substantial overlap". — [Woo 2025](https://doi.org/10.1002/alz.70788)
- 187 autopsies: p-tau217 tracks Thal and Braak stage and is unaffected by α-synuclein or primary tauopathy; 48% without Alzheimer pathology had raised GFAP. — [Kivisäkk 2026, Neurology](https://doi.org/10.1212/WNL.0000000000214351)
- PPMI amyloid PET positive: 10/48 PD (21%) — [Fiorenzato 2018](https://doi.org/10.3233/JAD-180390); 5/32 PD (15.6%) vs 2/11 controls — [Weinshel 2022](https://doi.org/10.3233/JPD-212989).
- PPMI SAA-positive PD: CSF Alzheimer profile (Aβ42/p-tau181 < 39.2) in 9.3% vs 9.8% of controls; these patients were older (67.9 vs 60.3) and more often APOE ε4 carriers (47.6% vs 22.6%). — [Zarhin 2026, J Parkinsons Dis](https://doi.org/10.1177/1877718X261477521)
- General population: amyloid positivity 10% at age 50 to 44% at 90, not associated with sex — [Jansen 2015, JAMA](https://doi.org/10.1001/jama.2015.4668); 13.3% under 70 and 38.3% at 70-77 — [Mielke 2022, Nat Med](https://doi.org/10.1038/s41591-022-01822-2).
- Prediction: 123 PD over 5.1 years, dementia HR 5.49 (2.37-12.74) for p-tau217 ≥ 0.268 pg/mL and 1.24 per 0.1 pg/mL. — [Li 2026, NPJ Parkinsons Dis](https://doi.org/10.1038/s41531-026-01469-7)
- Contradicting: 165 non-demented PD, cross-sectional, no association with cognition or MDS-UPDRS I-III after FDR correction. — [Kouchache 2026, Mov Disord](https://doi.org/10.1002/mds.70400)

### Inferences
- Higher p-tau217 in a PD subgroup most likely means a larger share of amyloid-positive patients; the difference is carried by a minority.
- Null cross-sectional and positive longitudinal results fit our design (baseline marker, later trajectory).

### Gaps
- No in vivo amyloid prevalence in PD by age band. No validation of the Roche assay against PET or autopsy in PD.

## Q2. Is a 14-16% higher geometric mean plausible?

### Takeaway
Yes. It corresponds to about 12-19 percentage points more amyloid-positive patients in the fast group, which is the order PPMI data predict for patients who decline cognitively.

### Cited Findings
- Roche Elecsys plasma p-tau217, amyloid-positive vs negative: 0.516 vs 0.220 pg/mL unimpaired, 0.835 vs 0.361 impaired (2.3-fold). — [Hibar 2026, Alzheimers Dement](https://doi.org/10.1002/alz.71009)
- PPMI SAA-positive PD at 5 years: MCI in 14 patients with the Alzheimer profile (58.3%) and 72 without (20%); attrition 43.9% vs 15%. — [Zarhin 2026](https://doi.org/10.1177/1877718X261477521)
- Lewy continuum, MCI vs unimpaired: 0.35 vs 0.30 pg/mL (1.17-fold, not significant). — [Woo 2025](https://doi.org/10.1002/alz.70788)
- PPMI CSF Aβ42 in PD: mean 909.5 pg/mL, SD 410.7, 31.5% below 683. — [Weinshel 2022](https://doi.org/10.3233/JPD-212989)

### Inferences
- Mixture model: ratio = F^(prevalence gap). For ratio 1.14 the gap is 19 points at F = 2.0, 15 at 2.35, 14 at 2.5, 12 at 3.0. Our CI (1.04-1.26) spans 4 to 25 points at F = 2.5.
- From Zarhin's counts the Alzheimer profile is about 13-18 points more frequent among patients with MCI at 5 years, giving an expected ratio of 1.12-1.18 for a purely cognitive grouping. Our seven-outcome cluster at 1.14 is at the upper end of that expectation.
- The same 15-point gap predicts a CSF Aβ42 difference of about 70-90 pg/mL (assuming amyloid-positive PD average 500-600 pg/mL). Our 69 pg/mL fits; it is non-significant because Aβ42 varies widely (SD 410).

### Gaps
- No published p-tau217 comparison between data-driven PD progression clusters. Published fold differences are arithmetic, so the true gap needed may be larger.

## Q3. Why CSF p-tau181 and total tau do not show it

### Takeaway
In early PD, CSF p-tau181 and total tau are lower than in controls, follow CSF α-synuclein, and are lower still in amyloid-positive patients; about 9% of p-tau181 values sit at the assay floor, mostly in amyloid-positive patients. A null result is expected.

### Cited Findings
All from [Irwin 2020, Ann Neurol](https://doi.org/10.1002/ana.25811) unless stated:
- Measuring range for p-tau181 is 8-120 pg/mL and total tau 80-1,300 pg/mL.
- PD vs controls: p-tau181 13.40 vs 15.44 pg/mL; total tau 157.7 vs 173.5 pg/mL.
- Baseline p-tau181 reported missing in 37/416 PD (8.9%) and 16/192 controls; total tau in 13/416.
- Missing p-tau181: 33/129 (25.6%) of PD with low Aβ42 vs 3/281 (1.1%) with normal Aβ42.
- PD with low Aβ42 had lower p-tau181 (10.82 vs 14.04) and total tau (124.1 vs 169.5), the opposite of AD.
- Correlations: p-tau181 vs α-synuclein 0.80; total tau vs p-tau181 0.97.
- Only 6.9% of PPMI PD were p-tau181-positive by the AD cutoff; the ratios p-tau181/Aβ42 and total tau/Aβ42 predicted cognitive impairment (p < 0.001) while p-tau181 (p = 0.20) and total tau (p = 0.60) alone did not. — [Weinshel 2022](https://doi.org/10.3233/JPD-212989)
- Prediction is inconsistent: positive in PPMI over 8 years — [Xu 2024](https://doi.org/10.1007/s00415-024-12856-6); "inconsistent" across 18 studies — [Abraham 2026](https://doi.org/10.1016/j.parkreldis.2026.108332).
- Plasma p-tau217 beats p-tau181 for amyloid PET (AUROC 0.855 vs 0.805) — [Mielke 2022](https://doi.org/10.1038/s41591-022-01822-2); plasma p-tau217 (91%) matches CSF p-tau217 and exceeds CSF p-tau181 (87%) — [Therriault 2023](https://doi.org/10.1002/alz.13026).

### Inferences
- If the fast group has more amyloid-positive patients, PPMI data predict lower CSF tau in that group, cancelling any Alzheimer-related rise. Ratios of 1.01 and 1.00 are what cancellation looks like.
- The 37 missing values match our 36 below-limit rows. Setting them to the limit compresses the amyloid-positive patients; a censored model would be cleaner.
- The proper CSF check is the p-tau181/Aβ42 ratio by subtype.

### Gaps
- Irwin does not state that missing values are below-range results. No PD study compares plasma p-tau217 with CSF p-tau181 in the same patients.

## Q4. Could non-disease factors create 14-16%?

### Takeaway
Kidney function, BMI, comorbidity and sex cannot; age needs a non-linear check because p-tau217 is flat until 65-70 and then rises almost only in amyloid-positive people.

### Cited Findings
- Age: rise starts at 65-70; slope 12 times steeper in amyloid-positive people. Men about 10% higher than women (0.144 vs 0.131 pg/mL). CKD +0.62 SD vs amyloid +0.82 SD. — [Mielke 2022](https://doi.org/10.1038/s41591-022-01822-2)
- Amyloid-negative unimpaired people: modest rise with age, no effect of BMI or kidney function. — [Du 2024](https://doi.org/10.1002/alz.14100)
- eGFR 45 vs 60: +31% (ALZpath) in amyloid-negative people. — [Bornhorst 2025, Neurology](https://doi.org/10.1212/WNL.0000000000210287)
- CKD "fold increase" 0.09-0.36 vs amyloid 1.26-1.27 in unimpaired people. — [Janelidze 2023](https://doi.org/10.1001/jamaneurol.2023.0199)
- eGFR not associated with p-tau217 after age and sex in the normal-to-mild range. — [Arslan 2025](https://doi.org/10.1186/s13195-025-01692-z)
- eGFR < 60 in 0.9% of non-demented PD. — [Li 2026](https://doi.org/10.1038/s41531-026-01469-7)
- Creatinine and BMI mainly affect NfL and GFAP, p-tau217 "to a lesser extent"; BMI effect on p-tau217 disappears after adjusting for amyloid. — [Pichet Binette 2023](https://doi.org/10.1002/alz.12787)
- Plasma tau fell as Lewy pathology increased (102 donors). — [Montoliu-Gaya 2025](https://doi.org/10.1002/alz.70562)
- PSP/corticobasal syndrome had higher p-tau217 than PD — [Li 2026, Neurology](https://doi.org/10.1212/WNL.0000000000214406); contradicted by Kivisäkk 2026 (Q1).

### Inferences
- A 14% difference would need CKD about 50 points more common in the fast group, or eGFR about 13% lower at equal age. Neither is credible.
- Non-linear age is partly the biology (amyloid rises with age). Test with a spline, age strata, and APOE ε4 frequency by subtype.
- Artefact likelihood: low for kidney, sex, comorbidity, BMI; moderate for age; unknown for assay batch.

### Gaps
- No confounder data for the Roche assay. No data on eGFR or BMI by PD progression subtype. Storage stability not searched.

## Q5. PPMI plasma p-tau217: assay and publications

### Takeaway
One preprint (PPMI authors) reports Roche Elecsys p-tau217 on a cobas e 801 and finds baseline p-tau217 predicts cognitive, functional and autonomic outcomes in SAA-positive PD, not MDS-UPDRS III.

### Cited Findings
- [Preprint] Tropea, Coughlin, Brooker et al., medRxiv 20 Nov 2026, PMID 43100360: 331 PD and 97 controls with p-tau217; median 0.15 vs 0.14 pg/mL; top tertile > 0.174 pg/mL; cognitive milestone HR 23.887 (5.458-104.544, unit unclear); MoCA slope -1.787 (p = 0.0006); functional dependence HR 14.126; MDS-UPDRS II slope 2.64 (p = 0.014); worse baseline SCOPA-AUT (p = 0.043); no MDS-UPDRS III association; tertiles differed by sex (p = 0.0395, direction not given). NfL and GFAP by NCRAD on Quanterix. Kidney function and BMI not mentioned. — [medRxiv](https://doi.org/10.64898/2026.11.18.26368420)
- Roche product name "Elecsys Phospho-Tau (217P) Plasma". — [Roche](https://diagnostics.roche.com/gb/en/c/elecsys-pt217p.html)
- Elecsys prototype: AUC 0.878-0.907 vs amyloid PET; below 0.189 pg/mL rules out amyloid; quantification limit 0.056 pg/mL. — [Hibar 2026](https://doi.org/10.1002/alz.71009)

### Inferences
- The PPMI label "Ptau217p" matches Roche's "217P" code. The preprint is a partial independent replication of our result and its domain pattern matches our cluster inputs.
- PPMI's median is below Roche's rule-out threshold, consistent with a positive minority.

### Gaps
- Project 276, the laboratory and the assay date are unverified. The abstract mentions a "balance outcome" that the Results extract did not confirm. No published PPMI plasma p-tau181 paper was found.

## Q6. Are fewer SAA-positive and higher p-tau217 one phenomenon?

### Takeaway
Partly at most. One cohort links SAA-negative PD to amyloid, PPMI has not tested it, and p-tau217 predicts decline within SAA-positive PD.

### Cited Findings
- SAA-negative PD: lower CSF Aβ42, 5 of 7 amyloid-positive on Aβ42/40, more PIGD. — [Fernandes Gomes 2025](https://doi.org/10.1002/alz.70284)
- PPMI: 80 SAA-negative PD; no co-pathology biomarkers analysed; 11/77 changed diagnosis (6 MSA, 1 PSP, 1 corticobasal). — [Brooker 2026](https://doi.org/10.1002/mds.70197)
- PPMI S/A groups (PD and controls pooled): APOE ε4 50.8% in SAA-negative amyloid-positive; dementia HR 2.72 per category. — [Qiang 2026](https://doi.org/10.1016/j.nbd.2026.107452)
- Alzheimer-continuum cohorts (n = 2,315): SAA-positive people had **more** amyloid. — [Pichet Binette 2024](https://doi.org/10.1002/alz.14225)

### Inferences
- With about 80 SAA-negative sporadic PD in PPMI, they can explain only part of a 14-point gap.
- Decisive check: repeat the comparison in SAA-positive patients only; cross-tabulate SAA by p-tau217 within subtype.

### Gaps
- No PPMI publication reports p-tau217 or amyloid status by SAA status in PD. Chahine 2025 full text not opened.

## Q7. Motor and autonomic decline, or only cognition?

### Takeaway
Not only cognition: low Aβ42 and p-tau217 relate to PIGD, freezing, autonomic symptoms and daily function, with small effects; the link to MDS-UPDRS III is weak or late.

### Cited Findings
- PPMI: lower Aβ42 predicted PIGD (β -0.007 per 100 pg/mL), MDS-UPDRS III (-0.16), SCOPA-AUT (-0.12); effects "relatively small". — [Irwin 2020](https://doi.org/10.1002/ana.25811)
- PPMI: Aβ42 predicted freezing of gait, HR 0.997 per pg/mL. — [Kim 2019](https://doi.org/10.1212/WNL.0000000000006692)
- PIGD phenotype has lower Aβ42 in de novo PD — [Alves 2013](https://doi.org/10.1136/jnnp-2012-303808); amyloid PET relates to PIGD severity — [Müller 2013](https://doi.org/10.1002/mds.25213); low Aβ42 predicts gait decline — [Rochester 2017](https://doi.org/10.1212/WNL.0000000000003840).
- DLB: Alzheimer profile gave faster MDS-UPDRS I (2.72 vs 1.21/yr) and II (4.60 vs 1.93/yr). — [Coughlin 2025](https://doi.org/10.1212/WNL.0000000000214346)
- PPMI: motor scores differed by Alzheimer profile only at 8 years (n = 16). — [Zarhin 2026](https://doi.org/10.1177/1877718X261477521)
- Contradicting: Alzheimer pathology staging did not differ between clinical subtypes at autopsy. — [De Pablo-Fernández 2019](https://doi.org/10.1001/jamaneurol.2018.4377)

### Inferences
- The domains linked to amyloid (MoCA, PIGD, SCOPA-AUT, MDS-UPDRS I and II) are the ones that build our cluster. Check which outcomes separate fast from slow most.

### Gaps
- No PPMI data on p-tau217 and MDS-UPDRS IV.

## Q8. Plasma GFAP

### Takeaway
GFAP predicts decline modestly and is not specific to amyloid; a non-significant ratio of 1.05 is expected.

### Cited Findings
- [Preprint] PPMI: cognitive milestone HR 1.004 per pg/mL; lost significance with APOE. — [medRxiv](https://doi.org/10.64898/2026.11.18.26368420)
- 184 PD: 69.8 vs 57.9 pg/mL in controls; higher in women; postural instability HR 1.009 per pg/mL. — [Lin 2023, BMC Med](https://doi.org/10.1186/s12916-023-03120-1)
- "Marginal role" after adjustment — [Pilotto 2024](https://doi.org/10.1007/s00415-024-12669-7); no association in non-demented PD — [Kouchache 2026](https://doi.org/10.1002/mds.70400).
- DLB: GFAP did not differ by amyloid status. — [Bolsewig 2024](https://doi.org/10.1212/WNL.0000000000209418)

### Inferences
- Per SD (about 36 pg/mL) the HRs are roughly 1.15-1.38. GFAP is more exposed than p-tau217 to kidney, BMI and sex effects.

### Gaps
- No GFAP data by amyloid status in PD.

## Q9. Sex differences in PD

### Takeaway
Almost no evidence; PPMI shows no sex difference in amyloid positivity, so a similar ratio in men and women is expected.

### Cited Findings
- Women were 31.8% of PD with low Aβ42 and 35.2% with normal Aβ42 — [Irwin 2020](https://doi.org/10.1002/ana.25811); 42.8% vs 36.2% by CSF Alzheimer profile, p = 0.3 — [Zarhin 2026](https://doi.org/10.1177/1877718X261477521).

### Inferences
- Our larger Aβ42 difference in women has no comparator; report it as a subgroup estimate.

### Gaps
- No PD study gives p-tau217 by sex with an effect size or tests sex as a modifier.

## Synthesis

### Takeaway
(1) Most likely cause: more Alzheimer-type amyloid co-pathology in the fast group. (2) CSF tau is flat because it falls with amyloid positivity in PD and hits the assay floor. (3) Artefact is unlikely except incomplete age adjustment. (4) 14-16% is the expected size.

### Cited Findings
- See Q1-Q7; key sources are [Irwin 2020](https://doi.org/10.1002/ana.25811), [Zarhin 2026](https://doi.org/10.1177/1877718X261477521), [Hibar 2026](https://doi.org/10.1002/alz.71009) and the [PPMI preprint](https://doi.org/10.64898/2026.11.18.26368420).

### Inferences
- Supported wording: "consistent with more Alzheimer co-pathology in fast progressors". Not supported: a causal claim.
- Checks in order of value: SAA-positive only; CSF p-tau181/Aβ42 ratio by subtype; APOE ε4 by subtype; non-linear age; proportion above 0.174 pg/mL; eGFR, BMI and assay batch; censored model for p-tau181.

### Gaps
- No PET or autopsy in our sample. Roche assay unvalidated in PD. Project 276 unverified. Preprint numbers read from extracts. Several papers abstract-only.
