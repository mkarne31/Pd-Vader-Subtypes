# PPMI documentation

- `PPMI_Data_User_Guide_20260806.pdf` is the PPMI Data User Guide (MJFF, updated 6 August 2026). It has no participant
  data: its examples are synthetic or aggregate. It is here for team members with approved PPMI access. Keep this repo
  private.

## What to download

Download from IDA (https://ida.loni.usc.edu/pages/access/studyData.jsp) using **Download → Study Data**. Pick the files
below and don't use the "ALL" option. Write down the download date: PPMI has no version control, and publications must
state it. Save the files in a folder outside this repo, never inside it.

### Needed for RQ1 (the reproduction of Hähnel et al. 2024)

| IDA group / subgroup | File | Used for |
|---|---|---|
| Study Docs / Data & Databases | Code List (Annotated), Data Dictionary (Annotated) | Checking codes (open issues 2, 3, 6) and file and column names |
| Study Docs / Study Methods | Methods for Defining PD Med Use | ON/OFF exam choice and the untreated rule (issues 1, 6) |
| Subject Characteristics / Patient Status | Participant Status | Cohort (PD), enrolment |
| Subject Characteristics / Subject Demographics | Demographics | Sex, birth date |
| Medical History | PD Diagnosis History | Diagnosis date |
| Motor Assessments / MDS-UPDRS | Part I (Non-motor Aspects of Daily Living) | UPDRS I (rater part) |
| Motor Assessments / MDS-UPDRS | Part I Patient Questionnaire | UPDRS I (patient part) |
| Motor Assessments / MDS-UPDRS | Part II Patient Questionnaire | UPDRS II, PIGD |
| Motor Assessments / MDS-UPDRS | Part III (Treatment Determination and Motor Examination) | UPDRS III, PIGD, Hoehn & Yahr, ON/OFF state |
| Motor Assessments / MDS-UPDRS | Part IV Motor Complications | UPDRS IV |
| Non-motor Assessments / Neuropsychological Tests | Montreal Cognitive Assessment (MoCA) | MoCA |
| Non-motor Assessments / Autonomic Tests | SCOPA-AUT | SCOPA-AUT |

### Needed later (validation, RQ3, medication reporting)

| IDA group / subgroup | File | Used for |
|---|---|---|
| Medical History | LEDD Concomitant Medication Log | Levodopa-equivalent dose (reporting only) |
| Imaging / DaTSCAN | DaTscan Analysis | Validation (striatal binding ratios) |
| Non-motor Assessments / Sleep Disorder Tests | Epworth Sleepiness Scale, REM Sleep Behavior Disorder Questionnaire | Validation |
| Biospecimen | SAA Biospecimen Analysis Results | RQ3: alpha-synuclein SAA |
| Biospecimen | Current Biospecimen Analysis Results | RQ3: NfL, Abeta42, p-tau |

## Notes from the guide that affect our code

- **MDS-UPDRS Part III `101` means "unable to rate"** (Section 6.1). It must be treated as missing (open issue 2).
- **Missing `PDSTATE`** (Section 6.1): when ON/OFF is blank, use `PAG_NAME`, which is `NUPDR3OF` or `NUPDR3ON`. Newer
  records use `NUPDRDOSE3` (open issue 6).
- **Demographics `SEX`**: 0 = female, 1 = male (Section 4.1).
- **Dates are rounded** to the month to protect privacy (Section 5).
- **One participant has two IDs**, PATNO 4067 and 244087 (Section 3.1).
- **`ENROLL_STATUS`** values differ in capitalisation, such as "Withdrew" and "withdrew" (Section 3.8).
- **EVENT_ID best practice** for longitudinal analysis is under review by PPMI (Section 5).
