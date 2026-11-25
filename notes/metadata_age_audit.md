# Donor age metadata audit (from source code, not yet from h5ad files)

*2026-11-18. Source: `0_preprocessing/Step 2/*.r` in
https://github.com/kasperlab/Yuan_CampamaSanz_et_al_2026_JID*

Metadata fields set by the pipeline (in `adata.obs`): `age_years`, `age_range`,
`development_stage_ontology_term`, `sun_exposure`, `anatomical_region_level_1`, `disease`.

## Key findings

1. **`sun_exposure` = "unknown" in every study.** The sun-exposed vs. sun-protected fallback is
   not possible from this field. A rough proxy is `anatomical_region_level_1`
   (Head vs. Torso), but body site is almost always fixed per study (confounded with dataset).
2. **Age is available for most studies.** Healthy donors only are counted below (labels such as
   HC / Normal / Ctrl / H). Which samples Skin Explorer keeps must still be checked in the h5ad files.
3. **Some studies have a wide age range inside one dataset.** These are the key studies for
   separating the aging signal from the dataset effect.

## Per-study table (healthy donors)

| Study | Healthy donors with age | Age range (years) | Within-study age spread | Body site |
|---|---|---|---|---|
| Zou_Liu_DevelopmentalCell_2020/2021 | 9 | 18–76 | **Wide** | Head (eyelid) |
| Belote_Torres_NatureCellBiology_2021 | 14 adults (+ fetal, neonatal) | 24–81 | **Wide** | varies |
| Boldo_Lyko_CommunicationsBiology_2020 | 5 | 25–70 | **Wide** | Torso |
| Xu_Chen_Nature_2022 | 5 (H01–H05) | 18–78 | **Wide** | ? |
| Reynolds_Greenleaf_NatureGenetics_2023 | 6 (C_PB, C_SD) | 20–65 | Wide | Head |
| Tabib_Lafyatis_NatureCommunications_2021 | ? (22 ages listed, healthy subset unclear) | 23–69 | Wide | Extremities |
| Theocharidis_Bhasin_NatureCommunications_2022 | ? (healthy subset unclear) | 34–81 | Wide | ? |
| Rojahn_Brunner_JACI_2020 | 7 (HC1–7) | 27–49 | Medium | ? |
| Rindler_Brunner_MolecularCancer_2021 | 4 (HC) | 44–57 | Narrow | ? |
| Gaydosik_Fuschiotti_ClinCancerRes_2019 | 4 (HC) | 48–64 | Narrow | unknown |
| Gao_Hu_CellDeathDisease_2021 | 3 (Ctrl) | 23–47 | Medium | ? |
| Hughes_Shalek_Immunity_2020 | 3 (Normal; 2 given as ranges) | 56–70 | Narrow, old | unknown |
| Vorstandlechner_Mildner_NatComm_2021 | 3 (skin) | 30–43 | Narrow | ? |
| Alkon_Stingl_JACI_2022 | 3 (NHS) | 24–37 | Young only | unknown |
| Liu_Landen_CellStemCell_2024/2025 | 3 | 22–29 | Young only | Torso |
| Boothby_Rosenblum_Nature_2021 | 3 (HC) | 64–67 | Old only | ? |
| Ji_Khavari_Cell_2020 | 10 (normal skin of cSCC patients) | 63–98 | Old only | ? |
| Wang_Atwood_NatureCommunications_2020 | all | 0 (neonatal) | – | Torso |
| Reynolds_Haniffa_Science_2021 | from a variable (`age_c`) | check h5ad | ? | ? |
| Kim_Nagao_NatureMedicine_2020, Takahashi_Lowry_JID_2020 | `age_range` only | check h5ad | ? | Torso / Head |
| Cheng_Cho_CellReports_2018, Dunlap_Rao_JCIInsight_2022, He_Guttman_JACI_2020, Wiedemann_Andersen_CellReports_2023 | none | unknown | – | – |

cSCC = cutaneous squamous cell carcinoma. JACI = Journal of Allergy and Clinical Immunology.

## Implications for the design

- **Young vs. old comparison is feasible.** Keep the "Wide" studies as the core set.
- Studies with only one age group (Ji = old only, Liu_Landen = young only) are **fully confounded**:
  any batch correction that mixes them will mix age with dataset. Good test cases for over-correction.
- Body site differs between studies, so it is a second confounder (include as a covariate).

## Body site coverage (`anatomical_region_level_1/2/3`)

Counts are **samples in the source scripts, including disease samples**: verify healthy samples in the h5ad files.

| Body site | Studies (age info) | Notes |
|---|---|---|
| Face | Zou_Liu (eyelid, 9 donors, 18–76); Xu (2); Boothby (2); Ji (2, old only) | Mostly one dataset → no multi-dataset benchmark possible |
| Scalp | Reynolds_Greenleaf (20–65); Takahashi (age range); Cheng (no age); Ji (2) | Hair-bearing; different biology from face |
| Arm / forearm | Tabib (forearm, 23–69); Rojahn (9); Rindler (10); Belote (8); Theocharidis (11); Xu (4); Vorstandlechner (2); Ji (3); Boothby (1) | **Most datasets with age** → best body-site-matched subset |
| Leg | Belote (12); Rindler (6); Gao (4); Xu, Boothby, Vorstandlechner (1 each) | Can join arm as "Extremities" |
| Torso (abdomen, back, breast, groin, hip) | Boldo (groin, 25–70); Kim (flank); Liu_Landen (lower back, young only); Vorstandlechner (abdomen); Xu; Reynolds_Haniffa; Cheng | Sun-protected sites |
| Special sites (exclude or treat separately) | Wang_Atwood (neonatal foreskin); Theocharidis (diabetic foot, 33); Wiedemann (palm, sole); Belote (foot, hand) | Acral and genital skin differ strongly from other skin |

## Still to verify in the h5ad files

- Which donors/samples are kept in each Skin Explorer h5ad (healthy only?).
- Exact values of `age_years` / `age_range` for Reynolds_Haniffa, Kim, Takahashi.
- Donor counts per study (to match the reported 146 donors).
