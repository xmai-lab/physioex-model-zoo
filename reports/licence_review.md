# Licence review: may the zoo publish weights trained on MASS and SHHS?

Issue: xmai-lab/physioex-model-zoo#5. All sources were read on **2026-12-20** unless stated otherwise.
Quotes are verbatim, copied from the fetched pages or API responses. Nothing here comes from memory.
This is a reading of published terms, not legal advice.

## Summary

| training set | public text on publishing trained weights | verdict |
|---|---|---|
| SHHS (NSRR) | The full NSRR Data Access and Use Agreement (DAUA) is not public. It is completed behind a sign-in. One DAUA clause is public only as quoted by a user on the NSRR forum. A reply on the NSRR forum (not part of the agreement) says that a model trained on SHHS may be put in a product if the data itself is not included. No public text covers *public redistribution of weights*. | **not addressed** (in public text) |
| MASS SS01–SS05 (CEAMS) | The "license for use of the MASS database" is sent by e-mail after approval and is not public. The public terms cover access, ethics approval and citation only. | **not addressed** (in public text) |

**Decision (2026-12-21):** the weights are published **openly under MIT**, without gating. See [Decision](#decision-2026-12-21).

## 1. NSRR (SHHS and the NSRR-distributed evaluation cohorts)

### 1.1 The agreement itself

- The DAUA text is not published as a public page. These public URLs return HTTP 404: `https://sleepdata.org/terms-of-access`, `https://sleepdata.org/dua`, `https://sleepdata.org/standard-dua`. The request flow (`https://sleepdata.org/data/requests/shhs/start`) needs a sign-in.
- The sleepdata.org source code (`github.com/nsrr/sleepdata.org`) stores legal documents in its database. There are routes `legal-documents` and `pages` (`config/routes.rb`), and a LaTeX print header `{\large DATA ACCESS AND USE AGREEMENT}` (`app/views/data_requests/print/_header.tex.erb`). The agreement body is not in the repository.
- The Wayback Machine was offline on the day of reading ("Internet Archive services are temporarily offline."). No archived copy was retrieved.

What NSRR states publicly about the DAUA, from <https://sleepdata.org/about/data-security> (read 2026-12-20):

> "Access to the resources is controlled by per-dataset-access control, and access is only granted to individuals who have completed the web-based Data Access and Use Agreement (DAUA). Each DAUA submission is reviewed by the NSRR Review Committee, and reviewers ascertain that use of data appears appropriate with the intention of data collected and that there is a commitment to keep the data stored securely by the end-user. NSRR DAUAs expire 3 years from the date access is granted"

### 1.2 Derived models: the only public statement

NSRR forum thread "Scope of Commercial Use (SHHS)", <https://sleepdata.org/forum/scope-of-commercial-use-shhs> (read 2026-12-20). A user quotes the DAUA. This is a second-hand quote of the agreement, not the agreement:

> "The DATA ACCESS AND USE AGREEMENT (DAUA) states:
> "permissible uses may include use of the Data/Datasets for research evaluation and testing of a product or technology but will not extend to proposals that include or incorporate the Data/Datasets into such product.""

The user asks: "Does this clause prohibit the integration of an AI model trained on SHHS data into a commercial product? Or does the term "Data/Datasets" refer strictly to the original data, allowing a trained model (a derivative work that does not contain the source data itself) to be used in a product?"

The reply from forum user `DanMobley`. The thread does not label him as staff. A "Mobley D" co-authors the NSRR paper that the SHHS page asks users to cite:

> "Hello. Thank you for your question. The clause prohibits the inclusion or incorporation of the actual Data or Datasets in the commercial product. It does not prohibit the integration of a model trained using the data into the product as long as you are not incorporating the actual data into the product."

The same thread quotes DAUA section 18 on acknowledgement:

> "In all publications and other citations that use resources... User agrees to acknowledge the appropriate grants and references..."

The NSRR reply:

> "The citation and acknowledgments are expected to be included in academic papers, technical white papers, etc., as you mention. They are not expected to be extended to end-user documentation for final products you produce or manufacture."

Reading: NSRR treats a trained model as distinct from "the actual Data or Datasets". The statement concerns putting a model into a product. It does not address public, open redistribution of weights to third parties. It is a forum reply, not an amendment of the agreement.

### 1.3 SHHS-specific terms

<https://sleepdata.org/datasets/shhs> (read 2026-12-20). The page has no "access restrictions" section; the words "commercial" and "restrict" do not occur on it. It sets a citation and acknowledgement duty:

> "When using this dataset, please cite the following: Zhang GQ, Cui L, Mueller R, Tao S, Kim M, Rueschman M, Mariani S, Mobley D, Redline S. The National Sleep Research Resource: towards a sleep data commons. J Am Med Inform Assoc. 2018 Oct 1;25(10):1351-1358. [...] Quan SF, Howard BV, Iber C, Kiley JP, Nieto FJ, O'Connor GT, Rapoport DM, Redline S, Robbins J, Samet JM, Wahl PW. The Sleep Heart Health Study: design, rationale, and methods. Sleep. 1997 Dec;20(12):1077-85. PMID: 9493915. Please include the following text in the Acknowledgements: The Sleep Heart Health Study (SHHS) was supported by National Heart, Lung, and Blood Institute cooperative agreements U01HL53916 (University of California, Davis), U01HL53931 (New York University), U01HL53934 (University of Minnesota), U01HL53937 and U01HL64360 (Johns Hopkins University), U01HL53938 (University of Arizona), U01HL53940 (University of Washington), U01HL53941 (Boston University), and U01HL63463 (Case Western Reserve University). The National Sleep Research Resource was supported by the National Heart, Lung, and Blood Institute (R24 HL114473, 75N92019R002, 75N92025R00007)."

The request page (<https://sleepdata.org/data/requests/shhs/start>) adds an access restriction. It concerns who may access the data, not publication:

> "NOTICE: The US DOJ implemented new regulations that prohibit access to US data by Countries of Concern and Covered Persons as defined by 28 CFR Part 202 ."

**Verdict SHHS: not addressed.** The public text does not mention publishing trained weights. The only related statement (§1.2) treats models as separate from the data. It is a forum reply on product use, not on public release.

### 1.4 NSRR evaluation cohorts (aggregate κ in model cards)

Dataset pages read on 2026-12-20:

| cohort | page | dataset-specific restriction stated on the page |
|---|---|---|
| MESA | <https://sleepdata.org/datasets/mesa> | none stated |
| MrOS | <https://sleepdata.org/datasets/mros> | none stated |
| CCSHS | <https://sleepdata.org/datasets/ccshs> | none stated |
| HomePAP | <https://sleepdata.org/datasets/homepap> | none stated |
| WSC | <https://sleepdata.org/datasets/wsc> | "Wisconsin Sleep Cohort data available on NSRR may be used for non-commercial use by those affiliated with an academic research institution only. Requests for data use will be approved exclusively for sleep related research." |
| CFS | <https://sleepdata.org/datasets/cfs> | "The Cleveland Family Study (CFS) dataset is only available for non-commercial use." |

On these pages, "none stated" means that "commercial", "restrict", "licen", "terms" and "limitation" do not occur in the page text.

Aggregate metrics: none of these pages forbids publishing aggregate results. The DAUA expects publication, given the section 18 acknowledgement duty quoted in §1.2. The WSC and CFS lines limit use to non-commercial use. An academic model card with a per-cohort κ falls within that. Each model card that reports a cohort must carry that cohort's citation and acknowledgement text. **Verdict: aggregate κ for NSRR evaluation cohorts is allowed in practice; there is no explicit clause on aggregate metrics.**

## 2. MASS (CEAMS), SS01–SS05

### 2.1 Access terms (CEAMS page)

<https://ceams-carsm.ca/en/mass/> (read 2026-12-20):

> "The Montreal Archive of Sleep Studies (MASS) is an open-access and collaborative database of laboratory-based polysomnography (PSG) recordings"

> "Biosignals: Polysomnographic data provided as EDF++ files including only the biosignals (EEG, EKG, EMG, EOG, etc.). Access to these files requires that the investigators submit a copy of their project (as approved by their local ethics board) and a proof of ethical approval. Upon reception of these documents, we will provide to the requesting investigators the whole set of PSG files."

> "Once your dossier is complete (documents a) and b) referred to above, if required), we will send you the license for use of the MASS database. If you agree to the terms we will send you the Open-access descriptor and the procedure to download the MASS data through the Canadian Dataverse Repository Borealis ."

> "PSG biosignals will never be available for direct download."

**The "license for use of the MASS database" is not published.** It is sent to each approved applicant. Its text could not be read for this review.

### 2.2 Borealis dataset terms (SS1–SS5)

Borealis Dataverse API, `https://borealisdata.ca/api/datasets/:persistentId/?persistentId=doi:10.5683/SP3/<id>` (read 2026-12-20). The terms are the same for the five biosignal datasets: SS1 `OVISPE`, SS2 `K26LXJ`, SS3 `9MYUCS`, SS4 `MUELFO`, SS5 `WZQMAB`. Each is version 1, released 2022-01.

> termsOfUse: "This dataset is made available under a Creative Commons CC0 license with the following additional/modified terms and conditions: "

> termsOfAccess: "Access to these files requires that the investigators submit a copy of their project (as approved by their local ethics review board) and a proof of ethical approval (IRB). Upon reception of these documents (via mass.cnmtl@ssss.gouv.qc.ca), we will grant access to the requesting investigators for this subset of PSG files."

> citationRequirements: "The user must cite [1] on any scholarly publication or communication that present results obtained using the dataset. [1] O'Reilly, C, Gosselin, N., Carrier, J., & Nielsen, T. (2014) Montreal Archive of Sleep Studies (MASS): An open-access resource for instrument benchmarking & exploratory research, Journal of Sleep Research, 23(6), pp. 628-35, doi: 10.1111/jsr.12169."

The five annotation datasets (`8ZEAWT`, `Y889CS`, `YD8AYI`, `CHG82L`, `7BBHEH`) carry the same termsOfUse and citationRequirements. They have no termsOfAccess, and `fileAccessRequest` is false.

The CC0 sentence ends in a colon. The "additional/modified terms and conditions" are not listed after it. **The CC0 statement must therefore not be read as permission to redistribute derivatives.** The emailed licence (§2.1) is the binding text.

**Verdict MASS: not addressed** in the public text. The only public obligations are ethics approval for access and citation of O'Reilly et al. (2014) in "any scholarly publication or communication that present results obtained using the dataset". A model card reporting MASS results falls under that citation duty.

## 3. Practice: how published sleep models trained on NSRR / MASS release weights

This is evidence of practice, not permission.

| model | training data (as stated by the authors) | where the weights are | stated licence |
|---|---|---|---|
| wav2sleep | README: "After jointly training on over 10,000 overnight recordings from publicly available polysomnography datasets, including SHHS and MESA" (<https://github.com/joncarter1/wav2sleep>) | public HF repos `joncarter/wav2sleep`, `joncarter/wav2sleep-eog` | GitHub repo: MIT; README: "This project is licensed under the MIT License"; HF card metadata: `license:mit` |
| SleepTransformer | README: "These are source code and experimental setup for [SHHS](https://sleepdata.org/datasets/shhs)." (<https://github.com/pquochuy/SleepTransformer>) | README: "**The model weights trained on SHHS** are available at https://zenodo.org/record/7927282"; Zenodo record "SleepTransformer model weights", open, 2023-05-11 | three different statements: GitHub repo licence field MIT; README "License ------------- CC-BY-NC-4.0"; Zenodo weights record `cc-by-4.0` |
| XSleepNet (and SeqSleepNet, FCNN-RNN) | README: "These are source code and experimental setup for [SHHS], [MASS], [Physionet 2018], [Sleep-EDF Explanded]" (<https://github.com/pquochuy/xsleepnet>) | README: "The pretrained models can be downloaded from [Part 1/2](https://zenodo.org/record/5809496) and [Part 2/2](https://zenodo.org/record/5809511)"; both Zenodo records open, 2021-12-29 | README: "CC-BY-NC-4.0"; Zenodo weights records: `cc-by-4.0` |
| U-Sleep | trained on NSRR, PhysioNet and other datasets: "Download all datasets from the [National Sleep Research Resource](https://sleepdata.org), [PhysioNet] or other sleep repositories as described and referenced in the Supplementary Material's *Dataset* section." (<https://github.com/perslev/U-Time>) | not released as downloadable weights: "If you are looking to use our pre-trained U-Sleep model for automated sleep staging, please refer to https://sleep.ai.ku.dk"; "U-Sleep is also available under research and commercial licenses on the [youSleep BETA platform](https://yousleep.ai)." | code: MIT (GitHub licence field) |
| SleepFM (clinical) | README: "Trained on a curated dataset of over 585,000 hours of PSG recordings from approximately 65,000 participants across multiple cohorts", and SHHS was "excluded from pretraining" (<https://github.com/zou-group/sleepfm-clinical>) | in the repo: `sleepfm/checkpoints/model_base`, `model_diagnosis`, `model_sleep_staging` | README: "Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)" |

Observations:
- **NSRR-trained weights are released publicly without gating:** wav2sleep (SHHS, MESA) on HF under MIT, and SleepTransformer (SHHS) on Zenodo under CC BY 4.0.
- **MASS-trained weights released publicly:** XSleepNet / SeqSleepNet pretrained models on Zenodo under CC BY 4.0. The XSleepNet experiments include MASS. Whether these particular Zenodo files include the MASS-trained models was not checked file by file.
- None of these releases quotes a data-provider clause that permits redistribution. The licences chosen vary: MIT, CC BY 4.0 and CC BY-NC 4.0, often inconsistent within the same project. U-Sleep keeps its weights behind a web service.

## 4. Other evaluation cohorts (aggregate results only)

| cohort | source (read 2026-12-20) | licence text | aggregate κ in a model card |
|---|---|---|---|
| HMC | <https://physionet.org/content/hmc-sleep-staging/1.1/> | "Access Policy: Anyone can access the files, as long as they conform to the terms of the specified license. License: Creative Commons Attribution 4.0 International Public License" | allowed, with attribution |
| Sleep-EDF (expanded) | <https://physionet.org/content/sleep-edfx/1.0.0/> | "Access Policy: Anyone can access the files, as long as they conform to the terms of the specified license. License: Open Data Commons Attribution License v1.0" | allowed, with attribution |
| DREAMS | Zenodo record 2650142, "The DREAMS Databases and Assessment Algorithm" (<https://zenodo.org/records/2650142>) | licence `cc-by-nc-nd-3.0`, access `open` | allowed, with attribution. Aggregate metrics are not a redistribution or adaptation of the data. Non-commercial. |
| DCSM | ERDA public archive `db553715ecbe1f3ac66c1dc569826eef` (<https://erda.ku.dk/public/archives/db553715ecbe1f3ac66c1dc569826eef/published-archive.html>) | no licence stated on the archive page. It states: "The intended purpose of the DCSM dataset is development and benchmarking of clinically applicable sleep staging algorithms." and "This dataset was published in: U-Sleep: Resilient High-Frequency Sleep Staging [...] npj Digital Medicine, 2021" | benchmarking is the stated purpose. Publishing aggregate results fits it. Cite the U-Sleep paper. |
| Alzheimer and Parkinson cohorts (`alzheimers_*`, `parkinsons_*`) | physioex readers | not reviewed | results on these cohorts are not published |
| LSEC | physioex reader | not reviewed | results on this cohort are not published |

## Decision (2026-12-21)

The maintainers publish the weights **openly, under the MIT licence, without gating**, in the public
Hugging Face repo `xmai-lab/physioex-zoo`. MIT is the licence of physioex and of this package.

Grounds:
1. The weights contain no recordings, annotations or participant data. The only NSRR statement on
   models separates "a model trained using the data" from "the actual Data or Datasets" (§1.2).
2. Weights trained on the same data are already public under open licences (§3): wav2sleep
   (SHHS, MESA) on Hugging Face under MIT, and SleepTransformer (SHHS) on Zenodo under CC BY 4.0.
3. The binding agreements (NSRR DAUA, MASS licence) are not public and say nothing in their public
   parts against releasing trained weights (§1, §2).

Every model card carries the dataset citations and acknowledgements quoted in §1.3 and §2.2, plus
the PhysioNet, Zenodo and DCSM attributions in §4. Results on the Alzheimer, Parkinson and LSEC
cohorts are not published.

## Spec coverage

| spec item | where |
|---|---|
| NSRR DUA, terms on derived products / models / redistribution / publication | §1.1, §1.2 (DAUA not public; forum-quoted clause and NSRR reply) |
| SHHS-specific terms | §1.3 |
| NSRR evaluation cohorts (MESA, MrOS, WSC, CCSHS, CFS, HomePAP), aggregate metrics | §1.4 |
| MASS access terms and data-sharing agreement; say if not public | §2.1 (licence not public), §2.2 (Borealis terms) |
| Practice: U-Sleep, SleepTransformer, wav2sleep, SleepFM (+ XSleepNet for MASS) | §3 |
| DCSM, HMC, DREAMS, Sleep-EDF, Parkinson/Alzheimer, LSEC | §4 (results on Parkinson/Alzheimer and LSEC not published) |
| Verdict per training set with the exact clause | Summary, §1.3, §2.2 |
| Recommendation (public / gated / private) | [Decision](#decision-2026-12-21): public, MIT |
| PDFs downloaded where terms are PDFs | no provider terms were published as PDF. The NSRR DAUA is a web form behind a sign-in, and the MASS licence is sent by e-mail. |
| No patient data or subject ids | aggregate statements only. No identifiers are quoted. |
