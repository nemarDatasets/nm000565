[![DOI](https://img.shields.io/badge/DOI-10.82901%2Fnemar.nm000565-blue)](https://doi.org/10.82901/nemar.nm000565)

# Data and code for "Acoustic regularities define perceptual and cortical representations of voice-likeness" (Hect et al., Current Biology, 2026)

This derivative iEEG dataset contains 53 BrainVision runs of repeat-averaged local field potentials from two auditory n-back tasks. It contains no raw recordings or individual trials.

## Source

[Jasmine Hect, Kyle Rupp, Avniel Ghuman, Lori Holt and Taylor Abel, Zenodo version 1.1](https://zenodo.org/records/20599001), DOI [10.5281/zenodo.20599001](https://doi.org/10.5281/zenodo.20599001), CC-BY-4.0. These five authors created the source release. The separate BIDS conversion is documented in `code/convert_hect2026_bids.py`. The associated paper is [Voice perception reflects graded sensitivity to acoustic cues along the auditory hierarchy](https://doi.org/10.1016/j.cub.2026.07.063).

## Scope and participant counts

The conversion used the neural matrices in `hect2026_neural_lfp.mat` and group stimulus ratings in `hect2026_behavioral.mat`. It excludes individual listener records, the other seven source files and the original MATLAB containers. Raw clinical recordings remain restricted.

The 42 rows in `participants.tsv` represent distinct matrix codes. There are 36 natural-sound codes and 17 synthetic-voice codes, with 11 shared across tasks. Zenodo reports 39 participants. The paper’s sample size section reports 38 participants. Figure 1 lists 33 for natural sounds and 16 for synthetic voices, including 10 who completed both tasks. These counts do not establish which matrix codes correspond to the same person. Do not use the 42 labels as independent individuals or infer which codes belong together.

## Acquisition and conversion

The study used a Ripple Grapevine Nomad R02000 at 1000 Hz. The authors applied a common average reference after channel rejection. The deposited responses are at 200 Hz. Each run contains 6 to 163 SEEG channels. The natural and synthetic tasks have 2,779 and 1,234 channel entries respectively.

The [authors’ analysis script](https://github.com/pbe-lab/Codeshare_Hect2026/blob/333bd1050d3442fb3f20dc37efe3915dff2d777a/hect2026_shareable.m#L419-L445) compares contact labels within matrix codes across tasks. The channel tables store the resulting `kp_vl_chans` and `kp_gsp_chans` flags as `shared_across_tasks`. A value of 1 marks a contact present in both tasks (644 per task across 11 codes). A value of 0 marks a contact present in one task (2,135 natural and 590 synthetic). Earlier versions incorrectly marked these 2,725 entries as bad. The flags provide no measure of signal quality.

- `task-naturalsound` corresponds to the natural sounds matrix (vl), with 144 averages of 2.805 seconds per run.
- `task-synthvoice` corresponds to the synthetic voices matrix (gsp), with 250 averages of 3.805 seconds per run.

The conversion concatenates averages in ascending rating order. Event onsets mark epoch starts. The event tables give stimulus rank, group rating and the epoch offset relative to stimulus presentation. The sum of epoch lengths does not measure recording time.

## Units

The source describes baseline normalization to z-scores over the 500 ms before stimulus onset. Across channel and stimulus pairs, the median standard deviation over that interval (excluding time zero) is 23.82 for natural sounds and 28.60 for synthetic voices. These values are inconsistent with the expected scale of repeat-averaged z-scores. The conversion casts values to float32 without rescaling. Units remain `n/a`. Avoid interpreting the values as volts or standard deviations.

## Privacy and history

The current tree contains 572 tracked files, including 53 BrainVision signal files, 53 headers and 53 marker files. It contains no MATLAB files. All nine MATLAB files belong to earlier commits. The historical free-text finding comes from the `lead_contact` field in `hect2026_metadata.mat`. That file matches the Zenodo checksum and the field identifies a credited creator. The earlier server scan also reported four partially read objects. The conversion retains averaged signals, channel metadata and group ratings without copying the contact field or individual listener responses into the BIDS files. Reconstructing all 53 signals and 53 headers from the pinned neural matrix and channel tables reproduced their SHA-256 checksums. The reports under `code/privacy_screen/` describe the earlier conversion and its comparison against the source.

## Ethics

The [study methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13595310/) state the following.

> The study protocol was approved by the University of Pittsburgh Institutional Review Board (STUDY20030060).

## Directory layout

The root participant table and JSON dictionary describe the labels used in the subject folders. Each `sub-*/ieeg/` directory groups the BrainVision signal (.eeg), header (.vhdr) and marker (.vmrk) files with their recording metadata, channel and event tables, and electrode information. Conversion scripts are in `code/`. The QC report and its summary are in `derivatives/neuralreport/`.
