---
title: 'sentropy: Similarity-Sensitive Entropy in Python'
tags:
  - sentropy
  - Shannon entropy
  - Simpson's index
  - metagenomics
  - immunomics
  - computational pathology
  - medical imaging
  - machine learning
  - Python
  - data science
  - diversity
authors:
  - name: Phuc Nguyen PhD
    orcid: 0000-0001-9993-8434
    affiliation: 1
  - name: Rohit Arora PhD
    orcid: 0000-0001-7128-6403
    affiliation: 1
  - name: Elliot D. Hill MSc
    orcid: 0009-0004-1987-3749
    affiliation: "1,2"
  - name: Jasper Braun PhD
    orcid: 0000-0003-1250-4399
    affiliation: 1
  - name: Alexandra Morgan
    orcid: 0000-0001-7787-0547
    affiliation: 1
  - name: Miao Li
    orcid: 0009-0004-4951-2899
    affiliation: 1
  - name: Liza M. Quintana MD
    orcid: 0000-0002-5043-7425
    affiliation: 1
  - name: Gabrielle Mazzoni
    affiliation: "1,3"
  - name: Ghee Rye Lee MMSc MM
    orcid: 0000-0001-6614-0223
    affiliation: "1,4"
  - name: Rima Arnaout MD
    orcid: 0000-0002-7134-0040
    affiliation: 5
  - name: Ramy Arnaout MD DPhil
    orcid: 0000-0001-6955-9310
    affiliation: "1,6,7"
affiliations:
- name: Department of Pathology, Beth Israel Deaconess Medical Center, Boston, MA 02215, United States
  index: 1
- name: Department of Biostatistics and Bioinformatics and Duke AI Health, Duke University School of Medicine, Durham, NC 27710, USA
  index: 2
- name: University of Virginia School of Medicine, Charlottesville, VA 22903, USA
  index: 3
- name: Department of Surgery, Duke University School of Medicine, Durham, NC 27710, USA
  index: 4
- name: Department of Medicine, Bakar Institute for Computational Health Sciences, and Center for Intelligent Imaging, University of California San Francisco, San Francisco, CA 94143, USA
  index: 5
- name: Division of Clinical Informatics, Beth Israel Deaconess Medical Center, Boston, MA 02215, USA
  index: 6
- name: Harvard Medical School, Boston, MA 02115, USA
  index: 7
date: 26 June 2026
bibliography: paper.bib
---

# Summary

Entropy, the main measure of information content, uncertainty, diversity, surprise, and disorder across many fields, derives exclusively from elements' frequencies, ignoring the rich information encoded by elements' similarities. Similarity-sensitive entropy or "sentropy" captures this missing information [@LeinsterCobbold2012; @reeve2016partitiondiversity; @leinsterEntropyDiversityAxiomatic2020]. The `sentropy` Python package calculates traditional entropy's sentropic counterparts, including variants by Rényi order $\alpha$/Hill viewpoint parameter $q$ (the Rényi sentropies, with Shannon sentropy for $\alpha=q=1$), sentropic versions of Hill's diversity indices [@hill1973diversity] (the similarity-sensitive effective/D-number forms of Shannon entropy, Simpson's index, the Berger-Parker index, etc.), and both the Leinster-Cobbold-Reeve (LCR) family of measures and the Vendi scores (quantum sentropies) [@nguyenComparingFrameworksSimilarityaware]. `sentropy` also calculates sentropic $\alpha$, $\beta$, and $\gamma$ diversities, relative sentropy (the sentropic generalization of Kullback-Leibler divergence), and cross sentropy. The package has 100% code coverage and is optimized for speed and large datasets.

# Statement of need
Shannon entropy and related "traditional" entropies measure the information encoded by the frequency distribution of a system's unique elements. Similarities among elements encode additional information. Some applications:

- **Biological sciences:** immunomes (incorporating sequence, structural, and/or functional similarities between antibodies and between T-cell receptors) [@aroraRepertoirescaleMeasuresAntigen2022], microbiomes (genetic and/or metabolic similarities among microorganisms), viromes (sequence and/or tropism similarities among viruses), transcriptomes (RNA transcripts), sequencing libraries (sequences), biomes (species)
- **Medical sciences:** imaging datasets (similarities among images) [@couch2024beyond], diseases, patient cohorts (patients), drug candidates, diets (foods)
- **Physical sciences:** materials, chemical compounds, minerals, geography and terrain
- **Engineering/industry:** machine learning (similarities among elements in image/text/video datasets), supply chains, industries (e.g. for antitrust determination), investment portfolios
- **Social sciences:** populations, societies, political organizations, boards of directors, classrooms, committees (to optimize representation), sports teams (similarities among players), museums (exhibits/artwork)

The `sentropy` package is designed to calculate the full range of sentropic quantities in these and other contexts.

# State of the field
Because entropy and diversity are closely related, packages that calculate diversity can be used to facilitate some sentropic measurements. 
Specifically, packages for calculating frequency- and similarity-sensitive $\alpha$ and $\beta$ diversities in effective-number form are available in R through [`rdiversity`](https://github.com/boydorr/rdiversity) [@reeve2016partitiondiversity] and Julia through [`Diversity.jl`](https://github.com/EcoJulia/Diversity.jl) [@reeve2016partitiondiversity], but, to our knowledge, no equivalent package exists for Python, a widely used language, particularly in machine learning. The Python package [`cdiversity`](https://github.com/AI-SysBio/cdiversity) [@pelissier2023] calculates Hill-number diversity but without similarity. The [ `vendi-score`](https://pypi.org/project/vendi-score/#description) [@friedman2023vendiscorediversityevaluation] Python package calculates Vendi scores but not $\alpha/\beta/\gamma$ diversities, relative sentropies, or the LCR framework's quantities.


# Software design
`sentropy` is designed for speed (via vectorization and parallelization), especially on large datasets. Large datasets present a special challenge: because sentropic measures require calculating the similarity between each pair of unique species in the dataset, and because pairwise similarities are usually inputted as elements of an $n\times n$ matrix ($Z$), naive implementations tax computer memory for large $n$, and may even be too large to write to disk. For example, assuming standard 8-byte floating point precision, a single dataset of a million unique elements would require 8TB of memory. Immunomes, microbiomes, and imaging datasets routinely contain tens or hundreds of thousands of unique elements, as do transcriptomes, cell atlases, and other complex datasets. Moreover, a single study can involve tens to hundreds of such datasets (e.g., one per sample/volunteer/patient) and thereby many millions of unique elements in all (for sentropic measurements on the entire collection). *rdiversity* and *Diversity* both require the similarity matrix to be stored in memory. `sentropy` implements on-the-fly calculations for such cases, processing similarities either row-by-row or in batches. Such streaming trades repeated similarity computation for a bounded memory footprint, avoiding large intermediate matrices while also achieving faster execution in our experiments.

`sentropy` is accessible both through the Python API and as a command-line executable, `sentropy`, which reads a counts file (CSV or TSV) and an optional similarity-matrix file and prints or saves the table of results. With two input files it computes similarity-sensitive relative sentropy or cross-sentropy between the two subsets. Currently the CLI accepts precomputed similarity matrices only — the more flexible similarity-function interface is available through the Python API.

This software article complements our previous preprint [@nguyen2026textitsentropypythonpackagerevealing], which introduced an early version of the 'sentropy' package. The early version of sentropy was released under the name `greylock`, and is much less developed in functionality than version 1.7.2 of 'sentropy' discussed in this article. Compared with the version described there, the present article adds the Vendi score, a faster relative sentropy computation, an implementation of the cross-sentropy, a revised API for the interset ordinariness measure, PyTorch and GPU support, a batch version of on-the-fly similarity calculation, and a more expansive command-line interface usage. This software article also complements the methods paper [@nguyenComparingFrameworksSimilarityaware] that compared the Leinster–Cobbold–Reeve and Vendi-score frameworks it implements.

# Research impact statement

Since its initial release, `sentropy` (originally called *[greylock](https://github.com/ArnaoutLab/diversity)*) has been adopted in peer-reviewed scientific literature spanning computational biology and information theory. The package was employed and cited in *Nature Communications* [@ferreiraSelfsupervisedLearningLabelfree2025a] for self-supervised cardiac ultrasound segmentation, where it supported analysis of over 18,000 clinical echocardiograms. Additionally, it formed the computational backbone of a theoretical investigation into similarity-sensitive entropy metrics published in Physical Review E [@nguyenComparingFrameworksSimilarityaware], involving comparative analysis across 53 benchmark ML datasets. `sentropy` also has applications in data efficiency and data pruning, important in machine learning [@chinnENRICHingMedicalImaging2023].

# AI usage disclosure
The authors used GitHub Copilot for inline code suggestions, and also used the Lumo, Perplexity, ChatGPT and Claude LLMs to help with code optimization. The authors reviewed and validated all AI-suggested edits and bear full responsibility for the final work.

# Author contribution statement

- Phuc Nguyen: Software (major refactor of the greylock API into the sentropy API), Investigation (medical imaging and pathology sections), Writing
- Rohit Arora: Software (original greylock implementation)
- Elliot D. Hill: Software (original greylock implementation), Writing
- Jasper Braun: Software (original greylock implementation), Investigation (immunomics section), Writing
- Alexandra Morgan: Software (original greylock implementation), Investigation (metagenomics section), Writing
- Miao Li: Software (testing the relative-sentropy functionality)
- Liza M. Quintana: Writing
- Gabrielle Mazzoni: Writing
- Ghee Rye Lee: Writing
- Rima Arnaout: Supervision, Funding acquisition
- Ramy Arnaout: Conceptualization, Supervision, Writing – original draft, Funding acquisition


# References
