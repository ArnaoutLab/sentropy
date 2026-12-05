![alt text](https://raw.githubusercontent.com/ArnaoutLab/sentropy/main/images/diversity_logo.png)

# <h1> <i>sentropy</i>: A Python package for revealing hidden differences in complex datasets</h1>

[![Python version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue)](https://www.python.org/downloads/release/python-380/)
[![Tests](https://github.com/ArnaoutLab/sentropy/actions/workflows/tests.yml/badge.svg)](https://github.com/ArnaoutLab/sentropy/actions/workflows/tests.yml)

[About](#about) | [Key terms](#key-terms) | [How to cite](#how-to-cite-this-work) | [Installation](#installation) | [Basic usage](#basic-usage) | [Shannon entropy](#shannon-entropy) | [Shannon-type sentropy](#shannon-type-sentropy) | [Multiple measures, *q*](#multiple-measures-and-multiple-q) | [Passing a similarity function](#passing-a-similarity-function) | [Passing a batch similarity function](#passing-a-batch-similarity-function) | [Representativeness](#representativeness) | [Results as a pandas dataframe](#results-as-a-pandas-dataframe) |[Relative sentropy and Cross-sentropy between subset pairs](#relative-sentropy-and-cross-sentropy-between-subset-pairs) | [Ordinariness](#ordinariness) | [Torch, GPU](#using-torch-and-the-gpu) | [Vendi score](#vendi-score) | [Command-line interface](#command-line-interface) | [More applications](#more-applications) | [Alternatives](#alternatives) | [Release history](#release-history) | [Community Guidelines](#community-guidelines)

# About

`sentropy` calculates similarity-sensitive entropies—sentropy—plus Shannon entropy and the other traditional Rényi entropies (of which Shannon entropy is the best known). This README explains how to use sentropy by way of examples; for a more complete description of the API and of the mathematical concepts, please see the [documentation website](https://sentropy.readthedocs.io/en/latest/).

**Sentropy reveals differences that traditional entropy cannot.** Consider two datasets:

[![Alt text](https://raw.githubusercontent.com/ArnaoutLab/sentropy/main/images/sentropy_overview.png)](https://arxiv.org/abs/2511.03849)


# Key terms

- **Shannon entropy** is a weighted sum of the relative probabilities (a.k.a. relative frequencies) of the unique elements in a system (e.g. a dataset), with a special weighting (namely, the log of each probability)
- **Rényi entropies** generalize Shannon entropy by allowing for different weightings, set by varying the **viewpoint parameter *q*** (the log corresponds to *q*=1)
- **sentropy** generalizes Rényi entropies by incorporating elements' similarities and differences via a **similarity matrix**, usually constructed using a **similarity function**
- Exponentiating traditional entropy yields **effective-number a.k.a. D-number forms**, which express entropies in the same, natural unit: the **effective number of elements** present in the dataset
- Higher entropy means more **diverse** (the "D" in D number)
- `sentropy` calculates multiple sentropic **measures**, including *ɑ*, *β*, *ɣ*, and *𝜌*, at both the subset (class) **level** and for the overall dataset

For the most complete background currently available, see [Leinster 2020](https://arxiv.org/abs/2012.02113) and references therein.

# How to cite this work

```
@misc{nguyen2023textitgreylockpythonpackagemeasuring,
      title={sentropy: A Python Package for Revealing Hidden Differences in Complex Datasets}, 
      author={Phuc Nguyen and Rohit Arora and Elliot D. Hill and Jasper Braun and Alexandra Morgan and Miao Li and Liza M. Quintana and Gabrielle Mazzoni and Ghee Rye Lee and Rima Arnaout and Ramy Arnaout},
      year={2023},
      eprint={2401.00102},
      archivePrefix={arXiv},
      primaryClass={q-bio.QM},
      url={https://arxiv.org/abs/2401.00102}, 
}
```

# Installation

`sentropy` is available via the Python Package Index (PyPI) and on GitHub at [https://github.com/ArnaoutLab/sentropy](https://github.com/ArnaoutLab/sentropy)

To install:
```
pip install sentropy
```

or for speedups using `ray` (which as of 31 Dec. 2025 is incompatible with the latest version of Python):
```
pip install sentropy[ray]
```

For unit tests (including a coverage report), run:
```
pip install 'sentropy[tests]'
pytest --pyargs sentropy --cov sentropy
```
The test suite runs successfully on Macintosh, Windows, and Unix systems. Any errors are most likely due to not having installed `ray`.

# Basic usage

The workhorse function is `sentropy.sentropy`:

```
from sentropy import sentropy
```

Main arguments: 

- `P`, a list-like object (e.g. a list, a numpy array) of relative frequencies (or a dictionary of these, one per subset or class; see [below](#representativeness))
- `similarity`, which can be passed as a matrix or a function; the default is the identity matrix $I$
- `q`, the viewpoint parameter; default is `q=1.`
- `measure`, which can be `alpha`, `beta`, `gamma`, or others in the [Leinster-Cobbold-Reeve (LCR) framework](https://arxiv.org/abs/2012.02113); the default is `alpha`
- `level`, which can be `overall` (a.k.a. `dataset`) or `subset` (a.k.a. `class`); the default is `overall`

(We recommend running the below in [ipython](https://ipython.org/), for maximal readability of the output.)

## Shannon entropy

When the similarity matrix is the identity matrix—`sentropy`'s default for `similarity`—there is no similarity between elements *i*≠*j* and sentropy reduces to traditional (Rényi) entropy. At the default `q=1`, this is Shannon entropy. Therefore passing `sentropy` only a `P` yields Shannon entropy, in effective-number form:

```
from sentropy import sentropy
import numpy as np

P = np.array([0.7, 0.3])          # two unique elements comprising 70% and 30% of this single-class dataset, respectively
D1 = sentropy(P)                  # sentropy *without* similarity at default q (q=1) = Shannon entropy,
                                  #   returned in default effective-number (D-number) form (preferred)
                                  # Equivalent to also including the arguments similarity=np.eye(2), measure="alpha", level="overall"
H1 = sentropy(P, eff_no=False)    # traditional, non-effective-number form (eff_no=False)

print(f"D1 = {D1:.2f} elements, which corresponds to H1 = {H1:.2f} nats (= {np.log2(D1):.2f} bits)")
```
Expected output:
```
D1 = 1.84 elements, which corresponds to H1 = 0.61 nats (= 0.88 bits)
```
**Intuition behind effective numbers.** Suppose instead of the frequencies being (0.7, 0.3) they were (0.999999, 0.000001). The population would consist almost completely of element 1. In an intuitive sense, element 2 "shouldn't count" as much. In this case, the effective-number form would be `sentropy(np.array([0.999999, 0.000001]))` = 1.00001. (The traditional form would be ~0, at 1e-5 nats or 2e-5 bits.) In contrast, (0.7, 0.3) is far less skewed, and so the effective number is far closer to 2, at 1.84. The effective number would be *equal* to 2 if the frequencies were equal: (0.5, 0.5).

## Shannon-type sentropy

Passing a non-identity similarity matrix (similarity≠*I*) results in sentropy–here, Shannon-type (i.e. *q*=1):
```
from sentropy import sentropy
import numpy as np

P = np.array([0.7, 0.3])                      # same dataset as above (two elements, one class)
S = np.array([                                # similarity matrix
  [1. , 0.2],                                 # 20% similar to each other
  [0.2, 1. ],
  ])
D1Z = sentropy(P, similarity=S)               # D-number form (preferred). Note defaults: level="overall", measure="alpha", q=1.
H1Z = sentropy(P, similarity=S, eff_no=False) # traditional form

print(f"D1Z = {D1Z:.2f} elements, which corresponds to H1Z = {H1Z:.2f} nats")
```
Expected output:
```
D1Z = 1.55 elements, which corresponds to H1Z = 0.44 nats
```
Non-zero similarity between elements 1 and 2 reduces the overall entropy of the system relative to the [first example above](#shannon-entropy), in which there was zero similarity between the two elements. This can be thought of as a reduction in diversity (whence the "D" in D-number). The "Z" is a convention that means "non-trivial similarity."
In this example, the similarity matrix is a numpy array. It can also be a pandas data frame or various kinds of spicy sparse matrices, e.g. COO or CSR matrices.

## Multiple measures and multiple *q*

To get results for multiple `q` (e.g. 0, 1, and ∞), multiple measures (e.g. alpha and beta), and/or both levels (overall and subset), pass a list-like object to the relevant argument; `sentropy()` returns an object with relevant values:
```
from sentropy import sentropy
import numpy as np

P = np.array([0.7, 0.3])                      # same dataset as above (two elements, one class)
S = np.array([                                # same similarity matrix as above
  [1. , 0.2],
  [0.2, 1. ],
  ])
qs = [0., 1., 2., np.inf]                     # multiple viewpoint parameters
measures = ["alpha", "beta", "gamma"]         # multiple measures
DZ = sentropy(P, similarity=S,                # sentropy...
              q=qs,                           #   ...at multiple qs...
              measure=measures)               #   ...for multiple measures
                                              # note when the result of the sentropy() call contains
                                              # multiple values, it returns a function
for measure in measures:
  for q in qs:
    DqZ = DZ(q=q, measure=measure, which='overall') # D-number form (preferred)
    print(f"D{q:.0f}Z {measure}:\t{DqZ:.2f} elements")
  print()
```
Expected output:
```
D0Z alpha:	1.60 elements
D1Z alpha:	1.55 elements
D2Z alpha:	1.51 elements
DinfZ alpha:	1.32 elements

D0Z beta:	1.00 elements
D1Z beta:	1.00 elements
D2Z beta:	1.00 elements
DinfZ beta:	1.00 elements

D0Z gamma:	1.60 elements
D1Z gamma:	1.55 elements
D2Z gamma:	1.51 elements
DinfZ gamma:	1.32 elements
```
Values never rise, and almost always fall, with increasing *q*. *q*=0, 1, 2, and ∞ can be thought of as "counting-", "Shannon-", "Simpson-", and "Berger-Parker-type" sentropy, respectively. *ɑ*=*ɣ* in this example because there is only one class (see [Leinster 2020](https://arxiv.org/abs/2012.02113)).

## Passing a similarity function

When the similarity matrix would be too large to fit in memory, a function can be passed to `similarity`, allowing similarity to be calculated on the fly:
```
from sentropy import sentropy
import numpy as np

# define a dataset consisting of two amino-acid sequences
elements = np.array(['CARDYW', 'CTRDYW', 'CAKDYW'])     # amino-acid sequences (reminiscent of human IGH CDR3s)
P = np.array([20, 1, 1])                                # the first is present 20 times; the second two are each present once

# define a similarity function where similarity decreases with edit distance between the sequences
from polyleven import levenshtein as edit_distance
def similarity_function(i, j):                          # i, j members of elements
    return 0.3**edit_distance(i, j)

# calculate dataset sentropy (at the defaults measure="alpha" and q=1.)
D1Z = sentropy(P, similarity=similarity_function,
               sfargs=elements)                         # sfargs contains arguments needed by the similarity_function
H1Z = np.log(D1Z)                                       # traditional form (which you could also have returned directly from the sentropy() call with eff_no = False)
print(f"D1Z = {D1Z:.2f} elements, which corresponds to H1Z = {H1Z:.2f} nats")
```
Expected output:
```
D1Z = 1.18 elements, which corresponds to H1Z = 0.16 nats
```
The strings in this example are amino acid sequences, such as might exist in a next-generation sequencing dataset. CARDYW outnumbers the other two 10:1; CTRDYW and CAKDYW might be sequencing errors or mutations. The three sequences are very similar. The combination of these two factors—a big difference in relative frequencies and small differences in sequence—results in this three-element dataset having an effective number of only 1.18 elements. 

By default, when a callable is passed to the `similarity` argument of `sentropy`, the computation is parallelized with the `ray` package. In order to turn off the parallelization, pass `parallelize=False`. If the similarity function is known to be symmetric and that the diagonal entries of the similarity matrix are all 1, a twofold speedup can be obtained by passing `symmetric=True`.

Furthermore, by default, Ray uses all available CPU cores. To limit it to `N` cores, initialize Ray yourself *before* calling `sentropy`:

```
import ray
ray.init(num_cpus=N)
```

Ray keeps its worker processes persistent after the computation finishes, so the memory they occupy is not freed by default. If you prefer to free up that memory, shut Ray down afterwards:

```
ray.shutdown()
```

Note that shutting Ray down means the *next* parallelized computation with `sentropy` will re-initialize it with all cores again, so you would need to repeat `ray.init(num_cpus=N)` as well.

## Passing a batch similarity function
It's also possible to pass a batch similarity function instead of a scalar one. To do this, we apply the decorator `@batch_similarity` imported from `sentropy.similarity` to the similarity function. For example, let's re-use the example of 3 amino-acid sequences from above and use the `rapidfuzz` package to vectorize the calculation of Levenshtein distances:

```
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from sentropy import sentropy
from sentropy.similarity import batch_similarity

elements = np.array(['CARDYW', 'CTRDYW', 'CAKDYW'])   # amino-acid sequences
P = np.array([20, 1, 1])                              # individuals per sequence

@batch_similarity
def similarity_function(A, B):
    # A, B: arrays of sequences; returns the similarity matrix 0.3 ** edit distance
    distances = process.cdist(
        list(A), list(B),
        scorer=Levenshtein.distance,
        workers=-1,                     # use all CPU cores
    )
    return 0.3 ** distances             # same decay as the scalar version

D1Z = sentropy(
    P,
    similarity=similarity_function,
    symmetric=True,                     # Levenshtein distance is symmetric
    sfargs=elements,
    q=1,
    measure="alpha",
)

print(f"D1Z = {D1Z:.2f} effective sequences")
```
We get the same answer 1.18 as using the scalar similarity of course. Here's another example with calculating the diversity of MNIST-like digit datasets using a similarity based on the pixelwise RMSE between images:

```
import numpy as np
from sklearn.datasets import load_digits
from sentropy import sentropy
from sentropy.similarity import batch_similarity

images, labels = load_digits(return_X_y=True)

X = images / 16.0
d = X.shape[1]

# One row per image, one column per digit class
counts = (labels[:, None] == np.arange(10)).astype(int)

@batch_similarity
def rmse_similarity(A, B):
    # Pairwise squared Euclidean distances
    sq = (
        (A * A).sum(axis=1)[:, None]
        + (B * B).sum(axis=1)[None, :]
        - 2.0 * (A @ B.T)
    )

    np.maximum(sq, 0.0, out=sq)

    # Convert RMSE into similarity
    return np.exp(-np.sqrt(sq / d))


result = sentropy(
    counts,
    similarity=rmse_similarity,
    symmetric=True,
    sfargs=X,
    q=1,
    measure=["alpha", "beta", "gamma"],
    return_dataframe=True
)

print(result)
```
In this example we get an alpha diversity of around 13.21, close to the number of classes (which is 10). We note that the batch RMSE similarity above can be numerically unstable because it involves the subtraction of two potentially large numbers, and recommend using it with double-precision datatype (np.float64). For a more numerically stable version of the batch RMSE similarity, we can use the `cdist` function from `scipy`:
```
from scipy.spatial.distance import cdist

@batch_similarity
def rmse_sim_batch(A, B):
    rmse = cdist(A, B, metric="sqeuclidean")
    rmse = np.sqrt(rmse / A.shape[1])
    return np.exp(-rmse)
```
For the user's convenience, we also provide code for a batch version of the cosine similarity (with a linear transformation applied so that the similarity is not negative):
```
@batch_similarity
def cosine_sim_batch(A, B):
    # Compute pairwise dot products
    dot = A @ B.T

    # Compute vector norms
    norm_A = np.linalg.norm(A, axis=1)
    norm_B = np.linalg.norm(B, axis=1)

    # Compute pairwise cosine similarities
    cosine = dot / (norm_A[:, None] * norm_B[None, :])

    # Map cosine similarity from [-1, 1] to [0, 1]
    return (1 + cosine) / 2
```
We note in passing that negative similarities between species can be incompatible with the Leinster-Reeve-Cobbold formalism (because the power means can become complex-valued).

## Representativeness

Suppose you have a dataset of fruits that has two classes, apples and oranges, and you want to know how representative each class is of the whole dataset. `sentropy` lets you do this by measuring the representativeness of each class (*𝜌*, "rho"), which is the reciprocal of *β* diversity (which measures distinctiveness):
```
from sentropy import sentropy
import numpy as np

# a dataset with two classes, "apples" and "oranges"
P1 = np.array([12, 3, 0, 0])                  # apples; e.g. 12 Granny Smith and 3 McIntosh (but no oranges)
P2 = np.array([0,  0, 4, 4])                  # oranges; e.g. 4 navel and 4 cara cara (but no apples) 
P  = {"apples": P1, "oranges": P2}            # package the classes as P
S = np.array([                                # similarities of all elements, regardless of class
  [1.,  0.7, 0.0, 0.0],                       #    note here the non-zero similarity between apples and oranges
  [0.7, 1.,  0.1, 0.3],
  [0.0, 0.1, 1.,  0.9],
  [0.0, 0.3, 0.9, 1. ],
  ])
D1Z = sentropy(P, similarity=S,
               level="subset",                # level="class" is identical; an alias/synonym
               measure="normalized_rho")
R1 = D1Z(which="apples")                      # note, no need to pass a measure or a viewpoint
R2 = D1Z(which="oranges")                     #    because D1Z only computed 1 measure and 1 viewpoint anyway,
                                              #    since no q (defaulting to q=1) and only one measure were passed
print(f"Normalized rho of Class 1 (apples):  {R1:.2f}")
print(f"Normalized rho of Class 2 (oranges): {R2:.2f}")
```
Expected output:
```
Normalized rho of Class 1 (apples):  0.67
Normalized rho of Class 2 (oranges): 0.38
```
The dataset has more apples, and so the "apples" class (Class 1) is more representative of the dataset.

## Results as a pandas dataframe

Same dataset as above, except now results are returned as a dataframe by passing `return_dataframe=True`:
```
from sentropy import sentropy
import numpy as np

# a dataset with two classes, "apples" and "oranges"
P1 = np.array([12, 3, 0, 0])              # apples; e.g. 12 Granny Smith and 3 McIntosh (zeros = oranges)
P2 = np.array([0,  0, 4, 4])              # oranges; e.g. 4 navel and 4 cara cara (zeros = apples)
P  = {"apples": P1, "oranges": P2}        # package the classes as P
S = np.array([                            # similarities of all elements, regardless of class
  [1.,  0.7, 0.0, 0.0],                   #    note here the non-zero similarity between apples and oranges
  [0.7, 1.,  0.1, 0.3],
  [0.0, 0.1, 1.,  0.9],
  [0.0, 0.3, 0.9, 1. ],
  ])
D1Z = sentropy(P, similarity=S,
               level="subset",            # level="class" is identical; an alias/synonym
               measure="normalized_rho",
               return_dataframe=True)
display(D1Z)                              # (ipython) sentropies on the diagonals; relative sentropies on the off-diagonals
```
Expected output:
```
     level  viewpoint  normalized_rho
0   apples          1        0.669532
1  oranges          1        0.375035
```

## Relative sentropy and cross-sentropy between subset pairs
The beta diversity in the LCR framework is basically the relative entropy (i.e. the Kullback-Leibler divergence) between a subset and the overall set. Similarly, the gamma diversity in the LCR framework is basically the cross-entropy between a subset and the overall set. Because the ordinary (i.e. similarity-insensitive) Kullback-Leibler divergence and the ordinary cross-entropy are used throughout machine learning (and elsewhere), we deem it important that the `sentropy` package can compute relative sentropies and cross-sentropies for any pair of subsets. This can be done by passing two `P` arguments, for example we can compute the similarity-sensitive KL divergence as follows:
```
from sentropy import sentropy
import numpy as np

# a dataset with two classes, "apples" and "oranges"
P1 = np.array([12, 3, 0, 0])              # apples; e.g. 12 Granny Smith and 3 McIntosh (zeros = oranges)
P2 = np.array([0,  0, 4, 4])              # oranges; e.g. 4 navel and 4 cara cara (zeros = apples)
S = np.array([                            # similarities of all elements, regardless of class
  [1.,  0.7, 0.1, 0.1],                   #    note here the non-zero similarity between apples and oranges
  [0.7, 1.,  0.1, 0.3],
  [0.1, 0.1, 1.,  0.9],
  [0.1, 0.3, 0.9, 1. ],
  ])
KLZ_12  = sentropy(P1, P2, similarity=S)  # KL of apples to oranges
KLZ_21  = sentropy(P2, P1, similarity=S)  # KL of oranges to apples (recall, KL is not symmetric)

print("Effective-number form of similarity-sensitive KL divergence (KLZ) of:")
print(f"  apples to oranges: {KLZ_12:.2f}")
print(f"  oranges to apples: {KLZ_21:.2f}")
```
Expected output:
```
Effective-number form of similarity-sensitive KL divergence (KLZ) of:
  apples to oranges: 7.84
  oranges to apples: 8.03
```
If we want to get both directions in a table, we can instead pass a pandas dataframe:
```
from sentropy import sentropy
import numpy as np
import pandas as pd

# a dataset with two classes, "apples" and "oranges"
P1 = np.array([12, 3, 0, 0])             # apples; e.g. 12 Granny Smith and 3 McIntosh (zeros = oranges)
P2 = np.array([0,  0, 4, 4])             # oranges; e.g. 4 navel and 4 cara cara (zeros = apples)
S = np.array([                           # similarities of all elements, regardless of class
  [1.,  0.7, 0.1, 0.1],                  #    note here the non-zero similarity between apples and oranges
  [0.7, 1.,  0.1, 0.3],
  [0.1, 0.1, 1.,  0.9],
  [0.1, 0.3, 0.9, 1. ],
  ])
P  = {"apples": P1, "oranges": P2}       # package the classes as P
P = pd.DataFrame(P)
KLZ_df = sentropy(P, P, similarity=S,    # return a dataframe with the KLs on the off-diagonals
              level="class",             
              return_dataframe=True)

KLZ_arr = sentropy(P, P, similarity=S,   # default returns a numpy array with the KLs on the off-diagonals
                  level="class")

print("As a dataframe:")
display(KLZ_df)
print()
print("As a numpy array:")
print(KLZ_arr)
```
Expected output:
```
As a dataframe:
           apples   oranges
apples   1.000000  7.842581
oranges  8.028965  1.000000

As a numpy array:
[[1.         7.84258081]
 [8.02896542 1.        ]]
```
We note that the two abundance matrices passed to `sentropy` need not be the same overall set; `sentropy` calculates the relative sentropy for any two subsets, one from the first overall set and one from the other overall set. We also note that by default, `sentropy` calculates the effective number form of the relative sentropy (i.e. the exponentiated relative sentropy), unless we pass `eff_no=False`.

The syntax to compute the similarity-sensitive analog of the cross entropy for any subset pairs is completely analogous, except that we need to pass `measure="sce"`. We summarize in the table below the relationships between calling `sentropy` with 2 abundance matrices and calling it with only one:

| Leinster–Reeve framework (one abundance matrix) | Two-matrix extension | Relationship |
| --- | --- | --- |
| **Beta diversity** | **Relative sentropy** (similarity-sensitive KL divergence, SKL) | Beta diversity is the exponentiated relative (s)entropy between a subset and its overall set. The 2-matrix relative sentropy generalizes this comparison to any pair of subsets. |
| **Gamma diversity** | **Cross-sentropy** (similarity-sensitive cross-entropy) | Gamma diversity is the exponentiated cross-(s)entropy between a subset and its overall set. The 2-matrix cross-sentropy generalizes this comparison to any pair of subsets. |

## Ordinariness

Suppose you have two datasets of animals. The first dataset consists of fish and ladybugs: a vertebrate and an invertebrate. The second dataset consists of bees, butterflies, and lobsters: all invertebrates. The two datasets are disjoint: there are no fish or ladybugs in the second dataset, and vice versa. However, there are genetic similarities between all these species even though they are in separate datasets. Therefore we can define the similarity between them based on genetic relatedness. Now: suppose you want some measure of how similar each element of the first dataset is to the second dataset, i.e. how much each element would "belong" in the second dataset. This is measured by *ordinariness*: ladybugs would be more "ordinary" in the second dataset, since ladybugs are invertebrates. Strictly speaking this can be calculated without `sentropy`:

```
import numpy as np
P = np.array([5000, 2000, 3000])             # frequencies of a dataset of bees, butterflies, and lobsters, respectively
S_fish    = np.array([0.22, 0.27, 0.28])     # fish's genetic similarities to bee, butterfly, and lobster
S_ladybug = np.array([0.60, 0.55, 0.45])     # ladybug's genetic similarities to each of these
S = np.stack([S_fish, S_ladybug])            # note, a non-square similarity matrix: (ladybug, fish) x (bee, butterfly, lobster)
O_fish, O_ladybug = S @ (P/P.sum())          # ordinariness of fish and ladybugs in the bees/butterflies/lobsters dataset

print("In this bee-butterfly-lobster dataset, with genetics-based similarity, how ordinary would we consider:")
print(f"  a fish?    {O_fish:.2f}")
print(f"  a ladybug? {O_ladybug:.2f}")
```
Expected output:
```
In this bee-butterfly-lobster dataset, with genetics-based similarity, how ordinary would we consider:
  a fish?    0.25
  a ladybug? 0.55
```

but `sentropy` provides speedup with Ray parallelization:

```
from sentropy import interset_ordinariness
import numpy as np

# Three objects in X whose ordinariness we want to calculate.
X = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [0.7, 0.7],
])

# Four objects in the reference set Y.
Y = np.array([
    [1.0, 0.0],
    [0.9, 0.1],
    [0.0, 1.0],
    [0.1, 0.9],
])

# Raw counts for the four elements of Y.
Y_counts = np.array([100, 50, 25, 25])

ordinariness = interset_ordinariness(
    X=X,
    Y=Y,
    Y_abundance=Y_counts,
    similarity=lambda x,y : np.dot(x,y),
)
print(ordinariness)
```
The expected output is
```
[0.7375, 0.2625, 0.7]
```
.
## Using torch and the GPU

To utilize torch instead of numpy, pass `backend="torch"`. To have the computation run on the GPU, pass `backend="torch"` and either `device="mps"` or `device="cuda"`.

```
from sentropy import sentropy
import numpy as np

# a dataset with two classes, "apples" and "oranges"
P1 = np.array([12, 3, 0, 0])                  # apples; e.g. 12 Granny Smith and 3 McIntosh (but no oranges)
P2 = np.array([0,  0, 4, 4])                  # oranges; e.g. 4 navel and 4 cara cara (but no apples) 
P  = {"apples": P1, "oranges": P2}            # package the classes as P
S = np.array([                                # similarities of all elements, regardless of class
  [1.,  0.7, 0.0, 0.0],                       #    note here the non-zero similarity between apples and oranges
  [0.7, 1.,  0.1, 0.3],
  [0.0, 0.1, 1.,  0.9],
  [0.0, 0.3, 0.9, 1. ],
  ])
D1Z = sentropy(P, similarity=S,
               level="subset",                # level="class" is identical; an alias/synonym
               measure="normalized_rho", backend="torch")
R1 = D1Z(which="apples")                      # note, no need to pass a measure or a viewpoint
R2 = D1Z(which="oranges")                     # because D1Z only computed 1 measure and 1 viewpoint anyway
print("R1 using torch:", R1)
print("R2 using torch:", R2)

D1Z = sentropy(P, similarity=S,
               level="subset",                # level="class" is identical; an alias/synonym
               measure="normalized_rho", backend="torch", device="mps")

R1 = D1Z(which="apples")                      # note, no need to pass a measure or a viewpoint
R2 = D1Z(which="oranges")                     # because D1Z only computed 1 measure and 1 viewpoint anyway
print("R1 using torch and GPU:", R1)
print("R2 using torch and GPU:", R2)
```

Expected output:
```
R1 using torch: tensor(0.6695, dtype=torch.float64)
R2 using torch: tensor(0.3750, dtype=torch.float64)
R1 using torch and GPU: tensor(0.6695, device='mps:0')
R2 using torch and GPU: tensor(0.3750, device='mps:0')
```

## Vendi score
This package also computes [Vendi scores](https://arxiv.org/abs/2210.02410), which is an alternative definition of similarity-sensitive diversity in addition to the Leinster-Cobbold-Reeve diversity framework. To compute Vendi scores, we simply pass `measure='vendi'` to the `sentropy` function.
The computation of the Vendi score assumes that the similarity matrix is symmetric and positive semi-definite. No error is raised if the similarity matrix does not obey those two assumptions.

# Command-line interface
The sentropy package can also be used from the command line as the `sentropy` command. For all the CLI options, run
```
sentropy -h
```

## Input and similarity files
The input file (`-i`) is a csv file or tsv file of the same format as the counts matrices expected by the `sentropy` function, saved with `index=False`. For example, use the `count1.csv` in `docs/example_data/`
```
   platter1  platter2
0      12        2
1       3        2
2       1        4
3       1        4
```
If a similarity matrix is used, the `-similarity` flag points to a csv or tsv file containing the pairwise similarities for the species in the input file. The order of species in the file must match the order in the abundance matrix (`count1.csv` here). For example, use the `similarity.csv` in `docs/example_data/`
```
     0    1    2    3
0  1.0  0.7  0.0  0.0
1  0.7  1.0  0.1  0.3
2  0.0  0.1  1.0  0.9
3  0.0  0.3  0.9  1.0
```
If `-similarity` is omitted, the identity similarity is used. Note: the CLI currently accepts precomputed similarity matrices only; the more flexible similarity-function interface (see Passing a similarity function) is available through the Python API.

## One input file: LCR measures and the Vendi score

From the command line from the `sentropy` directory (change `DATA_DIR` is needed):
```
DATA_DIR="docs/example_data/"

sentropy -i "${DATA_DIR}count1.csv" \
         -similarity "${DATA_DIR}similarity.csv" \
         -q 0 1 2 inf \
         -measure alpha beta normalized_rho
```
The output is a table with the requested measures for each viewpoint `q`. If no `-measure` flag is passed, then the measure `alpha` will be computed. If no `-q` flag is passed, the viewpoint parameter 1 is computed. You should see the following results
```
       level  viewpoint     alpha      beta  normalized_rho
0    overall        0.0  3.905850  0.541073        0.951199
1   platter1        0.0  3.270158  0.615077        0.953063
2   platter2        0.0  4.806413  0.436234        0.948558
3    overall        1.0  3.271888  0.608538        0.834007
4   platter1        1.0  2.603652  0.680869        0.860969
5   platter2        1.0  4.522241  0.519026        0.797250
6    overall        2.0  2.896006  0.660379        0.762734
7   platter1        2.0  2.352099  0.720604        0.813494
8   platter2        2.0  4.306931  0.590469        0.700787
9    overall        inf  2.056738  0.780000        0.530504
10  platter1        inf  2.056738  0.805714        0.727562
11  platter2        inf  3.536585  0.780000        0.530504
```

The Vendi score can also be computed, but it cannot be combined with the other measures in a single call, for example:
```
sentropy -i ${DATA_DIR}counts.csv -similarity ${DATA_DIR}similarity.csv -measure vendi -q 1
```
To save the result table to a file, pass `-o` (note that the output is always tab-delimited):
```
sentropy -i ${DATA_DIR}counts.csv -similarity ${DATA_DIR}similarity.csv -q 0 1 inf -o results.tsv
```

## Two input files: relative sentropy and cross-sentropy
With two input files, the CLI computes similarity-sensitive relative sentropy (`-measure sre`, the default in this mode) or similarity-sensitive cross-sentropy (`-measure sce`) between the two subsets, for example:
```
DATA_DIR="docs/example_data/"
sentropy -i ${DATA_DIR}count1.csv ${DATA_DIR}count1.csv -similarity ${DATA_DIR}similarity.csv -q 1 -measure sre
```
Both files must follow the same format (one column per subset, one row per species), and both must list their species in the same order as the similarity matrix. Exactly one or two input files must be given. You should see the following output
```
result: (1.0,           platter1  platter2
platter1  1.000000  1.953477
platter2  2.113172  1.000000)
```


# More applications

In [this preprint](https://arxiv.org/abs/2401.00102) of ours, we appled `sentropy` to various fields, including immunomics, metagenomics, medical imaging, and digital pathology. The code for each of these applications is in the following Jupyter notebooks. Please follow along with the paper:

- [Additional basic-usage examples](https://github.com/ArnaoutLab/diversity_notebooks_and_data/blob/main/fruits_and_animals/fruits_and_animals_fig1_2.ipynb)
- [Immunomics](https://github.com/ArnaoutLab/diversity_notebooks_and_data/blob/main/immunomics/immunomics_fig3.ipynb)
- [Metagenomics](https://github.com/ArnaoutLab/diversity_notebooks_and_data/blob/main/metagenomics/metagenomics_figs4-5.ipynb)
- [Medical imaging](https://github.com/ArnaoutLab/diversity_notebooks_and_data/blob/main/medical_imaging/medical_imaging_fig6-7.ipynb)
- [Pathology](https://github.com/ArnaoutLab/diversity_notebooks_and_data/blob/main/pathology/pathology_fig8.ipynb)

# Alternatives

To date, we know of no other python package that implements all the measures defined by [Reeve at al.](https://arxiv.org/abs/1404.6520)
 - packages in other languages that enable some of the capabilities of `sentropy`: [R](https://github.com/boydorr/rdiversity) and [Julia](https://github.com/EcoJulia/Diversity.jl)
 - [`cdiversity`](https://github.com/AI-SysBio/cdiversity) package calculates Hill-number diversity but without similarity for immune repertoires
 - [`vendi-score`](https://pypi.org/project/vendi-score/#description): alternative for `measure='vendi'` to the `sentropy` function

# Release History

Please see [release history](https://github.com/ArnaoutLab/sentropy/blob/main/docs/changelog.md)

# Community Guidelines
Please see [community](https://github.com/ArnaoutLab/sentropy/blob/main/docs/community.md) if you wish to wishing to contribute to the software, report issues or problems with the software, or seek support
