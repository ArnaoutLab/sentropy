# Understanding sentropy

This page is a short glossary. For the full theory see
[Leinster & Cobbold (2012)](https://doi.org/10.1890/10-2402.1),
[Reeve et al.](https://arxiv.org/abs/1404.6520) and
[Leinster (2020)](https://arxiv.org/abs/2012.02113).

## From Shannon entropy to sentropy

**Shannon entropy** is a weighted sum of the log relative frequencies of the
unique elements of a dataset. **Rényi entropies** generalize it with a
*viewpoint parameter* $q$ ($q=1$ is Shannon). **Sentropy** generalizes Rényi
entropy further by using a **similarity matrix** $Z$, whose entry
$Z_{ij} \in [0, 1]$ says how similar elements $i$ and $j$ are
($Z_{ii}=1$). With the identity matrix, sentropy reduces to ordinary Rényi
entropy.

**Effective numbers.** Exponentiating an entropy gives an *effective number*
(also called a D-number or Hill number): the number of equally abundant,
completely dissimilar elements that would give the same entropy. `sentropy`
returns effective numbers by default; use `eff_no=False` for entropies in nats.
Higher means more diverse.

## The viewpoint parameter $q$

$q$ controls how much rare elements count. At $q=0$ every element counts
equally; as $q$ grows, common elements dominate; at $q=\infty$ only the most
common element matters. Informally, $q = 0, 1, 2, \infty$ give "counting-",
"Shannon-", "Simpson-" and "Berger–Parker-type" sentropy. Values never rise as
$q$ increases. Values of $q$ above 100 are treated as $\infty$.

Commonly used values of the viewpoint parameter are non-negative. However, the sentropy package supports negative viewpoint parameters as well. At $q < 0$, the rarer elements are up-weighted, and at $q = -\infty$ only the rarest element matters. 

## Levels: dataset and class

A dataset can be split into **classes** (also called subsets). Measures can be
computed for the **overall** dataset, for each **subset**/class, or both
(`level="overall"`, `"subset"`/`"class"`, `"both"`).

## Measures

Pass these names as `measure=`. "Raw" measures weight each class by its share
of the whole dataset; "normalized" measures first normalize each class to sum
to one, so classes of different sizes are directly comparable.

| `measure=` | What it quantifies |
|---|---|
| `alpha`, `normalized_alpha` | Diversity of a class on its own: the effective number of distinct elements in it. |
| `beta`, `normalized_beta` | **Distinctiveness** of a class relative to the rest of the dataset. |
| `rho`, `normalized_rho` | **Representativeness** of a class of the whole dataset; the reciprocal of $\beta$. |
| `beta_hat`, `rho_hat` | $\beta$ and $\rho$ rescaled using the number of classes. |
| `gamma` | Diversity of the whole dataset as seen from a class; the exponentiated cross-entropy between the class and the dataset. |
| `sre` | **Relative sentropy** (similarity-sensitive KL divergence). Needs two count arguments. |
| `sce` | **Cross-sentropy** (similarity-sensitive cross-entropy). Needs two count arguments. |
| `vendi` | The [Vendi score](https://arxiv.org/abs/2210.02410), an alternative similarity-sensitive diversity based on the eigenvalues of the similarity matrix. |

For a dataset with a single class, $\alpha = \gamma$ and $\beta = 1$.

## Hatted measures
The hatted measures rho_hat and beta_hat are not standard measures in the original Leinster–Cobbold–Reeve (LCR) framework. They are rescaled versions of rho and beta, respectively, using the number of classes, $N$:

[
\hat{\rho} = \frac{\rho-1}{N-1},
\qquad
\hat{\beta} = \frac{\beta-\frac{1}{N}}{1-\frac{1}{N}}
= \frac{N\beta-1}{N-1}.
]

Recall that $\beta=1/\rho$. These transformations are defined for $N>1$.

The motivation for these rescalings is to put the measures on an intuitive reference scale. In the naïve-type case (i.e. when the similarity matrix is the identity, $Z=I$), the familiar bounds are $1 \leq \rho \leq N$ and, equivalently, $1/N \leq \beta \leq 1$. The hatted measures map these reference intervals to $[0,1]$: rho_hat maps $\rho=1$ to 0 and $\rho=N$ to 1, while beta_hat maps $\beta=1/N$ to 0 and $\beta=1$ to 1.

Importantly, these are reference bounds, not universal bounds. For general similarity matrices, $\rho$ has a lower bound of 1 but need not be bounded above by $N$. Reeve et al. discuss this distinction in Appendix S2.1.2 and give an example in Appendix S2.2.12 (the sexual contact network) in which $\rho>N$. Consequently, rho_hat can exceed 1 and beta_hat can be negative. Such values are mathematically possible and should not automatically be interpreted as errors; they indicate that the result lies outside the naïve-type reference interval.

The number of classes $N$ is the number of columns in the counts matrix, including columns corresponding to empty classes.

## Ordinariness

The **ordinariness** of an element is the abundance-weighted average of its
similarity to every element of a dataset: how much it "belongs". It is the
building block of all the measures above, and
{func}`~sentropy.sentropy.interset_ordinariness` computes it for elements of one set with
respect to a *different* reference set.
