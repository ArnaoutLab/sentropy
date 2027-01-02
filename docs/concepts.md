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
The hatted measures rho_hat and beta_hat are not standard measures found in the Leinster-Cobbold-Reeve literature. As mentioned above, they are basically rescaled versions of rho and beta using the number of classes ($N$). The formulas for them are:

$\hat{\rho} = \frac{\rho-1}{N-1},$
$\hat{\beta} = \frac{\beta-\frac{1}{N}}{1-\frac{1}{N}}.$

In the formulas above, we treat $\rho$ as if it is bounded below by 1, and above by $N$ (and the bounds for $\beta$ are the reciprocal of the bounds for $\rho$). Technically speaking, $\rho$ is indeed lower bounded by 1, but it does not have a strict upper bound, as discussed in [Reeve et al.](https://arxiv.org/abs/1404.6520). However, in the naive-type case (i.e. in the similarity-insensitive case), the metacommunity version of $\rho$ (denoted by $R$ in Reeve et al.) is upper bounded by $N$, so we adopted $N$ as a reference scale for the upper bound. 
We note that in pathological cases where $\rho > N$ (e.g. the sexual contact network in Reeve et al.'s section S2.2.12), $\hat{\beta}$ becomes negative.

When there are empty subsets, $N$ only counts the number of non-empty subsets.

## Similarity-sensitive relative entropy and cross-entropy

The two-input measures `sre` (similarity-sensitive relative entropy) and `sce` (similarity-sensitive cross-entropy) are not standard measures in the Leinster-Cobbold-Reeve framework. They are similarity-sensitive generalizations of relative entropy and cross-entropy, respectively. Let $P=(p_i)$ and $Q=(q_i)$ be normalized abundance distributions over the same set of elements, and let $Z$ be their shared similarity matrix. Define the ordinariness of element $i$ with respect to a distribution $P$ as

$$
\mathcal{O}_i(P)=\sum_j Z_{ij}p_j,
$$

and analogously for $Q$.

The effective-number form of SRE is

$$
{}^{q}\!D_{\mathrm{SRE}}(P\|Q) =
\left(
\sum_i p_i
\left[
\frac{\mathcal{O}_i(P)}
{\mathcal{O}_i(Q)}
\right]^{q-1}
\right)^{\frac{1}{q-1}}.
$$

The corresponding entropy (nats) is

$$
{}^{q}\!H_{\mathrm{SRE}}(P\|Q) =
\frac{1}{q-1}
\log
\left(
\sum_i p_i
\left[
\frac{\mathcal{O}_i(P)}
{\mathcal{O}_i(Q)}
\right]^{q-1}
\right).
$$

Similarly, the effective-number form of SCE is

$$
{}^{q}\!D_{\mathrm{SCE}}(P,Q) =
\left(
\sum_i p_i
\mathcal{O}_i(Q)^{q-1}
\right)^{\frac{1}{1-q}}.
$$

The corresponding entropy (nats) is

$$
{}^{q}\!H_{\mathrm{SCE}}(P,Q) =
\frac{1}{1-q}
\log
\left(
\sum_i p_i
\mathcal{O}_i(Q)^{q-1}
\right).
$$

At $q=1$, the expressions are defined by continuity, giving

$$
H_{\mathrm{SRE}}(P\|Q) =
\sum_i p_i
\log\frac{\mathcal{O}_i(P)}{\mathcal{O}_i(Q)}
$$

and

$$
H_{\mathrm{SCE}}(P,Q) =
-\sum_i p_i\log\mathcal{O}_i(Q).
$$

The SRE and SCE measures are directional: $P$ supplies the weighting distribution, while $Q$ supplies the reference ordinariness in both cases. When `eff_no=True` (the default), the package returns the effective-number forms; when `eff_no=False`, it returns the entropy forms in nats.

## Ordinariness

The **ordinariness** of an element is the abundance-weighted average of its
similarity to every element of a dataset: how much it "belongs". It is the
building block of all the measures above, and
{func}`~sentropy.sentropy.interset_ordinariness` computes it for elements of one set with
respect to a *different* reference set.
