"""Module for set and subset diversity measures."""

from typing import Iterable, Optional, Union

from pandas import concat, DataFrame, Index, RangeIndex, Series
from numpy import ndarray, errstate
from scipy.sparse import issparse
from sentropy.exceptions import InvalidArgumentError

from sentropy.abundance import Abundance
from sentropy.similarity import (
    _is_default_index,
    Similarity,
    SimilarityFromArray,
    SimilarityFromDataFrame,
    SimilarityFromFunction,
    SimilarityFromSymmetricFunction,
    SimilarityFromFile,
    SimilarityIdentity,
)

from sentropy.components import Components
from sentropy.powermean import power_mean
from sentropy.backend import get_backend

from torch import Tensor

def _import_ray():
    """Return the sentropy.ray module, or explain how to do without it."""
    try:
        from sentropy import ray
    except ImportError as exc:
        raise ImportError(
            "Similarity functions are parallelized with Ray by default, but "
            "ray could not be imported. Install it with "
            "`pip install 'sentropy[ray]'`, or pass `parallelize=False`."
        ) from exc
    return ray


def build_similarity(
    similarity,
    symmetric: bool = False,
    X=None,
    chunk_size: Optional[int] = 10,
    parallelize: bool = True,
    backend=None,
) -> Similarity:
    """Build a Similarity object from the flexible `similarity` argument.

    Factored out of Set.__init__ so callers that need to compare two
    Abundance objects over the *same* species/feature space (e.g.
    sentropy_two_abundances) can build one Similarity and reuse it,
    instead of constructing an equivalent-but-separate one per Abundance —
    which, for an expensive similarity, would mean evaluating it twice.
    """
    if similarity is None:
        return SimilarityIdentity(backend=backend)
    elif isinstance(similarity, ndarray) or isinstance(similarity, Tensor):
        return SimilarityFromArray(similarity=similarity, backend=backend)
    elif isinstance(similarity, DataFrame):
        return SimilarityFromDataFrame(similarity=similarity, backend=backend)
    elif issparse(similarity):
        return SimilarityFromArray(similarity=similarity, backend=backend)
    elif isinstance(similarity, str):
        if chunk_size is None:
            raise ValueError("chunk_size cannot be None when similarity is a file.")
        return SimilarityFromFile(similarity, chunk_size=chunk_size, backend=backend)
    elif callable(similarity):
        if X is None:
            raise ValueError("X cannot be None when similarity is a callable.")
        species_labels = None
        if isinstance(X, DataFrame):
            if not _is_default_index(X.index):
                species_labels = X.index
            X = X.to_numpy()
        if chunk_size is None: 
            raise ValueError("chunk_size cannot be None when similarity is a callable.")
        if symmetric:
            if parallelize:
                SimilarityFromSymmetricRayFunction = _import_ray().SimilarityFromSymmetricRayFunction
                return SimilarityFromSymmetricRayFunction(
                    func=similarity, X=X, backend=backend, species_labels=species_labels
                )
            return SimilarityFromSymmetricFunction(
                func=similarity, X=X, chunk_size=chunk_size, backend=backend, species_labels=species_labels
            )
        else:
            if parallelize:
                SimilarityFromRayFunction = _import_ray().SimilarityFromRayFunction
                return SimilarityFromRayFunction(
                    func=similarity, X=X, backend=backend, species_labels=species_labels
                )
            return SimilarityFromFunction(
                func=similarity, X=X, chunk_size=chunk_size, backend=backend, species_labels=species_labels
            )
    else:
        return similarity


class Set:
    similarity: Similarity
    """Creates diversity components and calculates diversity measures."""

    MEASURES = (
        "alpha",
        "rho",
        "beta",
        "gamma",
        "normalized_alpha",
        "normalized_rho",
        "normalized_beta",
        "rho_hat",
        "beta_hat",
    )

    def __init__(
        self,
        counts: Union[DataFrame, ndarray],
        similarity: Union[ndarray, Similarity, None] = None,
        symmetric: Optional[bool] = False,
        X: Optional[Union[ndarray, DataFrame]] = None,
        chunk_size: Optional[int] = 10,
        parallelize: Optional[bool] = True,
        backend: str = "numpy",
        device: Optional[str] = None,
        subsets_names: Optional[Iterable[Union[str,int]]] = None,
        species_names: Optional[Iterable] = None,
    ) -> None:
        """
        Parameters
        ----------
        counts:
            2-d array with one column per subset, one row per
            species, containing the count of each species in the
            corresponding subsets.
        similarity:
            Optional. Can be:
            - None → use identity (frequency-only)
            - NumPy ndarray, torch Tensor or scipy sparse matrix →
              similarity matrix
            - pandas DataFrame → converted to NumPy array
            - str → path to a csv/tsv similarity file
            - callable taking two rows of X → similarity function
            - Similarity object → used as is
        symmetric:
            Only relevant if similarity is callable. Indicates whether
            similarity(i,j) == similarity(j,i). Default False.
        X:
            Array of features. Only relevant if similarity is callable.
        chunk_size:
            How many rows in the similarity matrix to generate at once.
            Only relevant if similarity is callable or from file.
        parallelize:
            Whether or not to parallelize with ray.
            Only relevant when similarity is callable.
        backend:
            whether to use numpy or torch
        device:
            if backend is torch, whether to use cpu or gpu
        subsets_names:
            Optional names of the subsets (columns of counts).
        species_names:
            Optional species names, checked against any labels carried
            by the similarity.
        """
        # store backend instance
        self.backend = get_backend(backend, device)
        self.counts = counts
        self.abundance = Abundance(
            counts=counts, subsets_names=subsets_names, backend=self.backend
        )
        self.similarity = build_similarity(
            similarity=similarity,
            symmetric=symmetric,
            X=X,
            chunk_size=chunk_size,
            parallelize=parallelize,
            backend=self.backend,
        )
        # Guard the documented contract: similarity dimension must
        # equal the number of species before any matmul runs.
        self.similarity.validate_species(self.counts.shape[0], species_names)

        self._components = None
        self.subset_diversity_hash: dict = {}
        self.species_names = species_names

    @property
    def components(self):
        """Ordinariness vectors — computed on first access, then cached."""
        if self._components is None:
            self._components = Components(
                abundance=self.abundance, similarity=self.similarity
            )
        return self._components

    def subset_diversity(
        self, q: float, m: str, eff_no: bool = True
    ) -> Union[ndarray, Tensor]:
        """Calculates subset diversity measures.

        Parameters
        ----------
        q:
            Viewpoint parameter for diversity measure.
        m:
            Name of the diversity measure. Valid measures include:
            "alpha", "rho", "beta", "gamma", "normalized_alpha",
            "normalized_rho", "normalized_beta", "rho_hat" and "beta_hat".
        eff_no:
            Whether to compute effective numbers or entropies.

        Returns
        -------
        A numpy.ndarray with a diversity measure for each subset. 
        
        Notes
        -----
        A subset with no individuals yields NaN for that entry. Other 
        subsets are unaffected. For "rho_hat" and "beta_hat", N counts 
        only the non-empty subsets.
        """
        if m not in self.MEASURES:
            raise (
                InvalidArgumentError(
                    f"Invalid measure '{m}'. "
                    "Argument 'measure' must be one of: "
                    f"{', '.join(self.MEASURES)}"
                )
            )

        if f"subset_{m}_q={q}" in self.subset_diversity_hash.keys():
            diversity_measure = self.subset_diversity_hash[f"subset_{m}_q={q}"]
            if eff_no == False:
                return self.backend.log(diversity_measure)
            else:
                return diversity_measure

        numerator = self.components.numerators[m]
        denominator = self.components.denominators[m]

        if m == "gamma":
            denominator = self.backend.broadcast_to(
                denominator,
                self.abundance.normalized_subset_abundance.shape,
            )

        # divide with safe handling
        ratio = self.backend.divide(numerator, denominator)

        diversity_measure = power_mean(
            order=1 - q,
            weights=self.abundance.normalized_subset_abundance,
            items=ratio,
            backend=self.backend,
        )
        if m in {"beta", "normalized_beta"}:
            diversity_measure = 1 / diversity_measure

        if m in {"rho_hat", "beta_hat"}:
            # N counts only the subsets that contain individuals
            N = int((self.abundance.subset_normalizing_constants > 0).sum())
            if N > 1:
                if m == "rho_hat":
                    diversity_measure = (diversity_measure - 1) / (N - 1)
                else:
                    diversity_measure = ((N / diversity_measure) - 1) / (N - 1)

        self.subset_diversity_hash[f"subset_{m}_q={q}"] = diversity_measure

        if not eff_no:
            if m == "beta_hat" and self.backend.name == "numpy":
                with errstate(divide="ignore", invalid="ignore"): #because beta_hat can be 0, and its log can be -infinity
                    return self.backend.log(diversity_measure)
            return self.backend.log(diversity_measure)
        else:
            return diversity_measure

    def set_diversity(
        self, q: float, m: str, eff_no: bool = True
    ) -> Union[ndarray, Tensor]:
        """Calculates set diversity measures. 

        Parameters
        ----------
        q:
            Viewpoint parameter for diversity measure.
        m:
            Name of the diversity measure. Valid measures include:
            "alpha", "rho", "beta", "gamma", "normalized_alpha",
            "normalized_rho", "normalized_beta", "rho_hat" and "beta_hat".
        eff_no:
            Whether to compute effective numbers or entropies.

        Returns
        -------
        A Python float: the set diversity measure.

        Notes
        -----
        Empty subsets have zero weight in the overall average. 
        Empty subsets have zero weight in the overall average and are 
        not counted in N for "rho_hat" and "beta_hat".
        """

        subset_diversity = self.subset_diversity(q, m, eff_no=True)

        if m == "beta_hat" and self.backend.name == "numpy":
            with errstate(invalid="ignore"): #because subset beta_hat's can be negative, leading to a complex number for the overall set
                diversity_measure = power_mean(
                    1 - q,
                    self.abundance.subset_normalizing_constants,
                    subset_diversity,
                    backend=self.backend,
                )
        else:
            diversity_measure = power_mean(
                1 - q,
                self.abundance.subset_normalizing_constants,
                subset_diversity,
                backend=self.backend,
            )

        if eff_no == False:
            return self.backend.log(diversity_measure).item()
        else:
            return diversity_measure.item()

    def subsets_to_dataframe(self, q: float, ms=MEASURES, eff_no: bool = True):
        """Table containing all subset diversity values.

        Parameters
        ----------
        q:
            Viewpoint parameters. Affects the contribution of rare species to the diversity
            measure. When q = 0 all species (rare or frequent)
            contribute equally. When q = infinity, only the
            single most frequent species contribute.
        ms:
            Measures to compute.
        eff_no:
            Whether to compute effective numbers or entropies.

        Returns
        -------
        A pandas.DataFrame containing all subset diversity
        measures for a given viewpoint
        """
        data = {}

        for m in ms:
            val = self.subset_diversity(q, m, eff_no)

            if isinstance(val, Tensor):
                val = val.cpu()

            data[m] = val

        df = DataFrame(data)
        df.insert(0, "viewpoint", q)
        df.insert(0, "level", Series(self.abundance.subsets_names))
        return df

    def set_to_dataframe(self, q: float, ms=MEASURES, eff_no: bool = True):
        """Table containing all set diversity values.
        
        Parameters
        ----------
        q:
            Affects the contribution of rare species to the diversity
            measure. When q = 0 all species (rare or frequent)
            contribute equally. When q = infinity, only the
            single most frequent species contributes.
        ms:
            Measures to compute.
        eff_no:
            Whether to compute effective numbers or entropies.

        Returns
        -------
        A pandas.DataFrame containing all set diversity
        measures for a given viewpoint
        """

        data = {}

        for m in ms:
            val = self.set_diversity(q, m, eff_no)

            data[m] = val

        df = DataFrame(
            data,
            index=Index(["overall"], name="level"),
        )

        df.insert(0, "viewpoint", q)
        df = df.reset_index()

        return df

    def to_dataframe(
        self, qs: Iterable[float], ms=MEASURES, level: str = "overall", eff_no: bool = True
    ):
        """Table containing all set and subset diversity
        values.

        Parameters
        ----------
        qs:
            Viewpoint parameters. Affects the contribution of rare species to the diversity
            measure. When viewpoint = 0 all species (rare or frequent)
            contribute equally. When viewpoint = infinity, only the
            single most frequent species contributes.
        ms:
            Measures to compute.
        level:
            Whether to compute subset-level diversities or overall set level ones, or both.
        eff_no:
            Whether to compute effective numbers or entropies.

        Returns
        -------
        A pandas.DataFrame containing all set and subset
        diversity measures for a given viewpoint
        """
        dataframes = []
        for q in qs:
            if level in ["both", "overall"]:
                dataframes.append(self.set_to_dataframe(q=q, ms=ms, eff_no=eff_no))
            if level in ["both", "subset"]:
                dataframes.append(self.subsets_to_dataframe(q=q, ms=ms, eff_no=eff_no))
        return concat(dataframes).reset_index(drop=True)
