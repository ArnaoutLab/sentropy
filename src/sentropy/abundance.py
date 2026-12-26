"""Module for calculating relative sub- and metacomunity abundances.

Classes
-------
Abundance
    Relative (normalized) species abundances in (meta-/sub-) communities.
    All derived quantities are computed lazily on first access and cached.
"""

from typing import Iterable, Union, Tuple, Optional

from numpy import ndarray, column_stack
from torch import Tensor
from pandas import DataFrame, RangeIndex

from sentropy.backend import get_backend, BaseBackend
from sentropy.similarity import Similarity, _is_default_index
from sentropy.exceptions import InvalidArgumentError

def parse_counts(counts):
    """Return (counts_array, subsets_names, species_names)."""
    if isinstance(counts, DataFrame):
        index = counts.index
        sp = None if _is_default_index(index) else list(index)
        return counts.to_numpy(), counts.columns.to_list(), sp
    if isinstance(counts, dict):
        return column_stack(list(counts.values())), list(counts.keys()), None
    if isinstance(counts, ndarray) or isinstance(counts, Tensor):
        if counts.ndim == 1:
            counts = counts.reshape(-1, 1)
        return counts, list(range(counts.shape[1])), None
    raise TypeError("counts must be a numpy ndarray, pandas DataFrame, dict, or torch Tensor.")

def joint_ordinariness(P: "Abundance", Q: "Abundance", similarity: Similarity):
    """Compute (set, subset, normalized_subset) ordinariness for two
    Abundance objects that share the same similarity, in a single pass.

    Equivalent to `similarity @ P` and `similarity @ Q` computed
    separately, but evaluates the (possibly expensive) similarity matrix
    only once by concatenating P's and Q's abundance vectors into one
    array before the matmul — the same trick `_premultiply_batched` uses
    to fold a single Abundance's set/subset/normalized vectors together.
    """
    backend = P.backend

    def _unify(a: "Abundance"):
        return backend.concatenate(
            (a.set_abundance, a.subset_abundance, a.normalized_subset_abundance),
            axis=1,
        )

    combined = backend.concatenate((_unify(P), _unify(Q)), axis=1)
    all_ord = similarity.self_similar_weighted_abundances(combined)

    wP = 1 + 2 * P.num_subsets
    wQ = 1 + 2 * Q.num_subsets
    P_block, Q_block = all_ord[:, :wP], all_ord[:, wP : wP + wQ]

    def _split(block, n):
        return block[:, [0]], block[:, 1 : 1 + n], block[:, 1 + n :]

    return _split(P_block, P.num_subsets), _split(Q_block, Q.num_subsets)


class Abundance:
    """Relative species abundances in (meta-/sub-) communities,
    with all components needed for diversity calculations.

    Derived quantities (subset_abundance, set_abundance, etc.) are
    computed lazily on first access and cached. This avoids unnecessary
    work when only a subset of the quantities are needed — for example,
    a Vendi score only requires normalized_subset_abundance, not
    set_abundance or subset_normalizing_constants.

    Dependency chain:
        total ← subset_abundance ← set_abundance
        subset_abundance ← subset_normalizing_constants ← normalized_subset_abundance
    """

    def __init__(
        self,
        counts: Union[ndarray, DataFrame, dict],
        subsets_names: Optional[Iterable[Union[str, int]]] = None,
        backend: Union[BaseBackend, None] = None,
    ) -> None:
        self.backend = backend if backend is not None else get_backend("numpy")
        self.counts = (
            self.backend.asarray(counts)
            if hasattr(self.backend, "asarray")
            else self.backend.array(counts)
        )
        self.subsets_names = subsets_names
        self.num_subsets = self.counts.shape[1]

        # Counts must be real, finite, non-negative numbers. Checked before
        # anything else: NaN/inf would otherwise propagate silently through
        # normalization and only surface as NaN diversity values, and
        # negative counts make the abundance distribution meaningless.
        if not bool(self.backend.all(self.backend.isfinite(self.counts))):
            raise InvalidArgumentError(
                f"counts must be finite: found NaN or inf. "
                "Check the input file for empty cells, 'NaN'/'inf' strings, "
                "or a mis-parsed delimiter."
            )
        if bool(self.backend.any(self.counts < 0)):
            raise InvalidArgumentError(
                "counts must be non-negative: negative counts have no "
                "meaning as abundances."
            )

        # An all-zero counts table has no probability distribution to
        # normalize; fail fast with a clear message (mirrors
        # rdiversity's "Partition must not sum to zero").
        if not self.backend.any(self.counts != 0):
            raise InvalidArgumentError(
                "counts must not sum to zero: an all-zero abundance table "
                "has no probability distribution to normalize."
            )

        # Lazy caches — populated on first access
        self._total = None
        self._subset_abundance = None
        self._set_abundance = None
        self._subset_normalizing_constants = None
        self._normalized_subset_abundance = None

    # --- Lazy properties ---

    @property
    def total(self):
        """Total count across all species and subsets."""
        if self._total is None:
            self._total = self.backend.sum(self.counts)
        return self._total

    @property
    def subset_abundance(self):
        """Relative abundances: counts / total (columns sum to subset weights)."""
        if self._subset_abundance is None:
            self._subset_abundance = self.counts / self.total
        return self._subset_abundance

    @property
    def set_abundance(self):
        """Metacommunity abundance: row-wise sum of subset_abundance."""
        if self._set_abundance is None:
            self._set_abundance = self.backend.sum(
                self.subset_abundance, axis=1, keepdims=True
            )
        return self._set_abundance

    @property
    def subset_normalizing_constants(self):
        """Column sums of subset_abundance (weights for aggregating subsets)."""
        if self._subset_normalizing_constants is None:
            self._subset_normalizing_constants = self.backend.sum(
                self.subset_abundance, axis=0
            )
        return self._subset_normalizing_constants

    @property
    def normalized_subset_abundance(self):
        """Subset-normalized abundances: each non-empty column sums
        to 1. An empty subset (all-zero column) stays all-zero
        instead of becoming NaN."""
        if self._normalized_subset_abundance is None:
            denom = self.subset_normalizing_constants
            # Guard 0/0 for empty subsets: a zero denominator is
            # replaced by 1, so an empty subset yields an all-zero
            # column rather than NaN. (Adding the boolean mask works
            # for both numpy and torch via bool->float promotion.)
            safe_denom = denom + (denom == 0)
            self._normalized_subset_abundance = (
                self.subset_abundance / safe_denom
            )
        return self._normalized_subset_abundance

    # --- Similarity interaction ---

    def premultiply_by(
        self, similarity: Similarity
    ) -> Tuple[Union[ndarray, Tensor], Union[ndarray, Tensor], Union[ndarray, Tensor]]:
        """Multiply similarity matrix with all abundance vectors.

        Returns (set_ordinariness, subset_ordinariness, normalized_subset_ordinariness).
        For expensive similarities, batches the three matmuls into one.
        """
        if similarity.is_expensive():
            return self._premultiply_batched(similarity)
        return self._premultiply_separate(similarity)

    def _premultiply_separate(self, similarity: Similarity):
        """Three independent matmuls — cheap similarity (e.g. identity, array)."""
        set_ord = similarity.self_similar_weighted_abundances(self.set_abundance)
        subset_ord = similarity.self_similar_weighted_abundances(
            self.subset_abundance
        )
        norm_ord = similarity.self_similar_weighted_abundances(
            self.normalized_subset_abundance
        )
        return set_ord, subset_ord, norm_ord

    def _premultiply_batched(self, similarity: Similarity):
        """Single matmul on concatenated vectors — expensive similarity (e.g. file, function)."""
        unified = self.backend.concatenate(
            (
                self.set_abundance,
                self.subset_abundance,
                self.normalized_subset_abundance,
            ),
            axis=1,
        )
        all_ord = similarity.self_similar_weighted_abundances(unified)
        n = self.num_subsets
        return (
            all_ord[:, [0]],
            all_ord[:, 1 : (1 + n)],
            all_ord[:, (1 + n) :],
        )
