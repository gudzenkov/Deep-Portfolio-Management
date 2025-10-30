import numpy as np
import polars as pl
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.cluster.hierarchy import cophenet
from scipy.spatial.distance import pdist
import pylab



# On 20151227 by MLdP <lopezdeprado@lbl.gov>
# Hierarchical Risk Parity


def getIVP(cov, **kargs):
    # Compute the inverse-variance portfolio
    ivp = 1. / np.diag(cov)
    ivp /= ivp.sum()
    return ivp


def getClusterVar(cov,cItems):
    # Compute variance per cluster
    cov_=cov.loc[cItems,cItems] # matrix slice
    w_=getIVP(cov_).reshape(-1,1)
    cVar=np.dot(np.dot(w_.T,cov_),w_)[0,0]
    return cVar


def getQuasiDiag(link):
    # Sort clustered items by distance
    link = link.astype(int)
    sortIx = pd.Series([link[-1, 0], link[-1, 1]])
    numItems = link[-1, 3]  # number of original items
    while sortIx.max() >= numItems:
        sortIx.index = range(0, sortIx.shape[0] * 2, 2)  # make space
        df0 = sortIx[sortIx >= numItems]  # find clusters
        i = df0.index
        j = df0.values - numItems
        sortIx[i] = link[j, 0]  # item 1
        df0 = pd.Series(link[j, 1], index=i + 1)
        sortIx = pd.concat([sortIx, df0])  # item 2
        sortIx = sortIx.sort_index()  # re-sort
        sortIx.index = range(sortIx.shape[0])  # re-index
    return sortIx.tolist()


def getRecBipart(cov, sortIx):
    # Compute HRP alloc
    w = pd.Series(1, index=sortIx)
    cItems = [sortIx]  # initialize all items in one cluster
    while len(cItems) > 0:
        cItems = [i[j:k] for i in cItems for j, k in ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]  # bi-section
        for i in range(0, len(cItems), 2):  # parse in pairs
            cItems0 = cItems[i]  # cluster 1
            cItems1 = cItems[i + 1]  # cluster 2
            cVar0 = getClusterVar(cov, cItems0)
            cVar1 = getClusterVar(cov, cItems1)
            alpha = 1 - cVar0 / (cVar0 + cVar1)
            w[cItems0] *= alpha  # weight 1
            w[cItems1] *= 1 - alpha  # weight 2
    return w


def correlDist(corr):
    """
    Calculate distance matrix from correlation matrix.

    CRITICAL: NO silent fallbacks - fails on invalid data.

    Parameters:
    -----------
    corr : pd.DataFrame
        Correlation matrix

    Returns:
    --------
    pd.DataFrame
        Distance matrix

    Raises:
    -------
    ValueError
        If correlation matrix contains NaN or invalid values
    """
    # Validate no NaN values
    if corr.isnull().any().any():
        raise ValueError("CRITICAL: NaN values in correlation matrix")

    # Validate correlation range (allow small numerical errors)
    corr_min = corr.values.min()
    corr_max = corr.values.max()
    if corr_min < -1.01 or corr_max > 1.01:
        raise ValueError(f"CRITICAL: Correlation values outside [-1, 1]: min={corr_min}, max={corr_max}")

    # Clip correlations slightly to avoid numerical issues with perfect correlations
    corr_clipped = corr.clip(-0.999, 0.999)

    # Calculate distance matrix
    dist = ((1 - corr_clipped) / 2.)**.5

    # Validate result
    if dist.isnull().any().any():
        raise ValueError("CRITICAL: NaN values in distance matrix")
    if not np.isfinite(dist.values).all():
        raise ValueError("CRITICAL: Non-finite values in distance matrix")

    return dist


def getHRP(cov, corr):
    """
    Construct hierarchical risk parity portfolio.

    CRITICAL: NO silent fallbacks - validates all inputs and outputs.
    Preserves index/column order from input.

    Parameters:
    -----------
    cov : pd.DataFrame
        Covariance matrix with asset names as index/columns
    corr : pd.DataFrame
        Correlation matrix with asset names as index/columns

    Returns:
    --------
    pd.Series
        Portfolio weights indexed by asset names in sorted order

    Raises:
    -------
    ValueError
        If inputs contain NaN, non-positive variances, or mismatched indices
    """
    # Validate inputs
    if cov.isnull().any().any():
        raise ValueError("CRITICAL: NaN values in covariance matrix")
    if corr.isnull().any().any():
        raise ValueError("CRITICAL: NaN values in correlation matrix")

    # Validate indices match
    if not (cov.index.tolist() == cov.columns.tolist()):
        raise ValueError("CRITICAL: Covariance matrix index != columns")
    if not (corr.index.tolist() == corr.columns.tolist()):
        raise ValueError("CRITICAL: Correlation matrix index != columns")
    if not (cov.index.tolist() == corr.index.tolist()):
        raise ValueError(f"CRITICAL: Covariance index {cov.index.tolist()} != correlation index {corr.index.tolist()}")

    # Create a working copy
    cov_work = cov.copy()

    # Validate and fix diagonal elements (variances must be positive)
    for i in range(len(cov_work)):
        if cov_work.iloc[i, i] <= 0:
            raise ValueError(
                f"CRITICAL: Non-positive variance for asset {cov_work.index[i]}: {cov_work.iloc[i, i]}"
            )

    # Calculate distance matrix
    dist = correlDist(corr)

    # Hierarchical clustering
    link = linkage(dist, 'single')

    # Get quasi-diagonal ordering
    sortIx = getQuasiDiag(link)

    # Map indices to asset names
    sorted_assets = corr.index[sortIx].tolist()

    # Recursive bisection to get weights
    hrp = getRecBipart(cov_work, sorted_assets)

    # Validate output
    if hrp.isnull().any():
        raise ValueError("CRITICAL: NaN values in HRP weights")
    if not np.isfinite(hrp.values).all():
        raise ValueError("CRITICAL: Non-finite values in HRP weights")

    # Validate all input assets have weights
    if not set(hrp.index) == set(cov.index):
        raise ValueError(
            f"CRITICAL: HRP weights missing assets. Input: {set(cov.index)}, Output: {set(hrp.index)}"
        )

    # Return weights sorted by original index order
    return hrp.sort_index()
