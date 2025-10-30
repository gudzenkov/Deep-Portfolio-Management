import numpy as np


class StaticAgent:
    """
    Base class for static allocation strategies.

    CRITICAL: NO silent fallbacks - explicit errors on mismatch.
    """

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float)

        # Validate weights
        if not np.isfinite(self.weights).all():
            raise ValueError("CRITICAL: Non-finite weights in static agent")
        if not np.isclose(self.weights.sum(), 1.0, atol=1e-6):
            raise ValueError(f"CRITICAL: Static weights sum to {self.weights.sum()}, not 1.0")

    def act(self, state):
        """
        Return static weights.

        CRITICAL: Fails explicitly if asset count doesn't match.
        """
        n_assets = state.shape[1] if hasattr(state, 'shape') else len(state.columns)

        if len(self.weights) != n_assets:
            raise ValueError(
                f"CRITICAL: Static agent has {len(self.weights)} weights but state has {n_assets} assets"
            )

        return self.weights


class EqualWeightAgent(StaticAgent):
    """Equal weight (1/N) portfolio agent."""

    def __init__(self, n_assets):
        super().__init__(np.ones(n_assets) / n_assets)


class SingleAssetAgent(StaticAgent):
    """Single asset (100% allocation) agent like HODL."""

    def __init__(self, n_assets, asset_index=0):
        weights = np.zeros(n_assets)
        weights[min(asset_index, n_assets - 1)] = 1.0
        super().__init__(weights)