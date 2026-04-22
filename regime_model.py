"""
regime_model.py — Market Regime Detection
===========================================
GMM-based regime detection with bull/bear/sideways classification
and regime-adaptive risk management helpers.
"""

import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
from typing import Optional, Dict, Tuple


class RegimeModel:
    """
    Detects market regimes (Bull, Bear, Sideways) using Gaussian Mixture Models.
    Provides regime probabilities and risk management helpers.
    """

    def __init__(self, n_components: int = 3, random_state: int = 42):
        self.n_components = n_components
        self.gmm = GaussianMixture(
            n_components=n_components,
            covariance_type='full',
            random_state=random_state,
            n_init=3,
        )
        self.regime_probs: Optional[np.ndarray] = None
        self.regime_labels: Dict[int, str] = {}  # maps component idx → 'bull'/'bear'/'sideways'
        self._fitted = False

    def fit(self, data: pd.DataFrame) -> 'RegimeModel':
        """
        Fit the GMM on features (typically returns + volatility).
        Automatically labels regimes based on mean return.
        """
        clean_data = data.dropna()
        if len(clean_data) < 50:
            return self

        self.gmm.fit(clean_data)
        self._fitted = True

        # Label regimes by return mean
        # Find which feature column represents returns (first one)
        means = self.gmm.means_[:, 0]  # first feature = returns
        sorted_indices = np.argsort(means)

        # Lowest mean = bear, highest = bull, middle = sideways
        if self.n_components >= 3:
            self.regime_labels = {
                sorted_indices[0]: 'bear',
                sorted_indices[-1]: 'bull',
            }
            for idx in sorted_indices[1:-1]:
                self.regime_labels[idx] = 'sideways'
        elif self.n_components == 2:
            self.regime_labels = {
                sorted_indices[0]: 'bear',
                sorted_indices[1]: 'bull',
            }

        return self

    def predict_regimes(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Predict regime probabilities for each timestep.
        Adds columns: 'regime_0', 'regime_1', ..., 'regime_pred', 'regime_bear', 'regime_bull'
        """
        if not self._fitted:
            return data

        clean_data = data.dropna()
        if clean_data.empty:
            return data

        probs = self.gmm.predict_proba(clean_data)
        self.regime_probs = probs

        # Create probability columns
        cols = [f'regime_{i}' for i in range(self.n_components)]
        probs_df = pd.DataFrame(probs, index=clean_data.index, columns=cols)

        # Hard prediction
        preds = self.gmm.predict(clean_data)
        probs_df['regime_pred'] = preds

        # Named regime probabilities
        bear_idx = [k for k, v in self.regime_labels.items() if v == 'bear']
        bull_idx = [k for k, v in self.regime_labels.items() if v == 'bull']

        if bear_idx:
            probs_df['regime_bear'] = probs[:, bear_idx[0]]
        if bull_idx:
            probs_df['regime_bull'] = probs[:, bull_idx[0]]

        # Join back
        merged = data.join(probs_df, how='left')
        return merged

    def get_bear_probability(self, data_row: pd.Series) -> float:
        """Get bear regime probability for a single timestep."""
        if 'regime_bear' in data_row.index:
            return float(data_row['regime_bear'])

        # Fallback: find bear regime column
        bear_idx = [k for k, v in self.regime_labels.items() if v == 'bear']
        if bear_idx and f'regime_{bear_idx[0]}' in data_row.index:
            return float(data_row[f'regime_{bear_idx[0]}'])
        return 0.0

    def get_bull_probability(self, data_row: pd.Series) -> float:
        """Get bull regime probability for a single timestep."""
        if 'regime_bull' in data_row.index:
            return float(data_row['regime_bull'])

        bull_idx = [k for k, v in self.regime_labels.items() if v == 'bull']
        if bull_idx and f'regime_{bull_idx[0]}' in data_row.index:
            return float(data_row[f'regime_{bull_idx[0]}'])
        return 0.0

    def get_regime_stats(self, data: pd.DataFrame) -> Optional[np.ndarray]:
        """Returns mean/cov of each regime."""
        if not self._fitted:
            return None
        return self.gmm.means_

    def get_regime_summary(self) -> str:
        """Human-readable regime summary."""
        if not self._fitted:
            return "Model not fitted."

        lines = ["Regime Summary:"]
        for idx, label in sorted(self.regime_labels.items()):
            mean = self.gmm.means_[idx]
            lines.append(f"  {label.upper()} (regime_{idx}): mean_return={mean[0]:.6f}")
        return "\n".join(lines)
