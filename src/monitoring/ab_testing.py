"""
A/B Testing Framework
=====================
Statistical comparison of forecasting models.
Compares new model vs naive baseline using hypothesis testing.
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ABTestEvaluator:
    """
    A/B testing evaluator for demand forecasting models.
    
    Compares prediction errors of two models using:
    - Welch's t-test (unequal variance t-test)
    - Effect size (Cohen's d)
    - Confidence intervals
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        mon_cfg = config["monitoring"]
        self.significance = mon_cfg.get("ab_test_significance", 0.05)

    # ------------------------------------------------------------------
    # Core Comparison
    # ------------------------------------------------------------------
    def compare_models(
        self, baseline_errors: np.ndarray, model_errors: np.ndarray,
        baseline_name: str = "Naive Baseline",
        model_name: str = "Advanced Model",
    ) -> dict:
        """
        Compare two models using absolute prediction errors.
        
        Parameters
        ----------
        baseline_errors : absolute errors from baseline model
        model_errors : absolute errors from the new model
        baseline_name : display name for baseline
        model_name : display name for new model
        
        Returns
        -------
        dict with test results and recommendation
        """
        baseline_abs = np.abs(baseline_errors)
        model_abs = np.abs(model_errors)

        # Welch's t-test (two-sample, unequal variance)
        t_stat, p_value = stats.ttest_ind(
            baseline_abs, model_abs, equal_var=False
        )

        # Effect size (Cohen's d)
        pooled_std = np.sqrt(
            (baseline_abs.std() ** 2 + model_abs.std() ** 2) / 2
        )
        cohens_d = (
            (baseline_abs.mean() - model_abs.mean()) / pooled_std
            if pooled_std > 0
            else 0
        )

        # Confidence interval for mean difference
        mean_diff = baseline_abs.mean() - model_abs.mean()
        se_diff = np.sqrt(
            baseline_abs.var() / len(baseline_abs)
            + model_abs.var() / len(model_abs)
        )
        ci_low = mean_diff - 1.96 * se_diff
        ci_high = mean_diff + 1.96 * se_diff

        # Improvement percentage
        improvement_pct = (
            (baseline_abs.mean() - model_abs.mean()) / baseline_abs.mean() * 100
            if baseline_abs.mean() > 0
            else 0
        )

        # Decision
        is_significant = p_value < self.significance
        model_is_better = model_abs.mean() < baseline_abs.mean()

        if is_significant and model_is_better:
            recommendation = f"✅ ADOPT {model_name} — statistically significant improvement"
        elif is_significant and not model_is_better:
            recommendation = f"⚠️ KEEP {baseline_name} — {model_name} is significantly worse"
        else:
            recommendation = f"⏸️ INCONCLUSIVE — no statistically significant difference (p={p_value:.4f})"

        result = {
            "baseline_name": baseline_name,
            "model_name": model_name,
            "baseline_mae": round(float(baseline_abs.mean()), 4),
            "model_mae": round(float(model_abs.mean()), 4),
            "improvement_pct": round(float(improvement_pct), 2),
            "t_statistic": round(float(t_stat), 4),
            "p_value": round(float(p_value), 6),
            "cohens_d": round(float(cohens_d), 4),
            "ci_95_low": round(float(ci_low), 4),
            "ci_95_high": round(float(ci_high), 4),
            "is_significant": bool(is_significant),
            "model_is_better": bool(model_is_better),
            "recommendation": recommendation,
            "sample_size_baseline": len(baseline_abs),
            "sample_size_model": len(model_abs),
        }

        logger.info(f"\n{'='*60}")
        logger.info(f"A/B TEST RESULTS")
        logger.info(f"{'='*60}")
        logger.info(f"  {baseline_name} MAE: {result['baseline_mae']}")
        logger.info(f"  {model_name} MAE:    {result['model_mae']}")
        logger.info(f"  Improvement:          {result['improvement_pct']}%")
        logger.info(f"  p-value:              {result['p_value']}")
        logger.info(f"  Cohen's d:            {result['cohens_d']}")
        logger.info(f"  → {recommendation}")
        logger.info(f"{'='*60}\n")

        return result

    # ------------------------------------------------------------------
    # Multi-Model Tournament
    # ------------------------------------------------------------------
    def tournament(
        self, model_results: dict, baseline_name: str = "Naive Baseline"
    ) -> pd.DataFrame:
        """
        Compare multiple models against a baseline.
        
        Parameters
        ----------
        model_results : dict mapping model_name → np.array of errors
            Must include baseline_name as a key.
        baseline_name : which model to use as baseline
        
        Returns
        -------
        DataFrame with comparison results for each model
        """
        if baseline_name not in model_results:
            raise ValueError(f"Baseline '{baseline_name}' not in results")

        baseline_errors = model_results[baseline_name]
        comparisons = []

        for name, errors in model_results.items():
            if name == baseline_name:
                continue
            result = self.compare_models(
                baseline_errors, errors,
                baseline_name=baseline_name,
                model_name=name,
            )
            comparisons.append(result)

        if not comparisons:
            return pd.DataFrame()

        df = pd.DataFrame(comparisons)
        df = df.sort_values("model_mae", ascending=True)

        logger.info(f"\n{'='*60}")
        logger.info(f"TOURNAMENT RESULTS (vs {baseline_name})")
        logger.info(f"{'='*60}")
        for _, row in df.iterrows():
            logger.info(
                f"  {row['model_name']:20s} | "
                f"MAE={row['model_mae']:.4f} | "
                f"Δ={row['improvement_pct']:+.1f}% | "
                f"p={row['p_value']:.4f}"
            )
        logger.info(f"{'='*60}\n")

        return df

    # ------------------------------------------------------------------
    # Sample Size Calculator
    # ------------------------------------------------------------------
    @staticmethod
    def required_sample_size(
        effect_size: float = 0.2, alpha: float = 0.05, power: float = 0.8
    ) -> int:
        """
        Calculate required sample size per group for t-test.
        
        Uses the formula: n = (z_α/2 + z_β)² × 2 / d²
        
        Parameters
        ----------
        effect_size : expected Cohen's d
        alpha : significance level
        power : desired statistical power
        """
        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = stats.norm.ppf(power)
        n = 2 * ((z_alpha + z_beta) / effect_size) ** 2
        result = int(np.ceil(n))
        logger.info(
            f"Required sample size: {result} per group "
            f"(d={effect_size}, α={alpha}, power={power})"
        )
        return result
