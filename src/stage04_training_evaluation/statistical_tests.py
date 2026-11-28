"""Statistical significance testing (two-tailed paired Student's t-test and Cohen's d)."""

from typing import Dict
import numpy as np
from scipy import stats


def paired_t_test(errors_model_a: np.ndarray, errors_model_b: np.ndarray) -> Dict[str, float]:
    """Compare absolute prediction error vectors via paired t-test and effect size."""
    ea = np.asarray(errors_model_a, dtype=np.float64).ravel()
    eb = np.asarray(errors_model_b, dtype=np.float64).ravel()
    t_stat, p_val = stats.ttest_rel(ea, eb)
    diff = ea - eb
    sd = float(np.std(diff, ddof=1))
    cohens_d = float(np.mean(diff) / sd) if sd > 0.0 else 0.0
    return {"t_stat": float(t_stat), "p_value": float(p_val), "cohens_d": cohens_d}
