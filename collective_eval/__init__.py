"""Collective-metacognition diagnostics for simulated persona crowds."""
from .population import CrowdConfig, CrowdResponses, simulate
from .aggregate import (AGGREGATORS, majority, confidence_weighted, surprisingly_popular, accuracy,
                        error_correlation, effective_crowd_size, metacognitive_auroc,
                        confident_consensus_errors, risk_coverage, label_free_report,
                        collective_confidence, shares)
