# SPDX-License-Identifier: GPL-3.0-or-later
"""Execution of independent computations: resource detection, worker policy, replicate runner."""
from .resources import ExecutionPlan, Hardware, detect_hardware, plan_execution, recommended_workers
from .replicates import RunCancelled, replicate_rng, resolve_entropy, run_replicates

__all__ = ["ExecutionPlan", "Hardware", "RunCancelled", "detect_hardware", "plan_execution", "recommended_workers",
           "replicate_rng", "resolve_entropy", "run_replicates"]
