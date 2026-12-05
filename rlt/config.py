"""Default hyperparameters of the RLT module, shared by every host learner."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RLTConfig:
    """One method-agnostic configuration used for all hosts in the paper."""

    # kNN reliability (Eq. 1): K neighbours, excluding the sample itself.
    neighbors: int = 3
    # lambda in Sigma + lambda * I for the shared covariance.
    covariance_ridge: float = 1e-4
    # Fraction of current-task feature pairs held out by SafeFit to pick alpha.
    transport_validation_fraction: float = 0.2
    # Aligned FC: S generated features per seen class, refit with SGD.
    aligned_samples_per_class: int = 64
    aligned_epochs: int = 5
    aligned_lr: float = 1e-2
    aligned_momentum: float = 0.9
    aligned_weight_decay: float = 5e-4
    aligned_seed: int = 2024
    # gamma_{c,t} = task_age_floor + task_age_strength * tau_c / t.
    task_age_floor: float = 0.9
    task_age_strength: float = 0.1


DEFAULT_RLT_CONFIG = RLTConfig()
