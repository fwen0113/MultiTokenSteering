from dataclasses import dataclass
from enum import Enum


@dataclass
class ExperimentConfigConceptor:
    """
    Configuration for the Conceptor experiment

    Attributes:
        extraction_layer (int): The layer to extract activations from.
        beta (float): The beta value for conceptor steering.
        aperture (float): The aperture value for conceptors
    """
    extraction_layer: int
    beta: float
    aperture: float


@dataclass
class ExperimentConfigAveraging:
    """
    Configuration for the Averaging experiment

    Attributes:
        extraction_layer (int): The layer to extract activations from.
        beta (float): The beta value for averaging.
    """
    extraction_layer: int
    beta: float


@dataclass
class ExperimentConfigPropagation:
    """
    Configuration for the layer-propagation conceptor experiment.

    Attributes:
        extraction_layer (int): Layer where the conceptor is extracted and applied.
        end_layer (int): Last layer that receives the propagated delta.
        beta (float): Scaling factor for the conceptor intervention.
        aperture (float): Aperture value for the conceptor.
    """
    extraction_layer: int
    end_layer: int
    beta: float
    aperture: float


class ExperimentType(Enum):
    """
    Enum class for the different types of experiments
    """
    BASELINE = "baseline"
    CONCEPTOR = "conceptor"
    CONCEPTOR_MEAN = "conceptor-mean"
    CONCEPTOR_PROPAGATION = "conceptor-propagation"
    CONCEPTOR_BOOTSTRAPPED = "conceptor-bootstrapped"
    ADDITION = "addition"
    ADDITION_MEAN = "addition-mean"
    ADDITION_SEQUENTIAL = "addition-sequential"
    # Soft-Prompt enhanced Conceptor: train think-token embeddings, then
    # extract multi-token Conceptors from those positions, and intervene
    # at test time using both soft prompts and Conceptors.
    SOFT_PROMPT_CONCEPTOR = "soft-prompt-conceptor"
    # Learned Task Vector (Yang et al., ICLR 2026): directly train a single
    # d_model vector v per layer via gradient descent (CE loss on answer token
    # with v injected at the last-token residual stream).  At inference, add
    # beta * v at the same layer and position.  Unlike ActAdd, v is never
    # extracted from hidden states — it is optimised end-to-end.
    LEARNED_TV = "learned-tv"