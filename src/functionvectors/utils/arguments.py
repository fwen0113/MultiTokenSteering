import argparse


def str2bool(value):
    """
    Convert a command line argument to a boolean value.
    """
    if isinstance(value, bool):
        return value
    if value.lower() in {'yes', 'true', 't', 'y', '1'}:
        return True
    elif value.lower() in {'no', 'false', 'f', 'n', '0'}:
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def comma_separated_ints(value):
    try:
        return [int(x.strip()) for x in value.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid comma-separated list of integers: {value}")


def comma_separated_floats(value):
    try:
        return [float(x.strip()) for x in value.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid comma-separated list of integers: {value}")


def parse_arguments():
    """
    Parse arguments from the command line. For instructions, please run
    `python main.py -h`.
    """
    parser = argparse.ArgumentParser(description="Experiment Configuration")

    # experiment type
    ####################
    parser.add_argument(
        "--experiment_type", 
        type=str, 
        default="baseline", 
        choices=["baseline", "conceptor", "conceptor-mean", "conceptor-propagation",
                 "conceptor-bootstrapped", "addition", "addition-mean", "addition-sequential",
                 "soft-prompt-conceptor", "learned-tv"],
        help="Type of experiment (choices: %(choices)s, default: %(default)s)",
    )
    
    # task
    ####################
    parser.add_argument(
        "--task", 
        type=str, 
        default="antonyms", 
        # choices=["antonyms", "synonyms", "analogies", "other_tasks"],
        # help="Task for steering (choices: %(choices)s, default: %(default)s)",
        help="""Task for steering (default: %(default)s), can also be a combination of two tasks \
        by separating them with an ampersand, e.g. 'singular-plural&capitalize'""",
    )

    # model
    ####################
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="EleutherAI/gpt-j-6b", 
        help="Name of the model (default: %(default)s)",
    )
    parser.add_argument(
        "--dtype", 
        type=str, 
        default="float16", 
        choices=["float16", "float32"],
        help="Data type (choices: %(choices)s, default: %(default)s)",
    )

    # dataset details
    ####################
    parser.add_argument(
        "--num_steering_prompts", 
        type=int, 
        default=5000, 
        help="Number of samples to steer in total for each config ($N_p$, default: %(default)s)"
    )
    parser.add_argument(
        "--num_steering_examples_per_prompt",
        type=int,
        default=30,
        help="Number of steering examples in each line per prompt ($N$, default: %(default)s)",
    )
    parser.add_argument(
        "--num_input_prompts", 
        type=int, 
        default=100, 
        help="Number of input prompts to test the model on ($N_t$, default: %(default)s)"
    )
    parser.add_argument(
        "--num_thought_tokens",
        type=int,
        default=5,
        help="Number of thought tokens to extract and steer (default: %(default)s)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=50,
        help="Batch size for steering (default: %(default)s)",
    )
    parser.add_argument(
        "--activation_batch_size",
        type=int,
        default=50,
        help="Batch size for extracting activations (lower = less memory, default: %(default)s)",
    )
    
    # steering hyperparameters
    ####################
    parser.add_argument(
        "--list_extraction_layers",
        # nargs="+",
        # type=int,
        type=comma_separated_ints,
        default=list(range(9, 17)),
        help="Layers to steer (can only do 9-17 for GPT-J, default: %(default)s)",
    )
    parser.add_argument(
        "--list_beta_averaging",
        # nargs="+",
        # type=float,
        type=comma_separated_floats,
        default=[2.3],
        help="Beta value(s) for averaging (default: %(default)s)",
    )
    parser.add_argument(
        "--list_beta_conceptor",
        # nargs="+",
        # type=float,
        type=comma_separated_floats,
        default=[3.9],
        help="Beta value(s) for conceptor steering (default: %(default)s)",
    )
    parser.add_argument(
        "--list_apertures_normal",
        # nargs="+",
        # type=float,
        type=comma_separated_floats,
        default=[0.0125],
        help="Aperture value(s) for normal conceptors (default: %(default)s)",
    )
    parser.add_argument(
        "--list_apertures_mean_centered",
        # nargs="+",
        # type=float,
        type=comma_separated_floats,
        default=[0.05],
        help="Aperture value(s) for mean-centered conceptors (default: %(default)s)",
    )

    # directories
    ####################
    parser.add_argument(
        "--mean_activations_path",
        type=str,
        default="../../Results/activations_mean_train.pkl",
        help="Path to mean activations (default: %(default)s)",
    )
    parser.add_argument(
        "--results_path", 
        type=str, 
        default="../../results/", 
        help="Path to save results (default: %(default)s)",
    )
    parser.add_argument(
        "--results_file", 
        type=str, 
        default="results.csv",
        help="Filename for results CSV (default: %(default)s)",
    )
    
    # experiment details
    ####################
    parser.add_argument(
        "--num_experiments", 
        type=int, 
        default=1, 
        help="Number of experiments (default: %(default)s)",
    )
    parser.add_argument(
        "--save_results", 
        type=str2bool,
        default=True,
        help="Flag to save results (default: %(default)s)",
    )

    parser.add_argument(
        "--propagation_end_layer",
        type=int,
        default=None,
        help=(
            "Last layer that receives the propagated delta in "
            "conceptor-propagation mode. Defaults to max(list_extraction_layers)+4."
        ),
    )

    # ── Soft-Prompt Conceptor training arguments ──────────────────────────────
    parser.add_argument(
        "--soft_prompt_epochs",
        type=int,
        default=200,
        help="Number of training epochs for soft-prompt embeddings (default: %(default)s)",
    )
    parser.add_argument(
        "--soft_prompt_lr",
        type=float,
        default=5e-4,
        help="Learning rate for soft-prompt training (default: %(default)s)",
    )
    parser.add_argument(
        "--soft_prompt_batch_size",
        type=int,
        default=8,
        help="Batch size during soft-prompt training (default: %(default)s)",
    )
    parser.add_argument(
        "--soft_prompt_grad_clip",
        type=float,
        default=1.0,
        help="Gradient clipping norm for soft-prompt training (default: %(default)s)",
    )
    parser.add_argument(
        "--soft_prompt_max_seq_len",
        type=int,
        default=512,
        help="Max token length for soft-prompt training sequences (default: %(default)s)",
    )
    parser.add_argument(
        "--soft_prompt_save_path",
        type=str,
        default=None,
        help="Path to save trained soft-prompt embeddings (.pt). "
             "Skips saving if not set.",
    )
    parser.add_argument(
        "--soft_prompt_load_path",
        type=str,
        default=None,
        help="Path to load pre-trained soft-prompt embeddings (.pt). "
             "If set, skips training and loads from this file.",
    )
    parser.add_argument(
        "--soft_prompt_use_all_patterns",
        type=str2bool,
        default=True,
        help="If True, extract activations from ALL think-colon patterns in each "
             "steering example (more samples). If False, use only the last (query) "
             "pattern. (default: %(default)s)",
    )

    # config file
    ####################
    parser.add_argument(
        "--config", 
        type=str, 
        help="Path to the YAML config file (will overwrite all other options)",
    )

# ── Learned Task Vector (LTV) ──────────────────────────────────────────────
    parser.add_argument(
        "--ltv_range_size",
        type=int,
        default=1,
        help="Number of consecutive layers to jointly train per LTV group. "
            "range_size=1 replicates single-layer LTV (original paper). "
            "range_size=6 trains layers [start, start+6) jointly.",
    )
    parser.add_argument(
        "--ltv_epochs",
        type=int,
        default=5,
        help="Training epochs for Learned Task Vector.",
    )
    parser.add_argument(
        "--ltv_lr",
        type=float,
        default=1e-2,
        help="AdamW learning rate for LTV vectors.",
    )
    parser.add_argument(
        "--ltv_batch_size",
        type=int,
        default=1,
        help="Micro-batch size for LTV training (keep low to avoid OOM).",
    )
    parser.add_argument(
        "--ltv_accum_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps for LTV training. "
            "Effective batch = ltv_batch_size * ltv_accum_steps.",
    )
    parser.add_argument(
        "--ltv_num_positions",
        type=int,
        default=4,
        help="ltv_num_positions for LTV training. ",
    )
    parser.add_argument(
        "--ltv_grad_clip",
        type=float,
        default=1.0,
        help="Max-norm gradient clipping for LTV vectors (0 = disabled).",
    )
    parser.add_argument(
        "--ltv_num_steering_prompts",
        type=int,
        default=None,
        help="LTV 训练使用的 steering examples 数量上限 (None = 全部使用).",
    )
    parser.add_argument(
        "--ltv_weight_decay",
        type=float,
        default=0.0,
        help="AdamW weight decay (L2 regularisation) for LTV parameters. "
             "0.0 = disabled (default). Try 1e-4 ~ 1e-2 to reduce overfitting.",
    )
    parser.add_argument(
        "--ltv_early_stop_patience",
        type=int,
        default=3,
        help="Stop training if val_loss does not improve for this many consecutive "
             "epochs. 0 = disabled. Data is split 8:1:1 (train/val/test); "
             "best parameters are restored at the end and test loss is reported.",
    )
    parser.add_argument(
        "--ltv_vector_type",
        type=str,
        default="all",
        choices=["all", "dummy_only", "residual_only"],
        help="Which learnable components to use for LTV. "
             "'all': dummy embeddings + residual vectors (default). "
             "'dummy_only': only substitute dummy token embeddings, no residual injection. "
             "'residual_only': only inject residual vectors, no dummy embedding substitution.",
    )
    return parser.parse_args()
