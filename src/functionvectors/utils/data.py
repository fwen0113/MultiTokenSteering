import json
import pickle
import random


def load_input_output_pairs(path):
    """
    Loads input-output pairs from a JSON file located at the specified path.
    These pairs could represent any type of relational data, such as antonyms, country-capital, or uncapitalized-capitalized pairs.

    Args:
        path (str): The path to the JSON file containing the input-output pairs.

    Prints:
        The number of pairs loaded from the file.
    """
    with open(path, "r") as file:
        pairs = json.load(file)
        return pairs


def get_output(input_string, pairs):
    """
    Retrieves the corresponding output for a given input string from a list of input-output pairs.

    Args:
        input_string (str): The input string for which to find the corresponding output.
        pairs (list): The list of input-output pairs.

    Returns:
        str or None: The corresponding output string if found, otherwise None.
    """
    for pair in pairs:
        if pair["input"] == input_string:
            return pair["output"]
    return None


def get_input(output_string, pairs):
    """
    Retrieves the corresponding input for a given output string from a list of input-output pairs.

    Args:
        output_string (str): The output string for which to find the corresponding input.
        pairs (list): The list of input-output pairs.

    Returns:
        str or None: The corresponding input string if found, otherwise None.
    """
    for pair in pairs:
        if pair["output"] == output_string:
            return pair["input"]
    return None


def create_random_pairs_string(pairs, num_pairs):
    """
    Returns:
        prompt_string (str): "ex1:ans1, ex2:ans2, ..., query:" (query 不带 answer)
        query_answer  (str): query 的 ground-truth answer
    """
    sampled_pairs = random.sample(pairs, num_pairs)
    if num_pairs == 1:
        pairs_string = f"{sampled_pairs[-1]['input']}:"
    else:
        pairs_string = (
            ", ".join([f"{p['input']}:{p['output']}" for p in sampled_pairs[:-1]])
            + f", {sampled_pairs[-1]['input']}:"
        )
    print('pairs_string',pairs_string)
    query_answer = sampled_pairs[-1]["output"]
    print('query_answer',query_answer)
    return pairs_string, query_answer


def get_unique_random_inputs_formatted(pairs, n):
    """
    Returns a list of N unique input strings randomly sampled from the list of input-output pairs,
    with each input string formatted by adding a ':' at the end.

    Args:
        pairs (list): The list of input-output pairs to sample from.
        n (int): The number of unique input strings to return.

    Returns:
        list: A list of N unique input strings, each formatted with a ':' at the end.
    """
    unique_inputs = list(set(pair["input"] for pair in pairs))
    if len(unique_inputs) == 0:
        raise ValueError("No unique inputs available to sample from.")

    if len(unique_inputs) < n:
        sampled_inputs = random.choices(unique_inputs, k=n)
    else:
        sampled_inputs = random.sample(unique_inputs, n)

    # Note: The input strings in the JSON already contain "#####"
    # So we just add the colon for formatting (no space after colon to ensure last 6 tokens are #, ####, #, etc., and :)
    formatted_inputs = [input_string + ":" for input_string in sampled_inputs]
    return formatted_inputs



def generate_experiment_data(
    model, num_experiments, steering_prompts_path,
    num_steering_prompts, num_steering_examples_per_prompt, num_input_prompts,
):
    experiment_data = {}

    for exp in range(num_experiments):
        input_output_pairs = load_input_output_pairs(steering_prompts_path)
        # 8:1:1 split — consistent with learned_tv.py's training split.
        # train_pairs : used to build few-shot steering examples (in-context)
        # test_pairs  : used as prompts_to_steer (held-out inference targets)
        n_total    = len(input_output_pairs)
        n_train    = int(n_total * 0.5)
        train_pairs = input_output_pairs[:n_train]
        test_pairs  = input_output_pairs[n_train:]

        steering_examples, steering_answers = [], []
        for _ in range(num_steering_prompts):
            s, a = create_random_pairs_string(train_pairs, num_steering_examples_per_prompt)
            steering_examples.append(s)
            steering_answers.append(a)

        prompts_to_steer = get_unique_random_inputs_formatted(test_pairs, num_input_prompts)

        correct_outputs_full = []
        for prompt in prompts_to_steer:
            extracted_input = prompt[:-1]   # 去掉末尾 ":"，input 末尾原本带空格
            output = get_output(extracted_input, input_output_pairs)
            if output is None:
                print(f"Warning: no output for input: '{extracted_input}'")
            correct_outputs_full.append(output)

        correct_outputs_1st = []
        for out in correct_outputs_full:
            if out is None:
                correct_outputs_1st.append(None)
            else:
                toks = model.tokenizer.tokenize(out)
                correct_outputs_1st.append(toks[0] if toks else None)

        experiment_data[exp] = {
            "prompts_to_steer":    prompts_to_steer,
            "steering_examples":   steering_examples,   # List[str]
            "steering_answers":    steering_answers,    # List[str]，与 examples 平行
            "correct_outputs_1st": correct_outputs_1st,
        }

    return experiment_data


def load_mean_activations(mean_activations_path: str, device: str = "cuda"):
    """
    Loads mean activations from a pickle file located at the specified path.

    Args:
        mean_activations_path (str): The path to the pickle file containing the mean activations.
        device (str): The device to move the tensors to (default: "cuda").

    Returns:
        dict: A dictionary containing the mean activations, with keys as layer indices and values as tensors.
    """
    with open(mean_activations_path, "rb") as file:
        mean_train_activations = pickle.load(file)

    mean_train_activations = {
        key: tensor.to(device) for key, tensor in mean_train_activations.items()
    }
    return mean_train_activations
