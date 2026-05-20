from typing import Dict, List

from .models import FunctionDefinition, Prompt
import json
from pydantic import ValidationError


def read_data(path: str) -> Dict[int, FunctionDefinition]:
    """Reads and parses the function definitions from a JSON file.

    Args:
        path (str): The file path to the function definitions JSON.

    Returns:
        Dict[int, FunctionDefinition]: A dictionary mapping an integer index
            to its corresponding FunctionDefinition object.
    """
    try:
        with open(path, "r") as file:
            data = json.load(file)
    except FileNotFoundError:
        print("ERROR: File not found")
        return {}
    except json.JSONDecodeError:
        print("ERROR: Invalid JSON format")
        return {}

    my_objects: Dict[int, FunctionDefinition] = {}
    try:
        index = 0
        for obj in data:
            obj_name = index
            new_object = FunctionDefinition(**obj)
            my_objects[obj_name] = new_object
            index += 1
    except (ValidationError, KeyError) as e:
        if isinstance(e, KeyError):
            print(f"ERROR: Validation failed {e}")
        else:
            for error in e.errors():
                print(f"-You are {error['type']}"
                      f"{error['loc']} {error['msg']}")
        exit(1)

    return my_objects


def create_function_string(all_functions:
                           Dict[int, FunctionDefinition],
                           function_count: int) -> str:
    """Creates a formatted string containing function names and descriptions.

    Args:
        all_functions (Dict[int, FunctionDefinition]): Dictionary of available
            functions.
        function_count (int): The total number of functions to format.

    Returns:
        str: A single string with all functions listed with their descriptions.
    """
    string = ""
    i = 0
    while i < function_count:
        string += f"{i}. {all_functions[i].name}:"
        f"{all_functions[i].description}\n"
        i += 1
    return string


def read_prompt(path: str) -> List[Prompt]:
    """Reads and loads a list of prompt objects from a JSON file.

    Args:
        path (str): The file path to the prompts JSON file.

    Returns:
        List[Prompt]: A list of validated Prompt objects.
    """
    try:
        with open(path, "r") as file:
            data = json.load(file)
        if not isinstance(data, list):
            raise ValueError(f"Please check your"
                             f" data syntax in this path {path}")
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")
        exit(1)
    my_prompts: List[Prompt] = []
    try:
        for p in data:
            new_object = Prompt(**p)
            my_prompts.append(new_object)
    except ValidationError as e:
        print("ERROR: Validation failed")
        for error in e.errors():
            print(f"- {error['msg']}")
        exit(1)
    return my_prompts


def get_list_functions(all_functions: Dict[int, FunctionDefinition],
                       len_function: int) -> List[str]:
    """Extracts a plain list of all function names.

    Args:
        all_functions (Dict[int, FunctionDefinition]): Dictionary of available
            functions.
        len_function (int): Total number of functions to extract.

    Returns:
        List[str]: A list of strings containing only the function names.
    """
    list_functions = []
    index = 0
    while index < len_function:
        list_functions.append(all_functions[index].name)
        index += 1
    return list_functions


def index_of_function(all_functions: List[str], function_name: str) -> int:
    """Finds the index of a given function name within a list.

    Args:
        all_functions (List[str]): List of available function names.
        function_name (str): The specific function name to look up.

    Returns:
        int: The index of the matched function name.
    """
    index = 0
    for name in all_functions:
        if name == function_name:
            return index
        index += 1
    return index


def user_prompts(prompt_index: int, path: str) -> str:
    """Retrieves the raw text string of a specific user prompt.

    Args:
        prompt_index (int): The index of the target prompt.
        path (str): The file path to the prompts JSON data.

    Returns:
        str: The raw user prompt string.
    """
    prompts = read_prompt(path)
    return prompts[prompt_index].prompt


def prompt_counted(path: str) -> int:
    """Counts the total number of prompts available in a JSON file.

    Args:
        path (str): The file path to the prompts JSON file.

    Returns:
        int: The total count of prompt entries.
    """
    try:
        with open(path, "r") as file:
            data = json.load(file)
        if not isinstance(data, list):
            raise ValueError(f"Please check your"
                             f"data syntax in this path {path}")
    except (FileNotFoundError, ValueError) as e:
        print(e)
        exit(1)
    return len(data)


def prompt_builded(prompt: str, join_functions: str) -> str:
    """Constructs the initial routing prompt for the LLM function selector.

    Args:
        prompt (str): The raw user input request.
        join_functions (str): A string listing all available functions.

    Returns:
        str: The complete system prompt ready to be sent to the LLM.
    """
    my_prompt = (
        "You are a function-calling assistant."
        f"Match the User Request to the best Function Name.\n"
        "Return ONLY the function name. No explanation.\n\n"
        "Available Functions:\n"
        f"{join_functions}"
        "Examples:\n"
        "Input: Hello, can you greet me?\n"
        "Output: fn_greet\n\n"
        "Input: What is the capital of France?\n"
        "Output: non_seported\n\n"
        "Input: Calculate the sum of 10 and 20\n"
        "Output: fn_add_numbers\n\n"
        "Input: Find the square root of 16\n"
        "Output: fn_get_square_root\n\n"
        "Input: Reverse 'hello'\n"
        "Output: fn_reverse_string\n"
        f"User Request: {prompt}\n"
        "Output: "
    )
    return my_prompt


def build_prompt(all_functions: Dict[int, FunctionDefinition],
                 index: int, prompt: str) -> str:
    """Constructs the parameter extraction prompt for JSON generation.

    Args:
        all_functions (Dict[int, FunctionDefinition]): Dictionary of available
            functions.
        index (int): The index of the matched function definition.
        prompt (str): The raw user request.

    Returns:
        str: The fully constructed constraint prompt for parameter extraction.
    """
    return (
        "<|im_start|>system\n"
        "You are a smart parameter extraction engine.\n"
        "You are given a function name and a user request.\n"
        "Infer the parameters from the request.\n\n"

        f"Function: {all_functions[index].name}\n"
        f"parameters: {all_functions[index].parameters}\n\n"
        "Rules:\n"
        "- Return ONLY valid JSON.\n"
        "- Format:\n"
        '{ "name": "<function>", "parameters": { ... } }\n'
        "- Do NOT add explanation.\n"
        "- Infer parameter names logically.\n"
        "- Use meaningful parameter names based on the function name.\n\n"
        "- All numeric values MUST be returned as floats, even "
        "if they are whole numbers (e.g., 2 -> 2.0). Never return integers."

        "Examples:\n"
        "Function: fn_add_numbers\n"
        "User: what is the sum of 2 and 4\n"
        'Assistant: { "name": "fn_add_numbers", '
        '"parameters": {"a": 2.0, "b": 4.0} }\n\n'

        "Function: fn_get_square_root\n"
        "User: Calculate the square root of 144\n"
        'Assistant: { "name": "fn_get_square_root",'
        ' "parameters": {"a": 144.0} }\n\n'


        "Function: fn_greet\n"
        "User: Greet shrek\n"
        'Assistant: { "name": "fn_greet", "parameters": {"name": shrek} }\n\n'

        "Function: fn_reverse_string\n"
        "User: reverse hello\n"
        'Assistant: {"prompt": "Reverse the string hello",'
        ' "name": "fn_reverse_string", "parameters": {"s": "hello"} }\n\n'

        "<|im_end|>\n"

        "<|im_start|>user\n"
        f"{prompt}\n"
        "<|im_end|>\n"

        "<|im_start|>assistant\n"
    )
