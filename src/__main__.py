from typing import List

from llm_sdk import Small_LLM_Model
import json
import argparse
from src.decoder import BuildJson, FunctionCaller
from .parser import (create_function_string,
                     index_of_function,
                     read_data,
                     get_list_functions,
                     prompt_builded,
                     user_prompts,
                     build_prompt,
                     prompt_counted)

def main() -> None:
    """The main entry point of the function-calling program.

    It parses command-line arguments, initializes the LLM model, iterates
    through user prompts to route them to specific functions, generates
    structured JSON parameters constrained decoding, and writes results to an
    output file.
    """
    input_file = 'data/input/function_calling_tests.json'
    functions_definition = 'data/input/functions_definition.json'
    output = 'data/output/function_calling_results.json'

    parser = argparse.ArgumentParser()

    parser.add_argument("--functions_definition", default=functions_definition)
    parser.add_argument("--input", default=input_file)
    parser.add_argument("--output", default=output)
    args = parser.parse_args()

    llm = Small_LLM_Model()

    prompt_count = prompt_counted(args.input)
    function_count = prompt_counted(args.functions_definition)
    all_functions = read_data(args.functions_definition)
    join_functions = create_function_string(all_functions, function_count)
    counter = 0
    output_list = []
    while True:
        functions_list = get_list_functions(all_functions, function_count)
        user_prompt = user_prompts(counter, args.input)
        prompt_build = prompt_builded(user_prompt, join_functions)
        defined_function = FunctionCaller(llm, functions_list)
        function_name = defined_function.functionfcaller(prompt_build)
        index_function = index_of_function(functions_list, function_name)
        my_prompt = build_prompt(all_functions, index_function, user_prompt)
        json_format = BuildJson(llm, user_prompt, function_name, all_functions,
                                my_prompt, index_function,
                                prompt_count, counter)
        text = json_format.get_json_format()
        output_list.append(text)
        if counter == prompt_count - 1:
            break
        counter += 1

    def write_in_file(output_list: List[str], path: str) -> None:
        """Writes the generated JSON string outputs into a single JSON file.

        Args:
            output_list (List[str]): A list of valid JSON-formatted strings.
            path (str): The target file path to append the outputs into.
        """
        with open(path, 'w') as f:
            f.write("")
        for text in output_list:
            obj = json.loads(text)
            with open(path, 'a') as f:
                if text == output_list[0]:
                    f.write("[\n")
                f.write(json.dumps(obj, indent=2))
                if text != output_list[-1]:
                    f.write(",\n")
                else:
                    f.write("\n]")
    write_in_file(output_list, args.output)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        exit(1)