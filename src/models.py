from pydantic import BaseModel
from typing import Dict


class Parameter(BaseModel):
    """Represents the metadata of a single function parameter.

    Attributes:
        type (str): The data type of the parameter (e.g., "string", "number").
    """
    type: str


class FunctionDefinition(BaseModel):
    """Represents a complete function definition mapped from JSON.

    Attributes:
        name (str): The name of the function.
        description (str): A brief explanation of what the function does.
        parameters (Dict[str, Parameter]): A dictionary mapping parameter names
            to their corresponding Parameter metadata objects.
        returns (Parameter): The expected return type metadata of the function.
    """
    name: str
    description: str
    parameters: Dict[str, Parameter]
    returns: Parameter


class Prompt(BaseModel):
    """Represents a single user prompt configuration.

    Attributes:
        prompt (str): The raw text of the user request.
    """
    prompt: str
