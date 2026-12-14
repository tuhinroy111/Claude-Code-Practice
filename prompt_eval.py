from client import client, model
import re
import ast
from statistics import mean
import json


def add_user_message(messages, text):
    user_message = {"role": "user", "content": text}
    messages.append(user_message)


def chat(messages, system=None, effort="low", stop_sequences=None):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
        "output_config": {"effort": effort},
    }
    if system:
        params["system"] = system
    if stop_sequences is not None:
        params["stop_sequences"] = stop_sequences

    message = client.messages.create(**params)
    text = "".join(
        block.text for block in message.content if block.type == "text"
    )
    if not text:
        raise RuntimeError("Anthropic response did not contain a text block")
    return text

#prompt evaluation dataset generation
def generate_dataset():
    prompt = """
Generate an evaluation dataset for prompt evaluation. It will evaluate prompts that generate Python,
JSON, or regular expressions for AWS-related tasks. Return only a valid JSON array, without Markdown
fences or surrounding text. Each object must have a "task" string field.

Example:
[
    {
        "task": "Description of task",
        "format": "python" | "json" | "regex",
        "solution_criteria": "Key criteria for evaluating the solution"
    }
]

* Focus on tasks that can be solved by writing a single Python function, a single JSON object, or a regular expression.
* Focus on tasks that do not require writing much code

Generate exactly 3 objects.
"""

    messages = []
    add_user_message(messages, prompt)
    text = chat(messages)
    return json.loads(text)


dataset = generate_dataset()

print(dataset)

with open("prompt_eval_dataset.json", "w") as f:
    json.dump(dataset, f, indent=2)

#ends here


#running the dataset and capturing the results and grading the results
def grade_by_model(test_case, output):
    eval_prompt = f"""
    You are an expert AWS code reviewer. Your task is to evaluate the following AI-generated solution.

    Original Task:
    <task>
    {test_case["task"]}
    </task>

    Solution to Evaluate:
    <solution>
    {output}
    </solution>

    Criteria you should use to evaluate the solution:
    <criteria>
    {test_case["solution_criteria"]}
    </criteria>

    Output Format
    Provide your evaluation as a structured JSON object with the following fields, in this specific order:
    - "strengths": An array of 1-3 key strengths
    - "weaknesses": An array of 1-3 key areas for improvement
    - "reasoning": A concise explanation of your overall assessment
    - "score": A number between 1-10

    Respond with only valid JSON, without Markdown fences or surrounding text.
    Keep your response concise and direct.
    Example response shape:
    {{
        "strengths": ["Clear structure"],
        "weaknesses": ["Missing input validation"],
        "reasoning": "The solution meets the main requirement but needs stronger validation.",
        "score": 8
    }}
    """

    messages = []
    add_user_message(messages, eval_prompt)
    eval_output = chat(messages)
    return json.loads(eval_output)

def validate_json(text):
    try:
        json.loads(text.strip())
        return 10
    except json.JSONDecodeError:
        return 0


def validate_python(text):
    try:
        ast.parse(text.strip())
        return 10
    except SyntaxError:
        return 0


def validate_regex(text):
    try:
        re.compile(text.strip())
        return 10
    except re.error:
        return 0

def grade_syntax(response, test_case):
    format = test_case["format"]
    if format == "json":
        return validate_json(response)
    elif format == "python":
        return validate_python(response)
    else:
        return validate_regex(response)

def run_prompt(test_case):
    """Merges the prompt and test case input, then returns the result"""
    prompt = f"""
    Please solve the following task:

    {test_case["task"]}

    Required format: {test_case["format"]}
    Respond only with the requested content. Do not include Markdown fences, explanations, or comments.
    """
    messages = []
    add_user_message(messages, prompt)
    output = chat(messages)
    return output

def run_test_case(test_case):
    """Calls run prompt, then grades the result"""
    output = run_prompt(test_case)
    model_grade = grade_by_model(test_case, output)
    model_score = model_grade["score"]
    syntax_score = grade_syntax(output, test_case)
    score = (model_score + syntax_score) / 2
    reasoning = model_grade["reasoning"]
    return {
        "test_case": [test_case],
        "output": output,
        "score": score,
        "reasoning": reasoning
    }

def run_prompt_eval(dataset):
    """Loads the dataset, runs the prompt evaluation, and returns the results for each test case"""
    results = []

    for test_case in dataset:
        result = run_test_case(test_case)
        results.append(result)

    average_score = mean(result["score"] for result in results)
    print(f"Average Score: {average_score:.2f}\n\n")
    return results

with open("prompt_eval_dataset.json", "r") as f:
    dataset = json.load(f)

results = run_prompt_eval(dataset)
print(json.dumps(results, indent=2))
#ends here