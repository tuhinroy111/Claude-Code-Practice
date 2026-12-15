"""Generate, run, grade, and report on prompt-evaluation datasets.

The module converts the workflow in ``001_prompting.ipynb`` into an import-safe
Python script. Configure ``TASK_DESCRIPTION``, ``PROMPT_INPUTS_SPEC``, and
``PROMPT_TEMPLATE`` near the bottom before running it. API calls use the
``ANTHROPIC_API_KEY`` environment variable, which may be set in a project
``.env`` file.
"""

import concurrent.futures
import html
import json
import re
from statistics import mean
from textwrap import dedent
from typing import Any, Callable, Mapping, Optional, Sequence

from anthropic import Anthropic
from dotenv import load_dotenv


load_dotenv()

client = Anthropic()
model = "claude-sonnet-5-5"


def add_user_message(messages: list, text: str) -> None:
    """Append a user turn to a Messages API conversation.

    Args:
        messages: Conversation history to mutate.
        text: User's plain-text message.
    """
    messages.append({"role": "user", "content": text})


def add_assistant_message(messages: list, text: str) -> None:
    """Append an assistant turn to a Messages API conversation.

    Args:
        messages: Conversation history to mutate.
        text: Assistant's plain-text response.
    """
    messages.append({"role": "assistant", "content": text})


def chat(
    messages: list,
    system: Optional[str] = None,
    stop_sequences: Optional[Sequence[str]] = None,
) -> str:
    """Send a non-streaming request and return its text response.

    Args:
        messages: Alternating user/assistant turns for the Messages API.
        system: Optional system instruction that sets the model's role.
        stop_sequences: Optional non-empty strings that tell the model when to
            stop generating.

    Returns:
        All text blocks in the response joined into one string.

    Raises:
        RuntimeError: If the API response contains no text blocks.
    """
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": 4096,
        "messages": messages,
        # Sonnet 5.5 otherwise thinks up front and may consume the output cap.
        "thinking": {"type": "between_tools"},
    }
    if system:
        params["system"] = system
    if stop_sequences:
        params["stop_sequences"] = list(stop_sequences)

    response = client.messages.create(**params)
    text = "".join(
        block.text for block in response.content if block.type == "text"
    )
    if not text:
        block_types = [block.type for block in response.content]
        detail = (
            "Anthropic response contained no text block "
            f"(stop_reason={response.stop_reason!r}, "
            f"content_block_types={block_types!r}, "
            f"output_tokens={response.usage.output_tokens})"
        )
        if response.stop_reason == "max_tokens":
            detail += "; increase max_tokens to allow a final text response"
        raise RuntimeError(detail)
    return text


def generate_prompt_evaluation_report(evaluation_results: list) -> str:
    """Render evaluation results as a self-contained HTML report.

    Args:
        evaluation_results: Result dictionaries returned by
            :meth:`PromptEvaluator.run_evaluation`.

    Returns:
        HTML containing summary statistics and one row per test case.
    """
    scores = [result["score"] for result in evaluation_results]
    total_tests = len(scores)
    average_score = mean(scores) if scores else 0.0
    pass_rate = (
        100 * sum(score >= 7 for score in scores) / total_tests
        if total_tests
        else 0.0
    )

    rows = []
    for result in evaluation_results:
        test_case = result["test_case"]
        prompt_inputs = "<br>".join(
            "<strong>{}:</strong> {}".format(
                html.escape(str(key)), html.escape(str(value))
            )
            for key, value in test_case["prompt_inputs"].items()
        )
        criteria = "<br>• ".join(
            html.escape(str(item)) for item in test_case["solution_criteria"]
        )
        score = result["score"]
        if score >= 8:
            score_class = "score-high"
        elif score <= 5:
            score_class = "score-low"
        else:
            score_class = "score-medium"

        rows.append(
            f"""
            <tr>
                <td>{html.escape(str(test_case["scenario"]))}</td>
                <td>{prompt_inputs}</td>
                <td>• {criteria}</td>
                <td><pre>{html.escape(str(result["output"]))}</pre></td>
                <td><span class="score {score_class}">{html.escape(str(score))}</span></td>
                <td>{html.escape(str(result["reasoning"]))}</td>
            </tr>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Prompt Evaluation Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; line-height: 1.6; margin: 20px; color: #333; }}
        .summary {{ display: flex; gap: 20px; flex-wrap: wrap; }}
        .summary div {{ background: #f0f0f0; border-radius: 5px; padding: 15px; }}
        .summary strong {{ display: block; font-size: 1.4em; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
        th {{ background: #4a4a4a; color: white; text-align: left; }}
        th, td {{ padding: 10px; border-bottom: 1px solid #ddd; vertical-align: top; }}
        tr:nth-child(even) {{ background: #f9f9f9; }}
        pre {{ white-space: pre-wrap; overflow-wrap: anywhere; margin: 0; }}
        .score {{ font-weight: bold; padding: 5px 10px; border-radius: 3px; }}
        .score-high {{ background: #c8e6c9; color: #2e7d32; }}
        .score-medium {{ background: #fff9c4; color: #f57f17; }}
        .score-low {{ background: #ffcdd2; color: #c62828; }}
    </style>
</head>
<body>
    <h1>Prompt Evaluation Report</h1>
    <section class="summary">
        <div>Total Test Cases<strong>{total_tests}</strong></div>
        <div>Average Score<strong>{average_score:.1f} / 10</strong></div>
        <div>Pass Rate (≥7)<strong>{pass_rate:.1f}%</strong></div>
    </section>
    <table>
        <thead>
            <tr>
                <th>Scenario</th>
                <th>Prompt Inputs</th>
                <th>Solution Criteria</th>
                <th>Output</th>
                <th>Score</th>
                <th>Reasoning</th>
            </tr>
        </thead>
        <tbody>
            {"".join(rows)}
        </tbody>
    </table>
</body>
</html>
"""


class PromptEvaluator:
    """Create test datasets, evaluate prompt outputs, and save reports.

    Args:
        max_concurrent_tasks: Maximum number of API-backed test-case
            generation or evaluation tasks to run simultaneously. Higher
            values can increase throughput but may trigger rate limits.
    """

    def __init__(self, max_concurrent_tasks: int = 3) -> None:
        """Create an evaluator with a limit on parallel API operations.

        Args:
            max_concurrent_tasks: Maximum concurrent tasks; must be positive.
        """
        if max_concurrent_tasks < 1:
            raise ValueError("max_concurrent_tasks must be at least 1")
        self.max_concurrent_tasks = max_concurrent_tasks

    def render(self, template_string: str, variables: Mapping[str, Any]) -> str:
        """Replace named ``{placeholders}`` in a prompt template.

        Args:
            template_string: Text containing placeholders to substitute.
            variables: Values keyed by placeholder name.

        Returns:
            The rendered string. Unknown placeholders are left unchanged.
        """
        placeholders = re.findall(r"{([^{}]+)}", template_string)
        rendered = template_string
        for placeholder in placeholders:
            if placeholder in variables:
                rendered = rendered.replace(
                    "{" + placeholder + "}", str(variables[placeholder])
                )
        return rendered.replace("{{", "{").replace("}}", "}")

    def generate_unique_ideas(
        self,
        task_description: str,
        prompt_inputs_spec: Mapping[str, str],
        num_cases: int,
    ) -> list:
        """Ask the model for distinct test-scenario ideas.

        Args:
            task_description: What the prompt under evaluation should do.
            prompt_inputs_spec: Input names mapped to descriptions of their
                expected values.
            num_cases: Number of scenario ideas to request.

        Returns:
            A list of scenario descriptions.
        """
        if num_cases < 1:
            raise ValueError("num_cases must be at least 1")

        input_descriptions = "\n".join(
            f"- {key}: {value}" for key, value in prompt_inputs_spec.items()
        ) or "(no input fields)"
        example = json.dumps(
            [
                "A typical input",
                "An edge case",
                "An unusual but valid input",
            ],
            indent=2,
        )
        prompt = dedent(
            """
            Generate {num_cases} unique, diverse test-scenario ideas for a
            prompt that accomplishes this task:

            <task_description>
            {task_description}
            </task_description>

            The prompt receives these inputs:
            <prompt_inputs>
            {prompt_inputs}
            </prompt_inputs>

            Return only a valid JSON array of short descriptions, with no
            Markdown fences or surrounding text. Example:
            {example}
            Each idea should be distinct, relevant, specific, and quick to
            solve in no more than 400 output tokens. Return exactly
            {num_cases} ideas.
            """
        )
        rendered_prompt = self.render(
            prompt,
            {
                "num_cases": num_cases,
                "task_description": task_description,
                "prompt_inputs": input_descriptions,
                "example": example,
            },
        )
        messages = []
        add_user_message(messages, rendered_prompt)
        response = chat(
            messages,
            system=(
                "You design diverse, distinct, practical test scenarios."
            ),
        )
        ideas = json.loads(response)
        if not isinstance(ideas, list):
            raise ValueError("The generated ideas must be a JSON array")
        return ideas

    def generate_test_case(
        self,
        task_description: str,
        idea: str,
        prompt_inputs_spec: Optional[Mapping[str, str]] = None,
    ) -> dict:
        """Generate one detailed test case for a scenario idea.

        Args:
            task_description: What the prompt under evaluation should do.
            idea: Scenario to turn into a concrete input and criteria.
            prompt_inputs_spec: Allowed input names mapped to descriptions.
                Defaults to no input fields.

        Returns:
            A dictionary with ``prompt_inputs`` and ``solution_criteria``.
        """
        prompt_inputs_spec = prompt_inputs_spec or {}
        allowed_keys = list(prompt_inputs_spec)
        example_inputs = {
            key: f"Example value ({description})"
            for key, description in prompt_inputs_spec.items()
        }
        shape = json.dumps(
            {
                "prompt_inputs": example_inputs,
                "solution_criteria": ["A concise, measurable criterion"],
            },
            indent=2,
        )
        prompt = dedent(
            """
            Generate one detailed, realistic test case for this task:
            <task_description>
            {task_description}
            </task_description>

            Scenario:
            <scenario>
            {idea}
            </scenario>

            The only permitted prompt_inputs keys are:
            {allowed_keys}

            Return only a valid JSON object with this shape:
            {output_shape}

            Include all permitted input keys, no others, and 1-4 concise,
            measurable solution criteria. Criteria must test only the task's
            direct requirements and the supplied inputs. The solution should
            be quick to produce and need no more than 400 output tokens.
            """
        )
        rendered_prompt = self.render(
            prompt,
            {
                "task_description": task_description,
                "idea": idea,
                "allowed_keys": json.dumps(allowed_keys),
                "output_shape": shape,
            },
        )
        messages = []
        add_user_message(messages, rendered_prompt)
        response = chat(
            messages,
            system="You create practical, focused prompt-evaluation test cases.",
        )
        test_case = json.loads(response)
        test_case["task_description"] = task_description
        test_case["scenario"] = idea
        return test_case

    def generate_dataset(
        self,
        task_description: str,
        prompt_inputs_spec: Optional[Mapping[str, str]] = None,
        num_cases: int = 1,
        output_file: str = "prompt_engineering_dataset.json",
    ) -> list:
        """Generate test cases concurrently and save them as JSON.

        Args:
            task_description: What the prompt under evaluation should do.
            prompt_inputs_spec: Allowed prompt input names and descriptions.
            num_cases: Number of test cases to generate.
            output_file: Path where the JSON dataset will be written.

        Returns:
            The generated test-case dictionaries.

        Raises:
            RuntimeError: If any concurrent test-case generation fails.
        """
        prompt_inputs_spec = prompt_inputs_spec or {}
        ideas = self.generate_unique_ideas(
            task_description, prompt_inputs_spec, num_cases
        )
        dataset = []
        total = len(ideas)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_concurrent_tasks
        ) as executor:
            future_to_idea = {
                executor.submit(
                    self.generate_test_case,
                    task_description,
                    idea,
                    prompt_inputs_spec,
                ): idea
                for idea in ideas
            }
            for completed, future in enumerate(
                concurrent.futures.as_completed(future_to_idea), start=1
            ):
                dataset.append(future.result())
                print(f"Generated {completed}/{total} test cases")

        with open(output_file, "w", encoding="utf-8") as dataset_file:
            json.dump(dataset, dataset_file, indent=2)
        return dataset

    def grade_output(
        self,
        test_case: Mapping[str, Any],
        output: str,
        extra_criteria: Optional[str] = None,
    ) -> dict:
        """Ask the model to score an output against a test case's criteria.

        Args:
            test_case: Case containing task description, inputs, and criteria.
            output: Model-generated answer being evaluated.
            extra_criteria: Optional mandatory requirements that can cap the
                score when violated.

        Returns:
            A grading dictionary with strengths, weaknesses, reasoning, and
            a numeric score from 1 to 10.
        """
        extra_criteria_section = ""
        if extra_criteria:
            extra_criteria_section = (
                "Mandatory requirements; any violation means a score of 3 "
                "or lower:\n" + extra_criteria
            )
        prompt = dedent(
            """
            Evaluate the solution rigorously using only the listed criteria.

            Task:
            {task_description}

            Inputs:
            {prompt_inputs}

            Solution:
            {output}

            Criteria:
            {solution_criteria}

            {extra_criteria}

            Score from 1 to 10. A score of 1-3 means a mandatory requirement
            failed; 4-6 means significant deficiencies; 7-8 means minor
            issues; and 9-10 means all criteria are met. Do not invent extra
            requirements. Return only valid JSON with this shape:
            {response_shape}
            """
        )
        rendered_prompt = self.render(
            prompt,
            {
                "task_description": test_case["task_description"],
                "prompt_inputs": json.dumps(
                    test_case["prompt_inputs"], ensure_ascii=False
                ),
                "output": output,
                "solution_criteria": "\n".join(
                    test_case["solution_criteria"]
                ),
                "extra_criteria": extra_criteria_section,
                "response_shape": json.dumps(
                    {
                        "strengths": ["A key strength"],
                        "weaknesses": ["A possible improvement"],
                        "reasoning": "A concise assessment.",
                        "score": 8,
                    },
                    indent=2,
                ),
            },
        )
        messages = []
        add_user_message(messages, rendered_prompt)
        response = chat(
            messages,
            system="You are a precise and consistent solution evaluator.",
        )
        grade = json.loads(response)
        if not 1 <= grade["score"] <= 10:
            raise ValueError("The model's score must be between 1 and 10")
        return grade

    def run_test_case(
        self,
        test_case: Mapping[str, Any],
        run_prompt_function: Callable[[Mapping[str, Any]], str],
        extra_criteria: Optional[str] = None,
    ) -> dict:
        """Run the prompt under evaluation, then grade its output.

        Args:
            test_case: Dataset case containing prompt inputs and criteria.
            run_prompt_function: Callable that receives prompt inputs and
                returns the prompt's output.
            extra_criteria: Optional mandatory grading requirements.

        Returns:
            A result dictionary with the output, original case, score, and
            grading reasoning.
        """
        output = run_prompt_function(test_case["prompt_inputs"])
        grade = self.grade_output(test_case, output, extra_criteria)
        return {
            "output": output,
            "test_case": dict(test_case),
            "score": grade["score"],
            "reasoning": grade["reasoning"],
        }

    def run_evaluation(
        self,
        run_prompt_function: Callable[[Mapping[str, Any]], str],
        dataset_file: str,
        extra_criteria: Optional[str] = None,
        json_output_file: str = "output.json",
        html_output_file: str = "output.html",
    ) -> list:
        """Evaluate every case in a dataset and save JSON and HTML reports.

        Args:
            run_prompt_function: Callable that runs the prompt under
                evaluation for a set of prompt inputs.
            dataset_file: JSON file containing generated test cases.
            extra_criteria: Optional mandatory grading requirements.
            json_output_file: Destination for detailed results in JSON.
            html_output_file: Destination for the human-readable HTML report.

        Returns:
            Results, one dictionary per test case.

        Raises:
            ValueError: If the dataset is empty.
            RuntimeError: If any test case fails during evaluation.
        """
        with open(dataset_file, "r", encoding="utf-8") as dataset_handle:
            dataset = json.load(dataset_handle)
        if not dataset:
            raise ValueError(f"No test cases found in {dataset_file}")

        results = []
        total = len(dataset)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_concurrent_tasks
        ) as executor:
            future_to_case = {
                executor.submit(
                    self.run_test_case,
                    test_case,
                    run_prompt_function,
                    extra_criteria,
                ): test_case
                for test_case in dataset
            }
            for completed, future in enumerate(
                concurrent.futures.as_completed(future_to_case), start=1
            ):
                results.append(future.result())
                print(f"Graded {completed}/{total} test cases")

        average_score = mean(result["score"] for result in results)
        print(f"Average score: {average_score:.2f}")

        with open(json_output_file, "w", encoding="utf-8") as results_file:
            json.dump(results, results_file, indent=2)
        report = generate_prompt_evaluation_report(results)
        with open(html_output_file, "w", encoding="utf-8") as report_file:
            report_file.write(report)
        return results


# Task description and input schema used to generate evaluation cases.
TASK_DESCRIPTION = (
    "Write a compact, concise 1 day meal plan for a single athlete"
)
PROMPT_INPUTS_SPEC: dict[str, str] = {
    "height": "Athlete's height in cm",
    "weight": "Athlete's weight in kg",
    "goal": "Goal of the athlete",
    "restrictions": "Dietary restrictions of the athlete",
}

# Prompt under evaluation. Braced names are filled from each test case's inputs.
PROMPT_TEMPLATE = """
Generate a one-day meal plan for an athlete that meets their dietary restrictions.

<athlete_information>
- Height: {height}
- Weight: {weight}
- Goal: {goal}
- Dietary restrictions: {restrictions}
</athlete_information>

Guidelines:
1. Include an accurate daily calorie amount.
2. Show protein, fat, and carbohydrate amounts.
3. Specify when to eat each meal.
4. Use only foods that fit the dietary restrictions.
5. List all portion sizes in grams.
6. Keep the plan budget-friendly if requested.

Example input:
<sample_input>
height: 170
weight: 70
goal: Maintain fitness and improve cholesterol levels
restrictions: High cholesterol
</sample_input>

Example output:
Here is a one-day meal plan for an athlete aiming to maintain fitness and
improve cholesterol levels:

- Calorie target: Approximately 2500 calories
- Macronutrients: Protein 140g, fat 70g, carbohydrates 340g
- Breakfast (7:00 AM): Oatmeal (80g dry) with berries (100g), walnuts (15g),
  and skim milk (240g).
- Mid-morning snack (10:00 AM): Apple (150g) with almond butter (30g).
- Lunch (1:00 PM): Grilled chicken breast (120g), mixed greens (150g),
  cucumber (50g), tomato (50g), vinaigrette (30g), and whole-wheat bread
  (60g).
- Afternoon snack (4:00 PM): Non-fat Greek yogurt (170g) with a banana (120g).
- Dinner (7:00 PM): Baked salmon (140g), steamed broccoli (200g), and quinoa
  (75g dry).
- Evening snack (9:00 PM): Almonds (20g).

This example prioritizes lean protein, whole grains, fruits, and vegetables
while limiting saturated and trans fats.
"""

# Additional mandatory criteria passed to the model grader.
EXTRA_CRITERIA = """
The output should include:
- Daily caloric total
- Macronutrient breakdown
- Meals with exact foods, portions, and timing
"""

NUM_TEST_CASES = 3
DATASET_FILE = "prompt_engineering_dataset.json"


def run_prompt(prompt_inputs: Mapping[str, Any]) -> str:
    """Run the configured prompt against one set of generated inputs.

    Args:
        prompt_inputs: Values supplied to the prompt for a single test case.

    Returns:
        The model's text response.

    Raises:
        ValueError: If ``PROMPT_TEMPLATE`` has not been configured.
        KeyError: If the template references a missing input key.
    """
    if not PROMPT_TEMPLATE.strip():
        raise ValueError("Set PROMPT_TEMPLATE before running the evaluation")
    prompt = PromptEvaluator().render(PROMPT_TEMPLATE, prompt_inputs)
    messages = []
    add_user_message(messages, prompt)
    return chat(messages)


def main() -> None:
    """Generate a dataset, run the evaluation, and write its reports.

    Configure the task, input specification, and prompt template constants
    above before running this script. The dataset, JSON results, and HTML
    report are written to the current working directory.
    """
    if not TASK_DESCRIPTION.strip():
        raise SystemExit("Set TASK_DESCRIPTION near the bottom of this file")
    if not PROMPT_TEMPLATE.strip():
        raise SystemExit("Set PROMPT_TEMPLATE near the bottom of this file")

    evaluator = PromptEvaluator(max_concurrent_tasks=3)
    evaluator.generate_dataset(
        task_description=TASK_DESCRIPTION,
        prompt_inputs_spec=PROMPT_INPUTS_SPEC,
        num_cases=NUM_TEST_CASES,
        output_file=DATASET_FILE,
    )
    results = evaluator.run_evaluation(
        run_prompt_function=run_prompt,
        dataset_file=DATASET_FILE,
        extra_criteria=EXTRA_CRITERIA,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
