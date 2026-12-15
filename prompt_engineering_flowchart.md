# Prompt Engineering Evaluation Flow

This diagram follows [`prompt_engineering.py`](./prompt_engineering.py) from
startup through dataset generation, prompt execution, grading, and report
creation.

```mermaid
flowchart TD
    START([Run prompt_engineering.py]) --> CONFIG["Load .env and create Anthropic client<br/>Model: Sonnet 5.5 · max_tokens: 4096<br/>thinking: between_tools"]
    CONFIG --> CHECK{"Task description and prompt template configured?"}
    CHECK -- No --> CONFIG_ERROR["Exit with a configuration message"]
    CHECK -- Yes --> EVALUATOR["Create PromptEvaluator<br/>max_concurrent_tasks = 3"]

    subgraph DATASET["1 · Generate the test dataset"]
        TASK["Use task description, input schema,<br/>and number of cases"] --> IDEAS["generate_unique_ideas()<br/>Ask Claude for diverse scenarios"]
        IDEAS --> IDEAS_JSON{"Response is a JSON list?"}
        IDEAS -- API error --> API_ERROR["Stop: surface the API or task error"]
        IDEAS_JSON -- No --> DATA_ERROR["Stop: invalid JSON or unexpected response"]
        IDEAS_JSON -- Yes --> PARALLEL_CASES["generate_test_case() for each idea<br/>Run concurrently"]
        PARALLEL_CASES -- API or parse error --> API_ERROR
        PARALLEL_CASES --> CASE_JSON["Parse each test case<br/>Add scenario and task description"]
        CASE_JSON --> SAVE_DATA[("Save prompt_engineering_dataset.json")]
    end

    EVALUATOR --> TASK
    SAVE_DATA --> LOAD_DATA["run_evaluation(): load dataset JSON"]
    LOAD_DATA --> NONEMPTY{"Dataset contains test cases?"}
    NONEMPTY -- No --> EMPTY_ERROR["Stop: raise ValueError"]
    NONEMPTY -- Yes --> PARALLEL_EVAL["Submit each case to the evaluation pool"]

    subgraph CASE_EVAL["2 · Evaluate each test case"]
        PARALLEL_EVAL --> RUN_CASE["run_test_case()"]
        RUN_CASE --> RENDER["run_prompt(): fill PROMPT_TEMPLATE<br/>with this case's prompt_inputs"]
        RENDER --> PROMPT_API["chat(): send prompt to Anthropic"]
        PROMPT_API -- API error --> API_ERROR
        PROMPT_API --> TEXT{"Text response received?"}
        TEXT -- No --> TEXT_ERROR["Stop: raise RuntimeError with response details"]
        TEXT -- Yes --> GRADE["grade_output(): compare response<br/>with task criteria and EXTRA_CRITERIA"]
        GRADE --> GRADE_API["chat(): ask Claude for strengths,<br/>weaknesses, reasoning, and score"]
        GRADE_API -- API error --> API_ERROR
        GRADE_API --> GRADE_JSON{"Valid JSON and score from 1 to 10?"}
        GRADE_JSON -- No --> GRADE_ERROR["Stop: parsing or score validation error"]
        GRADE_JSON -- Yes --> RESULT["Return case, output, score,<br/>and grading reasoning"]
    end

    RESULT --> COLLECT["Collect all case results"]
    COLLECT --> AVERAGE["Calculate average score"]

    subgraph REPORTS["3 · Save and present results"]
        AVERAGE --> JSON_OUT[("Write output.json")]
        AVERAGE --> REPORT["generate_prompt_evaluation_report()<br/>Calculate pass rate and build HTML"]
        REPORT --> HTML_OUT[("Write output.html")]
        JSON_OUT --> PRINT["Print results as formatted JSON"]
        HTML_OUT --> PRINT
    end

    PRINT --> DONE([Evaluation complete])

    classDef startEnd fill:#17324d,color:#fff,stroke:#17324d,stroke-width:2px
    classDef process fill:#e8f1fb,color:#102a43,stroke:#527da8
    classDef api fill:#e8f5e9,color:#1b4332,stroke:#52a36b
    classDef decision fill:#fff4d6,color:#5b4500,stroke:#c49a28
    classDef storage fill:#f0eafa,color:#38245c,stroke:#8064a2
    classDef error fill:#fde8e7,color:#7f1d1d,stroke:#c94c4c

    class START,DONE startEnd
    class CONFIG,EVALUATOR,TASK,PARALLEL_CASES,CASE_JSON,LOAD_DATA,PARALLEL_EVAL,RUN_CASE,RENDER,GRADE,COLLECT,AVERAGE,REPORT,PRINT process
    class IDEAS,PROMPT_API,GRADE_API api
    class CHECK,IDEAS_JSON,NONEMPTY,TEXT,GRADE_JSON decision
    class SAVE_DATA,JSON_OUT,HTML_OUT storage
    class CONFIG_ERROR,DATA_ERROR,EMPTY_ERROR,TEXT_ERROR,GRADE_ERROR,API_ERROR error
```

## What the outputs contain

- `prompt_engineering_dataset.json`: generated scenarios and input values.
- `output.json`: each model response, its score, and grader reasoning.
- `output.html`: a summary report with average score, pass rate, and per-case
  details.

API, JSON parsing, and validation errors stop the relevant run and surface to
the caller rather than being silently treated as successful results.
