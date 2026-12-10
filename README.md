# JobOrama — AI-Powered Multi-Agent Resume & Job Matching System

> **JobOrama** is a Python application that uses specialized CrewAI agents and Groq-hosted LLMs to analyze a job description, evaluate a candidate's resume against the role, draft tailored application materials, and verify the generated content against the original source documents.

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![CrewAI](https://img.shields.io/badge/Orchestration-CrewAI-6B46C1)](https://docs.crewai.com/)
[![LLM Provider](https://img.shields.io/badge/LLM-Groq-F55036)](https://console.groq.com/)
[![Model](https://img.shields.io/badge/Model-GPT--OSS%20120B-black)](https://console.groq.com/docs/models)
[![Package Manager](https://img.shields.io/badge/Environment-uv-6E56CF)](https://docs.astral.sh/uv/)
[![Reports](https://img.shields.io/badge/Reports-Markdown-083FA1)](https://www.markdownguide.org/)

---

## Contents

- [1. Project overview](#1-project-overview)
- [2. What JobOrama does](#2-what-joborama-does)
- [3. Architecture at a glance](#3-architecture-at-a-glance)
- [4. Important: prepare your input files first](#4-important-prepare-your-input-files-first)
- [5. Installation and setup](#5-installation-and-setup)
- [6. Configure the Groq API](#6-configure-the-groq-api)
- [7. Run JobOrama](#7-run-joborama)
- [8. End-to-end workflow explained](#8-end-to-end-workflow-explained)
- [9. How the LLM is called](#9-how-the-llm-is-called)
- [10. The four agents and their responsibilities](#10-the-four-agents-and-their-responsibilities)
- [11. Candidate scoring: LLM classification, Python calculation](#11-candidate-scoring-llm-classification-python-calculation)
- [12. Application verification and revision loop](#12-application-verification-and-revision-loop)
- [13. Generated reports](#13-generated-reports)
- [14. Project structure](#14-project-structure)
- [15. Configuration reference](#15-configuration-reference)
- [16. Run tests](#16-run-tests)
- [17. Troubleshooting](#17-troubleshooting)
- [18. Privacy, security, and responsible use](#18-privacy-security-and-responsible-use)
- [19. Design decisions and limitations](#19-design-decisions-and-limitations)
- [20. Potential future improvements](#20-potential-future-improvements)
- [21. Contributing](#21-contributing)

---

## 1. Project overview

JobOrama demonstrates how a multi-agent AI workflow can support a job application process while keeping candidate assessment and content verification as separate responsibilities.

A user provides two text files:

1. **A resume** containing the candidate's real education, employment, skills, projects, and other experience.
2. **A job description** containing the target employer's requirements and responsibilities.

JobOrama processes these files through a sequence of specialized agents:

1. A **Job Analyst** extracts and prioritizes requirements from the vacancy.
2. A **Candidate Analyst** compares the resume with those requirements and classifies the evidence.
3. Python calculates a weighted candidate-fit score from the classifications.
4. An **Application Writer** drafts a tailored resume, cover letter, and interview preparation questions.
5. A **Verification Agent** checks the application against the original resume and job description.
6. When the verifier requests changes, the workflow sends its findings back to the writer and repeats the writing and verification stages, subject to a configured attempt limit.

The application saves Markdown reports so that the user can inspect each stage rather than receiving only one final answer.

### Main objective

The goal is not to make an LLM decide whether someone should be hired. The goal is to build an auditable workflow that:

- extracts requirements from a real vacancy;
- compares requirements with evidence in a supplied resume;
- makes the scoring calculation explicit and repeatable;
- drafts application material without intentionally adding unsupported facts;
- checks generated claims against the original source; and
- preserves the intermediate results for human review.

> **Important:** The fit score is a heuristic comparison of resume evidence against extracted job criteria. It is not a hiring probability, an ATS score, or a guarantee of interview selection.

---

## 2. What JobOrama does

| Capability | Description | Main output |
|---|---|---|
| Job requirement extraction | Extracts distinct requirements and classifies their priority. | `01_job_analysis.md` |
| Candidate evidence analysis | Labels the evidence for each requirement as supported, partially supported, not evidenced, or contradicted. | `02_candidate_analysis.md` |
| Deterministic fit calculation | Applies Python-defined weights and match values to the LLM's classifications. | Included in `02_candidate_analysis.md` |
| Application drafting | Produces a tailored resume, cover letter, and interview questions. | `03_application_pack.md` |
| Application verification | Checks claims against the original resume and job description. | `04_verification_report.md` |
| Revision workflow | Passes verifier feedback to the writer and verifies the revised application. | Updated application and verification reports |
| Consolidated reporting | Combines the available stage outputs into one report. | `final_report.md` |

### What it does not do

- It does not guarantee that a candidate will get shortlisted or hired.
- It does not independently verify employment, degrees, certificates, or references with external organizations.
- It does not browse the internet to validate whether a vacancy is still open.
- It does not prove that a candidate lacks a skill merely because that skill is absent from the resume.
- It does not replace the candidate's responsibility to review every generated statement before applying.

---

## 3. Architecture at a glance

The workflow is sequential. Each stage receives the input it needs from the earlier stages. Candidate scoring and report assembly are handled by Python rather than delegated to an LLM.

```mermaid
flowchart TD
    A["User supplies resume.txt and job_description.txt"] --> B["Load and validate input files"]
    B --> C["Job Analyst Agent"]
    C --> D["01_job_analysis.md"]
    D --> E["Candidate Analyst Agent"]
    A --> E
    E --> F["Candidate evidence JSON"]
    F --> G["Python validation and weighted scoring"]
    G --> H["02_candidate_analysis.md"]
    H --> I["Application Writer Agent"]
    A --> I
    I --> J["03_application_pack.md"]
    J --> K["Verification Agent"]
    A --> K
    K --> L{"Verification status"}
    L -->|"PASS"| M["Create final report"]
    L -->|"NEEDS_REVISION and attempts remain"| N["Send findings to writer"]
    N --> I
    L -->|"Revision limit reached"| M
    L -->|"Missing or unrecognized status"| O["Mark UNVERIFIED"]
    O --> M
    M --> P["final_report.md"]
```

### High-level data flow

```mermaid
flowchart LR
    R["Original resume"] --> CA["Candidate analysis"]
    JD["Job description"] --> JA["Job analysis"]
    JA --> CA
    CA --> SCORE["Python scoring"]
    R --> AW["Application writer"]
    JD --> AW
    SCORE --> AW
    AW --> APP["Application pack"]
    R --> VERIFY["Verification"]
    JD --> VERIFY
    APP --> VERIFY
    VERIFY --> DECISION{"Pass?"}
    DECISION -->|"No"| FEEDBACK["Revision feedback"]
    FEEDBACK --> AW
    DECISION -->|"Yes"| REPORT["Final report"]
```

### Main architectural layers

| Layer | Responsibility | Implementation |
|---|---|---|
| Input layer | Reads and validates the two required text files. | `main.py`, `inputs/` |
| Configuration layer | Defines agent roles, task instructions, and expected outputs. | `config/agents.yaml`, `config/tasks.yaml` |
| LLM integration layer | Creates model clients and connects CrewAI to Groq. | `crew.py` |
| Agent orchestration layer | Runs specialized agents and tasks in sequence. | CrewAI `Agent`, `Task`, and `Crew` |
| Business logic layer | Validates model-produced candidate JSON and calculates the fit score. | Candidate scoring functions in `main.py` |
| Verification layer | Audits the generated application and controls the revision loop. | Verification task and workflow in `main.py` |
| Reporting layer | Saves stage outputs and assembles the final Markdown report. | Output helpers in `main.py` |

---

## 4. Important: prepare your input files first

**This is a required step for every new user.** JobOrama expects two files with exact names in an `inputs` folder at the project root.

The application does not automatically create a resume or job description for you. It reads the files that you create.

### 4.1 Create the `inputs` folder

At the same level as `pyproject.toml`, create a folder named:

```text
inputs
```

For example, your project should look like:

```text
JobOrama/
├── inputs/
│   ├── resume.txt
│   └── job_description.txt
├── src/
├── tests/
├── pyproject.toml
├── uv.lock
└── README.md
```

**Important:** Do not create `inputs` inside `src/` or inside `src/joborama/`. It must be in the project root, alongside `pyproject.toml`.

### 4.2 Create `resume.txt`

Inside `inputs/`, create a plain-text file named exactly:

```text
resume.txt
```

Paste the text of your resume into this file.

A simple example layout is shown below. It is only a format example—replace every example detail with your own accurate information.

```text
Name: Jordan Example
Location: Mumbai, India

PROFESSIONAL SUMMARY
Entry-level analyst with an academic background in statistics
and practical experience using spreadsheets.

EDUCATION
Bachelor's degree in ...
Institution: ...
Year: ...

TECHNICAL SKILLS
- Excel
- SQL
- Python

PROJECTS
Project: Sales Data Analysis
Description: ...
Tools used: ...

PROFESSIONAL EXPERIENCE
Role: ...
Organization: ...
Dates: ...
Responsibilities:
- ...
- ...

CERTIFICATIONS
- ...
```

#### Resume preparation checklist

- [ ] Use the exact filename `resume.txt`.
- [ ] Include your real education and dates.
- [ ] Include only skills you genuinely possess.
- [ ] Describe projects you actually completed.
- [ ] Include employment and internship details accurately.
- [ ] Preserve measurable results only when they are real and explainable.
- [ ] Remove confidential customer, employer, or client information.
- [ ] Save the file as UTF-8 plain text.

**Why plain text?** The current application reads files using Python's `Path.read_text()` method. It expects `.txt` files, not PDF or Word documents. Convert your resume to text before using it.

### 4.3 Create `job_description.txt`

In the same `inputs/` folder, create a second file named exactly:

```text
job_description.txt
```

Paste the full job description for the position you want to evaluate.

Use a real vacancy whenever possible. Include the relevant sections:

- Job title
- Company or organization
- Location and work mode, if stated
- Job summary
- Responsibilities
- Mandatory qualifications
- Preferred qualifications
- Required technical skills
- Experience requirements
- Education requirements

Example:

```text
Job Title: Junior Data Analyst

Company: Example Analytics

Location: Mumbai, India

Job Summary:
The candidate will support business reporting and data analysis.

Responsibilities:
- Clean and validate business datasets.
- Prepare recurring reports.
- Build dashboards.
- Identify trends and communicate findings.

Requirements:
- Knowledge of Excel and SQL.
- Basic Python knowledge.
- Strong analytical skills.
- Bachelor's degree.
- Good communication skills.

Preferred:
- Power BI experience.
- Previous internship in analytics.
```

This is a fictional example. Use the actual job description for your own assessment.

#### Job description preparation checklist

- [ ] Use the exact filename `job_description.txt`.
- [ ] Paste the actual vacancy description.
- [ ] Include both responsibilities and qualifications.
- [ ] Preserve experience requirements and mandatory skills.
- [ ] Remove unnecessary website navigation, advertisements, and unrelated page text.
- [ ] Do not add requirements that the employer did not state.
- [ ] Save the file as UTF-8 plain text.

### 4.4 Final input folder check

Before running JobOrama, confirm that the two files exist:

```text
JobOrama/
└── inputs/
    ├── resume.txt
    └── job_description.txt
```

The filenames are case-sensitive in some environments and must match the paths used by the program.

### 4.5 Privacy and GitHub

Your actual resume and job description should normally remain local and should not be committed to a public GitHub repository.

A suitable `.gitignore` should include:

```gitignore
# Secrets
.env
.env.*

# Personal input files
inputs/resume.txt
inputs/job_description.txt

# Generated reports
outputs/

# Python environment and caches
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
```

You can publish fictional example files separately, but never publish a real candidate's private information without authorization.

---

## 5. Installation and setup

### Prerequisites

| Requirement | Purpose |
|---|---|
| Python | Runs the application and its supporting code. |
| `uv` | Manages the project environment and dependencies. |
| Groq API key | Authenticates requests to the Groq-hosted model. |
| Git | Optional; useful for cloning and version control. |

The project was developed using Python 3.12 and `uv`. Use a Python version supported by the project's `pyproject.toml`.

### Step 1 — Clone the repository

Replace the URL with the URL of your GitHub repository:

```bash
git clone https://github.com/YOUR-USERNAME/JobOrama.git
cd JobOrama
```

Alternatively, download the repository ZIP from GitHub and extract it.

### Step 2 — Install `uv`

Follow the official installation instructions:

- [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

Check that it is available:

```bash
uv --version
python --version
```

### Step 3 — Install project dependencies

From the project root, run:

```bash
uv sync
```

This creates or updates the project's virtual environment and installs dependencies described in the project configuration and lockfile.

### Step 4 — Create the input files

Follow [Section 4](#4-important-prepare-your-input-files-first) before running the program.

### Step 5 — Configure the API key

Follow [Section 6](#6-configure-the-groq-api).

### Step 6 — Run JobOrama

```bash
uv run joborama
```

---

## 6. Configure the Groq API

JobOrama uses Groq as its LLM provider. The application reads the API key and model configuration from a `.env` file.

### 6.1 Obtain a Groq API key

1. Open the [Groq Console](https://console.groq.com/).
2. Sign in or create an account.
3. Open the API keys section.
4. Create an API key.
5. Copy it and store it securely.

Never commit the key to GitHub or paste it into source code.

### 6.2 Create `.env`

Create a file named `.env` in the project root, at the same level as `pyproject.toml`.

Add:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
MODEL=groq/openai/gpt-oss-120b
```

Replace the placeholder with your own key.

The file should be located at:

```text
JobOrama/
├── .env
├── pyproject.toml
├── inputs/
└── src/
```

### 6.3 Environment variables

| Variable | Purpose | Example |
|---|---|---|
| `GROQ_API_KEY` | Authenticates with Groq. | Secret value; do not publish. |
| `MODEL` | Selects the configured model identifier. | `groq/openai/gpt-oss-120b` |

The code loads `.env` from the project root using `python-dotenv`.

### 6.4 How the Groq connection is configured

The project creates a CrewAI `LLM` object using Groq's OpenAI-compatible API endpoint.

Conceptually, the configuration looks like this:

```python
LLM(
    model="groq/openai/gpt-oss-120b",
    provider="openai",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    temperature=0.2,
    reasoning_effort="low",
    max_completion_tokens=...,
)
```

The actual implementation reads the model and API key from environment variables and uses different completion-token budgets for different roles.

**Why `provider="openai"`?** The application uses the OpenAI-compatible request interface while directing the request to Groq's API endpoint. This does not mean the request is sent to OpenAI; the configured base URL is Groq's endpoint.

### 6.5 Role-specific token budgets

The current `crew.py` uses separate LLM configurations for the four agents:

| Agent role | LLM configuration | Maximum completion tokens |
|---|---|---:|
| Job Analyst | `JOB_LLM` | 2,048 |
| Candidate Analyst | `CANDIDATE_LLM` | 3,072 |
| Application Writer | `WRITER_LLM` | 4,096 |
| Verification Agent | `VERIFY_LLM` | 3,072 |

The verification configuration also supplies a Groq-specific `include_reasoning=False` request option through `extra_body`.

These are configured maximums, not a promise that every call will consume that number of tokens. Actual usage depends on the input and generated response.

### 6.6 Rate limits and usage

LLM providers enforce request and token limits. Long resumes, long job descriptions, and long application packs increase prompt size.

The workflow includes a configurable delay between stage calls in `main.py`. Adjust the delay according to the limits of your Groq account.

If a provider returns an error or an empty response, do not repeatedly rerun the entire workflow without inspecting the error. The first three stages may already have consumed API usage and saved their outputs.

---

## 7. Run JobOrama

Before running, check the following:

- [ ] Dependencies installed with `uv sync`.
- [ ] `.env` exists in the project root.
- [ ] `GROQ_API_KEY` is set correctly.
- [ ] `MODEL` points to a model available to your Groq account.
- [ ] `inputs/resume.txt` exists and contains your resume.
- [ ] `inputs/job_description.txt` exists and contains the target vacancy.
- [ ] The input files are not empty.

Run:

```bash
uv run joborama
```

The console prints the current stage, token usage when available, and messages relating to the workflow.

### Typical sequence

```text
Running stage: Job analysis

Running stage: Candidate evidence analysis

Deterministic candidate fit score calculated.

Application attempt 1/2

Running stage: Application writing

Running stage: Verification
```

If verification requests revision and another attempt is available, the workflow sends its findings to the writer and repeats the application and verification stages.

The exact messages and token usage can differ between runs.

### Run from the project root

The command should be executed from the repository root—the directory containing `pyproject.toml`.

If using VS Code:

1. Open the JobOrama repository folder.
2. Open **Terminal → New Terminal**.
3. Confirm that the terminal is in the project root.
4. Run `uv run joborama`.

---

## 8. End-to-end workflow explained

### Stage 0 — Input loading and validation

Before invoking any agent, `main.py`:

1. Determines the project root from the location of the Python module.
2. Locates the `inputs` and `outputs` directories.
3. Creates the `outputs` directory if it does not exist.
4. Checks that both required input files exist.
5. Reads both files as UTF-8 text.
6. Rejects empty resume or job-description content.

This prevents the workflow from silently running with missing or empty input.

### Stage 1 — Job analysis

**Agent:** Job Analyst  
**Input:** `job_description.txt`  
**Output:** `outputs/01_job_analysis.md`

The Job Analyst reads the supplied vacancy and extracts up to ten distinct criteria. It classifies each criterion into one of three priority groups:

| Priority | Meaning | Scoring weight |
|---|---|---:|
| Mandatory | Explicitly required qualification or skill. | 3 |
| Core Responsibility | Important duty or responsibility of the position. | 2 |
| Preferred | Additional or desirable qualification. | 1 |

The task asks for a concise table rather than a long narrative. This requirement helps keep the next stage's context focused.

**Example output format:**

| Criterion | Priority | Short description |
|---|---|---|
| SQL proficiency | Mandatory | Query and analyze relational datasets. |
| Dashboard development | Core Responsibility | Prepare visual reports for stakeholders. |
| Power BI | Preferred | Experience with a business intelligence tool. |

The example is illustrative, not an output from a particular vacancy.

### Stage 2 — Candidate evidence analysis

**Agent:** Candidate Analyst  
**Inputs:** Original resume and job analysis from Stage 1  
**Output:** `outputs/02_candidate_analysis.md`

The Candidate Analyst compares each extracted requirement against the resume.

For every criterion, it returns one JSON object containing:

- `criterion`
- `priority`
- `status`
- `evidence`

The expected status values are:

| Status | Meaning | Match value |
|---|---|---:|
| Supported | Relevant evidence is present in the resume. | 1.0 |
| Partially Supported | Some evidence exists, but it does not fully establish the requirement. | 0.5 |
| Not Evidenced | The supplied resume does not demonstrate the requirement. | 0.0 |
| Contradicted | The supplied information conflicts with the requirement or claim being assessed. | 0.0 |

The task explicitly instructs the model not to omit, merge, duplicate, or invent criteria.

The model is expected to return JSON. Python then parses and validates that JSON before calculating the score.

### Stage 3 — Deterministic fit-score calculation

**Component:** Python  
**Input:** Candidate Analyst JSON  
**Output:** Included in `02_candidate_analysis.md`

The LLM classifies the evidence; Python performs the arithmetic.

This separation is deliberate. A language model can produce inconsistent arithmetic, so the project calculates the score programmatically.

The formula is:

\[
\text{Fit Score} =
\frac{\sum(\text{priority weight} \times \text{match value})}
{\sum(\text{priority weights})}
\times 100
\]

Where:

- Mandatory weight = 3
- Core Responsibility weight = 2
- Preferred weight = 1
- Supported match = 1.0
- Partially Supported match = 0.5
- Not Evidenced match = 0.0
- Contradicted match = 0.0

#### Example calculation

Suppose a job has these three criteria:

| Criterion | Priority weight | Candidate status | Match value |
|---|---:|---|---:|
| SQL proficiency | 3 | Supported | 1.0 |
| Dashboard development | 2 | Partially Supported | 0.5 |
| Financial modelling | 1 | Not Evidenced | 0.0 |

Weighted points:

```text
(3 × 1.0) + (2 × 0.5) + (1 × 0.0) = 4
```

Maximum possible weight:

```text
3 + 2 + 1 = 6
```

Final fit score:

```text
(4 / 6) × 100 = 66.7
```

The category thresholds in the current implementation are:

| Score | Category |
|---|---|
| 75 or above | Strong Match |
| 50 to below 75 | Partial Match |
| Below 50 | Low Match |

These thresholds are project-defined heuristics. They are not industry-standard hiring thresholds.

#### Input validation and safeguards

The scoring implementation also checks that:

- the model response contains a JSON object;
- the `criteria` field is a non-empty list;
- each criterion is represented by an object;
- criterion descriptions are not empty;
- duplicate criteria are rejected;
- priorities use one of the allowed values;
- match statuses use one of the allowed values; and
- the total possible weight is not zero.

If validation fails, Python raises an error rather than calculating a misleading score.

### Stage 4 — Application writing

**Agent:** Application Writer  
**Inputs:** Original resume, original job description, candidate assessment, and revision feedback  
**Output:** `outputs/03_application_pack.md`

The writer is instructed to create three sections:

1. A tailored resume of no more than 400 words.
2. A personalized cover letter of no more than 180 words.
3. Three relevant interview questions with brief preparation tips.

The writer is instructed not to invent:

- skills or tools;
- employers or job titles;
- dates or years of experience;
- educational qualifications;
- certifications;
- projects;
- achievements; or
- numerical results.

The original resume is the source of candidate facts. The job description is the source of employer requirements; it is not evidence that the candidate possesses those skills.

### Stage 5 — Application verification

**Agent:** Verification Agent  
**Inputs:** Original resume, original job description, and generated application pack  
**Output:** `outputs/04_verification_report.md`

The verifier acts as an independent reviewer. It checks the application for:

- unsupported skills and qualifications;
- invented or inaccurate projects;
- inaccurate employment dates or roles;
- unsupported achievements or metrics;
- misleading education or certification claims;
- material factual inconsistencies; and
- relevance to the target position.

The verifier must begin with one of these status lines:

```text
STATUS: PASS
```

or:

```text
STATUS: NEEDS_REVISION
```

The verifier is also instructed to keep its report concise.

**Important distinction:** A passing verification means the generated application appears consistent with the supplied source documents under the verifier's checks. It does not mean that the candidate meets every employer requirement or that each statement has been independently confirmed with an external organization.

### Stage 6 — Revision loop

The project has a bounded revision process.

The current `main.py` defines:

```python
MAX_ATTEMPTS = 2
```

The workflow behaves as follows:

1. The writer generates the first application pack.
2. The verifier checks it.
3. If the verifier returns `STATUS: PASS`, the workflow generates the final report with a PASS status.
4. If the verifier returns `STATUS: NEEDS_REVISION` and another attempt remains, the findings are sent back to the writer.
5. The writer recreates the complete application using the original resume and job description.
6. The verifier checks the revised application.
7. If the revision limit is reached without a pass, the application remains unapproved and the final report records the outstanding status.

The revision feedback is based on the verifier's findings. The writer is instructed to correct problems using the original sources and not invent replacement facts.

```mermaid
sequenceDiagram
    participant Main as Workflow
    participant Writer as Application Writer
    participant Verifier as Verification Agent
    participant Files as Output files

    Main->>Writer: Original resume, job description, candidate assessment
    Writer->>Files: Save application pack
    Main->>Verifier: Original sources + application pack
    Verifier->>Files: Save verification report
    alt PASS
        Verifier-->>Main: STATUS: PASS
        Main->>Files: Assemble final report
    else NEEDS_REVISION and attempts remain
        Verifier-->>Main: Specific findings
        Main->>Writer: Revision feedback + original sources
        Writer->>Files: Save revised application pack
        Main->>Verifier: Verify revised application
        Verifier->>Files: Save final verification report
    else Revision limit reached
        Verifier-->>Main: Still needs revision
        Main->>Files: Assemble report without approval
    end
```

If the response is missing or the status is unrecognized, the workflow treats the result as unapproved rather than assuming a pass.

---

## 9. How the LLM is called

This section explains the connection between the Python application, CrewAI, the OpenAI-compatible client interface, and Groq.

### 9.1 Configuration and authentication

At import time, `crew.py`:

1. Determines the project root.
2. Loads `.env` using `load_dotenv`.
3. Reads `GROQ_API_KEY`.
4. Reads `MODEL`, with a default model identifier if it is not set.
5. Creates CrewAI LLM objects using `build_groq_llm()`.

If the API key is missing, the function raises a `RuntimeError` instead of attempting an unauthenticated request.

### 9.2 Why there are four LLM objects

The code creates separate LLM configuration objects:

```python
JOB_LLM = build_groq_llm(2048)
CANDIDATE_LLM = build_groq_llm(3072)
WRITER_LLM = build_groq_llm(4096)

VERIFY_LLM = build_groq_llm(
    3072,
    additional_params={
        "extra_body": {
            "include_reasoning": False
        }
    },
)
```

All four use the configured Groq model, but their completion-token budgets differ by task.

The application writer has the largest budget because it produces a multi-section application pack. Verification is expected to return a short audit report.

The verification request includes a provider-specific option inside `extra_body`. This placement matters when using an OpenAI-compatible client: passing an unsupported provider-specific parameter as a top-level argument can cause a client-side error before the request reaches the provider.

### 9.3 How a task reaches Groq

The conceptual request path is:

```mermaid
flowchart TD
    A["main.py prepares task inputs"] --> B["CrewAI Crew.kickoff(inputs=...)"]
    B --> C["CrewAI Task"]
    C --> D["CrewAI Agent"]
    D --> E["Role-specific LLM object"]
    E --> F["OpenAI-compatible API client"]
    F --> G["Groq API endpoint"]
    G --> H["Configured GPT-OSS model"]
    H --> I["Model response"]
    I --> J["CrewAI processes task output"]
    J --> K["Python receives result.raw"]
    K --> L["Save, validate, score, or verify"]
```

In this project, the configured endpoint is:

```text
https://api.groq.com/openai/v1
```

The model identifier is read from the `MODEL` environment variable. The default in the supplied code is:

```text
groq/openai/gpt-oss-120b
```

### 9.4 What `kickoff(inputs=...)` does

A stage is executed with a call conceptually similar to:

```python
result = crew.kickoff(
    inputs={
        "resume_text": resume_text,
        "job_description": job_description,
    }
)

stage_output = result.raw
```

CrewAI uses the supplied input dictionary to populate placeholders in the task description.

For example:

```yaml
description: >
  Analyze the job description below.

  JOB DESCRIPTION:
  {job_description}
```

When the crew is kicked off with a `job_description` value, CrewAI substitutes that value into the task context before the agent performs the task.

The returned `result.raw` is the raw task output consumed by the workflow. For the candidate analysis stage, this is expected to be JSON text, which Python parses and validates.

### 9.5 Why the API-compatible endpoint is used

The code configures:

```python
provider="openai"
base_url="https://api.groq.com/openai/v1"
```

This tells the client to use the OpenAI-compatible request interface while directing requests to Groq's endpoint.

The provider-compatible interface is a transport mechanism. The actual destination is determined by the configured base URL and API key.

### 9.6 Request settings

The current configuration uses:

| Setting | Value | Role |
|---|---|---|
| Temperature | `0.2` | Keeps generation relatively controlled. |
| Reasoning effort | `low` | Sets the configured reasoning-effort level. |
| Maximum completion tokens | Role-specific | Limits generated completion tokens. |
| API key | Environment variable | Authenticates with Groq. |
| Base URL | Groq OpenAI-compatible endpoint | Routes the request to Groq. |

A token limit is not the same as a guaranteed response length. The actual output depends on the prompt, provider behavior, and model response.

### 9.7 Why rate-limit handling matters

The workflow makes multiple LLM calls. A normal successful run can require:

- one job-analysis call;
- one candidate-analysis call;
- one application-writing call;
- one verification call;
- and, when revision is necessary, another writing and verification call.

This means a run commonly involves four stage calls and can involve up to six stage calls with one revision, excluding any lower-level client retries.

`REQUEST_GAP_SECONDS` in `main.py` controls the delay between the workflow's stage calls. Increase it when necessary to respect the limits on your provider account.

If a response is empty or a request fails:

1. Read the actual exception.
2. Check the Groq console for rate-limit or request errors.
3. Check that the API key and model identifier are correct.
4. Inspect the size of the resume, job description, and application pack.
5. Avoid immediately rerunning every stage.

Some earlier outputs may already be saved even when a later stage fails.

---

## 10. The four agents and their responsibilities

Agent definitions are stored in `src/joborama/config/agents.yaml`. Task instructions are stored in `src/joborama/config/tasks.yaml`. The Python crew class in `crew.py` connects these configurations to LLM objects.

| Agent | Role | Main responsibility |
|---|---|---|
| `job_analyst` | Job Requirements Analyst | Extract and prioritize job criteria. |
| `candidate_analyst` | Candidate Evidence Analyst | Compare resume evidence with the extracted criteria. |
| `application_writer` | Job Application Writer | Create a tailored resume, cover letter, and interview preparation. |
| `verification_agent` | Application Verification Specialist | Audit generated content against the original sources. |

### Why use separate agents?

Each agent has a defined responsibility and a separate task prompt. This makes the workflow easier to reason about than asking one general-purpose agent to perform the entire process in a single response.

The separation also creates explicit hand-off points:

- The candidate analyst receives the job analyst's output.
- The writer receives the candidate assessment.
- The verifier receives the original sources and the generated application.
- The writer receives verification feedback only when revision is needed.

### Crew configuration

Each crew is created with:

- one specialized agent;
- one corresponding task;
- `Process.sequential`;
- `verbose=False`;
- `tracing=True`.

Each agent is also configured with `max_iter=1` in the supplied `crew.py`. This limits the agent's iteration setting; it does not eliminate all possible HTTP or provider-level retries.

### Why tracing is relevant

The current crew definitions set `tracing=True`. Tracing can help inspect execution activity and diagnose a failed run. However, traces may contain prompts, task inputs, or outputs depending on the tracing integration.

Before using real or confidential resumes, review the tracing and data-handling settings of the services involved. Disable tracing when it is not needed for your use case.

---

## 11. Candidate scoring: LLM classification, Python calculation

The scoring design separates two different problems:

1. **Interpretation:** Does the resume provide evidence for a requirement?
2. **Arithmetic:** Given the classification, what is the weighted score?

The LLM performs the first task. Python performs the second.

### 11.1 Priority weights

The project maps priorities to numerical weights:

```python
PRIORITY_WEIGHTS = {
    "mandatory": ("Mandatory", 3),
    "core responsibility": ("Core Responsibility", 2),
    "preferred": ("Preferred", 1),
}
```

Mandatory requirements carry more weight than preferred requirements.

### 11.2 Match values

```python
MATCH_VALUES = {
    "supported": ("Supported", 1.0),
    "partially supported": ("Partially Supported", 0.5),
    "not evidenced": ("Not Evidenced", 0.0),
    "contradicted": ("Contradicted", 0.0),
}
```

### 11.3 Formula

For every criterion:

```text
points = priority_weight × match_value
```

Then:

```text
fit_score =
    (sum of all earned points / sum of all possible weights) × 100
```

### 11.4 Interpretation

| Status | Interpretation |
|---|---|
| Supported | The resume provides relevant evidence. |
| Partially Supported | The resume has some related evidence, but the requirement is not fully demonstrated. |
| Not Evidenced | The resume does not demonstrate the requirement. This does not prove the candidate lacks it. |
| Contradicted | The supplied information conflicts with the criterion or claim being assessed. |

### 11.5 Why not ask the LLM for a score?

A language model can explain evidence, but its arithmetic may be inconsistent. The Python implementation makes the score reproducible for a given set of validated classifications and weights.

The classification itself is still model-generated and should be reviewed. A deterministic formula does not make an inaccurate classification correct.

---

## 12. Application verification and revision loop

Verification is a central feature of JobOrama. It exists because application-writing models can produce polished text that accidentally adds details not present in the source resume.

### 12.1 Source-of-truth rule

The verifier receives all three documents:

- original resume;
- original job description;
- generated application pack.

The resume is the source of candidate facts. The job description defines what the employer wants, but it does not prove that the candidate has a requested skill.

For example:

- If the vacancy asks for Power BI and the resume explicitly lists Power BI, that is evidence.
- If the vacancy asks for Power BI but the resume does not mention it, the writer must not claim that the candidate has Power BI experience.
- If the candidate has used a related tool, the application may describe that genuine transferable experience without mislabeling it as Power BI.

### 12.2 What verification checks

The task instructs the verifier to look for:

- invented qualifications;
- unsupported skills and tools;
- inaccurate dates;
- fabricated achievements;
- misleading experience claims;
- inconsistencies between the resume and application;
- relevance to the job description.

The report is intentionally kept short and begins with a structured status line.

### 12.3 Status meanings

| Status | Meaning | What the user should do |
|---|---|---|
| `STATUS: PASS` | No material unsupported claims were identified by the verifier. | Review the final report manually before use. |
| `STATUS: NEEDS_REVISION` | The verifier identified claims or content requiring correction. | Inspect the findings and revised application. |
| `STATUS: UNVERIFIED` | Verification did not complete successfully or the result was not recognized. | Do not treat the application as approved. Investigate the error. |

A PASS is not a guarantee that every statement is true. The verifier only sees the supplied documents and can still make mistakes.

### 12.4 Why verification may request revision

Common examples include:

- a tool appears in the generated resume but not in the original resume;
- a course or certification was added without evidence;
- an internship date is changed;
- a project description includes invented metrics;
- the cover letter claims professional experience that the resume does not show.

The project is designed to flag unsupported details rather than fill gaps with plausible-sounding content.

### 12.5 What happens after revision

When the verifier returns `NEEDS_REVISION` and an attempt remains, `main.py`:

1. extracts the verification report;
2. prepares revision feedback;
3. sends the feedback to the application writer along with the original resume and job description;
4. requests a complete corrected application pack;
5. runs verification again.

The original sources remain the reference point. The writer is not supposed to invent facts to satisfy the feedback.

### 12.6 Human review is still required

The final application belongs to the candidate. Before sending it to an employer:

- read every bullet;
- verify every date and number;
- confirm that every technical skill is genuine;
- check that the cover letter accurately describes your interest and experience;
- remove any information you do not want to disclose; and
- make sure you can explain every project and achievement in an interview.

---

## 13. Generated reports

JobOrama writes its reports into the `outputs/` directory. The directory is created automatically if it does not exist.

| File | Description |
|---|---|
| `01_job_analysis.md` | Extracted job requirements, priorities, and short descriptions. |
| `02_candidate_analysis.md` | Candidate evidence classifications, weighted calculation, strengths, and gaps. |
| `03_application_pack.md` | Tailored resume, cover letter, and interview preparation questions. |
| `04_verification_report.md` | Verification status and findings. |
| `final_report.md` | Consolidated report combining the available stage outputs. |

### 13.1 Inspect individual reports

Open the `outputs` folder in VS Code or another text editor.

For example:

```text
outputs/
├── 01_job_analysis.md
├── 02_candidate_analysis.md
├── 03_application_pack.md
├── 04_verification_report.md
└── final_report.md
```

The exact files present depend on how far the workflow completed.

### 13.2 Final report status

The final report records the verification status. Do not interpret `NEEDS_REVISION` or `UNVERIFIED` as approval.

If a provider exception stops the main workflow before report assembly, earlier stage files may still exist. Inspect them before deciding whether a new full run is necessary.

### 13.3 Markdown reports

The reports use Markdown so they can be:

- opened directly in VS Code;
- rendered in GitHub;
- shared for review after removing private data;
- versioned locally; or
- converted into another document format.

---

## 14. Project structure

The following is the logical project layout. The `inputs/` and `outputs/` directories may need to be created locally; the application expects the two input files at the paths described earlier.

```text
JobOrama/
│
├── inputs/
│   ├── resume.txt
│   └── job_description.txt
│
├── outputs/
│   ├── 01_job_analysis.md
│   ├── 02_candidate_analysis.md
│   ├── 03_application_pack.md
│   ├── 04_verification_report.md
│   └── final_report.md
│
├── knowledge/
│   └── user_preference.txt
│
├── src/
│   └── joborama/
│       ├── __init__.py
│       ├── crew.py
│       ├── main.py
│       ├── config/
│       │   ├── agents.yaml
│       │   └── tasks.yaml
│       └── tools/
│           ├── __init__.py
│           └── custom_tool.py
│
├── tests/
│   └── test_fit_score.py
│
├── .env
├── .env.example
├── .gitignore
├── AGENTS.md
├── pyproject.toml
├── uv.lock
├── README.md
├── retry_verification.py
└── test_groq.py
```

Some files are optional or may not be present in every checkout. The essential runtime files are `pyproject.toml`, the `src/joborama/` package and its configuration, `.env`, and the two files in `inputs/`.

### Important files explained

| File | Responsibility |
|---|---|
| `crew.py` | Builds the Groq LLM configurations, defines agents, tasks, and individual crews. |
| `main.py` | Loads inputs, runs stages, calculates candidate report output, manages revisions, and creates the final report. |
| `config/agents.yaml` | Defines agent roles, goals, and backstories. |
| `config/tasks.yaml` | Defines task descriptions, input placeholders, expected outputs, and output files. |
| `retry_verification.py` | Optional utility to retry verification using an already generated application pack. |
| `test_groq.py` | Optional Groq connectivity or diagnostic script; inspect it before use. |
| `tests/` | Contains automated tests for project logic. |
| `knowledge/user_preference.txt` | A scaffold-related knowledge file. It is not attached to the four agents in the supplied `crew.py` configuration. |

---

## 15. Configuration reference

### 15.1 Workflow settings in `main.py`

The current implementation defines settings similar to:

```python
MAX_ATTEMPTS = 2
REQUEST_GAP_SECONDS = 35
```

`MAX_ATTEMPTS` controls the number of application-writing and verification attempts. `REQUEST_GAP_SECONDS` controls the delay inserted before subsequent stage calls.

Adjust these values according to your use case and provider limits. If you increase the number of attempts, remember that each additional write-and-verify cycle can create more LLM requests and API usage.

### 15.2 Agent settings in `crew.py`

Each agent is configured with its role-specific LLM, `max_iter=1`, and `verbose=False`.

Each crew uses a sequential process with tracing enabled in the supplied implementation.

### 15.3 Task settings in YAML

The task configuration controls:

- instructions given to each agent;
- placeholders populated by `kickoff(inputs=...)`;
- expected output format;
- output file destinations.

Changing YAML task descriptions changes the model's instructions without requiring the entire orchestration flow to be rewritten.

However, the Python code expects specific output formats. For example, candidate analysis must return valid JSON with a non-empty `criteria` list and the expected fields. Changing the prompt without updating the parser can break the workflow.

### 15.4 Changing the scoring weights

The priority weights and match values are defined in the Python scoring logic. Changing them changes the resulting score.

Before changing them:

1. document the rationale;
2. update any tests;
3. explain the new calculation in the README;
4. compare example outputs; and
5. avoid presenting the resulting score as an objective hiring probability.

---

## 16. Run tests

The repository includes tests for candidate scoring logic.

Install project dependencies first:

```bash
uv sync
```

Run tests:

```bash
uv run pytest
```

If test dependencies are defined in a development dependency group, make sure that group is installed. Consult `pyproject.toml` if the test command reports that `pytest` is unavailable.

### What should be tested

Useful test cases include:

- a fully supported candidate profile;
- partially supported requirements;
- no evidenced requirements;
- invalid priority values;
- invalid match-status values;
- duplicate criteria;
- malformed JSON;
- missing criteria;
- zero total weight; and
- report creation when one or more stage output files are missing.

### LLM integration testing

Unit tests of Python scoring logic do not prove that the Groq API is available.

An integration test requires:

- a valid API key;
- an available model;
- network connectivity;
- sufficient provider quota; and
- a compatible installed client/library version.

Keep live API tests separate from deterministic unit tests where possible, because live tests can consume tokens and fail due to external service conditions.

---

## 17. Troubleshooting

<details>
<summary><strong>Error: resume.txt or job_description.txt is missing</strong></summary>

**Cause:** The required input file does not exist at the expected path.

**Fix:** Create `inputs/resume.txt` and `inputs/job_description.txt`. Make sure `inputs/` is in the project root, alongside `pyproject.toml`, not inside `src/`.

</details>

<details>
<summary><strong>Error: Resume and job description cannot be empty</strong></summary>

**Cause:** One of the input files exists but contains no readable text after whitespace is removed.

**Fix:** Open both files, add the relevant content, save them as UTF-8 `.txt` files, and run again.

</details>

<details>
<summary><strong>Error: GROQ_API_KEY is missing from .env</strong></summary>

**Cause:** The environment variable is absent or the `.env` file is not in the project root.

**Fix:** Add `GROQ_API_KEY=your_key_here` and `MODEL=groq/openai/gpt-oss-120b` to `.env`. Check the filename carefully. It must be `.env`, not `.env.txt`.

Never paste your API key into an issue, screenshot, or public GitHub discussion.

</details>

<details>
<summary><strong>Error: Invalid response from LLM call — None or empty</strong></summary>

**Possible causes include:**

- provider-side request failure;
- rate or token limit;
- model or endpoint incompatibility;
- a response that did not contain usable output;
- an input that is too large for the current request configuration.

**What to do:**

1. Read the preceding error messages, not just the final exception.
2. Check the Groq console for recent errors and usage.
3. Confirm that the model identifier and endpoint are correct.
4. Inspect the input sizes.
5. Avoid repeatedly rerunning all stages.
6. If earlier reports were saved, inspect them before restarting.

An empty-response exception alone does not identify which provider-side condition occurred.

</details>

<details>
<summary><strong>Error: Completions.create() got an unexpected keyword argument 'include_reasoning'</strong></summary>

**Cause:** A provider-specific parameter was passed to the OpenAI-compatible client in a form it did not accept.

In this project, the verification configuration uses:

```python
additional_params={
    "extra_body": {
        "include_reasoning": False
    }
}
```

Do not move `include_reasoning` to the top level of the LLM configuration unless the installed client/provider integration explicitly supports it.

</details>

<details>
<summary><strong>Warning: VIRTUAL_ENV does not match the project environment</strong></summary>

This can happen when a parent directory has another active virtual environment. When using `uv run`, `uv` normally selects the project's own environment. The warning is not necessarily a failure.

Run commands from the JobOrama project root and use:

```bash
uv run joborama
```

</details>

<details>
<summary><strong>Candidate Analyst returned invalid JSON</strong></summary>

The Candidate Analyst is expected to return a JSON object with a non-empty `criteria` array. The Python code validates the JSON before calculating the score.

Check:

- whether the candidate task prompt still requests JSON only;
- whether all required fields are present;
- whether priority and status values match the allowed options; and
- whether the model added extra text or malformed JSON.

Do not remove validation merely to make an invalid response pass.

</details>

<details>
<summary><strong>Verification returns NEEDS_REVISION</strong></summary>

This is not an API error. It means the verifier identified content that requires correction.

Read `outputs/04_verification_report.md`. Common issues include unsupported tools, inaccurate dates, unverified certifications, invented projects, and claims of professional experience that are not present in the original resume.

The workflow can pass the findings back to the writer when an attempt remains. Review the final application manually even after a PASS.

</details>

<details>
<summary><strong>Verification returns UNVERIFIED</strong></summary>

UNVERIFIED means that JobOrama did not obtain a recognized successful verification result. It is not equivalent to PASS.

Inspect the verification report and terminal exception. Check provider availability, rate limits, input sizes, and response format before retrying.

</details>

---

## 18. Privacy, security, and responsible use

Resumes can contain personal information such as names, email addresses, phone numbers, education history, employment history, and location. Job descriptions can also contain confidential information.

### 18.1 API processing

JobOrama sends the resume, job description, and relevant task context to the configured Groq API for model processing.

Before using personal or confidential information:

- review the current provider privacy and data-use terms;
- obtain permission when processing someone else's resume;
- remove unnecessary personal identifiers;
- do not include confidential employer or customer data; and
- use a test resume when demonstrating the project publicly.

### 18.2 API key safety

- Store the key in `.env`.
- Keep `.env` in `.gitignore`.
- Never hardcode the key in Python or YAML.
- Never publish terminal screenshots containing the key.
- Rotate the key if it is accidentally exposed.

### 18.3 Tracing

The supplied crews use `tracing=True`. Review the tracing configuration and the data captured by the connected CrewAI tracing service before using real resumes.

For privacy-sensitive use, consider disabling tracing and confirming that no sensitive prompts or outputs are being sent to an unnecessary observability service.

### 18.4 Human review

AI-generated application material must be reviewed by the candidate.

A verifier can miss an error. A writer can introduce an unsupported claim. A candidate analyst can misclassify evidence. The score can reflect a subjective interpretation of the job description.

The candidate is responsible for ensuring that the final application is accurate.

### 18.5 Fairness and limitations

The model may interpret ambiguous job requirements or resume wording incorrectly. A candidate may possess a skill that is not described in the resume. A job description may contain unrealistic or biased requirements.

The fit score should therefore be used as a structured review aid—not as an automated rejection or hiring decision.

---

## 19. Design decisions and limitations

### Why four agents?

The workflow separates requirement extraction, candidate evidence analysis, application writing, and verification. This makes agent responsibilities explicit and creates inspectable outputs between stages.

### Why deterministic scoring?

Python calculates the weights and arithmetic after the LLM classifies the evidence. This improves calculation consistency and makes the formula transparent.

### Why verify against original sources?

The generated application is not allowed to become its own source of truth. The verifier receives the original resume and job description so it can inspect the generated claims against the source material.

### Why use a bounded revision loop?

Unbounded agent loops can consume unnecessary API quota and may repeatedly rewrite content. A maximum attempt count keeps the workflow finite and predictable.

### Current limitations

- Input files must be plain-text `.txt` files.
- The application does not currently parse PDF or DOCX resumes directly.
- The job description must be supplied by the user.
- The application does not independently verify credentials or employment.
- Candidate fit depends on the criteria extracted by the Job Analyst.
- Evidence labels are model-generated and can be wrong.
- The scoring weights and thresholds are heuristic.
- Provider availability and rate limits can interrupt a run.
- Full workflow exception handling is not comprehensive in every stage; inspect saved outputs and the terminal error if a stage fails.

---

## 20. Potential future improvements

These are possible extensions, not claims about features already implemented.

- **Resume parser:** Add PDF and DOCX input support.
- **Web-based interface:** Let users upload a resume and paste a job description through a simple UI.
- **Job discovery:** Integrate a trusted job-search source to retrieve real vacancies.
- **Evidence traceability:** Link every candidate classification to an exact resume section.
- **Structured verification:** Require the verifier to return machine-readable findings for each application claim.
- **Improved retry handling:** Add controlled retry and backoff logic for transient provider failures.
- **Evaluation dataset:** Build a set of synthetic resumes and job descriptions for repeatable evaluation.
- **Model comparison:** Compare output quality and cost across supported models.
- **Privacy controls:** Make tracing and data retention settings explicit in configuration.
- **Application history:** Store run metadata without retaining unnecessary personal information.
- **Frontend dashboard:** Display candidate strengths, gaps, and reports in a single interface.

---

## 21. Contributing

Contributions and suggestions are welcome.

A useful contribution should:

1. solve a specific problem;
2. preserve the source-of-truth rule for candidate facts;
3. include tests for changes to scoring or parsing;
4. update the documentation when behavior changes; and
5. avoid committing API keys, personal resumes, or generated reports.

For larger changes, open an issue first to discuss the proposed design.

---

## Useful links

- [CrewAI documentation](https://docs.crewai.com/)
- [Groq documentation](https://console.groq.com/docs)
- [Groq API keys and console](https://console.groq.com/keys)
- [uv documentation](https://docs.astral.sh/uv/)
- [Python documentation](https://docs.python.org/3/)
- [GitHub Markdown guide](https://docs.github.com/en/get-started/writing-on-github)

---

## Final note

JobOrama is a practical demonstration of a multi-agent workflow with explicit task boundaries, LLM-based evidence interpretation, deterministic Python scoring, application drafting, and a verification-driven revision process.

**The intended workflow is simple: prepare your own `resume.txt`, provide a real `job_description.txt`, configure Groq, run JobOrama, and review every generated report before using the application.**
