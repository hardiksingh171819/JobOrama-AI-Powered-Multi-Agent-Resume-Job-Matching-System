from pathlib import Path
import json
import time

from joborama.crew import Joborama


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_ATTEMPTS = 2
REQUEST_GAP_SECONDS = 35

PRIORITY_WEIGHTS = {
    "mandatory": ("Mandatory", 3),
    "core responsibility": ("Core Responsibility", 2),
    "preferred": ("Preferred", 1),
}

MATCH_VALUES = {
    "supported": ("Supported", 1.0),
    "partially supported": ("Partially Supported", 0.5),
    "not evidenced": ("Not Evidenced", 0.0),
    "contradicted": ("Contradicted", 0.0),
}


def save_output(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def parse_candidate_json(raw: str) -> dict:
    """Extract and validate the JSON returned by Candidate Analyst."""

    start = raw.find("{")
    end = raw.rfind("}")

    if start < 0 or end < start:
        raise ValueError(
            "Candidate Analyst did not return a JSON object. "
            "No fit score was calculated."
        )

    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Candidate Analyst returned invalid JSON: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError("Candidate assessment must be a JSON object.")

    criteria = data.get("criteria")

    if not isinstance(criteria, list) or not criteria:
        raise ValueError(
            "Candidate assessment must contain a non-empty criteria list."
        )

    return data


def build_candidate_report(raw: str) -> str:
    """Calculate the fit score in Python from the model's classifications."""

    data = parse_candidate_json(raw)
    rows = []
    seen = set()

    for item in data["criteria"]:
        if not isinstance(item, dict):
            raise ValueError("Every criterion must be a JSON object.")

        criterion = str(item.get("criterion", "")).strip()
        if not criterion:
            raise ValueError("A criterion is missing its description.")

        key = criterion.casefold()
        if key in seen:
            raise ValueError(
                f"Duplicate criterion detected: {criterion}. "
                "Refusing to count it twice."
            )
        seen.add(key)

        priority_key = str(item.get("priority", "")).strip().lower()
        status_key = str(item.get("status", "")).strip().lower()

        if priority_key not in PRIORITY_WEIGHTS:
            raise ValueError(
                f"Unknown priority {item.get('priority')!r} "
                f"for criterion {criterion!r}."
            )

        if status_key not in MATCH_VALUES:
            raise ValueError(
                f"Unknown match status {item.get('status')!r} "
                f"for criterion {criterion!r}."
            )

        priority, weight = PRIORITY_WEIGHTS[priority_key]
        status, match_value = MATCH_VALUES[status_key]

        points = weight * match_value
        evidence = str(item.get("evidence", "Not supplied"))
        evidence = " ".join(evidence.split())[:220]
        evidence = evidence.replace("|", r"\|")

        rows.append({
            "criterion": criterion,
            "priority": priority,
            "weight": weight,
            "status": status,
            "match_value": match_value,
            "points": points,
            "evidence": evidence,
        })

    total_weight = sum(row["weight"] for row in rows)
    total_points = sum(row["points"] for row in rows)

    if total_weight == 0:
        raise ValueError("The total criterion weight cannot be zero.")

    score = round(100 * total_points / total_weight, 1)

    if score >= 75:
        category = "Strong Match"
    elif score >= 50:
        category = "Partial Match"
    else:
        category = "Low Match"

    report = [
        "# Candidate Fit Assessment",
        "",
        f"**Fit score: {score:.1f}/100 — {category}**",
        "",
        "> This is a heuristic measure of resume evidence against "
        "the supplied job criteria. It is not a probability of being hired.",
        "",
        "## Requirement-by-requirement assessment",
        "",
        "| Criterion | Priority | Weight | Status | Match value | Points | Evidence |",
        "|---|---|---:|---|---:|---:|---|",
    ]

    for row in rows:
        report.append(
            f"| {row['criterion']} "
            f"| {row['priority']} "
            f"| {row['weight']} "
            f"| {row['status']} "
            f"| {row['match_value']:.1f} "
            f"| {row['points']:.1f} "
            f"| {row['evidence']} |"
        )

    report.extend([
        "",
        "## Deterministic calculation",
        "",
        f"- Total weighted points: **{total_points:.1f}**",
        f"- Total possible weight: **{total_weight}**",
        f"- Formula: 100 × {total_points:.1f} / {total_weight}",
        f"- Calculated score: **{score:.1f}/100**",
        "",
        "## Mandatory qualification gaps",
        "",
    ])

    gaps = [
        row for row in rows
        if row["priority"] == "Mandatory"
        and row["status"] != "Supported"
    ]

    if gaps:
        for row in gaps:
            report.append(
                f"- **{row['criterion']} — {row['status']}:** "
                f"{row['evidence']}"
            )
    else:
        report.append(
            "No mandatory criteria were classified as anything "
            "other than Supported. This does not independently "
            "prove that every qualification is true."
        )

    report.extend([
        "",
        "## Demonstrated strengths",
        "",
    ])

    strengths = [row for row in rows if row["status"] == "Supported"]

    if strengths:
        for row in strengths:
            report.append(
                f"- **{row['criterion']}:** {row['evidence']}"
            )
    else:
        report.append(
            "No criteria were classified as Supported."
        )

    report.extend([
        "",
        "## Interpretation",
        "",
        "- Supported means the resume provides relevant evidence.",
        "- Partially Supported means the evidence is incomplete.",
        "- Not Evidenced means the resume does not demonstrate "
        "the criterion; it does not prove the candidate lacks it.",
        "- Contradicted indicates conflicting supplied evidence.",
        "- Contradictions should be reviewed even when the overall "
        "score is high.",
        "",
        "The classifications above are supplied by an LLM. "
        "Python calculated the weights, points, total and final score.",
        "",
    ])

    return "\n".join(report)


def get_status(report: str) -> str:
    for line in report.splitlines():
        line = line.strip()
        if line.startswith("STATUS:"):
            return line
    return ""


def create_final_report(outputs_dir: Path, status: str) -> Path:
    """Combine existing outputs without additional LLM requests."""

    sections = [
        "# JobOrama — Final Application Report",
        "",
        f"**Verification status:** {status}",
        "",
        "> Review the evidence and verification findings before using "
        "this application. A passing automated check is not a guarantee "
        "that every claim is correct.",
    ]

    files = [
        ("01_job_analysis.md", "1. Job Analysis"),
        ("02_candidate_analysis.md", "2. Candidate Fit Assessment"),
        ("03_application_pack.md", "3. Application Pack"),
        ("04_verification_report.md", "4. Verification Results"),
    ]

    for filename, heading in files:
        path = outputs_dir / filename
        sections.extend(["", "---", "", f"## {heading}", ""])

        if path.is_file():
            sections.append(path.read_text(encoding="utf-8").strip())
        else:
            sections.append(f"Output not available: {filename}")

    report_path = outputs_dir / "final_report.md"
    report_path.write_text(
        "\n".join(sections) + "\n",
        encoding="utf-8",
    )

    print(f"\nFinal report saved to: {report_path}")
    return report_path


def run():
    inputs_dir = PROJECT_ROOT / "inputs"
    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    resume_path = inputs_dir / "resume.txt"
    job_path = inputs_dir / "job_description.txt"

    for path in (resume_path, job_path):
        if not path.is_file():
            raise FileNotFoundError(f"Input file missing: {path}")

    resume_text = resume_path.read_text(encoding="utf-8").strip()
    job_description = job_path.read_text(encoding="utf-8").strip()

    if not resume_text or not job_description:
        raise ValueError("Resume and job description cannot be empty.")

    joborama = Joborama()
    stage_count = 0

    def run_stage(stage_name, crew, inputs):
        nonlocal stage_count

        if stage_count:
            print(
                f"\nWaiting {REQUEST_GAP_SECONDS}s "
                "before the next Groq request..."
            )
            time.sleep(REQUEST_GAP_SECONDS)

        print(f"\nRunning stage: {stage_name}")
        result = crew.kickoff(inputs=inputs)
        stage_count += 1

        usage = getattr(result, "token_usage", None)
        if usage is not None:
            print(f"Token usage for {stage_name}: {usage}")

        return result.raw

    # Stage 1: analyze the job once.
    job_analysis = run_stage(
        "Job analysis",
        joborama.job_analysis_crew(),
        {"job_description": job_description},
    )
    save_output(outputs_dir / "01_job_analysis.md", job_analysis)

    # Stage 2: classify candidate evidence once.
    candidate_json = run_stage(
        "Candidate evidence analysis",
        joborama.candidate_analysis_crew(),
        {
            "resume_text": resume_text,
            "job_analysis": job_analysis,
        },
    )

    # Python, not the LLM, calculates the score.
    candidate_analysis = build_candidate_report(candidate_json)
    save_output(
        outputs_dir / "02_candidate_analysis.md",
        candidate_analysis,
    )
    print("\nDeterministic candidate fit score calculated.")
    print(f"Saved: {outputs_dir / '02_candidate_analysis.md'}")

    revision_feedback = (
        "INITIAL DRAFT: Create the application from the supplied "
        "sources. No previous verification report exists."
    )

    # Only writing and verification repeat if revision is required.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\nApplication attempt {attempt}/{MAX_ATTEMPTS}")

        application_pack = run_stage(
            "Application writing",
            joborama.application_crew(),
            {
                "resume_text": resume_text,
                "job_description": job_description,
                "candidate_analysis": candidate_analysis,
                "revision_feedback": revision_feedback,
            },
        )
        save_output(
            outputs_dir / "03_application_pack.md",
            application_pack,
        )

        verification_report = run_stage(
            "Verification",
            joborama.verification_crew(),
            {
                "resume_text": resume_text,
                "job_description": job_description,
                "application_pack": application_pack,
            },
        )
        save_output(
            outputs_dir / "04_verification_report.md",
            verification_report,
        )

        status = get_status(verification_report)

        if status == "STATUS: PASS":
            create_final_report(outputs_dir, "PASS")
            print("\nJobOrama verification passed.")
            print(f"Review the files in: {outputs_dir}")
            return

        if status != "STATUS: NEEDS_REVISION": 
            print(
                "\nVerification status was missing or unrecognized. "
                "The application has NOT been approved."
            )
            print(verification_report)
            create_final_report(outputs_dir, "UNVERIFIED")
            return

        if attempt == MAX_ATTEMPTS:
            print(
                "\nThe revision limit was reached. "
                "The application has NOT been approved."
            )
            print(verification_report)
            create_final_report(outputs_dir, "NEEDS_REVISION")
            return

        revision_feedback = (
            "PREVIOUS VERIFICATION FAILED. Correct these findings "
            "using the original resume and job description. "
            "Do not invent evidence.\n\n"
            + verification_report[:2500]
        )

        print("Sending verification findings to the writer for correction.")

    return


def train():
    raise NotImplementedError("Training is not configured.")


def replay():
    raise NotImplementedError("Replay is not configured.")


def test():
    raise NotImplementedError("Custom evaluation is not configured.")


def run_with_trigger():
    raise NotImplementedError("Trigger execution is not configured.")


if __name__ == "__main__":
    run()