from pathlib import Path
import time

from joborama.crew import Joborama
from joborama.main import create_final_report, get_status, save_output

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
OUTPUTS = ROOT / "outputs"

resume_text = (INPUTS / "resume.txt").read_text(encoding="utf-8").strip()
job_description = (
    INPUTS / "job_description.txt"
).read_text(encoding="utf-8").strip()
application_pack = (
    OUTPUTS / "03_application_pack.md"
).read_text(encoding="utf-8").strip()

if not resume_text or not job_description or not application_pack:
    raise ValueError("A required input or saved application output is empty.")

print("Waiting 65 seconds before the verification request...")
time.sleep(65)

print("Running Verification only...")

try:
    result = Joborama().verification_crew().kickoff(
        inputs={
            "resume_text": resume_text,
            "job_description": job_description,
            "application_pack": application_pack,
        }
    )

    verification_report = (result.raw or "").strip()

    if not verification_report:
        raise ValueError("The verification model returned empty text.")

    usage = getattr(result, "token_usage", None)
    if usage is not None:
        print(f"Verification token usage: {usage}")

except Exception as exc:
    verification_report = (
        "# Verification Report\n\n"
        "STATUS: UNVERIFIED\n\n"
        "Verification could not be completed.\n\n"
        f"Error: {type(exc).__name__}: {exc}\n"
    )
    print(f"Verification failed: {type(exc).__name__}: {exc}")

save_output(
    OUTPUTS / "04_verification_report.md",
    verification_report,
)

status_line = get_status(verification_report)

if status_line == "STATUS: PASS":
    final_status = "PASS"
elif status_line == "STATUS: NEEDS_REVISION":
    final_status = "NEEDS_REVISION"
else:
    final_status = "UNVERIFIED"

create_final_report(OUTPUTS, final_status)

print(f"\nVerification status: {final_status}")
print(f"Check your report: {OUTPUTS / 'final_report.md'}")
