import os
from pathlib import Path

from dotenv import load_dotenv
from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")



def build_groq_llm(
    max_completion_tokens: int,
    additional_params: dict | None = None,
) -> LLM:
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    return LLM(
        model=os.getenv("MODEL", "groq/openai/gpt-oss-120b"),
        provider="openai",
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        temperature=0.2,
        reasoning_effort="low",
        max_completion_tokens=max_completion_tokens,
        additional_params=additional_params or {},
    )



# Same Groq model; different output budgets for each role.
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


@CrewBase
class Joborama:
    agents: list[BaseAgent]
    tasks: list[Task]

    @agent
    def job_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["job_analyst"],
            llm=JOB_LLM,
            max_iter=1,
            verbose=False,
        )

    @agent
    def candidate_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["candidate_analyst"],
            llm=CANDIDATE_LLM,
            max_iter=1,
            verbose=False,
        )

    @agent
    def application_writer(self) -> Agent:
        return Agent(
            config=self.agents_config["application_writer"],
            llm=WRITER_LLM,
            max_iter=1,
            verbose=False,
        )

    @agent
    def verification_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["verification_agent"],
            llm=VERIFY_LLM,
            max_iter=1,
            verbose=False,
        )

    @task
    def job_analysis_task(self) -> Task:
        return Task(
            config=self.tasks_config["job_analysis_task"],
            context=[],
        )

    @task
    def candidate_analysis_task(self) -> Task:
        return Task(
            config=self.tasks_config["candidate_analysis_task"],
            context=[],
        )

    @task
    def application_draft_task(self) -> Task:
        return Task(
            config=self.tasks_config["application_draft_task"],
            context=[],
        )

    @task
    def verification_task(self) -> Task:
        return Task(
            config=self.tasks_config["verification_task"],
            context=[],
        )

    @crew
    def job_analysis_crew(self) -> Crew:
        return Crew(
            agents=[self.job_analyst()],
            tasks=[self.job_analysis_task()],
            process=Process.sequential,
            verbose=False,
            tracing=True,
        )

    @crew
    def candidate_analysis_crew(self) -> Crew:
        return Crew(
            agents=[self.candidate_analyst()],
            tasks=[self.candidate_analysis_task()],
            process=Process.sequential,
            verbose=False,
            tracing=True,
        )

    @crew
    def application_crew(self) -> Crew:
        return Crew(
            agents=[self.application_writer()],
            tasks=[self.application_draft_task()],
            process=Process.sequential,
            verbose=False,
            tracing=True,
        )

    @crew
    def verification_crew(self) -> Crew:
        return Crew(
            agents=[self.verification_agent()],
            tasks=[self.verification_task()],
            process=Process.sequential,
            verbose=False,
            tracing=True,
        )