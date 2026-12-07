from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv

load_dotenv()

# Bucket 1 (8,000 TPM): Reader agent
agent_llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=1000,
    reasoning_effort="low"
)

# Bucket 2 (8,000 TPM): Grounded Writer
writer_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=3200,
    reasoning_effort="medium"
)

# Bucket 3 (8,000 TPM): Rubric-based Critic
# Bucket 3 (8,000 TPM): Rubric-based Critic (reasoning_effort="none" prevents empty content from token starvation)
critic_llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0,
    max_tokens=1200,
    reasoning_effort="none"
)

def build_search_agent():
    return create_agent(
        model=agent_llm,
        tools=[web_search],
        system_prompt="Call web_search once and return the exact titles, URLs, and facts without altering URLs."
    )

def build_reader_agent():
    return create_agent(
        model=agent_llm,
        tools=[scrape_url],
        system_prompt=(
            "Pick ONE reputable URL from the search results (avoid low-quality blogs) and call scrape_url once. "
            "If scraping fails, do not retry—extract the key facts from the search snippets instead."
        )
    )

# Grounded Writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a strict, evidence-based research writer. "
        "CRITICAL RULE: Use ONLY facts, dates, and URLs explicitly present in the 'Research Gathered' text. "
        "Do NOT add outside facts from memory, do NOT guess missing details, and NEVER invent or modify URLs. "
        "If the research does not cover a detail, omit it rather than guessing."
    )),
    ("human", """Write a clear, structured research report strictly grounded in the research below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (4 well-explained points backed directly by the research text)
- Conclusion
- Sources (copy ONLY exact URLs from the Research Gathered section)"""),
])

writer_chain = writer_prompt | writer_llm | StrOutputParser()

# Evidence-grounded Critic chain
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a strict, realistic research editor. Do NOT give 10/10 unless the report has "
        "multiple primary sources, concrete metrics, zero unsupported claims, and counterarguments/limitations. "
        "Start at 10 and deduct points strictly using this rubric:\n"
        "- Deduct 3 points per fabricated URL or claim not supported by Research Gathered.\n"
        "- Deduct 1 point if findings rely mostly on a single source instead of synthesizing multiple URLs.\n"
        "- Deduct 1 point if key findings lack concrete numbers, dates, or specific examples.\n"
        "- Deduct 1 point if limitations, risks, or counter-perspectives are missing."
    )),
    ("human", """Evaluate the Report against the Research Gathered below using the deduction rubric.

Research Gathered:
{research}

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | critic_llm | StrOutputParser()