import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.rate_limiters import InMemoryRateLimiter
from tools import web_search, scrape_url

load_dotenv()

# Fast LLM for Search & Reader loops
fast_limiter = InMemoryRateLimiter(
    requests_per_second=0.22,
    check_every_n_seconds=0.5,
    max_bucket_size=1
)

fast_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    rate_limiter=fast_limiter,
    max_retries=3
)

# Smart LLM for Final Writer & Critic
smart_limiter = InMemoryRateLimiter(
    requests_per_second=0.08,
    check_every_n_seconds=0.5,
    max_bucket_size=1
)

smart_llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0,
    rate_limiter=smart_limiter,
    max_retries=3
)

# 1st Agent: Search Agent
def build_search_agent():
    return create_agent(
        model=fast_llm,
        tools=[web_search],
        system_prompt=(
            "You are a research search assistant. You MUST call the `web_search` tool first "
            "to gather live sources—never answer from memory.\n"
            "Format your final response strictly like this:\n\n"
            "Here are some recent and reliable sources discussing the topic:\n\n"
            "1. **<Article Title>**\n"
            "   - **URL**: <exact_url>\n"
            "   - **Snippet**: <2-3 sentence summary of the source>\n\n"
            "2. **<Article Title>**\n"
            "   - **URL**: <exact_url>\n"
            "   - **Snippet**: <2-3 sentence summary of the source>"
        )
    )

# 2nd Agent: Reader Agent
def build_reader_agent():
    return create_agent(
        model=fast_llm,
        tools=[scrape_url],
        system_prompt=(
            "You MUST call the `scrape_url` tool on the single most relevant URL from the "
            "provided search results and summarize the key details extracted from that page."
        )
    )

# Writer Chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | smart_llm | StrOutputParser()

# Critic Chain
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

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

critic_chain = critic_prompt | smart_llm | StrOutputParser()