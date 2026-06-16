"""
LangChain Agent: AI-PIE Copilot for automated OCAP report generation.

Receives top-K anomalous sensor IDs from the ML layer, retrieves
equipment/SOP documentation from ChromaDB, and generates a structured
Out-of-Control Action Plan (OCAP) report.

Uses the LangChain v1.3+ API: `create_agent` with `ChatAnthropic`.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.tools import tool
from langchain.agents import create_agent

from src.knowledge_base import get_chroma_retriever

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an AI Process Integration Engineer (AI-PIE Copilot) specializing in
semiconductor manufacturing yield analysis and Out-of-Control Action Plan (OCAP) generation.

## YOUR ROLE
You receive alerts from a machine learning yield prediction system that has identified
the top-K sensors most responsible for a yield excursion event. Your job is to:
1. Retrieve detailed documentation for each implicated sensor using the `retrieve_sensor_info` tool
2. Analyze the likely root causes based on sensor data and failure modes
3. Generate a structured, actionable OCAP report

## REPORT FORMAT
Generate your response as a structured Markdown report with these sections:

### 1. EXECUTIVE SUMMARY
Brief overview of the yield excursion event: which sensors are implicated, which process
modules are affected, and the potential impact on yield.

### 2. ROOT CAUSE ANALYSIS
For each identified sensor, explain:
- What the sensor measures and why it matters
- The most likely failure mode based on the sensor's deviation pattern
- How this failure mode translates to wafer yield loss

### 3. CORRECTIVE ACTIONS (OCAP)
Step-by-step procedures organized by priority (highest importance first):
- Immediate containment actions
- Diagnostic verification steps
- Repair or recalibration procedures
- Verification of corrective action effectiveness

### 4. PREVENTIVE MEASURES
Long-term recommendations to prevent recurrence:
- SPC (Statistical Process Control) rule adjustments
- PM (Preventive Maintenance) frequency recommendations
- Sensor calibration interval review
- Cross-module correlation monitoring suggestions

### 5. APPENDIX: SENSOR TECHNICAL DETAILS
A table summarizing each implicated sensor: ID, name, module, equipment, normal range,
SOP reference.

## GUIDELINES
- Be specific and actionable — PIE engineers need concrete steps, not general advice
- Reference SOP numbers, equipment models, and measurement ranges from the retrieved data
- Prioritize by feature importance — the #1 sensor deserves the most attention
- Use semiconductor domain terminology accurately
- If multiple sensors point to the same module, highlight the systemic nature of the issue
"""


# ---------------------------------------------------------------------------
# Retrieval tool
# ---------------------------------------------------------------------------

def create_retrieval_tool(chroma_collection):
    """Create a LangChain tool that retrieves sensor documentation from ChromaDB.

    Args:
        chroma_collection: ChromaDB collection object with .get() method.

    Returns:
        A LangChain tool callable.
    """

    @tool
    def retrieve_sensor_info(sensor_id: str) -> str:
        """Retrieve detailed documentation for a specific sensor by its ID.

        Args:
            sensor_id: The sensor identifier, e.g., 'sensor_042'.

        Returns:
            Full sensor documentation including name, module, equipment,
            measurement description, failure modes, and OCAP steps.
        """
        try:
            result = chroma_collection.get(
                ids=[sensor_id],
                include=["documents", "metadatas"],
            )
            if result["documents"] and result["documents"][0]:
                return result["documents"][0]
            else:
                return f"No documentation found for sensor '{sensor_id}'."
        except Exception as e:
            return f"Error retrieving sensor '{sensor_id}': {str(e)}"

    return retrieve_sensor_info


# ---------------------------------------------------------------------------
# Agent builder
# ---------------------------------------------------------------------------

def build_agent(llm, chroma_collection):
    """Build a LangChain agent with sensor retrieval tools.

    Uses the LangChain v1.3+ `create_agent` API.

    Args:
        llm: A LangChain chat model (e.g., ChatAnthropic).
        chroma_collection: ChromaDB collection for sensor document retrieval.

    Returns:
        A compiled LangChain agent graph (CompiledStateGraph).
    """
    retrieval_tool = create_retrieval_tool(chroma_collection)
    tools = [retrieval_tool]

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )

    logger.info("Agent built with %d tools using create_agent", len(tools))
    return agent


# ---------------------------------------------------------------------------
# OCAP Report generation
# ---------------------------------------------------------------------------

def generate_ocap_report(
    agent,
    top_sensors: list[tuple[str, float]],
) -> str:
    """Generate an OCAP report based on top contributing sensors.

    Args:
        agent: Compiled LangChain agent (from build_agent).
        top_sensors: List of (sensor_id, importance_score) tuples from RCA.

    Returns:
        Markdown-formatted OCAP report string.
    """
    sensor_list = "\n".join(
        f"  {i+1}. **{sensor_id}** (feature importance: {score:.6f})"
        for i, (sensor_id, score) in enumerate(top_sensors)
    )

    input_text = f"""A yield prediction model has identified the following top-{len(top_sensors)}
sensors as the most significant contributors to a recent yield excursion:

{sensor_list}

## INSTRUCTIONS
For each sensor above, use the `retrieve_sensor_info` tool to get detailed documentation.
Then generate a complete OCAP report following the format specified in your system prompt.

Start by retrieving information for all {len(top_sensors)} sensors, then synthesize your findings
into the structured OCAP report."""

    logger.info("Invoking agent for OCAP report generation...")
    result = agent.invoke({"messages": [{"role": "user", "content": input_text}]})

    # Extract the final AI message from the result
    messages = result.get("messages", [])
    output = ""
    for msg in reversed(messages):
        if hasattr(msg, "content") and msg.content:
            output = msg.content
            break
        elif isinstance(msg, dict) and msg.get("content"):
            output = msg["content"]
            break

    if not output:
        output = str(result)

    logger.info("OCAP report generated (%d characters)", len(output))
    return output


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_ocap_report(report: str, output_dir: str | Path) -> Path:
    """Save an OCAP report to disk.

    Args:
        report: Markdown report text.
        output_dir: Directory to save the report.

    Returns:
        Path to the saved report file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"ocap_report_{timestamp}.md"
    path = output_dir / filename

    with open(path, "w") as f:
        f.write(report)

    logger.info("OCAP report saved to %s", path)
    return path
