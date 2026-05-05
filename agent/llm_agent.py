import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from agent.btc_agent import run_agent

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def _extract_json_payload(text: str):
    cleaned = text.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start:end + 1])

        raise


def ask_llm(prompt: str):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are a BTC price prediction LLM agent. Explain results clearly and simply."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content


def decide_tool_usage(user_query: str):
    decision_prompt = f"""
    User asked: "{user_query}"

    Decide whether BTC price prediction tools are needed.

    If the user asks about BTC price, prediction, live price, buy/sell signal,
    market comparison, or the next 15-minute price, return only valid JSON:

    {{"action": "RUN_BTC_ANALYSIS"}}

    Otherwise return only valid JSON:

    {{"action": "ANSWER_NORMAL"}}
    """

    result = ask_llm(decision_prompt)

    try:
        decision = _extract_json_payload(result)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {"action": "ANSWER_NORMAL"}

    action = decision.get("action", "ANSWER_NORMAL")
    if action not in {"RUN_BTC_ANALYSIS", "ANSWER_NORMAL"}:
        return {"action": "ANSWER_NORMAL"}

    return {"action": action}


def run_llm_agent(user_query: str):
    decision = decide_tool_usage(user_query)

    if decision["action"] == "RUN_BTC_ANALYSIS":
        btc_result = run_agent()

        final_prompt = f"""
        User query: {user_query}

        BTC analysis result:
        Live BTC Price: {btc_result['live']:.2f} USDT
        Predicted BTC Price: {btc_result['predicted']:.2f} USDT
        Difference: {btc_result['diff']:.4f} USDT
        Percentage Difference: {btc_result['pct_diff']:.3f}%

        Explain this result in simple user-friendly language.
        Give BUY/SELL/HOLD signal based on prediction vs live price.
        Mention clearly that this is not financial advice.
        """

        answer = ask_llm(final_prompt)

        return {
            "tool_used": True,
            "btc_result": btc_result,
            "answer": answer,
        }

    answer = ask_llm(user_query)

    return {
        "tool_used": False,
        "btc_result": None,
        "answer": answer,
    }