import streamlit as st
import datetime
from agent.llm_agent import run_llm_agent

st.set_page_config(page_title="BTC LLM Agent", layout="centered")

st.title("BTC 15-min Prediction LLM Agent")
st.write("Ask a BTC-related question and the agent will decide whether to run the prediction tool.")

user_query = st.text_area(
    "Your question",
    value="Will BTC go up or down in the next 15 minutes?",
    height=100,
)

if st.button("Run Agent"):
    with st.spinner("Agent is analyzing BTC market..."):
        try:
            result = run_llm_agent(user_query)

            st.markdown("### LLM Response")
            st.write(result["answer"])

            if result["tool_used"] and result["btc_result"]:
                btc = result["btc_result"]

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Live BTC Price (USDT)", f"{btc['live']:.2f}")

                with col2:
                    st.metric("Predicted Price (USDT)", f"{btc['predicted']:.2f}")

                st.write(
                    f"Difference: {btc['diff']:.4f} USDT "
                    f"({btc['pct_diff']:.3f}%)"
                )

                if btc["predicted"] > btc["live"]:
                    signal = "BUY 📈"
                elif btc["predicted"] < btc["live"]:
                    signal = "SELL 📉"
                else:
                    signal = "HOLD ⚖️"

                st.markdown(f"### Signal: {signal}")

            st.caption(f"Last updated: {datetime.datetime.now()}")

        except Exception as e:
            st.error(f"Error: {e}")

st.markdown("---")
st.caption("⚠️ AI-based prediction. Not financial advice.")