import streamlit as st
from agent.btc_agent import run_agent
import datetime


# Set title and page config
st.set_page_config(page_title="BTC Price Agent")
# main heading 
st.title("BTC 15-min Prediction Agent")

st.write("Live BTC price vs AI prediction using LSTM model.")

if st.button("Run Agent"):
    with st.spinner("Running AI Agent..."):
        try:
            res = run_agent()

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Live BTC Price (USDT)", f"{res['live']:.2f}")

            with col2:
                st.metric("Predicted Price (USDT)", f"{res['predicted']:.2f}")

            st.write(f"Difference: {res['diff']:.4f} USDT ({res['pct_diff']:.3f}%)")

            signal = "BUY " if res["predicted"] > res["live"] else "SELL "
            st.markdown(f"### Signal: {signal}")

            st.progress(min(abs(res["pct_diff"]) / 2, 1.0))

            st.caption(f"Last updated: {datetime.datetime.now()}")

        except Exception as e:
            st.error(f"Error: {e}")

st.markdown("---")