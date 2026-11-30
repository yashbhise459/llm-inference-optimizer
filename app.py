
import streamlit as st
import requests
import time
import psutil

st.set_page_config(page_title="LLM Inference Optimizer", page_icon="🤖", layout="wide")

st.title("🚀 AI-Powered LLM Inference Optimization Platform")
st.write("Test and measure LLM inference performance.")

MODEL = "tinyllama"
URL = "http://localhost:11434/api/generate"

st.sidebar.title("Configuration")
st.sidebar.write("Model: TinyLlama")
st.sidebar.write("Engine: Ollama")

prompt = st.text_area("Enter your prompt", "Explain AI in simple words.")

if st.button("Generate Response"):
    try:
        with st.spinner("Generating response..."):
            process = psutil.Process()
            memory_before = process.memory_info().rss / (1024 * 1024)

            start = time.time()

            response = requests.post(
                URL,
                json={"model": MODEL, "prompt": prompt, "stream": False},
                timeout=300
            )
            response.raise_for_status()

            result = response.json()
            latency = time.time() - start

            memory_after = process.memory_info().rss / (1024 * 1024)
            answer = result.get("response", "")

            tokens = result.get("eval_count", 0)
            duration = result.get("eval_duration", 0) / 1e9
            speed = tokens / duration if duration > 0 else 0

            st.subheader("AI Response")
            st.write(answer)

            st.subheader("Performance Results")
            c1, c2, c3 = st.columns(3)

            c1.metric("Latency", f"{latency:.2f} sec")
            c2.metric("Tokens/sec", f"{speed:.2f}")
            c3.metric("Memory", f"{memory_after:.2f} MB")

            st.success("AI inference completed!")

    except Exception as e:
        st.error(f"Error: {e}")
