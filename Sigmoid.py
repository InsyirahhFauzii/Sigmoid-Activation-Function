import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Sigmoid Activation", layout="wide")

st.title("Sigmoid Activation Function")
st.write(
    """
    This app visualizes the **Sigmoid** activation function, traditionally used in the output layer  
    for binary classification problems (outputs values between 0 and 1).
    """
)

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
st.sidebar.header("Settings")

x_min = st.sidebar.slider("X-axis minimum", -10.0, 0.0, -7.0, step=0.5)
x_max = st.sidebar.slider("X-axis maximum", 0.0, 10.0, 7.0, step=0.5)

x = np.linspace(x_min, x_max, 1000)
y = 1 / (1 + np.exp(-x))

fig, ax = plt.subplots(figsize=(12, 7))
ax.plot(x, y, color="#ff7f0e", linewidth=4, label="σ(x) = 1 / (1 + e⁻ˣ)")
ax.axhline(0, color='gray', linewidth=1, linestyle='--', alpha=0.8)
ax.axvline(0, color='gray', linewidth=1, linestyle='--', alpha=0.8)
ax.axhline(1, color='gray', linestyle='--', alpha=0.6)
ax.axhline(0.5, color='gray', linestyle='--', alpha=0.6)
ax.grid(True, alpha=0.3)
ax.set_xlabel("Input (x)", fontsize=14)
ax.set_ylabel("Output", fontsize=14)
ax.set_title("Sigmoid Activation Function", fontsize=18)
ax.legend(fontsize=14, loc="upper left")
ax.set_ylim(-0.05, 1.05)

st.pyplot(fig)

st.info("**Formula:** σ(x) = 1 / (1 + e⁻ˣ)\n\n " 
"→  Smooth S-curve, output in (0, 1)")