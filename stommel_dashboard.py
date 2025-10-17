import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Stommel Box Model Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Stommel Box Model Dynamics Simulator")

### Goal: Simulate and visualize the Stommel Box Model dynamics. Provide user controls for parameters.
st.write("Recomend initially Thermal Forcing to 3.0 and Timescale Ratio to 0.2, and slowly variying Freshwater Forcing Parameter to see interesting behaviour.")

with st.sidebar:
    # 1. Define the model parameters
    st.header("Model Parameters")
    eta_1 = st.slider("Thermal Forcing Strength", 1.0, 5.0, 3.0, 0.1)  # thermal forcing parameter
    eta_2 = st.slider("Freshwater Forcing Parameter", 0.0, 2.0, 1.0, 0.01)  # freshwater forcing parameter
    eta_3 = st.slider("Timescale Ratio", 0.05, 1.0, 0.2, 0.05)  # coupling parameter

    # 2. Set the initial conditions [T_initial, S_initial]
    ic1 = st.slider("Initial Temperature Difference (T)", -1.0, 3.0, 1.5, 0.1)
    ic2 = st.slider("Initial Salinity Difference (S)", -1.0, 3.0, 0.5, 0.1)


initial_conditions = [ic1, ic2]

# 3. Define the time span for the simulation
end = st.sidebar.slider("Simulation End Time", 10, 200, 100, 10)
t_span = (0, end) # Simulate from t=0 to t=20
t_eval = np.linspace(t_span[0], t_span[1], 1000) # Times to store the solution

def stommel_model(t, y, eta_1, eta_2, eta_3):
    """
    Defines the differential equations for the Stommel Box Model.

    Args:
        t: Time (the solver needs this, even if we don't use it).
        y: A list or array [T, S] representing the current state.
        eta_1, eta_2, eta_3: Model parameters.
    """
    T, S = y
    
    # Calculate the rate of change (the derivatives)
    dT_dt = eta_1 - T * (1 + abs(T - S))
    dS_dt = eta_2 - S * (eta_3 + abs(T - S))
    
    return [dT_dt, dS_dt]

# 4. Solve the ODEs
solution = solve_ivp(
    fun=lambda t, y: stommel_model(t, y, eta_1, eta_2, eta_3),
    t_span=t_span,
    y0=initial_conditions,
    t_eval=t_eval
)

# Extract the results
T_values = solution.y[0]
S_values = solution.y[1]
time = solution.t
T_stab = sum(T_values[-10:]) / 10
S_stab = sum(S_values[-10:]) / 10

# 5. Plot the results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Time series of T and S
ax1.plot(time, T_values, label='Temperature Difference (T)', color='red')
ax1.plot(time, S_values, label='Salinity Difference (S)', color='blue')
ax1.plot(time, [T_stab]*len(time), label='T Stable State', color='darkred', linestyle='--')
ax1.plot(time, [S_stab]*len(time), label='S Stable State', color='darkblue', linestyle='--')
ax1.set_xlabel('Time')
ax1.set_ylabel('Value')
ax1.set_title('Stommel Model Time Series')
ax1.legend()
ax1.grid(True)

# Plot 2: Phase portrait (T vs S)
ax2.plot(T_values, S_values, label='System Trajectory', color='purple')
ax2.scatter([initial_conditions[0]], [initial_conditions[1]], color='green', s=100, zorder=5, label='Start Point')
ax2.scatter([T_values[-1]], [S_values[-1]], color='orange', s=100, zorder=5, label='End Point')
ax2.set_xlabel('Temperature Difference (T)')
ax2.set_ylabel('Salinity Difference (S)')
ax2.set_title('Phase Plot')
ax2.legend()
ax2.grid(True)
ax2.set_aspect('equal', 'box')

plt.tight_layout()
#plt.show()
st.pyplot(fig)

# Display final stabilities
st.write(f"Final Stable States: T = {T_stab:.1f}, S = {S_stab:.1f}")

#plot bifurcation diagrams
@st.cache_data
def eta_2_stabilities(t_span=t_span, initial_conditions=initial_conditions, eta_1=eta_1, eta_3=eta_3):
    eta_2_values = np.linspace(0.0, 2.0, 200)
    T_stable = []
    S_stable = []
    for eta_2 in eta_2_values:
        solution = solve_ivp(
            fun=lambda t, y: stommel_model(t, y, eta_1, eta_2, eta_3),
            t_span=t_span,
            y0=initial_conditions,
            t_eval=t_eval
        )
        T_values = solution.y[0]
        S_values = solution.y[1]
        T_stab = sum(T_values[-10:]) / 10
        S_stab = sum(S_values[-10:]) / 10
        T_stable.append(T_stab)
        S_stable.append(S_stab)
    return eta_2_values, T_stable, S_stable

fig2, ax = plt.subplots(figsize=(10, 5)) 

eta_2_values, T_stable, S_stable = eta_2_stabilities(t_span=t_span, initial_conditions=initial_conditions, eta_1=eta_1, eta_3=eta_3)
ax.plot(eta_2_values, T_stable, label='Stable T', color='red')
ax.plot(eta_2_values, S_stable, label='Stable S', color='blue')

# Set labels and title using the axes object (ax)
ax.set_xlabel('$\eta_2$ (Freshwater Forcing Parameter)')
ax.set_ylabel('Stable States')
ax.set_title('Bifurcation Diagram: Stable States vs $\eta_2$')
ax.legend()
ax.grid(True)

col1, col2 = st.columns([2, 2])

with col1:
    st.pyplot(fig2)
with col2:
    st.image("Non-Dimensional Stommel.png")