import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import textwrap

# Page setup
st.set_page_config(page_title="Impact Investing Newsvendor Simulator", layout="centered", initial_sidebar_state="expanded")

st.title("Impact Investing Newsvendor Simulator")
st.write(
    """
    The traditional newsvendor problem models a single-period inventory decision where the seller must choose an order quantity (Q) before knowing actual demand (d). This project reinterprets the classic newvendor problem within the context of impact investing by modeling a **capital allocation decision** for an impact investing fund.  
    
    The user chooses how much capital to allocate to lending (Q), while borrower demand is uncertain. The model shows the trade-offs between **financial return**, **social impact**, and **unmet demand**:
        
    - If Q > D, leftover inventory creates an overage cost (i.e., idel capital that generates neither financial return nor social impact)
    - If Q < D, unmet demand causes a shortage cost (i.e., unmet borrower demand leading to missed social impact and lost financial returns)
        
    View the sidebar on the right to get started. Adjust the demand, return, and impact parameters to see how they influence the optimal capital allocation. The sliders allow you to explore different scenarios and understand the tradeoff between financial performance,
    social impact, idle capital, and unmet demand. The goal is to identify the allocation Q that best balances these outcomes given your assumptions.
    """
)

# Sidebar

# Basic parameters
st.sidebar.header("Demand & Market Parameters")

with st.sidebar.container():
    st.markdown(
        "**Mean demand (μ)**<br>"
        "<span style='font-size: 12px;'>Expected borrower demand (dollars).</span>",
        unsafe_allow_html=True,
    )
    mu = st.sidebar.number_input(
        "",
        min_value=0.0,
        max_value=10000000.0,
        value=3000000.0,
        step=100000.0
    )

with st.sidebar.container():
    st.markdown(
        "**Demand std dev (σ)**<br>"
        "<span style='font-size: 12px;'>Variability in borrower demand (dollars).</span>",
        unsafe_allow_html=True,
    )
    sigma = st.sidebar.number_input(
        "",
        min_value=0.0,
        max_value=5000000.0,
        value=600000.0,
        step=50000.0
    )

# Financial parameters
st.sidebar.markdown("---")
st.sidebar.header("Financial & Impact Parameters")

with st.sidebar.container():
    st.markdown(
        "**Financial return per $ deployed (r_fin)**<br>"
        "<span style='font-size: 12px;'>Return earned on each dollar lent out (decimal).</span>",
        unsafe_allow_html=True,
    )
    r_fin = st.sidebar.number_input(
        "",
        min_value=0.0,
        max_value=1.0,
        value=0.08,
        step=0.01
    )

with st.sidebar.container():
    st.markdown(
        "**Cost of capital per $ allocated (c_cap)**<br>"
        "<span style='font-size: 12px;'>Cost of setting aside capital (decimal). It reflects investor expectations, the cost of funds, and the opportunity cost of holding undeployed dollars.</span>",
        unsafe_allow_html=True,
    )
    c_cap = st.sidebar.number_input(
        "",
        min_value=0.0,
        max_value=1.0,
        value=0.03,
        step=0.005
    )

with st.sidebar.container():
    st.markdown(
        "**Impact value per $ deployed (v_impact)**<br>"
        "<span style='font-size: 12px;'>This represents the positive social impact score created for every dollar successfully lent out.</span>",
        unsafe_allow_html=True,
    )
    v_impact = st.sidebar.number_input(
        "",
        min_value=0.0,
        max_value=1.0,
        value=0.10,
        step=0.01
    )

with st.sidebar.container():
    st.markdown(
        "**Penalty per $ unmet demand (p_unmet)**<br>"
        "<span style='font-size: 12px;'>This captures the negative impact of turning away borrowers whose capital needs are not met. It represents missed opportunities for community benefit and the social cost of unmet financing demand.</span>",
        unsafe_allow_html=True,
    )
    p_unmet = st.sidebar.number_input(
        "",
        min_value=0.0,
        max_value=1.0,
        value=0.05,
        step=0.01
    )

with st.sidebar.container():
    st.markdown(
        "**Impact weight (α)**<br>"
        "<span style='font-size: 12px;'>How strongly the model prioritizes social impact relative to financial return. If α is small, the model behaves more like a financially driven fund. If α is large, the model behaves more like an impact-first fund, emphasizing borrower coverage and community benefit.</span>",
        unsafe_allow_html=True,
    )
    alpha = st.sidebar.number_input(
        "",
        min_value=0.0,
        max_value=10.0,
        value=1.5,
        step=0.1
    )


# Simulation settings
st.sidebar.markdown("---")
st.sidebar.header("Simulation & Optimization Settings")

with st.sidebar.container():
    st.markdown(
        "**Monte Carlo scenarios (N)**<br>"
        "<span style='font-size: 12px;'>Number of demand simulations per Q.</span>",
        unsafe_allow_html=True,
    )
    N = st.sidebar.number_input(
        "",
        min_value=1000,
        max_value=200000,
        value=10000,
        step=1000
    )

with st.sidebar.container():
    st.markdown(
        "**Q_min**<br>"
        "<span style='font-size: 12px;'>Minimum allocation tested (dollars).</span>",
        unsafe_allow_html=True,
    )
    Q_min = st.sidebar.number_input(
        "",
        min_value=0.0,
        max_value=10000000.0,
        value=0.0,
        step=100000.0
    )

with st.sidebar.container():
    st.markdown(
        "**Q_max**<br>"
        "<span style='font-size: 12px;'>Maximum allocation tested (dollars).</span>",
        unsafe_allow_html=True,
    )
    Q_max = st.sidebar.number_input(
        "",
        min_value=0.0,
        max_value=10000000.0,
        value=6000000.0,
        step=100000.0
    )

with st.sidebar.container():
    st.markdown(
        "**Number of Q points**<br>"
        "<span style='font-size: 12px;'>How many Q values to test between Q_min and Q_max.</span>",
        unsafe_allow_html=True,
    )
    num_Q = st.sidebar.slider(
        "",
        min_value=10,
        max_value=120,
        value=50
    )

# Functions
def sample_demand(N, mu, sigma, rng=None):
    """Sample N demand values from a truncated Normal (demand >= 0)."""
    if rng is None:
        rng = np.random.default_rng()
    D = rng.normal(mu, sigma, size=N)
    D = np.maximum(D, 0)
    return D

def simulate_for_Q(Q, mu, sigma, r_fin, c_cap, v_impact, p_unmet, alpha, N=10000, rng=None):
    """
    Run Monte Carlo simulation for a single capital allocation Q.
    Returns a dict with summary statistics.
    """
    if rng is None:
        rng = np.random.default_rng()

    D = sample_demand(N, mu, sigma, rng=rng)

    deployed = np.minimum(Q, D)
    idle = np.maximum(Q - D, 0)
    unmet = np.maximum(D - Q, 0)

    profit = r_fin * deployed - c_cap * Q
    impact = v_impact * deployed - p_unmet * unmet
    total_score = profit + alpha * impact

    return {
        "Q": Q,
        "E_profit": np.mean(profit),
        "E_impact": np.mean(impact),
        "E_total_score": np.mean(total_score),
        "E_idle": np.mean(idle),
        "E_unmet": np.mean(unmet),
        "prob_unmet": np.mean(unmet > 0)
    }
# For sensitivity analysis
def compute_optimal_Q_for_params(
    mu_val=None,
    sigma_val=None,
    alpha_val=None,
    c_cap_val=None,
    v_impact_val=None,
    p_unmet_val=None,
    Q_min_val=None,
    Q_max_val=None,
    num_Q_val=None,
    N_val=None,
):
    """
    Compute the optimal Q* (by total_score) for a given set of parameter overrides.
    Any parameter left as None falls back to the current global value from the sidebar.
    """

    # Fallbacks to current sidebar/global values
    mu_use = mu_val if mu_val is not None else mu
    sigma_use = sigma_val if sigma_val is not None else sigma
    alpha_use = alpha_val if alpha_val is not None else alpha
    c_cap_use = c_cap_val if c_cap_val is not None else c_cap
    v_impact_use = v_impact_val if v_impact_val is not None else v_impact
    p_unmet_use = p_unmet_val if p_unmet_val is not None else p_unmet

    Q_min_use = Q_min_val if Q_min_val is not None else Q_min
    Q_max_use = Q_max_val if Q_max_val is not None else Q_max
    num_Q_use = int(num_Q_val if num_Q_val is not None else num_Q)
    N_use = int(N_val if N_val is not None else N)

    Qs = np.linspace(Q_min_use, Q_max_use, num_Q_use)

    rng = np.random.default_rng(12345)  # fixed seed for comparability

    best_Q = None
    best_score = -np.inf

    for Q in Qs:
        # Sample demand for this parameter setting
        D = rng.normal(mu_use, sigma_use, size=N_use)
        D = np.maximum(D, 0)

        deployed = np.minimum(Q, D)
        idle = np.maximum(Q - D, 0)
        unmet = np.maximum(D - Q, 0)

        profit = r_fin * deployed - c_cap_use * Q
        impact = v_impact_use * deployed - p_unmet_use * unmet
        total_score = profit + alpha_use * impact

        mean_score = total_score.mean()
        if mean_score > best_score:
            best_score = mean_score
            best_Q = Q

    return best_Q

# Run sim
if Q_max <= Q_min:
    st.error("Please ensure Q_max > Q_min.")
else:
    Qs = np.linspace(Q_min, Q_max, int(num_Q))
    rng = np.random.default_rng()

    results = [
        simulate_for_Q(Q, mu, sigma, r_fin, c_cap, v_impact, p_unmet, alpha, N=N, rng=rng)
        for Q in Qs
    ]

    df = pd.DataFrame(results)

    # Summary table
    st.subheader("Simulation Summary by Allocation Level (Q)")
    st.markdown(
    """
    Each row corresponds to a different capital allocation level **Q** (in dollars). For each Q, the Monte Carlo simulation estimates:

    - **E_profit** – Expected financial return (average profit across all simulated scenarios).  
    - **E_impact** – Expected social impact score (higher means more impact created on average).  
    - **E_total_score** – Combined objective that weights profit and impact using the chosen α.  
    - **E_idle** – Expected amount of **idle capital** that remains unused (on average).  
    - **E_unmet** – Expected amount of **unmet demand**, i.e., borrowers not served.  
    - **prob_unmet** – Probability that unmet demand is greater than zero in a scenario.

    These outputs show how different allocation choices trade off financial performance, 
    social impact, idle capital, and the risk of failing to meet community demand.
    """
)
    
    st.dataframe(df.style.format({
        "Q": "{:.0f}",
        "E_profit": "{:.2f}",
        "E_impact": "{:.2f}",
        "E_total_score": "{:.2f}",
        "E_idle": "{:.2f}",
        "E_unmet": "{:.2f}",
        "prob_unmet": "{:.3f}",
    }))

    # Optimal Q
    best_row = df.loc[df["E_total_score"].idxmax()]
    
    Q_opt = best_row["Q"]
    E_profit = best_row["E_profit"]
    E_impact = best_row["E_impact"]
    E_total = best_row["E_total_score"]
    E_idle = best_row["E_idle"]
    E_unmet = best_row["E_unmet"]
    prob_unmet = best_row["prob_unmet"]
    
    st.subheader("Optimal Allocation (by Total Score)")
    
    st.markdown(
        """
        This section shows the capital allocation level Q* that yields the highest total score, which weighs both financial return and social impact. It represents the allocation that best balances profitability and mission-driven outcomes under the current model assumptions.
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Optimal Q*", f"${best_row['Q']:,.0f}")
        st.metric("Expected Profit", f"${best_row['E_profit']:,.0f}")
        st.metric("Expected Impact", f"{best_row['E_impact']:,.0f}")
        st.metric("Expected Total Score", f"{best_row['E_total_score']:,.0f}")

    with col2:
        st.metric("Expected Idle Capital", f"${best_row['E_idle']:,.0f}")
        st.metric("Expected Unmet Demand", f"${best_row['E_unmet']:,.0f}")
        st.metric("Prob(Unmet > 0)", f"{best_row['prob_unmet']:.3f}")
    
    st.caption(
        "Q* maximizes profit + α × impact. Adjust α in the sidebar to emphasize financial vs. impact outcomes."
    )
    
    # Interpretation
    with st.expander("🔍 **Interpretation of results**"):
        st.markdown(
            textwrap.dedent(
                f"""
                **Optimal Allocation (Q\*) — ${Q_opt:,.0f}**
                
                This is the capital level that maximizes the model’s total score, balancing financial 
                return with social impact. Allocating about **${Q_opt:,.0f}** achieves the best overall 
                performance under current assumptions.
    
                **Expected Profit — ${E_profit:,.2f}**  
                
                On average, this allocation yields about **${E_profit:,.0f}** in financial return after 
                accounting for the cost of capital.
    
                **Expected Impact — ${E_impact:,.2f}**  
                
                The model estimates roughly **${E_impact:,.0f}** in social impact value generated through 
                deployed lending and reduced unmet demand.
    
                **Expected Total Score — ${E_total:,.2f}**  
                
                This is the highest combined outcome across all Q values tested. It reflects the weighted 
                balance between profit and impact, using the chosen α value.
    
                **Expected Idle Capital — ${E_idle:,.0f}**  
                
                About **${E_idle:,.0f}** of capital is expected to remain unused on average. Some idle 
                capital is acceptable because higher allocations strengthen total impact and profit.
    
                **Expected Unmet Demand — ${E_unmet:,.0f}**  
                
                Unmet demand averages only **${E_unmet:,.0f}**, which is small relative to overall need. 
                This means the allocation serves nearly all borrowers in most scenarios.
    
                **Probability of Unmet Demand > 0 — {prob_unmet:.3f}**  
                
                There is only about a **{prob_unmet*100:.1f}%** chance that borrower demand will exceed 
                the allocated capital in a given period. This indicates low risk of turning away borrowers.
    
                **Summary:**  
                
                At approximately **${Q_opt:,.0f}**, the fund achieves a strong mix of financial return 
                and community impact, while maintaining low unmet demand and reasonable idle capacity. 
                This allocation level represents a well-balanced, mission-aligned strategy.
                """
            ),
            unsafe_allow_html=True,
        )

    # Plots
    st.subheader("Expected Outcomes vs. Allocation Q")

    fig1, ax1 = plt.subplots()
    ax1.plot(df["Q"], df["E_profit"], label="Expected Profit")
    ax1.plot(df["Q"], df["E_impact"], label="Expected Impact")
    ax1.plot(df["Q"], df["E_total_score"], label="Total Score")
    ax1.set_xlabel("Capital Allocation Q")
    ax1.set_ylabel("Expected Value")
    ax1.legend()
    st.pyplot(fig1)
    
    # Interpretation
    with st.expander("🔍 **Interpretation of chart**"):
        st.markdown(
            """
            This chart shows how the **expected outcomes change as the allocation level Q increases**.
    
            - At **low Q**, the fund is under-allocating capital. Expected profit is low because not much is deployed. Expected impact is also low because many borrowers go unfunded.
    
            - As **Q increases**, both expected profit and expected impact generally rise, because more capital is deployed into loans.
    
            - Beyond a certain point, **increasing Q further mostly creates idle capital**. Expected profit can flatten or decline as the cost of excess capital outweighs the additional return. Expected impact also flattens once most demand is already served.
    
            The useful region is where **both curves are relatively high** without requiring an extreme allocation. The optimal Q\* chosen by the model lies in this region where the balance between return, impact, and idle capital is most favorable.
            """
        )

    st.subheader("Profit vs. Impact Tradeoff")

    fig2, ax2 = plt.subplots()
    ax2.scatter(df["E_profit"], df["E_impact"])
    ax2.set_xlabel("Expected Profit")
    ax2.set_ylabel("Expected Impact")
    ax2.set_title("Tradeoff Curve")
    st.pyplot(fig2)

    # Interpretation
    with st.expander("🔍 **Interpretation of plot**"):
        st.markdown(
            """
            This plot compares **expected profit** (horizontal axis) with **expected impact** (vertical axis) 
            for each allocation level Q.
    
            - Each point represents one Q value, with its **x-position** showing expected profit and 
              its **y-position** showing expected impact.
            - Points toward the upper-right are the most desirable: they combine **higher profit** 
              and **higher impact**.
            - Points far to the right but low on the chart correspond to allocations that make good 
              profit but leave impact on the table (often associated with more unmet demand).
            - Points high on the impact axis but not far right may reflect allocations that are 
              very impact-friendly but less efficient financially.
    
            The optimal allocation Q* chosen by the model appears in the part of the chart where both expected profit and expected impact are relatively high, meaning it represents a strong balance between financial performance and social impact.
            """
        )
        
# ----------------- Sensitivity Analysis -----------------
st.subheader("Sensitivity Analysis")

with st.container():
    st.markdown(
        """
        This analysis shows how the **optimal allocation Q\*** changes when key parameters are 
        increased or decreased, while holding all other assumptions at their baseline levels.
        """
    )

    # Build a table with for each param
    sens_rows = []

    # Mean demand
    for_label = "Mean demand (μ)"
    mu_levels = [("Low", 2_500_000.0), ("Baseline", 3_000_000.0), ("High", 3_500_000.0)]
    row_mu = {"Parameter": for_label}
    for level_name, mu_val in mu_levels:
        Q_star = compute_optimal_Q_for_params(mu_val=mu_val)
        row_mu[level_name] = Q_star
    sens_rows.append(row_mu)

    # Standard dev
    for_label = "Demand std dev (σ)"
    sigma_levels = [("Low", 400_000.0), ("Baseline", 600_000.0), ("High", 800_000.0)]
    row_sigma = {"Parameter": for_label}
    for level_name, sigma_val in sigma_levels:
        Q_star = compute_optimal_Q_for_params(sigma_val=sigma_val)
        row_sigma[level_name] = Q_star
    sens_rows.append(row_sigma)

    # Impact weight
    for_label = "Impact weight (α)"
    alpha_levels = [("Low", 0.5), ("Baseline", 1.5), ("High", 3.0)]
    row_alpha = {"Parameter": for_label}
    for level_name, alpha_val in alpha_levels:
        Q_star = compute_optimal_Q_for_params(alpha_val=alpha_val)
        row_alpha[level_name] = Q_star
    sens_rows.append(row_alpha)

    # Cost of capital
    for_label = "Cost of capital (c_cap)"
    c_levels = [("Low", 0.02), ("Baseline", 0.03), ("High", 0.04)]
    row_c = {"Parameter": for_label}
    for level_name, c_val in c_levels:
        Q_star = compute_optimal_Q_for_params(c_cap_val=c_val)
        row_c[level_name] = Q_star
    sens_rows.append(row_c)

    # Impact value
    for_label = "Impact value per $ deployed (v_impact)"
    v_levels = [("Low", 0.05), ("Baseline", 0.10), ("High", 0.15)]
    row_v = {"Parameter": for_label}
    for level_name, v_val in v_levels:
        Q_star = compute_optimal_Q_for_params(v_impact_val=v_val)
        row_v[level_name] = Q_star
    sens_rows.append(row_v)

    # Penalty for unmet demand
    for_label = "Penalty per $ unmet demand (p_unmet)"
    p_levels = [("Low", 0.03), ("Baseline", 0.05), ("High", 0.07)]
    row_p = {"Parameter": for_label}
    for level_name, p_val in p_levels:
        Q_star = compute_optimal_Q_for_params(p_unmet_val=p_val)
        row_p[level_name] = Q_star
    sens_rows.append(row_p)

    # Convert to df
    df_sens = pd.DataFrame(sens_rows)

    # Format as $
    df_sens_display = df_sens.copy()
    for col in ["Low", "Baseline", "High"]:
        df_sens_display[col] = df_sens_display[col].apply(
            lambda x: f"${x:,.0f}" if pd.notnull(x) else ""
        )

    st.markdown("**Optimal Q\\* under Low / Baseline (default) / High assumptions:**")
    st.dataframe(df_sens_display, use_container_width=True)

with st.expander("🔍 **Interpretation of table**"):
    st.markdown(
        """
        This section summarizes how the **optimal capital allocation Q\*** changes when key model 
        parameters move up or down, holding the others fixed.

        - **Mean demand (μ)**  
          When expected borrower demand increases (from 2.5M to 3.5M), the model recommends a 
          **higher Q\*** (from about 3.18M up to 4.29M). This is intuitive: more demand justifies 
          allocating more capital.

        - **Demand volatility (σ)**  
          As demand becomes more volatile, Q\* shifts but not dramatically. In these runs, higher σ 
          slightly pulls Q\* down compared with the lower-volatility case, reflecting some caution 
          about over-allocating when demand is less predictable.

        - **Impact weight (α)**  
          Increasing α from a low to a baseline value raises Q\*, meaning that placing more weight on 
          social impact leads the model to allocate more capital. However, in this calibration, 
          moving from the baseline to an even higher α does **not** change Q\*, suggesting that the 
          optimal allocation is already in a region where the total score is fairly flat.

        - **Cost of capital (c_cap)**  
          When the cost of capital increases from 2% to 4%, the optimal Q\* decreases slightly. This 
          reflects the fact that over-allocating capital is more expensive, so the model becomes more 
          conservative.

        - **Impact value (v_impact)** and **penalty for unmet demand (p_unmet)**  
          In theory, increasing either parameter should push Q\* upward, since deploying capital and 
          avoiding unmet demand become more valuable. In the current parameter ranges, Q\* changes 
          very little across Low / Baseline / High levels, indicating that the model is relatively 
          **insensitive** to these parameters under the chosen settings.

        Overall, the sensitivity results are **intuitive and stable**: Q\* clearly responds to large 
        changes in demand and cost of capital, while being less sensitive to some of the impact 
        parameters within the tested ranges. This suggests that the recommended allocation is robust 
        to moderate changes in assumptions.
        """
    )

