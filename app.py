import streamlit as st
import pandas as pd
import numpy as np
import pickle
import time
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="PersonaAI | Personality Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS FOR ANIMATIONS & STYLING ---
st.markdown("""
<style>
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseGlow {
        0% { box-shadow: 0 0 15px rgba(99, 102, 241, 0.4), 0 0 30px rgba(236, 72, 153, 0.2); }
        50% { box-shadow: 0 0 28px rgba(99, 102, 241, 0.8), 0 0 50px rgba(236, 72, 153, 0.5); }
        100% { box-shadow: 0 0 15px rgba(99, 102, 241, 0.4), 0 0 30px rgba(236, 72, 153, 0.2); }
    }
    @keyframes badgePop {
        0% { transform: scale(0.8); opacity: 0; }
        70% { transform: scale(1.06); opacity: 1; }
        100% { transform: scale(1); opacity: 1; }
    }
    .main-header {
        animation: fadeSlideUp 0.7s ease-out;
        background: linear-gradient(90deg, #6366f1, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0px;
    }
    .sub-header {
        animation: fadeSlideUp 0.9s ease-out;
        color: #64748b;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    /* Stepper Bar */
    .stepper-container {
        display: flex;
        justify-content: space-between;
        margin-bottom: 1.5rem;
        gap: 10px;
    }
    .step-pill {
        flex: 1;
        text-align: center;
        padding: 10px 12px;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.3s ease;
    }
    .step-active {
        background: linear-gradient(90deg, #6366f1, #ec4899);
        color: white;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
    }
    .step-done {
        background: rgba(99, 102, 241, 0.15);
        color: #6366f1;
        border: 1px solid rgba(99, 102, 241, 0.4);
    }
    .step-upcoming {
        background: rgba(148, 163, 184, 0.12);
        color: #94a3b8;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    /* Result Card Styling */
    .result-card {
        animation: fadeSlideUp 0.6s ease-out, pulseGlow 3s infinite ease-in-out;
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #4f46e5;
        border-radius: 18px;
        padding: 30px;
        text-align: center;
    }
    .prediction-badge {
        display: inline-block;
        animation: badgePop 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        background: linear-gradient(90deg, #6366f1, #ec4899);
        color: white;
        padding: 12px 32px;
        border-radius: 50px;
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: 1px;
        margin: 15px 0;
    }
    /* Primary Button Styling */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #6366f1, #ec4899);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.8rem;
        font-size: 1.05rem;
        font-weight: 600;
        transition: all 0.25s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(236, 72, 153, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL BUNDLE ---
@st.cache_resource
def load_bundle():
    with open('personality_model.pkl', 'rb') as file:
        return pickle.load(file)

try:
    bundle = load_bundle()
    model = bundle['model']
    scaler = bundle['scaler']
    encoder = bundle['encoder']
    expected_features = bundle['features']
except FileNotFoundError:
    st.error("⚠️ `personality_model.pkl` not found! Make sure it is in the same folder as `app.py`.")
    st.stop()

# --- SIDEBAR SETTINGS ---
with st.sidebar:
    st.header("⚙️ Scale Configuration")
    st.info("Match this slider scale to the min/max range of your training dataset.")
    min_val = int(st.number_input("Minimum Trait Score", value=1))
    max_val = int(st.number_input("Maximum Trait Score", value=10))
    default_val = int((min_val + max_val) // 2)

    st.divider()
    st.markdown("### 📊 Model Specs")
    st.caption("**Algorithm:** Logistic Regression")
    st.caption(f"**Active Features:** {len(expected_features)}")
    st.caption(f"**Classes:** {', '.join(map(str, encoder.classes_))}")

# --- FEATURE GROUPS (ALL 26 ACTIVE COLUMNS) ---
feature_groups = [
    ("🗣️ Social & Interpersonal", [
        ('social_energy', 'Social Energy', 'How energized you feel after spending time with others'),
        ('alone_time_preference', 'Alone Time Preference', 'How much you enjoy or need solitude to recharge'),
        ('talkativeness', 'Talkativeness', 'Frequency and ease of starting or carrying conversations'),
        ('group_comfort', 'Group Comfort', 'Ease of interacting in large groups or crowds'),
        ('party_liking', 'Party Liking', 'Enjoyment of lively social gatherings and parties'),
        ('listening_skill', 'Listening Skill', 'Attentiveness and patience when others speak'),
        ('empathy', 'Empathy', 'Ability to understand and share others’ feelings'),
        ('friendliness', 'Friendliness', 'Warmth and openness toward new people')
    ]),
    ("🧭 Work Style & Structure", [
        ('organization', 'Organization', 'Preference for neatness, structure, and order'),
        ('leadership', 'Leadership', 'Tendency to take charge and guide teams'),
        ('public_speaking_comfort', 'Public Speaking Comfort', 'Confidence speaking in front of an audience'),
        ('routine_preference', 'Routine Preference', 'Comfort with predictable daily schedules'),
        ('planning', 'Planning', 'Tendency to map things out ahead of time'),
        ('work_style_collaborative', 'Collaborative Work Style', 'Preference for teamwork over solo execution'),
        ('decision_speed', 'Decision Speed', 'How quickly you make choices under normal conditions')
    ]),
    ("⚡ Exploration & Mindset", [
        ('deep_reflection', 'Deep Reflection', 'Time spent thinking deeply about abstract ideas'),
        ('risk_taking', 'Risk Taking', 'Willingness to take bold chances despite uncertainty'),
        ('curiosity', 'Curiosity', 'Drive to explore new concepts, topics, and questions'),
        ('excitement_seeking', 'Excitement Seeking', 'Craving for high-energy thrills and stimulation'),
        ('spontaneity', 'Spontaneity', 'Acting on impulse without rigid prior planning'),
        ('adventurousness', 'Adventurousness', 'Openness to unfamiliar experiences and challenges')
    ]),
    ("🎮 Lifestyle & Interests", [
        ('reading_habit', 'Reading Habit', 'Regular engagement with books, articles, or long-form text'),
        ('sports_interest', 'Sports Interest', 'Enthusiasm for playing or following athletics'),
        ('online_social_usage', 'Online Social Usage', 'Activity level on social media and digital communities'),
        ('travel_desire', 'Travel Desire', 'Motivation to visit new places and cultures'),
        ('gadget_usage', 'Gadget Usage', 'Daily reliance on and interest in tech devices')
    ])
]

# --- INITIALIZE SESSION STATE ---
if 'step' not in st.session_state:
    st.session_state.step = 0
if 'analyzed' not in st.session_state:
    st.session_state.analyzed = False
if 'answers' not in st.session_state:
    st.session_state.answers = {
        col: default_val for _, traits in feature_groups for col, _, _ in traits
    }

# --- HEADER ---
st.markdown('<h1 class="main-header">🧠 PersonaAI Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Complete all 4 behavioral dimensions step-by-step to decode your personality profile.</p>', unsafe_allow_html=True)

# --- VISUAL STEPPER ---
stepper_html = '<div class="stepper-container">'
for idx, (group_name, _) in enumerate(feature_groups):
    if idx < st.session_state.step or st.session_state.analyzed:
        css_class = "step-pill step-done"
        prefix = "✓ "
    elif idx == st.session_state.step:
        css_class = "step-pill step-active"
        prefix = f"Step {idx+1}: "
    else:
        css_class = "step-pill step-upcoming"
        prefix = f"Step {idx+1}: "
    stepper_html += f'<div class="{css_class}">{prefix}{group_name}</div>'
stepper_html += '</div>'
st.markdown(stepper_html, unsafe_allow_html=True)

# --- CURRENT STEP SLIDERS ---
if not st.session_state.analyzed:
    current_group_name, current_traits = feature_groups[st.session_state.step]
    st.subheader(f"{current_group_name}")

    cols = st.columns(2)
    for idx, (col_key, label, help_text) in enumerate(current_traits):
        with cols[idx % 2]:
            # Clamp saved value if user changed sidebar min/max
            saved_val = max(min_val, min(max_val, st.session_state.answers.get(col_key, default_val)))
            st.session_state.answers[col_key] = st.slider(
                label=label,
                min_value=min_val,
                max_value=max_val,
                value=saved_val,
                help=help_text,
                key=f"slider_{col_key}"
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # --- NAVIGATION BUTTONS (PREVIOUS / NEXT / ANALYZE) ---
    nav_col1, nav_col2, nav_col3 = st.columns([1, 2, 1])

    with nav_col1:
        if st.session_state.step > 0:
            if st.button("← Previous", use_container_width=True):
                st.session_state.step -= 1
                st.rerun()

    with nav_col3:
        if st.session_state.step < len(feature_groups) - 1:
            if st.button("Next →", type="primary", use_container_width=True):
                st.session_state.step += 1
                st.rerun()
        else:
            if st.button("✨ Analyze & Predict", type="primary", use_container_width=True):
                st.session_state.analyzed = True
                st.rerun()

# --- PREDICTION & GLOWING REVEAL ---
else:
    # Animated neural scan sequence
    scan_placeholder = st.empty()
    steps_text = [
        "⚡ Standardizing 26 behavioral vectors...",
        "🧠 Running Logistic Regression inference...",
        "🎯 Decoding personality probabilities..."
    ]
    progress_bar = st.progress(0)
    for i, msg in enumerate(steps_text):
        scan_placeholder.markdown(f"#### {msg}")
        for pct in range(i * 33, (i + 1) * 33 + 1):
            time.sleep(0.01)
            progress_bar.progress(min(pct, 100))
    scan_placeholder.empty()
    progress_bar.empty()

    # 1. Build DataFrame and enforce exact training column order
    input_df = pd.DataFrame([st.session_state.answers])[expected_features]

    # 2. Scale features
    scaled_features = scaler.transform(input_df)

    # 3. Predict class & probabilities
    pred_numeric = model.predict(scaled_features)
    pred_label = encoder.inverse_transform(pred_numeric)[0]
    probabilities = model.predict_proba(scaled_features)[0]

    # --- DISPLAY RESULTS ---
    res_col1, res_col2 = st.columns([1.1, 1])

    with res_col1:
        st.markdown(f"""
        <div class="result-card">
            <p style="color: #94a3b8; font-size: 0.95rem; letter-spacing: 2px; margin-bottom: 5px;">
                DECODED PERSONALITY PROFILE
            </p>
            <div class="prediction-badge">{pred_label}</div>
            <p style="color: #cbd5e1; font-size: 1rem; margin-top: 10px;">
                Model Confidence: <strong>{np.max(probabilities)*100:.1f}%</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 🎯 Class Probability Breakdown")
        prob_df = pd.DataFrame({
            'Personality Type': encoder.classes_,
            'Probability (%)': probabilities * 100
        }).sort_values(by='Probability (%)', ascending=False)

        for _, row in prob_df.iterrows():
            st.write(f"**{row['Personality Type']}** — {row['Probability (%)']:.1f}%")
            st.progress(float(row['Probability (%)'] / 100))

    with res_col2:
        categories = [name.split(" ", 1)[1] for name, _ in feature_groups]
        avg_scores = [
            np.mean([st.session_state.answers[t[0]] for t in traits])
            for _, traits in feature_groups
        ]
        categories_closed = categories + [categories[0]]
        scores_closed = avg_scores + [avg_scores[0]]

        fig = go.Figure(
            data=[
                go.Scatterpolar(
                    r=scores_closed,
                    theta=categories_closed,
                    fill='toself',
                    fillcolor='rgba(99, 102, 241, 0.35)',
                    line=dict(color='#ec4899', width=3),
                    name='Your Profile'
                )
            ],
            layout=go.Layout(
                polar=dict(
                    bgcolor='rgba(15, 23, 42, 0.7)',
                    radialaxis=dict(visible=True, range=[min_val, max_val], gridcolor='#334155'),
                    angularaxis=dict(gridcolor='#334155')
                ),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e2e8f0'),
                title=dict(text="🕸️ Behavioral Dimension Radar", x=0.22),
                showlegend=False,
                margin=dict(l=40, r=40, t=50, b=30),
                height=380
            )
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    reset_col1, reset_col2, reset_col3 = st.columns([1, 1, 1])
    with reset_col2:
        if st.button("🔄 Retake Assessment", type="primary", use_container_width=True):
            st.session_state.step = 0
            st.session_state.analyzed = False
            st.rerun()