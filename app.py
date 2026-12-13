
import streamlit as st
import os
from study_workflow import StudyPackWorkflow


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Study Pack Generator",
    page_icon="📚",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #2563eb;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.stage-card {
    padding: 15px;
    border-radius: 10px;
    background-color: #f1f5f9;
    margin-bottom: 10px;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "study_pack" not in st.session_state:
    st.session_state.study_pack = None

if "stage_results" not in st.session_state:
    st.session_state.stage_results = {}

if "workflow_status" not in st.session_state:
    st.session_state.workflow_status = {}


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">📚 AI Study Pack Generator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Generate personalized learning materials through a '
    'multi-stage AI workflow powered by Groq.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Configuration")

    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Enter your Groq API key."
    )

    st.markdown(
        "[Get your Groq API key](https://console.groq.com/keys)"
    )

    st.divider()

    st.subheader("AI Workflow")

    workflow_stages = [
        "1. Planning",
        "2. Content Generation",
        "3. Assessment",
        "4. Review",
        "5. Refinement"
    ]

    for stage in workflow_stages:
        st.write(f"🔹 {stage}")

    st.divider()

    st.caption("Model: Llama 3.3 70B Versatile")
    st.caption("Framework: Streamlit")
    st.caption("AI Provider: Groq")


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

st.header("🎯 Create Your Personalized Study Pack")

with st.form("study_pack_form"):

    col1, col2 = st.columns(2)

    with col1:

        subject = st.text_input(
            "Subject Name",
            placeholder="e.g. Mechanical Engineering"
        )

        topic = st.text_input(
            "Topic / Skill to Learn",
            placeholder="e.g. Thermodynamics"
        )

        level = st.selectbox(
            "Current Knowledge Level",
            [
                "Beginner",
                "Intermediate",
                "Advanced",
                "Expert"
            ]
        )

    with col2:

        duration = st.selectbox(
            "Completion Duration",
            [
                "1 Week",
                "2 Weeks",
                "1 Month",
                "2 Months",
                "3 Months",
                "6 Months",
                "Custom"
            ]
        )

        hours = st.number_input(
            "Study Hours Per Week",
            min_value=1,
            max_value=80,
            value=10
        )

        custom_duration = ""

        if duration == "Custom":
            custom_duration = st.text_input(
                "Enter Custom Duration",
                placeholder="e.g. 45 days"
            )

    objectives = st.text_area(
        "Learning Objectives",
        placeholder=(
            "What do you want to learn or achieve?\n"
            "Example:\n"
            "- Understand fundamental concepts\n"
            "- Solve numerical problems\n"
            "- Prepare for examinations"
        ),
        height=130
    )

    syllabus = st.text_area(
        "Syllabus / Reference Material (Optional)",
        placeholder=(
            "Paste your syllabus, course outline, "
            "important topics or reference material here."
        ),
        height=160
    )

    submitted = st.form_submit_button(
        "🚀 Generate My Study Pack",
        use_container_width=True
    )


# --------------------------------------------------
# WORKFLOW EXECUTION
# --------------------------------------------------

if submitted:

    if not api_key:
        st.error("Please enter your Groq API key.")

    elif not subject.strip() or not topic.strip():
        st.error("Please enter both subject and topic.")

    elif not objectives.strip():
        st.error("Please provide your learning objectives.")

    elif duration == "Custom" and not custom_duration.strip():
        st.error("Please enter your custom completion duration.")

    else:

        final_duration = (
            custom_duration.strip()
            if duration == "Custom"
            else duration
        )

        user_data = {
            "subject": subject.strip(),
            "topic": topic.strip(),
            "level": level,
            "duration": final_duration,
            "hours": hours,
            "objectives": objectives.strip(),
            "syllabus": syllabus.strip()
        }

        st.session_state.study_pack = None
        st.session_state.stage_results = {}
        st.session_state.workflow_status = {}

        st.header("🤖 AI Workflow Execution")

        progress_bar = st.progress(0)

        status_text = st.empty()

        stage_area = st.container()

        stage_names = [
            "Planning",
            "Content Generation",
            "Assessment",
            "Review",
            "Refinement"
        ]

        status_icons = {
            "running": "⏳",
            "completed": "✅",
            "failed": "❌"
        }

        def update_progress(index, stage_name, status):

            st.session_state.workflow_status[stage_name] = status

            if status == "completed":
                progress_bar.progress(
                    min(index / 5, 1.0)
                )

            elif status == "running":
                progress_bar.progress(
                    min(index / 5, 0.95)
                )

            status_text.write(
                f"{status_icons[status]} "
                f"Stage: {stage_name} — {status.title()}"
            )

        try:

            workflow = StudyPackWorkflow(
                api_key=api_key
            )

            with st.spinner(
                "AI agents are working on your study pack..."
            ):

                output = workflow.generate_study_pack(
                    user_data,
                    progress_callback=update_progress
                )

            st.session_state.study_pack = (
                output["final_study_pack"]
            )

            st.session_state.stage_results = (
                output["stage_results"]
            )

            progress_bar.progress(1.0)

            status_text.success(
                "All five AI workflow stages completed successfully!"
            )

            st.balloons()

        except Exception as e:

            st.error(
                f"Study pack generation failed: {str(e)}"
            )

            st.info(
                "Please check your API key, Groq API quota, "
                "internet connection and try again."
            )


# --------------------------------------------------
# WORKFLOW STATUS DISPLAY
# --------------------------------------------------

if st.session_state.workflow_status:

    st.divider()
    st.subheader("Workflow Execution Status")

    columns = st.columns(5)

    for index, stage in enumerate([
        "Planning",
        "Content Generation",
        "Assessment",
        "Review",
        "Refinement"
    ]):

        status = st.session_state.workflow_status.get(
            stage,
            "pending"
        )

        with columns[index]:

            if status == "completed":
                st.success(stage)

            elif status == "failed":
                st.error(stage)

            elif status == "running":
                st.info(stage)

            else:
                st.write(f"⚪ {stage}")


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

if st.session_state.stage_results:

    st.divider()

    st.header("📊 AI Workflow Results")

    results = st.session_state.stage_results

    tabs = st.tabs([
        "📋 Learning Plan",
        "📖 Study Content",
        "📝 Assessment",
        "🔍 Quality Review",
        "✨ Final Study Pack"
    ])

    tab_mapping = [
        ("Planning", 0),
        ("Content Generation", 1),
        ("Assessment", 2),
        ("Review", 3),
        ("Refinement", 4)
    ]

    for stage, tab_index in tab_mapping:

        with tabs[tab_index]:

            if stage in results:

                st.markdown(results[stage])

            else:

                st.info(
                    "This stage has not completed successfully."
                )


# --------------------------------------------------
# DOWNLOAD FINAL STUDY PACK
# --------------------------------------------------

if st.session_state.study_pack:

    st.divider()

    st.header("⬇️ Download Your Study Pack")

    st.download_button(
        label="📥 Download Study Pack (Markdown)",
        data=st.session_state.study_pack,
        file_name="personalized_study_pack.md",
        mime="text/markdown",
        use_container_width=True
    )

    st.success(
        "Your personalized study pack is ready!"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#64748b;">
        AI Study Pack Generator |
        Powered by Groq + Llama 3.3 70B |
        Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
