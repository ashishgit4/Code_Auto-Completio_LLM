"""Streamlit interface for the local LLM code completion project."""

import streamlit as st

from completion import CODE_LANGUAGES, LANGUAGE_OPTIONS, MODEL_NAME, generate_completion


st.set_page_config(page_title="Code Auto-Completion", page_icon="💻", layout="centered")
st.title("Code Auto-Completion")
st.caption(f"Generate code suggestions locally with {MODEL_NAME}.")

language = st.selectbox("Programming language", LANGUAGE_OPTIONS)
request = st.text_area(
    "What should the code do?",
    placeholder="For example: Write a function that checks whether a number is prime.",
    height=100,
)
code_context = st.text_area(
    "Incomplete code or surrounding context",
    placeholder="Paste an unfinished function or nearby code here (optional).",
    height=220,
)
max_new_tokens = st.slider(
    "Maximum generated tokens",
    min_value=32,
    max_value=512,
    value=256,
    step=32,
)

if st.button("Generate completion", type="primary", use_container_width=True):
    if not request.strip() and not code_context.strip():
        st.warning("Describe the code you need or provide incomplete code.")
    else:
        try:
            with st.spinner("Loading the model or generating a suggestion..."):
                st.session_state.completion = generate_completion(
                    request=request,
                    code_context=code_context,
                    language=language,
                    max_new_tokens=max_new_tokens,
                )
                st.session_state.completion_language = CODE_LANGUAGES[language]
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not generate a completion: {error}")
            st.info(
                "Check that the project dependencies are installed and that the first "
                "model download can reach Hugging Face."
            )

if st.session_state.get("completion"):
    st.subheader("Suggested code")
    st.code(
        st.session_state.completion,
        language=st.session_state.completion_language,
    )
    st.download_button(
        "Download suggestion",
        data=st.session_state.completion,
        file_name="code_suggestion.txt",
        mime="text/plain",
    )

st.caption(
    "Review and test generated code before using it. The model may produce incorrect "
    "or insecure suggestions."
)
