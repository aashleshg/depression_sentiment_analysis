
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "depression_distilbert"

st.set_page_config(
    page_title="Depression-Related Text Analysis",
    page_icon="🧠",
    layout="centered"
)

# -------------------- Styling --------------------

st.markdown("""
<style>
    .block-container {
        max-width: 850px;
        padding-top: 3rem;
        padding-bottom: 2rem;
    }

    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #888888;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .result-label {
        font-size: 1.1rem;
        font-weight: 600;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 15px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.15);
    }

    div.stButton > button {
        border-radius: 10px;
        height: 3rem;
        font-weight: 600;
    }

    div[data-testid="stTextArea"] textarea {
        border-radius: 12px;
    }

    .disclaimer {
        color: #888888;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# -------------------- Model --------------------

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device


tokenizer, model, device = load_model()


# -------------------- Header --------------------

st.markdown(
    '<div class="main-title">🧠 Depression-Related Text Analysis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An experimental machine learning project exploring '
    'patterns in text through classification.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# -------------------- Input --------------------

st.markdown("### Text Analysis")

st.write("Enter a text sample for the model to analyse.")

with st.container(border=True):

    text_input = st.text_area(
        "Your text",
        height=220,
        placeholder="Type or paste text here...",
        label_visibility="collapsed"
    )

    st.caption(f"Characters entered: {len(text_input)}")

    analyse_button = st.button(
        "Analyse Text",
        type="primary",
        use_container_width=True
    )


# -------------------- Prediction --------------------

if analyse_button:

    if not text_input.strip():
        st.warning("Please enter some text before analysing.")

    else:

        with st.spinner("Analysing text..."):

            inputs = tokenizer(
                text_input,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=256
            )

            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=1)

            predicted_class = probabilities.argmax(dim=1).item()

            class_0_prob = probabilities[0][0].item()
            class_1_prob = probabilities[0][1].item()

            confidence = probabilities[0][predicted_class].item()


        # -------------------- Results --------------------

        st.divider()

        st.markdown("### Analysis Results")

        with st.container(border=True):

            if predicted_class == 1:

                st.markdown(
                    '<div class="result-label">'
                    'Category 1 · Depression-associated'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.info(
                    "The model classified this text into "
                    "the depression-associated dataset category."
                )

            else:

                st.markdown(
                    '<div class="result-label">'
                    'Category 0 · Non-depression-associated'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.info(
                    "The model classified this text into "
                    "the non-depression-associated dataset category."
                )

            st.metric(
                "Model confidence in predicted class",
                f"{confidence:.2%}"
            )


        # -------------------- Probabilities --------------------

        st.markdown("### Class Probabilities")

        with st.container(border=True):

            st.write("**Category 0 · Non-depression-associated**")
            st.progress(class_0_prob)
            st.caption(f"{class_0_prob:.2%}")

            st.write("**Category 1 · Depression-associated**")
            st.progress(class_1_prob)
            st.caption(f"{class_1_prob:.2%}")


# -------------------- Disclaimer --------------------

st.divider()

st.markdown(
    """
    <div class="disclaimer">
    <b>Disclaimer:</b> This application is an experimental text classifier
    developed for academic purposes. It predicts dataset categories based
    on patterns learned during training. It is not a diagnostic tool and
    cannot determine a person's mental health. Model confidence does not
    represent clinical certainty.
    </div>
    """,
    unsafe_allow_html=True
)
