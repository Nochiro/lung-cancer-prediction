import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import numpy as np
import time
import altair as alt

DATASET_PATH = 'survey lung cancer.csv'

@st.cache_data
def load_data(path=DATASET_PATH):
    df = pd.read_csv(path)
    return df

@st.cache_data
def preprocess(df):
    le_gender = LabelEncoder()
    df['GENDER'] = le_gender.fit_transform(df['GENDER'])

    le_target = LabelEncoder()
    df['LUNG_CANCER'] = le_target.fit_transform(df['LUNG_CANCER'])

    symptom_cols = df.columns.drop(['GENDER', 'AGE', 'LUNG_CANCER'])
    df[symptom_cols] = df[symptom_cols].replace({1: 0, 2: 1})

    return df, {'le_gender': le_gender, 'le_target': le_target, 'symptom_cols': symptom_cols.tolist()}

@st.cache_resource
def train(df):
    X = df.drop(columns=['LUNG_CANCER'])
    y = df['LUNG_CANCER']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    return model, acc, X.columns

def main():
    st.set_page_config(page_title="Lung Cancer Predictor", layout='centered')
    st.title("Lung Cancer Prediction")
    st.write("Provide patient information and get a model prediction with confidence.")

    df = load_data()
    df_proc, fmap = preprocess(df.copy())
    model, accuracy, feature_names = train(df_proc)

    st.sidebar.header("Patient input")

    # Example presets to quickly populate inputs
    examples = {
        'Custom (empty)': None,
        'Typical Healthy (young, no symptoms)': {'GENDER': 'F', 'AGE': 30, 'symptoms': {s: 'NO' for s in fmap['symptom_cols']}},
        'Smoker with symptoms (higher risk)': {'GENDER': 'M', 'AGE': 65, 'symptoms': {s: ('YES' if s in ['SMOKING','COUGHING','SHORTNESS OF BREATH'] else 'NO') for s in fmap['symptom_cols']}},
        'Elderly symptomatic': {'GENDER': 'M', 'AGE': 72, 'symptoms': {s: 'YES' for s in fmap['symptom_cols']}}
    }

    choice = st.sidebar.selectbox("Load example patient", options=list(examples.keys()))
    if 'gender' not in st.session_state:
        st.session_state['gender'] = 'M'
    if 'age' not in st.session_state:
        st.session_state['age'] = 50
    # Ensure each symptom has a session state default
    for s in fmap['symptom_cols']:
        if s not in st.session_state:
            st.session_state[s] = 'NO'

    if st.sidebar.button("Apply example") and examples.get(choice):
        ex = examples[choice]
        st.session_state['gender'] = ex['GENDER']
        st.session_state['age'] = ex['AGE']
        for s, val in ex['symptoms'].items():
            st.session_state[s] = val

    gender = st.sidebar.selectbox("GENDER", options=['M', 'F'], key='gender')
    age = st.sidebar.number_input("AGE", min_value=1, max_value=120, value=st.session_state['age'], key='age')

    st.sidebar.markdown("---")
    st.sidebar.write("Symptoms (select YES if present)")
    symptom_vals = {}
    for s in fmap['symptom_cols']:
        # use session_state value as default via key
        val = st.sidebar.selectbox(s, options=['NO', 'YES'], index=0 if st.session_state.get(s, 'NO') == 'NO' else 1, key=s)
        symptom_vals[s] = 1 if val == 'YES' else 0

    if st.sidebar.button("Predict"):
        # show an animated spinner and a progress bar to make the UI feel responsive
        with st.spinner('Analyzing patient data...'):
            p = st.progress(0)
            for pct in [10, 30, 60, 90, 100]:
                time.sleep(0.04)
                p.progress(pct)

            user = {'GENDER': 1 if gender == 'M' else 0, 'AGE': age}
            user.update(symptom_vals)
            user_df = pd.DataFrame([user], columns=feature_names)

            pred_encoded = model.predict(user_df)[0]
            proba = model.predict_proba(user_df)[0]
            pred_label = fmap['le_target'].inverse_transform([pred_encoded])[0]

            confidence = proba[1] if pred_label == 'YES' else proba[0]

        st.subheader("Prediction Result")
        st.write(f"Prediction: **{pred_label}**")

        # animated probability bar using Altair
        prob_df = pd.DataFrame({'label': ['Confidence'], 'prob': [confidence]})
        chart = alt.Chart(prob_df).mark_bar(size=40).encode(
            x=alt.X('prob:Q', scale=alt.Scale(domain=[0,1]), title='Probability'),
            y=alt.Y('label:N', axis=None),
            color=alt.condition(alt.datum.prob > 0.6, alt.value('#de2d26'), alt.value('#3182bd'))
        ).properties(width=500, height=60)
        st.altair_chart(chart, use_container_width=False)

        st.write(f"Confidence: **{confidence:.2%}**")
        st.write(f"Model test accuracy: **{accuracy:.2%}** (on held-out test set)")

        # celebrate or warn depending on confidence
        if pred_label == 'YES' and confidence > 0.75:
            st.success("The model is quite confident. Consider clinical follow-up.")
            st.balloons()
        elif pred_label == 'YES' and confidence > 0.6:
            st.info("Moderate confidence: consider further tests.")
        elif confidence <= 0.6:
            st.warning("Low confidence: model unsure, interpret cautiously.")

        # Feature importances (interactive)
        fi = model.feature_importances_
        fi_df = pd.DataFrame({'feature': feature_names, 'importance': fi}).sort_values('importance', ascending=False).head(10)
        st.subheader('Top feature importances')
        bar = alt.Chart(fi_df).mark_bar().encode(
            x=alt.X('importance:Q', title='Importance'),
            y=alt.Y('feature:N', sort='-x', title='Feature'),
            tooltip=['feature', 'importance']
        ).properties(width=600, height=300)
        st.altair_chart(bar, use_container_width=False)

    # dataset preview removed to keep the UI focused and privacy-friendly

if __name__ == '__main__':
    main()
