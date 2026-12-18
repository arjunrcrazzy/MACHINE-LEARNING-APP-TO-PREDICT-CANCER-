import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go

@st.cache_data
def get_clean_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
    columns = [
        'id', 'diagnosis'
    ] + [
        f"{m}_{s}"
        for s in ['mean', 'se', 'worst']
        for m in [
            'radius', 'texture', 'perimeter', 'area',
            'smoothness', 'compactness', 'concavity',
            'concave_points', 'symmetry', 'fractal_dimension'
        ]
    ]
    data = pd.read_csv(url, header=None, names=columns)
    data = data.drop(['id'], axis=1)
    data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})
    return data

def add_sidebar():
    st.sidebar.header("Cell Nuclei Measurements")
    data = get_clean_data()
    slider_labels = [
        ("Radius (mean)", "radius_mean"),
        ("Texture (mean)", "texture_mean"),
        ("Perimeter (mean)", "perimeter_mean"),
        ("Area (mean)", "area_mean"),
        ("Smoothness (mean)", "smoothness_mean"),
        ("Compactness (mean)", "compactness_mean"),
        ("Concavity (mean)", "concavity_mean"),
        ("Concave points (mean)", "concave_points_mean"),
        ("Symmetry (mean)", "symmetry_mean"),
        ("Fractal dimension (mean)", "fractal_dimension_mean"),
        ("Radius (se)", "radius_se"),
        ("Texture (se)", "texture_se"),
        ("Perimeter (se)", "perimeter_se"),
        ("Area (se)", "area_se"),
        ("Smoothness (se)", "smoothness_se"),
        ("Compactness (se)", "compactness_se"),
        ("Concavity (se)", "concavity_se"),
        ("Concave points (se)", "concave_points_se"),
        ("Symmetry (se)", "symmetry_se"),
        ("Fractal dimension (se)", "fractal_dimension_se"),
        ("Radius (worst)", "radius_worst"),
        ("Texture (worst)", "texture_worst"),
        ("Perimeter (worst)", "perimeter_worst"),
        ("Area (worst)", "area_worst"),
        ("Smoothness (worst)", "smoothness_worst"),
        ("Compactness (worst)", "compactness_worst"),
        ("Concavity (worst)", "concavity_worst"),
        ("Concave points (worst)", "concave_points_worst"),
        ("Symmetry (worst)", "symmetry_worst"),
        ("Fractal dimension (worst)", "fractal_dimension_worst"),
    ]
    input_dict = {}
    for label, key in slider_labels:
        input_dict[key] = st.sidebar.slider(
            label,
            min_value=float(data[key].min()),
            max_value=float(data[key].max()),
            value=float(data[key].mean())
        )
    return input_dict

def get_radar_chart(input_data, data):
    categories = [
        'Radius', 'Texture', 'Perimeter', 'Area', 'Smoothness',
        'Compactness', 'Concavity', 'Concave Points',
        'Symmetry', 'Fractal Dimension'
    ]

    def scaled(key):
        return (input_data[key] - data[key].min()) / (data[key].max() - data[key].min())

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=[scaled(k) for k in ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean', 'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean']],
        theta=categories,
        fill='toself',
        name='Mean'
    ))

    fig.add_trace(go.Scatterpolar(
        r=[scaled(k) for k in ['radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se', 'compactness_se', 'concavity_se', 'concave_points_se', 'symmetry_se', 'fractal_dimension_se']],
        theta=categories,
        fill='toself',
        name='Standard Error'
    ))

    fig.add_trace(go.Scatterpolar(
        r=[scaled(k) for k in ['radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst', 'compactness_worst', 'concavity_worst', 'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst']],
        theta=categories,
        fill='toself',
        name='Worst'
    ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        title="Cell Nuclei Measurements"
    )
    return fig

def add_predictions(input_data):
    model = pickle.load(open("model/model.pkl", "rb"))
    scaler = pickle.load(open("model/scaler.pkl", "rb"))

    input_array = np.array(list(input_data.values())).reshape(1, -1)
    input_array_scaled = scaler.transform(input_array)

    prediction = model.predict(input_array_scaled)
    prediction_proba = model.predict_proba(input_array_scaled)

    st.subheader("Cell Cluster Prediction")
    st.write("The cell cluster is:")

    if prediction[0] == 1:
        st.write("<span class='diagnosis malignant'>Malignant</span>", unsafe_allow_html=True)
    else:
        st.write("<span class='diagnosis benign'>Benign</span>", unsafe_allow_html=True)

    st.write(f"Probability of being benign: {prediction_proba[0][0]:.2f}")
    st.write(f"Probability of being malignant: {prediction_proba[0][1]:.2f}")
    st.write("This app can assist medical professionals in making a diagnosis, but should not be used as a substitute for a professional diagnosis.")

def main():
    st.set_page_config(
        page_title="Breast Cancer Prediction App",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Benign / Malignant colour style
    st.markdown("""
        <style>
        .diagnosis { padding: 8px 16px; border-radius: 8px; font-weight: bold; font-size: 20px; }
        .benign { background-color: #d4edda; color: #155724; }
        .malignant { background-color: #f8d7da; color: #721c24; }
        </style>
    """, unsafe_allow_html=True)

    st.title("Machine Learning App To Predict Cancer 🩺")
    st.write("This application uses cell nuclei measurements from the Wisconsin Breast Cancer dataset.")

    data = get_clean_data()
    input_data = add_sidebar()

    col1, col2 = st.columns([4, 1])

    with col1:
        st.subheader("Cell Nuclei Radar Chart")
        radar_chart = get_radar_chart(input_data, data)
        st.plotly_chart(radar_chart, width="stretch")

    with col2:
        add_predictions(input_data)

if __name__ == "__main__":
    main()
