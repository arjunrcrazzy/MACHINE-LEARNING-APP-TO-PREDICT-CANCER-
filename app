import streamlit as st
import pickle
import pandas as pd
import plotly.graph_objects as go

# Load and clean dataset
@st.cache_data
def get_clean_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"

    columns = [
        'id', 'diagnosis'
    ] + [
        f"{m}_{s}"
        for m in [
            'radius', 'texture', 'perimeter', 'area',
            'smoothness', 'compactness', 'concavity',
            'concave_points', 'symmetry', 'fractal_dimension'
        ]
        for s in ['mean', 'se', 'worst']
    ]

    data = pd.read_csv(url, header=None, names=columns)

    # Remove unnecessary ID column
    data = data.drop(['id'], axis=1, errors='ignore')

    # Convert diagnosis into numerical values
    data['diagnosis'] = data['diagnosis'].map({
        'M': 1,
        'B': 0
    })

    return data

# Create sidebar with input sliders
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

# Radar chart - FIXED: now takes input_data and returns fig
def get_radar_chart(input_data):
    categories = [
        'Radius',
        'Texture',
        'Perimeter',
        'Area',
        'Smoothness',
        'Compactness',
        'Concavity',
        'Concave Points',
        'Symmetry',
        'Fractal Dimension'
    ]

    values = [
        input_data['radius_mean'],
        input_data['texture_mean'],
        input_data['perimeter_mean'],
        input_data['area_mean'],
        input_data['smoothness_mean'],
        input_data['compactness_mean'],
        input_data['concavity_mean'],
        input_data['concave_points_mean'],
        input_data['symmetry_mean'],
        input_data['fractal_dimension_mean']
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Mean Measurements'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True
            )
        ),
        showlegend=False,
        title="Cell Nuclei Measurements"
    )

    return fig

def main():
    st.set_page_config(
        page_title="Machine Learning App To Predict Cancer",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    input_data = add_sidebar()

    with st.container():
        st.title("Machine Learning App To Predict Cancer 🩺")
        st.write(
            "Please connect this app to your cytology lab "
            "to help diagnose breast cancer."
        )

        col1, col2 = st.columns([4, 1])

        with col1:
            st.subheader("Cell Nuclei Radar Chart")
            radar_chart = get_radar_chart(input_data)
            st.plotly_chart(radar_chart, use_container_width=True)

        with col2:
            st.subheader("Input Measurements")
            st.write(input_data)

if __name__ == "__main__":
    main()
