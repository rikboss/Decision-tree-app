import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
import matplotlib.pyplot as plt
import matplotlib
import re
st.set_page_config(layout="wide")
st.set_page_config(page_title="Belisboom App")
st.title("Belisboom App")
'''
*Selecteer features, train beslisboom, bekijk het resultaat*

Het model achter deze app is volledig getraind op gesimuleerde data. De resultaten zijn dus niet representatief voor de werkelijkheid en hebben geen enkele relatie tot de Lighthouse data of de casus van de Gemeente Rotterdam. De app is bedoeld om te laten zien hoe een beslisboom werkt en hoe je deze kunt visualiseren.'''

# load the data
data_path = Path('synth_data_scored.csv')
df = pd.read_csv(data_path)
df.columns = df.columns.str.strip()  # remove accidental whitespace from column names
target_column = 'Ja'
df.drop(columns=['Nee'], inplace=True)

# select features - these should come from a multiselect or similar widget in the final app
available_features = [
    'persoon_geslacht_vrouw',
    'relatie_kind_huidige_aantal',
    'relatie_partner_huidige_partner___partner__gehuwd_',
    'adres_aantal_brp_adres',
    'persoon_leeftijd_bij_onderzoek',
    'belemmering_hist_verslavingsproblematiek',
    'belemmering_financiele_problemen',
    'persoonlijke_eigenschappen_spreektaal_anders'
]

feature_labels = {
    'persoon_geslacht_vrouw': 'Vrouw',
    'relatie_kind_huidige_aantal': 'Aantal kinderen',
    'relatie_partner_huidige_partner___partner__gehuwd_': 'Gehuwd',
    'adres_aantal_brp_adres': 'Aantal adressen',
    'persoon_leeftijd_bij_onderzoek': 'Leeftijd',
    'belemmering_hist_verslavingsproblematiek': 'Verslaafd',
    'belemmering_financiele_problemen': 'Financiële problemen',
    'persoonlijke_eigenschappen_spreektaal_anders': 'Spreekt NL'
}

max_depth = st.slider(
    "Maximale diepte van de beslisboom - hoe dieper de boom hoe langer het duurt om te trainen en hoe complexer de boom wordt!",
    min_value=2,
    max_value=7,
    value=3,      # default value
    step=1
)

selected_features = st.multiselect(
    "Features",
    options=list(feature_labels.keys()),
    default=list(feature_labels.keys()),
    format_func=feature_labels.get
)

if st.button("Plot de beslisboom! (duurt even)"):
    missing = [c for c in selected_features if c not in df.columns]
    if missing:
        raise ValueError(f'Deze features ontbreken in de dataset: {missing}')

    X = df[selected_features].copy()
    y = df[target_column].copy()

    # prepare the data for training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # train the model
    model = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)

    # plot the decision tree
    fig_width = 10 + max_depth * 4
    fig_height = 6 + max_depth * 2.5
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    display_feature_names = [feature_labels[f] for f in selected_features]
    plot_tree(
        model,
        ax=ax,
        feature_names=display_feature_names,
        filled=True,
        rounded=True,
        fontsize=10,
        proportion=True,
        precision=3
    )
    def replace_text(obj):
        if type(obj) == matplotlib.text.Annotation:
            txt = obj.get_text()
            txt = re.sub("\nvalue[^$]*","",txt)
            txt = re.sub("\nsquared_error[^$]*samples","\nsamples",txt)
            obj.set_text(txt)
        return obj

    # fig.title('Decision Tree Visualization')
    ax.properties()['children'] = [replace_text(i) for i in ax.properties()['children']]
    st.pyplot(fig, use_container_width=True)