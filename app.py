import streamlit as st
import joblib
import pandas as pd
import datetime
import json

model = joblib.load('prediction_model.joblib')
with open('location_hierarchy.json') as f:
    hierarchy = json.load(f)

print(type(model))
print(model)

st.title('UK Property Price Prediction')
st.text('If you are a Property Buyer, Real Estate Investor or Bank that want to view the price of a Property.')
st.text('You can you our prediction model, that was trained on UK Property Price Paid data from 2015-2024')

st.markdown("""
    1. Dataset is licensed under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)
    2. Dataset can be found on [UK House Price Prediction dataset 2015 to 2024](https://www.kaggle.com/datasets/swarupsudulaganti/uk-house-price-prediction-dataset-2015-to-2024)
    3. Contains HM Land Registry data © Crown copyright and database right 2021. This data is licensed under the Open Government Licence v3.0.
    [Price Paid Data](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads#using-or-publishing-our-price-paid-data)
    4. Random Forest Regressor is our model, which was choosen using doing 5 fold cross validation 
    ### Warning 
    1. This model has 30.76% Accuracy Rate while in testing
    2. Be sure to do market research before any investment
    3. This website or any person associated with developing of this site is not liable for any investment make using the data or the result
    """)



input_date = st.date_input(
    "Select a date",
    value=datetime.datetime.now(),
    min_value=datetime.date(2015, 1, 2),
    max_value=datetime.date(2030, 1, 1),
)
min_date = datetime.date(2015, 1, 2)
reference_date = (input_date - min_date).days



col1, col2 = st.columns(2)
with col1:
    county = st.selectbox('County', list(hierarchy.keys()))
with col2:
    district = st.selectbox('District', list(hierarchy[county]))

with col1:
    town = st.selectbox("Town", list(hierarchy[county][district]))
with col2:
    locality = st.selectbox("Locality", hierarchy[county][district][town])

col1, col2, col3 = st.columns(3)
with col1:
    new_build = st.selectbox('New Build', [True, False])
with col2:
    freehold = st.selectbox('Free Hold', [True, False])
with col3:
    type_info = st.selectbox('Property Type', ['Detached', 'Semi-detached', 'Terraced', 'Flats/Maisonettes', 'Other'])

type_d, type_f, type_o, type_s, type_t = False, False, False, False, False

match type_info:
    case 'Detached':
        type_d = True
    case 'Semi-detached':
        type_s = True
    case 'Terraced':
        type_t = True
    case 'Flats/Maisonettes':
        type_f = True
    case 'Other':
        type_o = True

user_price = st.number_input(
    'Enter Asking Property Price (£)',
    min_value=0,
    value=200000,
    step=5000
)

if st.button('Predict Property Price'):
    user_input = pd.DataFrame({
        'new_build': [new_build],
        'freehold': [freehold],
        'locality': [locality],
        'town': [town],
        'district': [district],
        'county': [county],
        'type_d': [type_d],
        'type_f': [type_f],
        'type_o': [type_o],
        'type_s': [type_s],
        'type_t': [type_t],
        'reference_date': [reference_date],
    })

    prediction = model.predict(user_input)[0]

    lower_limit = prediction * 0.80
    upper_limit = prediction * 1.20

    st.subheader("UK Property Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Property Price",
            f"£{prediction:,.2f}"
        )

    with col2:
        st.metric(
            "Asking Property Price",
            f"£{user_price:,.2f}"
        )

    st.write("---")

    st.subheader("Property Price Evaluation")

    if lower_limit <= user_price <= upper_limit:
        st.success("Fair Price")
        st.write(
            f"The asking price is within the acceptable "
            f"20% range of the predicted price."
        )

    elif user_price > upper_limit:
        st.error("Overpriced")

        difference = user_price - prediction
        percentage = (difference / prediction) * 100

        st.write(
            f"The asking price is {percentage:.2f}% higher "
            f"than the predicted price."
        )

    else:
        st.warning("Underpriced")

        difference = prediction - user_price
        percentage = (difference / prediction) * 100

        st.write(
            f"The asking price is {percentage:.2f}% lower "
            f"than the predicted price."
        )

    st.write("---")

    st.caption("Model MAPE: 30.76%")
    
    # print(prediction)
    # st.text(prediction)
# print(reference_date, county, district, town, locality, new_build, freehold, type_info)
# print(type_d, type_s, type_t, type_f, type_o)

