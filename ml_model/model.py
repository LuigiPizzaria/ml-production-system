from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).parent / "model.pkl"

model = joblib.load(MODEL_PATH)

import pandas as pd


#Our preprocessing function doesn't need to replace missing values itself. It prepares the input, and our ML pipeline handles the missing values
def preprocess_input(car_data: dict) -> pd.DataFrame:
    required_features = [
        "make",
        "model",
        "reg_year",
        "mileage_miles",
        "fuel",
        "transmission"
    ]

    #convert dictionary we get to pandas df
    #treat dict as 1 row of data
    input_data = pd.DataFrame([car_data])

    #take only selected rows from the dataframe and put them into order
    #input_data = input_data[required_features]
    input_data = input_data.reindex(columns=required_features)

    return input_data

def predict_price(car_data: dict) -> float:
    #get dataframe
    prepared_data = preprocess_input(car_data)

    #predict this 1 thingy return
    prediction = model.predict(prepared_data)

    #return array of results, predict only 1 car so return first result and convert to float for price
    return float(prediction[0])


#DEMO !

if __name__ == "__main__":
    #"model": "Focus",
    test_car = {
        "make": "Ford",
        "model": "Focus",
        "reg_year": 2020,
        "mileage_miles": 45000,
        "fuel": "Petrol",
        "transmission": "Manual"
    }

    print("Prepared input:")
    print(preprocess_input(test_car))

    print("Predicted price:")
    print(predict_price(test_car))