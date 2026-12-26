import ml_model.model as car_model
from ml_model.model import preprocess_input


def test_preprocess_input_keeps_expected_features():
    car = {
        "make": "Audi",
        "model": "A6",
        "reg_year": 2009,
        "mileage_miles": 100000,
        "fuel": "diesel",
        "transmission": "automatic",
    }

    prepared = preprocess_input(car)

    expected_columns = [
        "make",
        "model",
        "reg_year",
        "mileage_miles",
        "fuel",
        "transmission",
    ]

    assert list(prepared.columns) == expected_columns
    #Did preprocessing return one row and six columns?”
    # If that’s true, the check passes. If it’s false, pytest reports a failure.
    assert prepared.shape == (1, 6)
    #checks make sure preprocessing kept the example car’s make and mileage
    assert prepared.loc[0, "make"] == "Audi"
    assert prepared.loc[0, "mileage_miles"] == 100000

def test_preprocess_input_reorders_features_and_drops_extra_column():
    car = {
        "mileage_miles": 100000,
        "transmission": "automatic",
        "price_gbp": 20000,
        "make": "Audi",
        "fuel": "diesel",
        "reg_year": 2009,
        "model": "A6",
    }

    prepared = preprocess_input(car)

    expected_columns = [
        "make",
        "model",
        "reg_year",
        "mileage_miles",
        "fuel",
        "transmission",
    ]

    #checks both which columns are present and their order
    assert list(prepared.columns) == expected_columns
    #hecks that price_gbp did not get into the model input.
    #It’s the value we’re trying to predict, so it shouldn’t be one of the input features.
    assert "price_gbp" not in prepared.columns

# test predict_price without relying on what the real car model predicts.
# We’ll give it a tiny fake model that always returns a known number.
# That lets us check the prediction function’s behavior in a predictable way.
class FakeModel:
    def predict(self, prepared_data):
        # The fake model has a predict method. When something calls it, it:
        # 1. Saves the data it received in self.prepared_data.
        # 2. Returns [12345.67].
        # That fixed number lets the test know exactly what answer to expect.
        self.prepared_data = prepared_data
        return [12345.67]


# test runs the real predict_price function and real preprocessing,
# but it substitutes a pretend model for the call to the trained model’s predict method.
# That makes the wrapper’s behavior predictable to test.

def test_predict_price_uses_model_and_returns_float(monkeypatch):
    #This creates an object from your FakeModel class
    fake_model = FakeModel()
    #temporarily swap the model inside the module
    #In the module called car_model, temporarily set the thing named model to fake_model
    #BEFORE car_model.model → trained model loaded from model.pkl
    #DURING TEST car_model.model → fake_model
    monkeypatch.setattr(car_model, "model", fake_model)

    car = {
        "make": "Audi",
        "model": "A6",
        "reg_year": 2009,
        "mileage_miles": 100000,
        "fuel": "diesel",
        "transmission": "automatic",
    }

    #call the real predict price, but model is swapped with fake model
    predicted_price = car_model.predict_price(car)

    #checks that predict_price took its first prediction and returned the same number.
    assert predicted_price == 12345.67
    #checks the value’s Python type. isinstance(value, float) is true when value is a float
    assert isinstance(predicted_price, float)
    #checks that the real prediction function passed along the prepared Audi row
    assert fake_model.prepared_data.loc[0, "make"] == "Audi"

    # When the test ends, pytest’s monkeypatch restores the original trained model in car_model.model.
    # So the swap is only for this test.