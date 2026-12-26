import pytest
from pydantic import ValidationError

from api.schemas import CarInput

#test the API’s CarInput schema directly.
# It should accept a valid car and reject values schema says are invalid.
# Create tests/test_schemas.py with:

#use the actual CarInput class from api/schemas.py

def test_car_input_accepts_valid_data():
    #creates a Pydantic object.
    #While creating it, Pydantic checks the fields against the rules in CarInput
    # example: reg_year must be at least 1900, and mileage must be at least 0
    car = CarInput(
        make="Audi",
        model="A6",
        reg_year=2009,
        mileage_miles=100000,
        fuel="diesel",
        transmission="automatic",
    )

    #check that the created object kept the make and mileage values
    assert car.make == "Audi"
    assert car.mileage_miles == 100000


def test_car_input_rejects_negative_mileage():
    #raise a Pydantic validation error.
    # The test tries to create a car with mileage -1.
    # schema says mileage must be ge=0 (greater than or equal to zero),
    # validation should fail. pytest.raises catches that expected error.
    with pytest.raises(ValidationError):
        CarInput(
            make="Audi",
            model="A6",
            reg_year=2009,
            mileage_miles=-1,
            fuel="diesel",
            transmission="automatic",
        )


def test_car_input_rejects_empty_make():
    #same kind of check for make=""
    with pytest.raises(ValidationError):
        CarInput(
            make="",
            model="A6",
            reg_year=2009,
            mileage_miles=100000,
            fuel="diesel",
            transmission="automatic",
        )