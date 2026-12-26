from pydantic import BaseModel, Field


class CarInput(BaseModel):
    make: str = Field(min_length = 1)
    model: str = Field(min_length = 1)
    reg_year: int = Field(ge=1900)
    mileage_miles: int = Field(ge=0)
    fuel: str = Field(min_length=1)
    transmission: str = Field(min_length=1)

class TaskResponse(BaseModel):
    task_id : str
    status : str

class TaskResultResponse(BaseModel):
    task_id: str
    status: str
    prediction_gbp: float | None = None