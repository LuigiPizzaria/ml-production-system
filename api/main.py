from fastapi import FastAPI
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(title="car price api")

from api.redis_client import redis_client
from redis.exceptions import RedisError
@app.get("/health")
def health_check():
    try:
        redis_client.ping()
        return {
            "status":"ok",
            "redis_connected":True
        }
    except RedisError:
        return{
            "status":"degraded",
            "redis_connected":False
        }

from api.schemas import CarInput, TaskResultResponse, TaskResponse
from uuid import uuid4
import json
from fastapi import HTTPException
from api.redis_client import QUEUE_NAME, make_result_key, redis_client

@app.post("/predict", status_code=202, response_model = TaskResponse)
def predict(car: CarInput) -> TaskResponse:
    #assign random id to task
    task_id = str(uuid4())

    #create job object to send to redis
    #add car dictionary from car pydantic
    job = {
        "task_id" : task_id,
        "car" : car.model_dump()
    }

    #for findig the result
    result_key = make_result_key(task_id)

    initial_result = {
        "task_id": task_id,
        "status": "queued",
        "prediction_gbp": None
    }

    #send to redis queue car as json text
    #add job to redis list named car_price:jobs
    #worker will later pick it up
    try:
        #save status before adding job to queue
        redis_client.set(result_key, json.dumps(initial_result))
        redis_client.lpush(QUEUE_NAME,json.dumps(job))
        logger.info(f"{task_id} prediction queued")

    except RedisError as error:
        logger.info(f"{task_id} prediction queueing failed")
        raise HTTPException(
            status_code=503,
            detail = "The redis queue is unavailable"
        ) from error

    #convert pydantic car model into normal python
    return TaskResponse(
        task_id = task_id,
        status = "queued"
    )

@app.get("/result/{task_id}", response_model=TaskResultResponse)
def result(task_id: str) -> TaskResultResponse:
    result_key = make_result_key(task_id)

    try:
        json_result = redis_client.get(result_key)
    except RedisError as error:
        raise HTTPException(
            status_code=503,
            detail = "The redis queue is unavailable"
        ) from error

    if json_result is None:
        raise HTTPException(
            status_code=404,
            detail = "Task id not found"
        )

    result_data = json.loads(json_result)
    return TaskResultResponse(**result_data)
