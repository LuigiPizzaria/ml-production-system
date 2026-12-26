import json
import logging

from api.redis_client import QUEUE_NAME, make_result_key, redis_client
from ml_model.model import predict_price

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


logger.info("Worker is waiting for jobs...")



# waits until a job appears, or takes the oldest in the queue,
# then removes that job from the queue.
# returns the queue name and the JSON text
#json.loads turn text back into a Python dictionary.

while True:
    #timeout 0 = wait forever for a job !
    queue_name, job_json = redis_client.brpop(QUEUE_NAME, timeout=0)
    job = json.loads(job_json)

    task_id = job["task_id"]
    car = job["car"]

    logger.info("Received task: %s", task_id)
    logger.info("Car details: %s", car)

    try:
        prediction = predict_price(car)

        result = {
            "task_id": task_id,
            "status": "completed",
            "prediction_gbp": prediction
        }
    except Exception:
        logger.exception("Prediction failed for task %s", task_id)

        result = {
            "task_id": task_id,
            "status": "failed",
            "prediction_gbp": None
        }

    result_key = make_result_key(task_id)
    redis_client.set(result_key, json.dumps(result))

    logger.info("Saved result for task %s: %s", task_id, result["status"])