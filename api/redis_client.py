import os

import redis

#create reusable redis connection object
#socket time out wait forever, standard 5 ms
redis_client = redis.Redis(
    host = os.getenv("REDIS_HOST", "127.0.0.1"),
    port = 6379,
    decode_responses = True,
    socket_timeout=None
)

QUEUE_NAME = "car_price:jobs"

RESULT_PREFIX = "car_price:result:"

def make_result_key(task_id: str) -> str:
    return f"{RESULT_PREFIX}{task_id}"