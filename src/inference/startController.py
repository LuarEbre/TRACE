import polars as pl
import json

from ModelController import ModelController
from GNNStrategy import GNNStrategy

# Set what strategies/models should be active and when
STRATEGIES = [
        GNNStrategy(model_name="GNN", radius=30.0, frame_step=1)
        ]

TRITON_URL: str = "localhost:8000"
REDIS_HOST: str = "localhost"
REDIS_PORT: str = 6379,

BLOCK_MS: int = 1000

if __name__ == "__main__":
    controller = ModelController(
            strategies=STRATEGIES,
            triton_url=TRITON_URL,
            redis_host=REDIS_HOST,
            redis_port=REDIS_PORT,
            )

    # Active runtime
    while True:
        streams = controller.redis.xread(
                {controller.queue_stream: controller._last_id},
                count=1, block=BLOCK_MS)
        
        for _, messages in streams:
            for msg_id, fields in messages:
                controller._last_id = msg_id

                df = pl.DataFrame(json.loads(fields["rows"]))
                frame = int(fields.get("frame", df["frame"][0] if "frame" in df.columns else 0))

                controller.step(frame, df)
