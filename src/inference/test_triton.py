import numpy as np
import tritonclient.http as httpclient

client = httpclient.InferenceServerClient(url="localhost:8000")

# Dummy-Graph: 4 Knoten mit je 16 Features, 4 Kanten
x = np.random.randn(4, 16).astype(np.float32)
edge_index = np.array([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64)

inputs = [
    httpclient.InferInput("x", x.shape, "FP32"),
    httpclient.InferInput("edge_index", edge_index.shape, "INT64"),
]
inputs[0].set_data_from_numpy(x)
inputs[1].set_data_from_numpy(edge_index)

outputs = [httpclient.InferRequestedOutput("pred_positions")]

response = client.infer(model_name="gnn", inputs=inputs, outputs=outputs)
pred = response.as_numpy("pred_positions")

print("Shape:", pred.shape, "Dtype:", pred.dtype)
print(pred)
