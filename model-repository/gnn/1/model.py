import os
import numpy as np
import torch
import triton_python_backend_utils as pb_utils

from src.models.gnn_model import GNNVehiclePositionPredictor


class TritonPythonModel:

    def initialize(self, args):
        model_dir = args["model_repository"]
        version = args["model_version"]
        weights_path = os.path.join(model_dir, version, "gnn_trained.pth")

        use_gpu = (
            args.get("model_instance_kind") == "GPU" and torch.cuda.is_available()
        )
        self.device = torch.device("cuda" if use_gpu else "cpu")

        self.model = GNNVehiclePositionPredictor(
            in_features=16, hidden_dim=64
        ).to(self.device)
        state_dict = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def execute(self, requests):
        responses = []

        for request in requests:
            x_np = pb_utils.get_input_tensor_by_name(request, "x").as_numpy()
            edge_np = pb_utils.get_input_tensor_by_name(
                request, "edge_index"
            ).as_numpy()

            x = torch.as_tensor(x_np, dtype=torch.float32, device=self.device)
            edge_index = torch.as_tensor(
                edge_np, dtype=torch.long, device=self.device
            )

            with torch.no_grad():
                pred = self.model(x, edge_index)

            out_np = pred.detach().cpu().numpy().astype(np.float32)
            out_tensor = pb_utils.Tensor("pred_positions", out_np)
            responses.append(
                pb_utils.InferenceResponse(output_tensors=[out_tensor])
            )

        return responses
