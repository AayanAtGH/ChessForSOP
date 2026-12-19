import torch
from model import ChessNNUE

# 1. Initialize and load the trained model
model = ChessNNUE()
model.load_state_dict(torch.load("nnue_weights.pth", map_location='cpu'))
model.eval()

# 2. Open a raw binary file for writing
with open("nnue.bin", "wb") as f:
    print("Exporting PyTorch weights to raw C++ binary...")

    # Helper function to extract, transpose (for C++ arrays), and write to bytes
    def write_layer(weight, bias):
        # Transpose so C++ can read it as [Input][Output] natively
        w_transposed = weight.detach().t().contiguous().numpy()
        f.write(w_transposed.tobytes())
        
        b = bias.detach().contiguous().numpy()
        f.write(b.tobytes())

    # 3. Write each layer sequentially
    write_layer(model.fc1.weight, model.fc1.bias)
    write_layer(model.fc2.weight, model.fc2.bias)
    write_layer(model.fc3.weight, model.fc3.bias)
    write_layer(model.fc4.weight, model.fc4.bias)

print("Export complete! 'nnue.bin' is ready for your engine.")