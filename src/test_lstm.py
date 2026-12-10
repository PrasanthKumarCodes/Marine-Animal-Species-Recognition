import torch
from lstm_model import MarineLSTM

def main():
    device = torch.device("cpu")

    model = MarineLSTM(
        num_classes=23,
        hidden_size=256,
        num_layers=2,
        pretrained=False
    ).to(device)

    model.eval()

    dummy_input = torch.randn(4, 3, 224, 224)

    with torch.no_grad():
        output = model(dummy_input)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("LSTM Model Verification")
    print("-----------------------")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)
    print("Device:", device)
    print("\nLSTM model verification successful!")

if __name__ == "__main__":
    main()