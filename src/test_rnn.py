
import torch
from rnn_model import MarineRNN


def main():

    print("\nMARINE RNN MODEL VERIFICATION")
    print("=" * 45)

    device = torch.device("cpu")

    model = MarineRNN(
        num_classes=23,
        hidden_size=256,
        num_layers=2,
        pretrained=False
    ).to(device)

    model.eval()

    dummy_input = torch.randn(4, 3, 224, 224)

    with torch.inference_mode():
        output = model(dummy_input)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)
    print("Number of classes:", 23)
    print("Device:", device)

    assert output.shape == (4, 23)

    print("\nRNN model verification successful!")


if __name__ == "__main__":
    main()
