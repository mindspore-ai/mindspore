import torch

def test_indices_or_sections_int():
    """
    Feature: tensor split.
    Description: Split a nine-element tensor into three sections using an integer.
    Expectation: The tensor_split call completes and returns the three sections.
    """
    input_x = torch.arange(9)
    output = torch.tensor_split(input_x, 3)
    print(output)

def test_indices_or_sections_tensor():
    """
    Feature: tensor split.
    Description: Split a nine-element tensor into three sections using a scalar tensor.
    Expectation: The tensor_split call completes and returns the three sections.
    """
    input_x = torch.arange(9)
    output = torch.tensor_split(input_x, torch.tensor(3))
    print(output)
