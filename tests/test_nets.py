import torch

from cocoa.nets import EnsembleMLP, predict


def test_shapes_and_chunked_prediction():
    net = EnsembleMLP(6, 4, layers=2, units=16, members=3)
    x = torch.randn(50, 6)
    out = net(x)
    assert out.shape == (3, 50, 4)
    assert torch.allclose(predict(net, x, chunk=7), out)


def test_members_are_independent():
    net = EnsembleMLP(5, 2, layers=2, units=8, members=3)
    x = torch.randn(20, 5)
    out = net(x)
    assert not torch.allclose(out[0], out[1])
    out[1].sum().backward()
    for p in net.parameters():
        # only member 1 receives a gradient
        assert torch.all(p.grad[0] == 0) and torch.all(p.grad[2] == 0)
        assert p.grad[1].abs().sum() > 0


def test_single_member_matches_plain_mlp():
    net = EnsembleMLP(3, 1, layers=1, units=4, members=1, activation="relu")
    x = torch.randn(10, 3)
    w1, b1 = net.net[0].weight[0], net.net[0].bias[0]
    w2, b2 = net.net[2].weight[0], net.net[2].bias[0]
    expected = torch.relu(x @ w1 + b1) @ w2 + b2
    assert torch.allclose(net(x)[0], expected)


def test_first_outputs_only():
    net = EnsembleMLP(6, 5, layers=2, units=16, members=3)
    x = torch.randn(40, 6)
    assert torch.allclose(net(x, outputs=1), net(x)[..., :1])
    assert torch.allclose(predict(net, x, chunk=7, outputs=2), net(x)[..., :2])
