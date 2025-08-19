from simple_colors import *
import os
from itertools import count
import torch
import torch.nn.functional as F

class AI:

    def __init__(self):
        pass

    def make_features(self, x):
        x = x.unsqueeze(1)
        return torch.cat([x ** i for i in range(1, POLY_DEGREE + 1)], 1)

    def f(self, x):
        """Approximated function."""
        return x.mm(first_target) + b_target.item()

    def poly_desc(self, W, b):
        """Creates a string description of a polynomial."""
        result = 'y = '
        for i, w in enumerate(W):
            result += '{:+.2f} x^{} '.format(w, i + 1)
        result += '{:+.2f}'.format(b[0])
        return result

    def get_batch(self, batch_size=32):
        """Builds a batch i.e. (x, f(x)) pair."""
        random = torch.randn(batch_size)
        x = self.make_features(random)
        y = self.f(x)
        return x, y

    def user_input(self):
        print(magenta("Enter an integer.\nUsed for machine learning:\n"))
        user_input = input("Enter: ")
        return int(user_input)


if __name__ == '__main__':
    ai_obj = AI()
    POLY_DEGREE = ai_obj.user_input()
    first_target = torch.randn(POLY_DEGREE, 1)
    b_target = torch.randn(1) * 5
    print(cyan(f"First generated matrix (with seed):\n {first_target}"))
    print(blue(f"Second generated matrix (without seed):\n {b_target}"))
    fc = torch.nn.Linear(first_target.size(0), 1)
    for batch_idx in count(1):
        batch_x, batch_y = ai_obj.get_batch()
        fc.zero_grad()
        output = F.smooth_l1_loss(fc(batch_x), batch_y)
        loss = output.item()
        output.backward()
        for param in fc.parameters():
            param.data.add_(-0.1 * param.grad)
        # Stop criterion
        if loss < 1e-3:
            break
    print('Loss: {:.6f} after {} batches'.format(loss, batch_idx))
    print('==> Learned function:\t' + ai_obj.poly_desc(fc.weight.view(-1), fc.bias))
    print('==> Actual function:\t' + ai_obj.poly_desc(first_target.view(-1), b_target))
