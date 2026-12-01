

import torch.nn as nn

class AggregatedBCELoss(nn.Module):
    def __init__(self, weight=None):
        super(AggregatedBCELoss, self).__init__()
        self.bce_loss = nn.BCELoss(weight=weight)

    def forward(self, inputs, labels):
        """
        inputs: [batch_size, layer_num, binary_length]
        labels: [batch_size, 1, binary_length]
        """
        bsz = inputs.shape[0]
        labels = labels.expand(bsz, -1, -1)
        labels = 1 - 2 * labels
        loss = 0
        for i in range(inputs.shape[1]):
            loss += (labels[:, 0, :] * inputs[:, i, :]).mean()
            # loss += self.bce_loss(inputs[:, i, :], labels[:, 0, :])
        return loss / inputs.shape[1]
