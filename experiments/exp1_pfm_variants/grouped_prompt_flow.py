"""Use one image-and-caption-conditioned planar flow per group of query tokens."""
import torch
from torch import nn

from prompt_flow import PlanarPromptFlow


class GroupedPromptFlow(nn.Module):
    def __init__(self, condition_dim, hidden_dim, num_flows, pretrained_tokens, groups):
        super().__init__()
        slots = pretrained_tokens.shape[1]
        if groups < 1 or slots % groups:
            raise ValueError(f"{slots} reference query tokens must divide evenly across {groups} groups")
        self.flows = nn.ModuleList()
        for tokens in pretrained_tokens.detach().chunk(groups, dim=1):
            flow = PlanarPromptFlow(condition_dim, hidden_dim, tokens.numel(), num_flows)
            with torch.no_grad():
                flow.prompt_decoder[-1].bias.copy_(tokens.reshape(-1))
            self.flows.append(flow)

    def forward(self, condition):
        # The Exp1 training objective only consumes the generated queries.
        banks = [flow(condition)[0] for flow in self.flows]
        return torch.cat(banks, dim=-1)
