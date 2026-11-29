import torch

from caption_pooling import CaptionPatchPool
from grouped_prompt_flow import GroupedPromptFlow
from model import PositiveQure
from prompt_flow import PlanarPromptFlow


class ReferencePFMQuRe(PositiveQure):
    def __init__(self, *args, pfm_config, **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = pfm_config["variant"]
        if self.experiment != "exp1":
            raise ValueError("Reference PFM variants require Exp1.")
        dims = dict(condition_dim=self.encoder_width + self.hidden_size,
                    hidden_dim=pfm_config["hidden_dim"], num_flows=pfm_config["num_flows"])
        if self.variant == "pfm_caption_patches":
            self.ref_flow = PlanarPromptFlow(**dims, num_prompts=self.num_query_tokens * self.hidden_size)
            with torch.no_grad():
                self.ref_flow.prompt_decoder[-1].bias.copy_(self.base.query_tokens.detach().reshape(-1))
            with torch.random.fork_rng(devices=[]):
                self.pool = CaptionPatchPool(self.encoder_width, self.hidden_size,
                                             pfm_config["attention_dim"], pfm_config["attention_scale"])
        elif self.variant == "pfm_grouped_queries":
            self.ref_flow = GroupedPromptFlow(**dims, pretrained_tokens=self.base.query_tokens,
                                              groups=pfm_config["groups"])
        else:
            raise ValueError(f"Unknown Exp1 PFM variant: {self.variant}")

    def _query_hidden(self, reference_images, captions):
        text = self._tokenize(captions)
        visual = self._vision(reference_images)
        words = self.base.Qformer.bert.embeddings.word_embeddings(text.input_ids)
        mask = text.attention_mask.unsqueeze(-1)
        caption_mean = (words * mask).sum(1) / mask.sum(1).clamp_min(1)
        if self.variant == "pfm_caption_patches":
            summary = self.pool(visual, caption_mean)
            flat, _ = self.ref_flow(torch.cat((summary, caption_mean), dim=-1))
        else:
            flat = self.ref_flow(torch.cat((visual.mean(1), caption_mean), dim=-1))
        queries = flat.reshape(visual.shape[0], self.num_query_tokens, self.hidden_size)
        query_mask = text.attention_mask.new_ones(queries.shape[:2])
        hidden = self._qformer(query_embeds=queries, input_ids=text.input_ids,
                               attention_mask=torch.cat((query_mask, text.attention_mask), dim=1),
                               encoder_hidden_states=visual, encoder_attention_mask=self._memory_mask(visual))
        return hidden[:, :self.num_query_tokens]
