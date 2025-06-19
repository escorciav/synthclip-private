# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import torch
import torch.nn as nn
import torch.nn.functional as F

import utils


class CLIPLoss(nn.Module):
    def __init__(self, gather_with_grad=False):
        super().__init__()
        self.gather_with_grad = gather_with_grad
        self.labels = None
        self.last_local_batch_size = None
        self.triplet_loss = nn.TripletMarginLoss(margin=0.2, p=2, reduction='mean')

    def forward(self, outputs):
        image_embed = outputs["image_embed"]
        text_embed = outputs["text_embed"]
        logit_scale = outputs["logit_scale"]
        if 'image_pos_embed' in outputs:
            image_pos_embed = outputs["image_pos_embed"]
            idx_pos = outputs["idx_pos"]
        local_batch_size = image_embed.size(0)

        if local_batch_size != self.last_local_batch_size:
            self.labels = local_batch_size * utils.get_rank() + torch.arange(
                local_batch_size, device=image_embed.device
            )
            self.last_local_batch_size = local_batch_size

        # normalized features
        image_embed = F.normalize(image_embed, dim=-1, p=2)
        text_embed = F.normalize(text_embed, dim=-1, p=2)
        if 'image_pos_embed' in outputs:
            image_pos_embed = F.normalize(image_pos_embed, dim=-1, p=2)
            image_embed_ = image_embed[idx_pos, ...]
            text_embed_ = text_embed[idx_pos, ...]

        # gather features from all GPUs
        if self.gather_with_grad:
            image_embed_all, text_embed_all = utils.all_gather_batch_with_grad(
                [image_embed, text_embed]
            )
        else:
            image_embed_all, text_embed_all = utils.all_gather_batch(
                [image_embed, text_embed]
            )

        # cosine similarity as logits
        logits_per_image = logit_scale * image_embed @ text_embed_all.t()
        logits_per_text = logit_scale * text_embed @ image_embed_all.t()

        loss_clip = (
            F.cross_entropy(logits_per_image, self.labels)
            + F.cross_entropy(logits_per_text, self.labels)
        ) / 2

        # compute accuracy
        with torch.no_grad():
            pred = torch.argmax(logits_per_image, dim=-1)
            correct = pred.eq(self.labels).sum()
            acc = 100 * correct / local_batch_size

        loss_out = {"clip_loss": loss_clip, "clip_acc": acc}
        if 'image_pos_embed' in outputs:
            loss_tri = self.triplet_loss(
                text_embed_, image_embed_, image_pos_embed)
            loss_out["loss_tri"] = loss_tri
                
            loss_total = loss_clip + 0.4 * loss_tri
        else:
            loss_total = loss_clip
        loss_out["loss"] = loss_total
        return loss_out
