# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import torch
import torch.nn as nn
import torch.nn.functional as F

import utils


class TripletMarginLoss(nn.Module):
    "DIM TripletMarginLoss as PyTorch yielded nan from some reasons"
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin

    def forward(self, norm_image_embed, norm_text_embed, idx_pos=None,
                image_pos_embed=None, **kwargs):
        # Optionally disable triplet loss (for warmup)
        if kwargs.get('disable_triplet', False):
            return {"loss_tri": torch.tensor(0.0, device=norm_image_embed.device),
                    "loss_tri_pos": torch.tensor(0.0, device=norm_image_embed.device),
                    "loss_tri_neg": torch.tensor(0.0, device=norm_image_embed.device)}

        assert idx_pos is not None and image_pos_embed is not None, \
            "idx_pos and image_pos_embed must be provided for MarginLoss"
        image_pos_embed = F.normalize(image_pos_embed, dim=-1, p=2)
        norm_image_embed = norm_image_embed[idx_pos, ...]
        norm_text_embed = norm_text_embed[idx_pos, ...]

        # NaN metering if debug flag is set
        debug = kwargs.get('debug', False)
        if debug:
            for name, tensor in [
                ("image_pos_embed", image_pos_embed),
                ("norm_image_embed", norm_image_embed),
                ("norm_text_embed", norm_text_embed)
            ]:
                if torch.isnan(tensor).any():
                    print(f"[TripletMarginLoss][DEBUG] NaN detected in {name}: ", tensor)

        pos = (norm_text_embed * norm_image_embed).sum(dim=-1)  # similarity ↑ good
        neg_ = (norm_text_embed * image_pos_embed).sum(-1)      # similarity ↓ good
        loss_tri_pos = F.relu(self.margin + neg_ - pos)         # flips the sign

        if debug:
            for name, tensor in [
                ("pos", pos),
                ("neg_", neg_),
                ("loss_tri_pos", loss_tri_pos)
            ]:
                if torch.isnan(tensor).any():
                    print(f"[TripletMarginLoss][DEBUG] NaN detected in {name}: ", tensor)

        # Trick to sample an actual negative for triplet margin loss
        # shuffled to get image negatives. TODO: pick hardest negatives
        B = pos.size(0)
        perm = torch.randperm(B, device=pos.device)
        perm = (perm + (perm == torch.arange(B, device=pos.device))).remainder(B)  # avoid i==j
        image_neg_embed = norm_image_embed[perm, ...]
        neg = (norm_text_embed * image_neg_embed).sum(-1)  # similarity ↓ good
        loss_tri_neg = F.relu(self.margin + neg - neg_)    # flips the sign

        if debug:
            for name, tensor in [
                ("neg", neg),
                ("loss_tri_neg", loss_tri_neg)
            ]:
                if torch.isnan(tensor).any():
                    print(f"[TripletMarginLoss][DEBUG] NaN detected in {name}: ", tensor)

        # A pedantic may name this as Quadruplet Margin loss XD
        loss = (loss_tri_pos + loss_tri_neg).mean()
        if debug and torch.isnan(loss):
            print("[TripletMarginLoss][DEBUG] NaN detected in final loss", loss)
        return {"loss_tri": loss, "loss_tri_pos": loss_tri_pos.mean(),
                "loss_tri_neg": loss_tri_neg.mean()}


class CLIPLoss(nn.Module):
    def __init__(self, gather_with_grad=False, eps=1e-9):
        super().__init__()
        self.gather_with_grad = gather_with_grad
        self.labels = None
        self.last_local_batch_size = None
        self.triplet_loss = TripletMarginLoss(margin=0.2)

    def forward(self, outputs):
        image_embed = outputs["image_embed"]
        text_embed = outputs["text_embed"]
        logit_scale = outputs["logit_scale"]
        local_batch_size = image_embed.size(0)

        if local_batch_size != self.last_local_batch_size:
            self.labels = local_batch_size * utils.get_rank() + torch.arange(
                local_batch_size, device=image_embed.device
            )
            self.last_local_batch_size = local_batch_size

        # normalized features
        image_embed = F.normalize(image_embed, dim=-1, p=2)
        text_embed = F.normalize(text_embed, dim=-1, p=2)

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
            loss_tri_margin = self.triplet_loss(
                image_embed, text_embed, **outputs)
            for k, v in loss_tri_margin.items():
                loss_out[k] = v

            loss_total = loss_clip + 0.4 * loss_tri_margin["loss_tri"]
        else:
            loss_total = loss_clip
        loss_out["loss"] = loss_total
        return loss_out
