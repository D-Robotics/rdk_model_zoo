# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Static image encoder and one-box mask decoder, without video memory."""
import torch


class Encoder(torch.nn.Module):
    def __init__(self, model, sam2):
        super().__init__()
        self.model = model
        self.sam2 = sam2

    def forward(self, image):
        if not self.sam2:
            return (self.model.image_encoder(image),)
        output = self.model.forward_image(image)["backbone_fpn"]
        embed = output[-1]
        if self.model.directly_add_no_mem_embed:
            embed = embed + self.model.no_mem_embed.reshape(1, 256, 1, 1)
        return embed, output[0], output[1]


class Decoder(torch.nn.Module):
    def __init__(self, model, sam2):
        super().__init__()
        self.sam2 = sam2
        prompt = model.sam_prompt_encoder if sam2 else model.prompt_encoder
        self.decoder = model.sam_mask_decoder if sam2 else model.mask_decoder
        height, width = prompt.input_image_size
        if height != width or height <= 0:
            raise ValueError("A square prompt input is required")
        self.side = float(height)
        self.grid = tuple(prompt.image_embedding_size)
        self.pe = prompt.pe_layer
        self.register_buffer("positions", prompt.get_dense_pe().detach())
        self.register_buffer("corners", torch.cat([prompt.point_embeddings[i].weight.detach()
                                                   for i in (2, 3)], dim=0))
        if sam2:
            # SAM 2 encodes boxes as points labeled 2/3 plus a padding token.
            self.register_buffer("padding", prompt.not_a_point_embed.weight.detach().view(1, 1, -1))
        self.register_buffer("no_mask", prompt.no_mask_embed.weight.detach().view(1, -1, 1, 1))

    def forward(self, box, embedding, *levels):
        coords = (box.reshape(1, 2, 2) + 0.5) / self.side
        sparse = self.pe._pe_encoding(coords) + self.corners
        if self.sam2:
            sparse = torch.cat([sparse, self.padding], dim=1)
        dense = self.no_mask.expand(1, -1, *self.grid)
        args = (embedding, self.positions, sparse, dense)
        if self.sam2:
            return self.decoder.predict_masks(*args, repeat_image=False, high_res_features=list(levels))[:2]
        return self.decoder.predict_masks(*args)


def attention(q, k, v):
    """Unmasked, dropout-free Hiera attention for opset 11."""
    return torch.softmax((q * (int(q.shape[-1]) ** -0.5)) @ k.transpose(-2, -1), -1) @ v


def relative_product(equation, q, table):
    """Lower the two ViT relative-position contractions to matrix products."""
    if equation == "bhwc,hkc->bhwk":
        return q @ table.transpose(-2, -1)
    if equation == "bhwc,wkc->bhwk":
        return (q.transpose(1, 2) @ table.transpose(-2, -1)).transpose(1, 2)
    raise ValueError(f"Unexpected relative-position contraction: {equation}")


def trace_encoder(encoder, tensor, path, names, opset):
    from contextlib import ExitStack
    from unittest.mock import patch

    with ExitStack() as stack:
        if encoder.sam2:
            trunk = encoder.model.image_encoder.trunk
            fixed = trunk._get_pos_embed((256, 256)).detach()
            stack.enter_context(patch.object(trunk, "_get_pos_embed", lambda hw: fixed))
        if opset == 11:
            if encoder.sam2:
                stack.enter_context(patch.object(torch.nn.functional, "scaled_dot_product_attention", attention))
            else:
                stack.enter_context(patch.object(torch, "einsum", relative_product))
        torch.onnx.export(encoder, tensor, str(path), opset_version=opset,
                          input_names=["image"], output_names=names, dynamo=False)
