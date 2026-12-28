import torch
import torch.nn as nn
import torch.nn.functional as F
import copy


class TransformerEncoderLayer(nn.Module):

    def __init__(self, embed_dim=1936, nhead=4, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, nhead, dropout=dropout)

        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, input_key_padding_mask):
        # Ensure key_padding_mask has the right dtype for MultiheadAttention
        if input_key_padding_mask is not None and input_key_padding_mask.dtype is not torch.bool:
            input_key_padding_mask = input_key_padding_mask.to(torch.bool)

        # src: [L, N, E], input_key_padding_mask: [N, L] (bool)
        src2, local_attention_weights = self.self_attn(
            src, src, src,
            key_padding_mask=input_key_padding_mask
        )

        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src, local_attention_weights


class TransformerDecoderLayer(nn.Module):

    def __init__(self, embed_dim=1936, nhead=4, dim_feedforward=2048, dropout=0.1):
        super().__init__()

        self.multihead2 = nn.MultiheadAttention(embed_dim, nhead, dropout=dropout)

        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)

        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, global_input, input_key_padding_mask, position_embed):
        # Ensure key_padding_mask has the right dtype for MultiheadAttention
        if input_key_padding_mask is not None and input_key_padding_mask.dtype is not torch.bool:
            input_key_padding_mask = input_key_padding_mask.to(torch.bool)

        # global_input: [L, N, E], position_embed: [L, N, E], mask: [N, L]
        tgt2, global_attention_weights = self.multihead2(
            query=global_input + position_embed,
            key=global_input + position_embed,
            value=global_input,
            key_padding_mask=input_key_padding_mask
        )
        tgt = global_input + self.dropout2(tgt2)
        tgt = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(F.relu(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)

        return tgt, global_attention_weights


class TransformerEncoder(nn.Module):

    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, input, input_key_padding_mask):
        # input: [L, N, E], mask: [N, L]
        output = input
        weights = torch.zeros(
            [self.num_layers, output.shape[1], output.shape[0], output.shape[0]],
            device=output.device
        )

        for i, layer in enumerate(self.layers):
            output, local_attention_weights = layer(output, input_key_padding_mask)
            weights[i] = local_attention_weights

        if self.num_layers > 0:
            return output, weights
        else:
            return output, None


class TransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, embed_dim):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, global_input, input_key_padding_mask, position_embed):
        # global_input: [L, N, E], mask: [N, L], position_embed: [L, N, E]
        output = global_input
        weights = torch.zeros(
            [self.num_layers, output.shape[1], output.shape[0], output.shape[0]],
            device=output.device
        )

        for i, layer in enumerate(self.layers):
            output, global_attention_weights = layer(
                output,
                input_key_padding_mask,
                position_embed
            )
            weights[i] = global_attention_weights

        if self.num_layers > 0:
            return output, weights
        else:
            return output, None


class transformer(nn.Module):
    ''' Spatial Temporal Transformer
        local_attention: spatial encoder
        global_attention: temporal decoder
        position_embedding: frame encoding (window_size*dim)
        mode: both  -- use the features from both frames in the window
              latter -- use the features from the latter frame in the window
    '''
    def __init__(self, enc_layer_num=1, dec_layer_num=3, embed_dim=1936, nhead=8,
                 dim_feedforward=2048, dropout=0.1, mode=None):
        super(transformer, self).__init__()
        self.mode = mode

        encoder_layer = TransformerEncoderLayer(
            embed_dim=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        self.local_attention = TransformerEncoder(encoder_layer, enc_layer_num)

        decoder_layer = TransformerDecoderLayer(
            embed_dim=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        self.global_attention = TransformerDecoder(decoder_layer, dec_layer_num, embed_dim)

        # present and next frame
        self.position_embedding = nn.Embedding(2, embed_dim)
        nn.init.uniform_(self.position_embedding.weight)

    def forward(self, features, im_idx):
        """
        features: [R, D]    (R = number of relations across all frames)
        im_idx:   [R]       (which frame each relation belongs to, 0..b-1)
        """
        rel_idx = torch.arange(im_idx.shape[0], device=features.device)

        # l = max number of relations in any single frame
        l = torch.sum(im_idx == torch.mode(im_idx)[0])
        b = int(im_idx[-1].item() + 1)

        # rel_input: [L, N, D]  (L=l, N=b)
        rel_input = torch.zeros([l, b, features.shape[1]], device=features.device)

        # masks: [N, L]   True where we want to IGNORE (padding positions)
        masks = torch.zeros([b, l], dtype=torch.bool, device=features.device)

        # fill rel_input and masks
        for i in range(b):
            count_i = torch.sum(im_idx == i)
            if count_i > 0:
                rel_input[:count_i, i, :] = features[im_idx == i]
                masks[i, count_i:] = True  # pad after valid entries
            else:
                # whole row for that frame is padding
                masks[i, :] = True

        # spatial encoder
        local_output, local_attention_weights = self.local_attention(rel_input, masks)
        # local_output: [L, N, D] -> [N, L, D] -> flatten -> keep non-padded
        local_output = (
            local_output.permute(1, 0, 2)
            .contiguous()
            .view(-1, features.shape[1])
        )[~masks.view(-1)]

        # temporal
        global_input = torch.zeros([l * 2, b - 1, features.shape[1]], device=features.device)
        position_embed = torch.zeros([l * 2, b - 1, features.shape[1]], device=features.device)
        idx = -torch.ones([l * 2, b - 1], device=features.device)
        idx_plus = -torch.ones([l * 2, b - 1], dtype=torch.long, device=features.device)

        # sliding window size = 2
        for j in range(b - 1):
            frame_mask = (im_idx == j) | (im_idx == j + 1)
            count_j = torch.sum(frame_mask)

            if count_j > 0:
                global_input[:count_j, j, :] = local_output[frame_mask]
                idx[:count_j, j] = im_idx[frame_mask]
                idx_plus[:count_j, j] = rel_idx[frame_mask]

                # position embeddings: first chunk = frame j, next chunk = frame j+1
                c_j = torch.sum(im_idx == j)
                c_j1 = torch.sum(im_idx == j + 1)
                if c_j > 0:
                    position_embed[:c_j, j, :] = self.position_embedding.weight[0]
                if c_j1 > 0:
                    position_embed[c_j:c_j + c_j1, j, :] = self.position_embedding.weight[1]

        # global_masks: [N, L] (bool) for decoder
        global_masks = (
            torch.sum(global_input.view(-1, features.shape[1]), dim=1) == 0
        ).view(l * 2, b - 1).permute(1, 0)

        global_output, global_attention_weights = self.global_attention(
            global_input,
            global_masks,
            position_embed
        )

        output = torch.zeros_like(features)

        if self.mode == 'both':
            # use both windows
            for j in range(b - 1):
                if j == 0:
                    output[im_idx == j] = global_output[:, j][idx[:, j] == j]

                if j == b - 2:
                    output[im_idx == j + 1] = global_output[:, j][idx[:, j] == j + 1]
                else:
                    output[im_idx == j + 1] = (
                        global_output[:, j][idx[:, j] == j + 1] +
                        global_output[:, j + 1][idx[:, j + 1] == j + 1]
                    ) / 2

        elif self.mode == 'latter':
            # only use latter frame window
            for j in range(b - 1):
                if j == 0:
                    output[im_idx == j] = global_output[:, j][idx[:, j] == j]
                output[im_idx == j + 1] = global_output[:, j][idx[:, j] == j + 1]

        return output, global_attention_weights, local_attention_weights


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])